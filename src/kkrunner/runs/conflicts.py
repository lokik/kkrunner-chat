"""Read/write reservations across local and target filesystem namespaces."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from uuid import uuid4

from kkrunner.targets import LocalTarget, Target
from kkrunner.execution import RunFileState
from kkrunner.files.paths import local_path_identities, paths_overlap
from kkrunner.files.manifest import FileManifest, FileSyncPolicy
from kkrunner.runs.records import RunRecord
from kkrunner.runs.model import WorkingDirectory


@dataclass(frozen=True)
class FileReservation:
    """A live client filesystem operation, not a calculation or history record."""

    files: FileManifest
    directory: WorkingDirectory
    target: Target = field(default_factory=LocalTarget)
    id: str = field(default_factory=lambda: uuid4().hex)

    @property
    def key(self):
        return ("file-reservation", self.id)


def _location(record):
    return record.execution if isinstance(record, RunRecord) else record


@dataclass(frozen=True)
class FileReference:
    """An ephemeral filesystem reference, with its declaration semantics."""

    path: str
    pattern: bool = False
    directory: bool = False

    def overlaps(self, other):
        return paths_overlap(
            self.path, other.path, first_pattern=self.pattern, second_pattern=other.pattern,
            first_directory=self.directory, second_directory=other.directory,
        )


def _entry_references(record, entries, *, remote):
    files = record.files
    directory = _location(record).directory

    def path(entry):
        if entry is None:
            return None
        value = entry.remote_path if remote else entry.local_path
        if remote and value is None and entry.local_path is not None and files.mapping is None:
            # Unmapped legacy declarations are relative to the working
            # directory. A resolved mapping is explicit: a missing side
            # means that side is not accessed (e.g. historical retrieval).
            local = entry.local_path
            if not os.path.isabs(local):
                local = os.path.join(directory.local, local)
            relative = os.path.relpath(local, directory.local)
            return os.path.normpath(os.path.join(directory.remote, relative))
        if value is None:
            return None
        return os.path.normpath(value if os.path.isabs(value) else os.path.join(directory.remote if remote else directory.local, value))

    for entry in entries:
        target = path(entry)
        if target is None:
            continue
        identities = (target,) if remote else local_path_identities(target)
        pattern = files.is_pattern(entry)
        for identity in identities:
            yield entry, FileReference(identity, pattern, entry.kind in ("directory", "tree"))


def _manifest_accesses(record, *, remote=None, collecting=False):
    """Resolve declared read/write paths on the execution host."""
    files = record.files
    directory = _location(record).directory
    remote = directory.remote is not None if remote is None else remote

    def accesses(entries):
        return {ref for _, ref in _entry_references(record, entries, remote=remote)}

    caches = files.caches
    outputs = (*files.stream_entries, *files.outputs)
    if collecting:
        # Collection only reads the producer's published artifacts. The
        # client may still need local inputs for subsequent interpretation.
        artifacts = (*(entry for entry in outputs if entry.collect), *caches)
        separate = directory.remote is not None and not files.shared_filesystem
        if remote and separate:
            return accesses(artifacts), set()
        reads = accesses(files.input_entries)
        if separate and (files.mapping is None or files.mapping.output_sync != FileSyncPolicy.NEVER):
            return reads, accesses(artifacts)
        return reads | accesses(artifacts), set()

    separate_local = (not remote and directory.remote is not None
                      and files.mapping is not None and not files.shared_filesystem)
    produce = not separate_local or files.mapping.output_sync != FileSyncPolicy.NEVER
    upload = remote and files.mapping is not None and files.mapping.input_sync != FileSyncPolicy.NEVER
    reads, writes = set(), set()
    for entry, ref in _entry_references(record, files.input_entries, remote=remote):
        reads.add(ref)
        if upload or (not remote and entry.write):
            writes.add(ref)
    for entry, ref in _entry_references(record, caches, remote=remote):
        reads.add(ref)
        if produce or (not remote and entry.write):
            writes.add(ref)
    # Uncollected outputs on a separate filesystem have no local access,
    # unless the caller explicitly writes them.
    outputs = (entry for entry in outputs if not separate_local or entry.collect or entry.write)
    for entry, ref in _entry_references(record, outputs, remote=remote):
        if not separate_local or entry.collect:
            (writes if produce else reads).add(ref)
        if not remote and entry.write:
            writes.add(ref)
    return reads, writes


def _add_version_references(files, references):
    """Add captured paths not already projected from the owning entries."""
    paths = {os.path.normpath(entry.version.path)
             for entry in (*(files.input_members or ()), *files.collected_output_entries)
             if entry.version is not None}
    for path in paths:
        if FileReference(path) not in references:
            references.update(FileReference(identity) for identity in local_path_identities(path))


def _reservation_accesses(record, *, remote=None):
    """Reserve the accesses of the current file phase, not historical references."""
    files = record.files
    if isinstance(record, FileReservation):
        return _manifest_accesses(record, remote=remote)
    if record.file_state.is_finalizing:
        return _manifest_accesses(record, remote=remote, collecting=True)
    if (record.file_state not in (RunFileState.READY, RunFileState.POSTPROCESSING)
            or files.captured_at is None):
        return _manifest_accesses(record, remote=remote)
    remote = _location(record).directory.remote is not None if remote is None else remote
    if remote:
        if not files.shared_filesystem:
            return set(), set()
        # Shared files may be accessed through a different local mount by
        # another client. Retain the declared target aliases conservatively.
        reads, writes = _manifest_accesses(record, remote=True)
        return reads | writes, set()

    # Cache paths remain reserved during processing, without hashing their
    # mutable contents or expanding the original wildcard declarations.
    reads = {ref for _, ref in _entry_references(
        record, (entry for entry in files.caches if not files.is_pattern(entry)),
        remote=False,
    )}
    # A recorded directory is a namespace declaration, not a content version.
    reads.update(ref for _, ref in _entry_references(
        record, (entry for entry in (*files.input_entries, *files.collected_output_entries)
                 if entry.kind == "directory" and entry.availability_state == "available"),
        remote=False,
    ))
    _add_version_references(files, reads)
    return reads, set()


def filesystem_namespace(record):
    """Identity of the execution filesystem, shared by reservations and cleanup."""
    transport = _location(record).target
    if isinstance(transport, LocalTarget):
        return ("local",)
    mapping = record.files.mapping
    if mapping is not None and mapping.filesystem_id is not None:
        return ("filesystem", mapping.filesystem_id)
    from kkrunner.targets import SshTarget

    if isinstance(transport, SshTarget):
        return ("ssh", str(transport.host).rsplit("@", 1)[-1].lower())
    # An unsupported transport must not be mistaken for the local filesystem.
    return ("unknown",)


def referenced_paths(record, *, remote=None):
    """All declared references and captured local versions, without expanding globs."""
    if remote is None:
        remote = _location(record).directory.remote is not None
    references = {ref for _, ref in _entry_references(record, record.files.entries, remote=remote)}
    if not remote:
        _add_version_references(record.files, references)
    return references


def _compare_target_filesystems(left, right):
    """Compare target paths only when they add a namespace beyond local paths."""
    if _location(left).directory.remote is None and _location(right).directory.remote is None:
        return False
    first, second = filesystem_namespace(left), filesystem_namespace(right)
    return first == second or ("unknown",) in (first, second)


def file_reference_overlaps(path, reference, *, directory=False):
    """Whether removing an exact file or directory would affect a reference."""
    return FileReference(path, directory=directory).overlaps(reference)


@dataclass(frozen=True)
class FileConflict:
    """A conflicting pair of declared file accesses, on one filesystem."""

    namespace: str
    first_path: str
    first_access: str
    second_path: str
    second_access: str


def _conflicting_accesses(left, right, left_accesses):
    """Yield conflicting accesses lazily; both decisions and reports use this rule."""
    def matches(first, second, namespace):
        reads1, writes1 = first
        reads2, writes2 = second
        for access1, paths1, access2, paths2 in (
            ("write", writes1, "write", writes2),
            ("write", writes1, "read", reads2),
            ("read", reads1, "write", writes2),
        ):
            if not paths1 or not paths2:
                continue
            # The projection already normalizes exact paths and includes their
            # local aliases. Only patterns and directories need pairwise tests.
            special = tuple(ref for ref in paths2 if ref.pattern or ref.directory)
            for ref1 in paths1:
                if ref1.pattern or ref1.directory:
                    candidates = paths2
                else:
                    if ref1 in paths2:
                        yield FileConflict(namespace, ref1.path, access1, ref1.path, access2)
                    candidates = special
                for ref2 in candidates:
                    if ref1.overlaps(ref2):
                        yield FileConflict(namespace, ref1.path, access1, ref2.path, access2)

    right_local = _reservation_accesses(right, remote=False)
    yield from matches(left_accesses(False), right_local, "local")
    if _compare_target_filesystems(left, right):
        right_target = (_reservation_accesses(right, remote=True)
                        if _location(right).directory.remote is not None else right_local)
        yield from matches(
            left_accesses(_location(left).directory.remote is not None),
            right_target, "target",
        )


def conflicting_runs(left, candidates, *, all_details=False):
    """Compare one reservation with many, resolving its namespace once per scan.

    Return each conflicting record and either the first collision or all
    sorted collision details. The projection is local to this invocation.
    """
    @lru_cache(maxsize=2)
    def left_accesses(remote):
        return _reservation_accesses(left, remote=remote)

    # No record can conflict with an operation that accesses no files.
    # Do not consume the lazy candidate iterable (which can load history).
    if not any(left_accesses(False)) and not (
        _location(left).directory.remote is not None and any(left_accesses(True))
    ):
        return

    for right in candidates:
        matches = _conflicting_accesses(left, right, left_accesses)
        if all_details:
            details = tuple(sorted(set(matches), key=lambda item: (
                item.namespace, item.first_access != "write", item.second_access != "write",
                item.first_path, item.second_path,
            )))
        else:
            first = next(matches, None)
            details = () if first is None else (first,)
        if details:
            yield right, details


def conflicting_files(left: RunRecord | FileReservation, right: RunRecord | FileReservation) -> tuple[FileConflict, ...]:
    """Describe collisions, including conservative wildcard overlaps."""
    return next((details for _, details in conflicting_runs(left, (right,), all_details=True)), ())


def submission_conflicts(left: RunRecord | FileReservation, right: RunRecord | FileReservation) -> bool:
    """Conservatively exclude overlapping declared read/write operations."""
    return next(conflicting_runs(left, (right,)), None) is not None
