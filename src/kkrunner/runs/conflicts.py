"""Read/write reservations across local and target filesystem namespaces."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import chain
from uuid import uuid4

from kkrunner.targets import LocalTarget
from kkrunner.execution import RunFileState
from kkrunner.files.paths import local_path_identities, paths_overlap
from kkrunner.files.manifest import FileManifest, FileSyncPolicy, InputFiles
from kkrunner.runs.records import RunRecord
from kkrunner.runs.model import WorkingDirectory


@dataclass(frozen=True)
class FileReservation:
    """A live client filesystem operation, not a calculation or history record."""

    local: tuple[frozenset[FileReference], frozenset[FileReference]] = (frozenset(), frozenset())
    remote: tuple[frozenset[FileReference], frozenset[FileReference]] | None = None
    namespace: tuple[str, ...] = ("local",)
    id: str = field(default_factory=lambda: uuid4().hex)

    @classmethod
    def from_plan(cls, plan):
        directory = WorkingDirectory(os.path.abspath(os.fspath(plan.directory)))
        reads, writes = _manifest_accesses(
            FileManifest.from_plan(plan, directory=directory.local), directory,
            remote=False, aliases=False,
        )
        return cls(local=(frozenset(reads), frozenset(writes)))

    @property
    def key(self):
        return ("file-reservation", self.id)


def _has_remote(record):
    return (record.remote is not None if isinstance(record, FileReservation)
            else record.execution.directory.remote is not None)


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


def _entry_references(entries, directory, *, remote, infer_remote=False, aliases=True):
    def path(entry):
        if entry is None:
            return None
        value = entry.remote_path if remote else entry.local_path
        if remote and value is None and entry.local_path is not None and infer_remote:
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
        identities = (target,) if remote or not aliases else local_path_identities(target)
        pattern = entry.is_pattern()
        for identity in identities:
            yield entry, FileReference(identity, pattern, entry.kind in ("directory", "tree"))


def reservation_references(entries, directory, *, remote=False):
    """Explicit accesses, with no inferred counterpart or frozen local aliases."""
    return frozenset(ref for _, ref in _entry_references(
        entries, directory, remote=remote, aliases=False,
    ))


def _manifest_accesses(files, directory, *, remote, collecting=False, aliases=True):
    """Resolve declared read/write paths on the execution host."""
    def references(entries):
        return _entry_references(entries, directory, remote=remote,
                                 infer_remote=files.mapping is None, aliases=aliases)

    def accesses(entries):
        return {ref for _, ref in references(entries)}

    caches = files.caches
    outputs = chain(files.outputs.stream_entries, files.outputs.entries)
    if collecting:
        # Collection reads the producer's results. The client may also
        # need local inputs for subsequent interpretation.
        results = chain((entry for entry in outputs if entry.collect), caches)
        separate = directory.remote is not None and not files.shared_filesystem
        if remote and separate:
            return accesses(results), set()
        reads = accesses(files.inputs)
        if separate and (files.mapping is None or files.output_sync != FileSyncPolicy.NEVER):
            return reads, accesses(results)
        return reads | accesses(results), set()

    separate_local = (not remote and directory.remote is not None
                      and files.mapping is not None and not files.shared_filesystem)
    produce = not separate_local or files.output_sync != FileSyncPolicy.NEVER
    upload = remote and files.mapping is not None and files.input_sync != FileSyncPolicy.NEVER
    reads, writes = set(), set()
    for entry, ref in references(files.inputs):
        reads.add(ref)
        if upload or (not remote and entry.write):
            writes.add(ref)
    for entry, ref in references(caches):
        reads.add(ref)
        if produce or (not remote and entry.write):
            writes.add(ref)
    # Uncollected outputs on a separate filesystem have no local access,
    # unless the caller explicitly writes them.
    outputs = (entry for entry in outputs if not separate_local or entry.collect or entry.write)
    for entry, ref in references(outputs):
        if not separate_local or entry.collect:
            (writes if produce else reads).add(ref)
        if not remote and entry.write:
            writes.add(ref)
    return reads, writes


def _add_version_references(files, references):
    """Add captured paths not already projected from the owning entries."""
    inputs = files.inputs if isinstance(files.inputs, InputFiles) else ()
    for entry in chain(inputs, files.outputs.collected()):
        if entry.version is None:
            continue
        path = os.path.normpath(entry.version.path)
        if FileReference(path) not in references:
            references.update(FileReference(identity) for identity in local_path_identities(path))


def _reservation_accesses(record, *, remote=None):
    """Reserve the accesses of the current file phase, not historical references."""
    remote = _has_remote(record) if remote is None else remote
    if isinstance(record, FileReservation):
        if remote:
            return record.remote or (frozenset(), frozenset())
        # Resolve local identities on each scan, including temporary scopes.
        return tuple({FileReference(identity, ref.pattern, ref.directory)
                      for ref in references for identity in local_path_identities(ref.path)}
                     for references in record.local)
    files = record.files
    directory = record.execution.directory
    if record.file_state.is_finalizing:
        return _manifest_accesses(files, directory, remote=remote, collecting=True)
    if (record.file_state not in (RunFileState.READY, RunFileState.POSTPROCESSING)
            or files.captured_at is None):
        return _manifest_accesses(files, directory, remote=remote)
    if remote:
        if not files.shared_filesystem:
            return set(), set()
        # Shared files may be accessed through a different local mount by
        # another client. Retain the declared target aliases conservatively.
        reads, writes = _manifest_accesses(files, directory, remote=True)
        return reads | writes, set()

    # Cache paths remain reserved during processing, without hashing their
    # mutable contents or expanding the original wildcard declarations.
    reads = {ref for _, ref in _entry_references(
        (entry for entry in files.caches if not entry.is_pattern()), directory,
        remote=False,
    )}
    # A recorded directory is a namespace declaration, not a content version.
    reads.update(ref for _, ref in _entry_references(
        (entry for entry in chain(files.inputs, files.outputs.collected())
         if entry.kind == "directory" and entry.availability_state == "available"),
        directory, remote=False,
    ))
    _add_version_references(files, reads)
    return reads, set()


def filesystem_namespace(record):
    """Identity of the execution filesystem, shared by reservations and cleanup."""
    if isinstance(record, FileReservation):
        return record.namespace
    transport = record.execution.target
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
        remote = _has_remote(record)
    references = {ref for _, ref in _entry_references(
        record.files.namespace_entries(), record.execution.directory, remote=remote,
        infer_remote=record.files.mapping is None,
    )}
    if not remote:
        _add_version_references(record.files, references)
    return references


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


def _conflicting_accesses(left_remote, left_namespace, right, left_accesses):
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
    right_remote = _has_remote(right)
    if left_remote or right_remote:
        right_namespace = filesystem_namespace(right)
        if left_namespace == right_namespace or ("unknown",) in (left_namespace, right_namespace):
            right_target = _reservation_accesses(right, remote=True) if right_remote else right_local
            yield from matches(left_accesses(left_remote), right_target, "target")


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
    left_remote = _has_remote(left)
    if not any(left_accesses(False)) and not (left_remote and any(left_accesses(True))):
        return

    left_namespace = filesystem_namespace(left)
    for right in candidates:
        matches = _conflicting_accesses(left_remote, left_namespace, right, left_accesses)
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
