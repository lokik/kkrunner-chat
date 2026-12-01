"""Read/write reservations across local and target filesystem namespaces."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import chain
from uuid import uuid4

from kkrunner.targets import LocalTarget
from kkrunner.execution import RunFileState
from kkrunner.files.paths import has_file_magic, local_path_identities, paths_overlap, quote_pattern_root
from kkrunner.files.manifest import FileManifest, FileSyncPolicy
from kkrunner.runs.records import RunRecord


@dataclass(frozen=True)
class FileReference:
    """An ephemeral filesystem reference, with its declaration semantics."""

    path: str
    pattern: bool = False
    directory: bool = False
    pattern_root: str | None = None

    def overlaps(self, other):
        return paths_overlap(
            quote_pattern_root(self.path, self.pattern_root),
            quote_pattern_root(other.path, other.pattern_root),
            first_pattern=self.pattern, second_pattern=other.pattern,
            first_directory=self.directory, second_directory=other.directory,
        )


@dataclass(frozen=True)
class FileReservation:
    """Read/write footprint; only scoped operations retain it between scans."""

    local: tuple[frozenset[FileReference], frozenset[FileReference]] = (frozenset(), frozenset())
    target: tuple[frozenset[FileReference], frozenset[FileReference]] | None = None
    namespace: tuple = ("local",)
    key: tuple = field(default_factory=lambda: ("file-reservation", uuid4().hex))

    @property
    def empty(self):
        return not any(self.local) and not (self.target and any(self.target))

    @classmethod
    def from_plan(cls, plan):
        return cls(local=tuple(map(frozenset, _manifest_accesses(FileManifest.from_plan(plan)))))

    @classmethod
    def from_record(cls, record, *, other_namespace=None):
        namespace = filesystem_namespace(record)
        target = (tuple(map(frozenset, _record_accesses(record, remote=True)))
                  if record.execution.directory.remote is not None
                  and (other_namespace is None or _same_namespace(namespace, other_namespace)) else None)
        return cls(tuple(map(frozenset, _record_accesses(record, remote=False))),
                   target, namespace, record.key)


def reservation_references(entries, directory=None, *, remote=False, manifest=None):
    """Project names on the selected filesystem, inferring unmapped declarations only on request."""
    return frozenset(ref for _, ref in _entry_references(
        entries, directory, remote=remote, manifest=manifest,
    ))


def _entry_references(entries, directory, *, remote, manifest):
    mapping = manifest.mapping if manifest is not None else None
    unmapped = manifest is not None and mapping is None
    root = None if mapping is None else mapping.remote_root if remote else mapping.local_root
    pattern_root = root if root is not None and has_file_magic(root) else None
    for entry in entries:
        path = entry.remote_path if remote else entry.local_path
        if remote and path is None and unmapped and entry.local_path is not None:
            # Unmapped target declarations follow the local working directory.
            path = os.path.relpath(entry.local_path, directory.local)
        if path is not None:
            if remote:
                path = os.path.normpath(path if os.path.isabs(path) else os.path.join(directory.remote, path))
            pattern = entry.is_pattern()
            yield entry, FileReference(path, pattern, entry.kind in ("directory", "tree"),
                                       pattern_root if pattern else None)


def _manifest_accesses(files, directory=None, *, remote=False, collecting=False):
    """Classify role accesses for production or collection, then project once."""
    separate = directory is not None and directory.remote is not None and not files.shared_filesystem
    outputs = files.outputs
    if collecting:
        inputs = () if remote and separate else files.inputs
        download = separate and not remote and (files.mapping is None or files.output_sync != FileSyncPolicy.NEVER)
        # Only results with a local destination can be discovered, collected
        # or retained for postprocessing. Remote-only cleanup references
        # are no longer producer reservations.
        results = (entry for entry in chain(outputs.collected(), outputs.caches)
                   if entry.local_path is not None)
        groups = ((inputs, True, False, False), (results, not download, download, False))
    else:
        separate_local = separate and not remote and files.mapping is not None
        produce = not separate_local or files.output_sync != FileSyncPolicy.NEVER
        upload = remote and files.mapping is not None and files.input_sync != FileSyncPolicy.NEVER
        groups = ((files.inputs, True, upload, False),
                  (outputs.caches, True, produce, False),
                  (chain(outputs.stream_entries, outputs.entries), not produce, produce, separate_local))

    reads, writes = set(), set()
    for entries, read, write, collected_only in groups:
        if collected_only:
            entries = (entry for entry in entries if entry.collect or entry.write)
        for entry, ref in _entry_references(entries, directory, remote=remote, manifest=files):
            # Uncollected outputs on a separate local filesystem reserve
            # only an explicit caller write, not a transfer.
            if not collected_only or entry.collect:
                if read:
                    reads.add(ref)
                if write:
                    writes.add(ref)
            if not collecting and not remote and entry.write:
                writes.add(ref)
    return reads, writes


def _local_references(references, identities):
    return {ref if path == ref.path else replace(ref, path=path)
            for ref in references for path in identities(ref.path)}


def _same_namespace(first, second):
    return first == second or ("unknown",) in (first, second)


def _reservation(record, *, other_namespace=None):
    return (FileReservation.from_record(record, other_namespace=other_namespace)
            if isinstance(record, RunRecord) else record)


def _record_accesses(record, *, remote):
    files = record.files
    directory = record.execution.directory
    if record.file_state.is_finalizing:
        return _manifest_accesses(files, directory, remote=remote, collecting=True)
    if (record.file_state not in (RunFileState.READY, RunFileState.POSTPROCESSING)
            or files.outputs.captured_at is None):
        return _manifest_accesses(files, directory, remote=remote)
    if remote and not files.shared_filesystem:
        return set(), set()

    # Postprocessing uses local captured files. On shared filesystems
    # protect those same members through their target aliases.
    # Cache paths remain reserved without hashing or expanding declarations.
    selected = chain(
        (entry for entry in files.outputs.caches if not entry.is_pattern()),
        (entry for entries, captured in ((files.inputs, files.inputs_materialized),
                                         (files.outputs.collected(), True))
         for entry in entries if (captured and entry.version is not None)
         or (entry.kind == "directory" and entry.availability_state == "available")),
    )
    return reservation_references(
        (entry for entry in selected if entry.local_path is not None),
        directory, remote=remote, manifest=files,
    ), set()


def filesystem_namespace(record):
    """Identity of the execution filesystem, shared by reservations and cleanup."""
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
    """All recorded namespace references, without expanding globs."""
    if remote is None:
        remote = record.execution.directory.remote is not None
    references = reservation_references(record.files.namespace_entries(), record.execution.directory,
                                        remote=remote, manifest=record.files)
    if remote:
        return references
    return _local_references(references, lru_cache(maxsize=None)(local_path_identities))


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


def _conflicting_accesses(first, second, namespace, *, first_aliases=None, second_aliases=None):
    """Yield conflicting read/write pairs in one filesystem namespace."""
    reads1, writes1 = first
    reads2, writes2 = second
    for access1, paths1, access2, paths2 in (
        ("write", writes1, "write", writes2),
        ("write", writes1, "read", reads2),
        ("read", reads1, "write", writes2),
    ):
        if not paths1 or not paths2:
            continue
        if first_aliases is not None:
            paths1 = first_aliases(paths1)
        if second_aliases is not None:
            paths2 = second_aliases(paths2)
        # Exact paths already include their local aliases. Only patterns
        # and directories need pairwise tests.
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


def _candidate_conflicts(left, right, aliases):
    yield from _conflicting_accesses(
        left.local, right.local, "local", first_aliases=aliases, second_aliases=aliases,
    )
    if (left.target is not None or right.target is not None) and (
            _same_namespace(left.namespace, right.namespace)):
        yield from _conflicting_accesses(
            left.local if left.target is None else left.target,
            right.local if right.target is None else right.target, "target",
            first_aliases=aliases if left.target is None else None,
            second_aliases=aliases if right.target is None else None,
        )


def conflicting_runs(left, candidates, *, all_details=False):
    """Compare actual accesses, independent of the reservation's source."""
    left = _reservation(left)
    if left.empty:
        return

    # Alias resolution is scan-local, not part of a persistent footprint.
    identities = lru_cache(maxsize=None)(local_path_identities)
    # Only the four local role sets of the current pair need projections.
    aliases = lru_cache(maxsize=4)(lambda refs: _local_references(refs, identities))
    for right in candidates:
        footprint = _reservation(right, other_namespace=left.namespace)
        if footprint.empty:
            continue
        matches = _candidate_conflicts(left, footprint, aliases)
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
