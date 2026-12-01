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
        root = plan.mapping.local_root
        if root is not None:
            root = os.path.abspath(os.path.expanduser(root))
        local, _ = _accesses(FileManifest.from_plan(plan), local_root=root)
        return cls(local=local)

    @classmethod
    def from_record(cls, record, *, other_namespace=None):
        namespace = filesystem_namespace(record)
        directory = record.execution.directory
        include_target = directory.remote is not None and (
            other_namespace is None or _same_namespace(namespace, other_namespace)
        )
        local, target = _accesses(record.files, directory, phase=record.file_state,
                                  include_target=include_target)
        return cls(local, target, namespace, record.key)


def _reference_projector(directory, manifest, *, remote, local_root=None):
    mapping = manifest.mapping if manifest is not None else None
    unmapped = manifest is not None and mapping is None
    root = local_root if mapping is None else mapping.remote_root if remote else mapping.local_root
    pattern_root = root if root is not None and has_file_magic(root) else None

    def project(entry):
        path = entry.remote_path if remote else entry.local_path
        if remote and path is None and unmapped and entry.local_path is not None:
            path = os.path.relpath(entry.local_path, directory.local)
        if path is None:
            return None
        if remote:
            path = os.path.normpath(path if os.path.isabs(path) else os.path.join(directory.remote, path))
        pattern = entry.is_pattern()
        return FileReference(path, pattern, entry.kind in ("directory", "tree"),
                             pattern_root if pattern else None)

    return project


def reservation_references(entries, directory=None, *, remote=False, manifest=None):
    """Project all names on one filesystem without expanding declarations."""
    project = _reference_projector(directory, manifest, remote=remote)
    return frozenset(ref for entry in entries if (ref := project(entry)) is not None)


def _accesses(files, directory=None, *, phase=RunFileState.NEW, include_target=False, local_root=None):
    """Classify each role once, then project its accesses into both namespaces.

    New reservations and historical reactivation are checked atomically.
    Ordinary staging/discovery replaces declarations by members within their
    lexical scope; later phases may release but must not acquire new accesses.
    """
    separate = directory is not None and directory.remote is not None and not files.shared_filesystem
    outputs = files.outputs
    read, write, both, none = (True, False), (False, True), (True, True), (False, False)
    processing = phase in (RunFileState.READY, RunFileState.POSTPROCESSING) and outputs.captured_at is not None
    producing = not processing and not phase.is_finalizing

    def group(entries, local, target):
        return ((entry, local, target) for entry in entries)

    if processing:
        # Keep cache names and captured members in the same local result
        # selection used by collection, including their shared target names.
        selected = chain(
            (entry for entry in files.inputs
             if entry.local_path is not None and (
                 files.inputs_materialized and entry.version is not None
                 or entry.kind == "directory" and entry.availability_state == "available"
             )),
            (entry for role, entries in outputs.result_groups() for entry in entries
             if (not entry.is_pattern() if role == "cache" else entry.version is not None
                 or entry.kind == "directory" and entry.availability_state == "available")),
        )
        accesses = group(selected, read, read if files.shared_filesystem else none)
    elif phase.is_finalizing:
        download = separate and (files.mapping is None or files.output_sync != FileSyncPolicy.NEVER)
        results = (entry for _, entries in outputs.result_groups() for entry in entries)
        accesses = chain(group(files.inputs, read, none if separate else read),
                         group(results, write if download else read, read))
    else:
        separate_local = separate and files.mapping is not None
        produce = not separate_local or files.output_sync != FileSyncPolicy.NEVER
        upload = files.mapping is not None and files.input_sync != FileSyncPolicy.NEVER
        accesses = chain(
            group(files.inputs, read, both if upload else read),
            group(outputs.caches, both if produce else read, both),
            ((entry, none if separate_local and not entry.collect else write if produce else read, write)
             for entry in chain(outputs.stream_entries, outputs.entries)),
        )

    local = (set(), set())
    target = (set(), set()) if include_target else None
    project_local = _reference_projector(directory, files, remote=False, local_root=local_root)
    project_target = _reference_projector(directory, files, remote=True) if include_target else None

    def add(sets, project, entry, read, write):
        if (read or write) and (ref := project(entry)) is not None:
            if read:
                sets[0].add(ref)
            if write:
                sets[1].add(ref)

    for entry, (local_read, local_write), (target_read, target_write) in accesses:
        caller_write = producing and entry.write and entry.local_path is not None
        add(local, project_local, entry, local_read, local_write or caller_write)
        if include_target:
            add(target, project_target, entry, target_read,
                target_write or (caller_write and files.shared_filesystem))

    return tuple(map(frozenset, local)), None if target is None else tuple(map(frozenset, target))


def _local_references(references, identities):
    return {ref if path == ref.path else replace(ref, path=path)
            for ref in references for path in identities(ref.path)}


def _same_namespace(first, second):
    return first == second or ("unknown",) in (first, second)


def _reservation(record, *, other_namespace=None):
    return (FileReservation.from_record(record, other_namespace=other_namespace)
            if isinstance(record, RunRecord) else record)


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
