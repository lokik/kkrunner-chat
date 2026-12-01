"""Read/write reservations across local and target filesystem namespaces."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import chain
from uuid import uuid4

from kkrunner.targets import LocalTarget
from kkrunner.execution import RunFileState
from kkrunner.files.paths import FileReference, local_path_identities, local_references, reference_projector
from kkrunner.files.manifest import FileManifest, FileSyncPolicy
from kkrunner.runs.records import RunRecord


_EMPTY_ACCESSES = (frozenset(), frozenset())


@dataclass(frozen=True)
class FileReservation:
    """Read/write footprint; only scoped operations retain it between scans."""

    local: tuple[frozenset[FileReference], frozenset[FileReference]] = _EMPTY_ACCESSES
    target: tuple[frozenset[FileReference], frozenset[FileReference]] = _EMPTY_ACCESSES
    namespace: tuple = ("local",)
    key: tuple = field(default_factory=lambda: ("file-reservation", uuid4().hex))

    @property
    def empty(self):
        return not any(self.local) and not any(self.target)

    @classmethod
    def from_plan(cls, plan):
        root = plan.mapping.local_root
        if root is not None:
            root = os.path.abspath(os.path.expanduser(root))
        files = FileManifest.from_plan(plan)
        project = reference_projector(None, files, remote=False, local_root=root)
        streams = (entry for entry in (files.outputs.stdout, files.outputs.stderr) if entry is not None)
        writable = (entry for entry in chain(files.inputs, files.outputs.entries, files.outputs.caches)
                    if entry.write)
        return cls(local=(frozenset(map(project, files.inputs)),
                          frozenset(map(project, chain(streams, writable)))))

    @classmethod
    def from_record(cls, record, *, other_namespace=None):
        if record.file_state.is_terminal:
            return cls(key=record.key)
        namespace = filesystem_namespace(record)
        directory = record.execution.directory
        include_target = directory.remote is not None and (
            other_namespace is None or same_filesystem_namespace(namespace, other_namespace)
        )
        local, target = _accesses(record.files, directory, phase=record.file_state,
                                  include_target=include_target)
        return cls(local, target, namespace, record.key)


def reservation_references(entries, directory=None, *, remote=False, manifest=None):
    """Project all names on one filesystem without expanding declarations."""
    project = reference_projector(directory, manifest, remote=remote)
    return frozenset(ref for entry in entries if (ref := project(entry)) is not None)


def _accesses(files, directory, *, phase, include_target):
    """Classify each role once, then project its accesses into both namespaces.

    New reservations and historical reactivation are checked atomically.
    Ordinary staging/discovery replaces declarations by members within their
    lexical scope; later phases may release but must not acquire new accesses.
    """
    separate = directory.remote is not None and not files.shared_filesystem
    outputs = files.outputs
    read, write, both, none = (True, False), (False, True), (True, True), (False, False)
    processing = phase in (RunFileState.READY, RunFileState.POSTPROCESSING)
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
        download = separate and files.output_sync != FileSyncPolicy.NEVER
        results = (entry for _, entries in outputs.result_groups() for entry in entries)
        accesses = chain(group(files.inputs, read, none if separate else read),
                         group(results, write if download else read, read))
    else:
        produce = not separate or files.output_sync != FileSyncPolicy.NEVER
        upload = separate and files.input_sync != FileSyncPolicy.NEVER
        accesses = chain(
            group(files.inputs, read, both if upload else read),
            group(outputs.caches, both if produce else read, both),
            ((entry, none if separate and not entry.collect else write if produce else read, write)
             for entry in outputs.entries),
        )

    local = (set(), set())
    target = (set(), set()) if include_target else None
    project_local = reference_projector(directory, files, remote=False)
    project_target = reference_projector(directory, files, remote=True) if include_target else None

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

    return tuple(map(frozenset, local)), _EMPTY_ACCESSES if target is None else tuple(map(frozenset, target))


def same_filesystem_namespace(first, second):
    """Compare execution namespaces conservatively when either is unknown."""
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
    return local_references(references, lru_cache(maxsize=None)(local_path_identities))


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
    if same_filesystem_namespace(left.namespace, right.namespace):
        yield from _conflicting_accesses(left.target, right.target, "target")


def conflicting_runs(left, candidates, *, all_details=False):
    """Compare actual accesses, independent of the reservation's source."""
    left = _reservation(left)
    if left.empty:
        return

    # Alias resolution is scan-local, not part of a persistent footprint.
    identities = lru_cache(maxsize=None)(local_path_identities)
    # Only the four local role sets of the current pair need projections.
    aliases = lru_cache(maxsize=4)(lambda refs: local_references(refs, identities))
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
