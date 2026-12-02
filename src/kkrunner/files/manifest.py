"""File declarations, transfer policy and captured file availability."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import chain
from pathlib import Path, PurePosixPath
import os
import posixpath
from typing import Literal, Optional

from kkrunner.files.versions import FileState, FileVersion, directory_state
from kkrunner.files.fingerprints import FileFingerprint
from kkrunner.files.paths import normalized_local_path, relative_local_path


@dataclass(frozen=True)
class FileEntry:
    """One file declaration or concrete member with its captured identity."""

    local_path: Optional[str] = None
    remote_path: Optional[str] = None
    availability_state: Literal["pending", "available", "failed", "skipped"] = "pending"
    availability_message: Optional[str] = None
    optional: bool = False
    kind: Literal["file", "directory", "pattern", "tree"] = "file"
    write: bool = False
    version: Optional[FileVersion] = None

    def __post_init__(self):
        if self.local_path is not None:
            object.__setattr__(self, "local_path", normalized_local_path(self.local_path))
        if self.remote_path is not None:
            object.__setattr__(self, "remote_path", os.fspath(self.remote_path))
        if self.local_path is None and self.remote_path is None:
            raise ValueError("A file entry must have at least one location")
        if self.availability_state not in ("pending", "available", "failed", "skipped"):
            raise ValueError("Invalid per-file availability state")
        if self.availability_state == "available" and self.kind in ("pattern", "tree"):
            raise ValueError("Only concrete file entries can be available")
        if self.availability_message is not None and self.availability_state != "failed":
            raise ValueError("An availability error belongs to a failed file")
        if self.version is not None:
            if self.kind != "file" or self.local_path is None:
                raise ValueError("A file version must identify its concrete local file")


    def is_pattern(self):
        """Whether the entry itself declares a glob, independently of its role."""
        return self.kind == "pattern"

    def _local_identity(self):
        # A pattern is an expression, not a filesystem pathname. Files and
        # directory roots, on the other hand, occupy the same namespace.
        return self.local_path, self.is_pattern()




class FileSyncPolicy(str, Enum):
    """Policy controlling transfers between local and remote workspaces."""

    CHANGED = "changed"
    ALWAYS = "always"
    MISSING = "missing"
    NEVER = "never"

    def should_transfer(self, source_exists: bool, destination_exists: bool, *, same_content: bool) -> bool:
        """Decide transfer from presence and verified equality, not digests.

        Only CHANGED needs content equality when both files exist.
        The caller handles missing mandatory files separately.
        """
        if self == FileSyncPolicy.NEVER or not source_exists:
            return False
        if self == FileSyncPolicy.ALWAYS or not destination_exists:
            return True
        return self == FileSyncPolicy.CHANGED and not same_content


def _validate_mapping(mapping):
    """Validate filesystem identity independently of transfer policy."""
    if type(mapping.shared_filesystem) is not bool:
        raise TypeError("shared_filesystem must be a bool")
    if mapping.filesystem_id is not None and (not isinstance(mapping.filesystem_id, str) or not mapping.filesystem_id):
        raise ValueError("filesystem_id must be a nonempty string or None")


def _sync_policy(name, value):
    try:
        return FileSyncPolicy(value).value
    except ValueError as exc:
        raise ValueError(f"Invalid {name} file synchronization policy") from exc


@dataclass(frozen=True)
class FileMapping:
    """Filesystem namespace, independent of any calculation policy.

    Configured roots may be omitted or symbolic. A committed mapping has
    canonical absolute roots and must pass validate() on historical use.
    """

    local_root: str | None = None
    remote_root: str | None = None
    filesystem_id: Optional[str] = None
    shared_filesystem: bool = False

    def __post_init__(self):
        for name in ("local_root", "remote_root"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, os.fspath(value))
        _validate_mapping(self)

    def canonicalized(self, target):
        """Freeze the configured local root before preprocessing."""
        if target.is_local:
            return self
        local = Path(self.local_root or Path.home()).expanduser().resolve()
        return replace(self, local_root=os.fspath(local))

    def resolve(self, target):
        """Resolve the target root using the already frozen local root."""
        root = self.remote_root if self.remote_root is not None else "~"
        if posixpath.isabs(root):
            root = posixpath.normpath(root)
        else:
            if root != "~" and not root.startswith("~/"):
                root = "~/" + root
            root = target.resolve_path(root)
        if not posixpath.isabs(root):
            raise ValueError(f"Resolved remote root must be absolute: {root}")
        return replace(self, remote_root=posixpath.normpath(root))

    def validate(self):
        """Check an established namespace without changing its recorded roots."""
        if self.local_root is None:
            raise ValueError("Recorded local root must be canonical and absolute")
        local = Path(self.local_root)
        if local.resolve() != local:
            raise ValueError(f"Recorded local root is no longer canonical: {local}")
        if self.remote_root is None or not posixpath.isabs(self.remote_root):
            raise ValueError(f"Recorded remote root must be absolute: {self.remote_root}")
        if posixpath.normpath(self.remote_root) != self.remote_root:
            raise ValueError(f"Recorded remote root must be canonical: {self.remote_root}")

    def map_local(self, path, *, recorded=None):
        """Validate local containment; preserve an explicitly recorded target name."""
        relative = relative_local_path(path, Path(self.local_root))
        return recorded if recorded is not None else posixpath.join(
            posixpath.normpath(self.remote_root), *relative.parts,
        )

    def map_remote(self, path):
        """Map an absolute target name back, preserving its local spelling."""
        path = posixpath.normpath(os.fspath(path))
        root = posixpath.normpath(self.remote_root)
        if not posixpath.isabs(path):
            raise ValueError(f"Remote path must be absolute: {path}")
        if not posixpath.isabs(root):
            raise ValueError(f"Remote path {path} is outside mapped root {root}")
        relative = posixpath.relpath(path, root)
        if relative == ".." or relative.startswith("../"):
            raise ValueError(f"Remote path {path} is outside mapped root {root}")
        local_root = Path(self.local_root)
        local = local_root.joinpath(*PurePosixPath(relative).parts)
        relative_local_path(local, local_root)
        return local


@dataclass(frozen=True)
class OutputFiles:
    """Typed output roles and cache membership, frozen by terminal discovery."""

    # Exactly one phase owns the collectable names. None means consumed;
    # an empty declaration tuple still requires a discovery checkpoint.
    # Caches share that phase, retaining declarations until final discovery.
    declarations: Optional[tuple[FileEntry, ...]] = ()
    caches: tuple[FileEntry, ...] = ()
    members: tuple[FileEntry, ...] = ()
    uncollected: tuple[FileEntry, ...] = ()
    # Named members occupy a stable prefix; expansion and publication preserve it.
    stdout_index: Optional[int] = field(default=None, kw_only=True)
    stderr_index: Optional[int] = field(default=None, kw_only=True)
    failed_declarations: tuple[FileEntry, ...] = field(default=(), kw_only=True)
    # Pre-launch target evidence used only for cache synchronization.
    cache_baselines: tuple[tuple[str, FileFingerprint], ...] = field(default=(), kw_only=True)
    captured_at: Optional[str] = field(default=None, kw_only=True)

    @property
    def entries(self):
        """Current output namespace, excluding uncollected declarations."""
        return self.members if self.declarations is None else self.declarations

    @property
    def stdout(self):
        return None if self.stdout_index is None else self.entries[self.stdout_index]

    @property
    def stderr(self):
        return None if self.stderr_index is None else self.entries[self.stderr_index]

    def stream_paths(self, *, remote=False):
        """Named stdout/stderr paths on the filesystem of the observer."""
        return tuple(None if entry is None else (entry.remote_path if remote else entry.local_path)
                     for entry in (self.stdout, self.stderr))

    def result_groups(self, *, remote=False):
        """Iterate local result destinations by role; remote collection requires both paths."""
        def selected(entries):
            return (entry for entry in entries if entry.local_path is not None
                    and (not remote or entry.remote_path is not None))

        return (("output", selected(self.entries)),
                ("cache", selected(self.caches)))

    def versions_by_path(self):
        """Last captured output identity for each canonical local name."""
        return {entry.local_path: entry.version for entry in self.entries
                if entry.version is not None}

    @property
    def first_failed_file(self):
        return next((entry for _, entries in self.result_groups() for entry in entries
                     if entry.availability_state == "failed"),
                    self.failed_declarations[0] if self.failed_declarations else None)

    @property
    def availability_state(self):
        """Derived summary for callers; never stored independently."""
        if self.failed_declarations:
            return "failed"
        statuses = {entry.availability_state
                    for _, entries in self.result_groups() for entry in entries}
        if not statuses and self.captured_at is not None:
            return "skipped"
        if "failed" in statuses:
            return "failed"
        if not statuses or "pending" in statuses:
            return "pending"
        if statuses == {"skipped"}:
            return "skipped"
        return "available"

    @property
    def availability_message(self):
        failed = self.first_failed_file
        return None if failed is None else failed.availability_message

    def publish_results(self, updates=None, *, captured_at=None, pending=None, retry_failed=False):
        """Apply changed local facts and lifecycle decisions in one reconstruction.

        Reopening a failed member precedes explicit updates; settlement applies
        only to members still pending afterward. Final capture clears unselected
        output identities and retires cache baselines. Cache members never
        acquire an output version. Settling pending declarations consumes the
        expansion rules even when discovery could not start or complete.
        """
        if captured_at is not None and self.declarations is not None:
            raise ValueError("Final capture requires materialized outputs and versions")
        if not updates and captured_at is None and pending is None and not retry_failed:
            return self
        updates = updates or {}
        unmatched = {path for path, facts in updates.items() if "version" in facts}
        settling = pending is not None and self.declarations is not None
        diagnostics = []

        def mapped(entry, role):
            if entry.local_path is not None:
                facts = {} if entry.kind in ("pattern", "tree") else updates.get(entry.local_path, {})
                state, message = entry.availability_state, entry.availability_message
                if retry_failed and state == "failed":
                    state, message = "pending", None
                state, message = facts.get("availability", (state, message))
                version = entry.version
                if role == "output" and entry.kind == "file":
                    if "version" in facts:
                        version = facts["version"]
                        if version is not None:
                            unmatched.discard(entry.local_path)
                    elif captured_at is not None:
                        version = None
                if pending is not None and state == "pending":
                    state, message = pending
                if (state, message) != (entry.availability_state, entry.availability_message) or version is not entry.version:
                    entry = replace(entry, availability_state=state, availability_message=message, version=version)
            if settling and entry.kind in ("pattern", "tree"):
                if entry.availability_state == "failed":
                    diagnostics.append(entry)
                return None
            return entry

        def mapped_collection(entries, role):
            transformed = []
            changed = False
            for entry in entries:
                member = mapped(entry, role)
                changed |= member is not entry
                if member is not None:
                    transformed.append(member)
            return tuple(transformed) if changed else entries

        entries = mapped_collection(self.entries, "output")
        caches = mapped_collection(self.caches, "cache")
        if unmatched:
            raise ValueError("An output version requires a concrete collected file")
        if (captured_at is None and not settling and not diagnostics and entries is self.entries
                and caches is self.caches):
            return self
        changes = dict(caches=caches)
        if self.declarations is None or settling:
            changes.update(declarations=None, members=entries)
        else:
            changes["declarations"] = entries
        if settling or captured_at is not None:
            changes["cache_baselines"] = ()
        if captured_at is not None:
            changes["captured_at"] = captured_at
        return replace(self, **changes,
                       failed_declarations=(*self.failed_declarations, *diagnostics)
                       if diagnostics else self.failed_declarations)

    @property
    def state(self):
        if self.captured_at is None:
            return FileState.CURRENT
        directories = (entry.local_path for entry in self.entries
                       if entry.kind == "directory" and entry.availability_state in ("available", "pending", "failed")
                       and entry.local_path is not None)
        state = FileState.CURRENT
        for observed in chain(map(directory_state, directories),
                              (version.state(path) for path, version in self.versions_by_path().items())):
            if observed is FileState.OVERWRITTEN:
                return observed
            if observed is FileState.UNAVAILABLE or (
                observed is FileState.MISSING and state is FileState.CURRENT
            ):
                state = observed
        return state


@dataclass(frozen=True)
class FileManifest:
    """Typed file plan and captured membership for transfer and reconnect.

    External declarations and history enter through from_declarations() and
    from_dict(); internal updates use their already established collections.
    """

    # Staging consumes the declaration tuple, publishing concrete members.
    input_declarations: Optional[tuple[FileEntry, ...]] = ()
    input_members: tuple[FileEntry, ...] = ()
    outputs: OutputFiles = OutputFiles()
    mapping: Optional[FileMapping] = None
    input_sync: str = FileSyncPolicy.CHANGED.value
    output_sync: str = FileSyncPolicy.CHANGED.value
    # Named roles select local paths; their metadata belongs to the collection.
    # A role may retain its requested path even when staging finds no member.
    input_path: Optional[str] = None
    stdin_path: Optional[str] = None

    @classmethod
    def from_declarations(cls, *, directory=".", input_file=None, stdin=None,
                          input_files=(), output_file=None, error_file=None,
                          output_files=(), cache_files=(),
                          input_sync=FileSyncPolicy.CHANGED, output_sync=FileSyncPolicy.CHANGED):
        """Resolve declarations once, without observing the filesystem."""
        from kkrunner.files.paths import file_path, has_file_magic
        from kkrunner.files.file_spec import FileSpec, sequence

        directory = os.path.abspath(directory)
        input_files, output_files, cache_files = map(sequence, (input_files, output_files, cache_files))

        def declared_entry(value, *, required=False, stream=False, literal=False):
            path = file_path(value, directory, required=required)
            if path is None:
                return None
            if isinstance(value, FileSpec):
                if (literal or stream) and value.kind == "pattern":
                    raise ValueError("A named file role cannot use a pattern declaration")
                kind = "file" if stream else "tree" if value.kind == "directory" else value.kind
                return FileEntry(local_path=path, optional=value.optional and not stream,
                                 kind=kind, write=value.write)
            from io import IOBase
            writable = not isinstance(value, (str, bytes, os.PathLike))
            kind = ("pattern" if not (literal or stream or writable)
                    and has_file_magic(os.fspath(value)) else "file")
            if isinstance(value, IOBase):
                writable = value.writable()
            return FileEntry(local_path=path, kind=kind, write=writable)

        inputs, named = {}, {}
        for role, value in chain((("primary", input_file),),
                                 (("input", value) for value in input_files),
                                 (("stdin", stdin),)):
            entry = declared_entry(value, required=role != "stdin", literal=role != "input")
            if entry is None:
                continue
            if role == "primary" and entry.optional:
                raise ValueError(f"Primary input {entry.local_path} cannot be declared optional")
            if isinstance(value, FileSpec) and not value.collect:
                raise ValueError("collect=False is only supported for output_files")
            key = entry._local_identity()
            if role != "input":
                named[role] = key
            previous = inputs.get(key)
            if previous is not None:
                if role != "stdin" and previous.optional != entry.optional:
                    raise ValueError(f"Conflicting optionality for file {entry.local_path}: the same input cannot be both required and optional")
                if previous.kind != entry.kind:
                    raise ValueError(f"Conflicting file kinds for input {entry.local_path}")
            optional = entry.optional and role != "stdin"
            write = entry.write or (previous is not None and previous.write)
            if (optional, write) != (entry.optional, entry.write):
                entry = replace(entry, optional=optional, write=write)
            inputs[key] = entry

        for value in (output_file, error_file):
            if isinstance(value, FileSpec) and not value.collect:
                raise ValueError("collect=False is not supported for output streams")
        stdout = declared_entry(output_file, stream=True)
        stderr = declared_entry(error_file, stream=True)
        streams = {}
        for entry in (stdout, stderr):
            if entry is None:
                continue
            key = entry._local_identity()
            if key in streams:
                entry = replace(entry, write=entry.write or streams[key].write)
            streams[key] = entry
        stream_keys = streams.keys()
        stream_indices = {key: index for index, key in enumerate(streams)}
        if inputs.keys() & stream_keys:
            raise ValueError("Duplicate file declaration: input/output collision")

        outputs, caches, uncollected = {}, {}, {}
        for role, values in (("output", output_files), ("cache", cache_files)):
            for value in values:
                collect = not isinstance(value, FileSpec) or value.collect
                entry = declared_entry(value, required=True)
                if entry is None:
                    continue
                key = entry._local_identity()
                if role == "output":
                    if key in stream_keys:
                        if entry.kind == "file" and collect:
                            continue
                        raise ValueError(f"Duplicate file declaration: output stream collision {entry.local_path}")
                    if key in inputs:
                        raise ValueError("Duplicate file declaration: input/output collision")
                    if key in outputs or key in uncollected:
                        raise ValueError(f"Duplicate file declaration: output {entry.local_path}")
                    (outputs if collect else uncollected)[key] = entry
                else:
                    if not collect:
                        raise ValueError("collect=False is only supported for output_files")
                    if key in inputs or key in stream_keys or key in outputs or key in uncollected or key in caches:
                        raise ValueError(f"Duplicate file declaration: cache {entry.local_path}")
                    caches[key] = entry
        # Keep the named roles first, as in the staging order. A shared role
        # or auxiliary declaration addresses the same entry, not a second copy.
        keys = dict.fromkeys(chain(named.values(), inputs))
        return cls(
            input_path=named.get("primary", (None, False))[0],
            stdin_path=named.get("stdin", (None, False))[0],
            input_declarations=tuple(inputs[key] for key in keys),
            outputs=OutputFiles((*streams.values(), *outputs.values()),
                                tuple(caches.values()),
                                uncollected=tuple(uncollected.values()),
                                stdout_index=None if stdout is None else stream_indices[stdout._local_identity()],
                                stderr_index=None if stderr is None else stream_indices[stderr._local_identity()]),
            input_sync=_sync_policy("input_sync", input_sync),
            output_sync=_sync_policy("output_sync", output_sync),
        )

    @classmethod
    def from_dict(cls, data):
        """Decode current persisted file data into the typed runtime model."""
        def entry(value):
            fields = dict(value)
            for name in ("optional", "write"):
                if type(fields.get(name, False)) is not bool:
                    raise TypeError(f"FileEntry.{name} must be a bool")
            if fields.get("kind", "file") not in ("file", "directory", "pattern", "tree"):
                raise ValueError("Invalid recorded file entry kind")
            if fields.get("version") is not None:
                fields["version"] = FileVersion.from_dict(fields["version"])
            return FileEntry(**fields)

        def entries(values):
            if not isinstance(values, (list, tuple)):
                raise TypeError("Recorded file collections must be arrays")
            return tuple(map(entry, values))

        fields = dict(data)
        for name in ("input_declarations", "input_members"):
            if name in fields and (name != "input_declarations" or fields[name] is not None):
                fields[name] = entries(fields[name])
        for name in ("input_sync", "output_sync"):
            if name in fields:
                fields[name] = _sync_policy(name, fields[name])
        if "outputs" in fields:
            outputs = dict(fields["outputs"])
            for name in ("declarations", "members", "caches",
                         "uncollected", "failed_declarations"):
                if name in outputs and (name != "declarations" or outputs[name] is not None):
                    outputs[name] = entries(outputs[name])
            if "cache_baselines" in outputs:
                observations = outputs["cache_baselines"]
                if not isinstance(observations, (list, tuple)) or any(
                        not isinstance(item, (list, tuple)) or len(item) != 2
                        or not isinstance(item[0], str)
                        or not isinstance(item[1], (list, tuple)) for item in observations):
                    raise TypeError("Recorded cache baselines must be pathname/fingerprint arrays")
                outputs["cache_baselines"] = tuple((path, FileFingerprint(*fingerprint)) for path, fingerprint in observations)
            result = OutputFiles(**outputs)
            if any(entry.kind not in ("pattern", "tree") or entry.availability_state != "failed"
                   for entry in result.failed_declarations):
                raise ValueError("Failed declarations require failed collectable expansions")
            if result.declarations is None:
                if any(entry.kind not in ("file", "directory")
                       for entry in chain(result.members, result.caches)):
                    raise ValueError("File collection requires concrete result members")
            elif result.members or result.captured_at is not None:
                raise ValueError("Final capture requires materialized outputs")
            indices = tuple(index for index in (result.stdout_index, result.stderr_index)
                            if index is not None)
            if (any(type(index) is not int for index in indices)
                    or set(indices) != set(range(len(set(indices))))
                    or any(index >= len(result.entries) or result.entries[index].kind != "file"
                           for index in indices)):
                raise ValueError("Named stream indices must select literal files in the output prefix")
            fields["outputs"] = result
        if fields.get("mapping") is not None:
            fields["mapping"] = FileMapping(**fields["mapping"])
        manifest = cls(**fields)
        if manifest.input_declarations is None:
            if any(entry.kind not in ("file", "directory") for entry in manifest.input_members):
                raise ValueError("Materialized inputs require literal file or directory entries")
        else:
            if manifest.input_members:
                raise ValueError("Pending inputs require declarations and no materialized members")
            for name in ("input_path", "stdin_path"):
                path = getattr(manifest, name)
                if path is not None and manifest._named_input(path) is None:
                    raise ValueError(f"{name} must select a literal input declaration")
        return manifest

    def __post_init__(self):
        for name in ("input_path", "stdin_path"):
            path = getattr(self, name)
            if path is not None:
                object.__setattr__(self, name, normalized_local_path(path))
        if self.shared_filesystem:
            object.__setattr__(self, "input_sync", FileSyncPolicy.NEVER.value)
            object.__setattr__(self, "output_sync", FileSyncPolicy.NEVER.value)

    @property
    def inputs(self):
        """Current input namespace, without copying declarations or members."""
        return self.input_members if self.input_declarations is None else self.input_declarations

    @property
    def shared_filesystem(self):
        return self.mapping is not None and self.mapping.shared_filesystem

    def with_outputs(self, outputs):
        """Replace the output collection only when its publication changed."""
        return self if outputs is self.outputs else replace(self, outputs=outputs)

    def _named_input(self, path):
        if path is None:
            return None
        return next((entry for entry in self.inputs
                     if entry.local_path == path and not entry.is_pattern()), None)

    @property
    def input(self):
        return self._named_input(self.input_path)

    @property
    def stdin(self):
        return self._named_input(self.stdin_path)

    def versioned_entries(self, *, original_input=False):
        """Yield recorded versions in selection order, without observing files.

        The last output receipt supersedes earlier receipts and original inputs.
        Original-input reads deliberately exclude all output receipts.
        """
        entries = self.input_members if original_input else chain(
            reversed(self.outputs.entries), self.input_members,
        )
        return (entry for entry in entries if entry.version is not None)

    def namespace_entries(self):
        """Iterate all declared or selected names, including remote-only and uncollected entries."""
        return chain(self.inputs, self.outputs.entries, self.outputs.caches,
                     self.outputs.uncollected)
