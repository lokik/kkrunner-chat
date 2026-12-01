"""File declarations, transfer policy and captured file availability."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import chain
from pathlib import Path, PurePosixPath
import os
import posixpath
from typing import Optional

from kkrunner.files.versions import FileState, FileVersion, directory_state
from kkrunner.files.paths import normalized_local_path, relative_local_path


class FileAvailabilityState(str, Enum):
    """Availability of a declared local file."""

    PENDING = "pending"
    AVAILABLE = "available"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class FileEntry:
    """One file declaration or concrete member with its captured identity."""

    local_path: Optional[str] = None
    remote_path: Optional[str] = None
    availability_state: Optional[str] = None
    availability_message: Optional[str] = None
    optional: bool = False
    kind: str = "file"
    collect: bool = True
    write: bool = False
    version: Optional[FileVersion] = None

    def __post_init__(self):
        if self.local_path is not None:
            object.__setattr__(self, "local_path", normalized_local_path(self.local_path))
        if self.remote_path is not None:
            object.__setattr__(self, "remote_path", os.fspath(self.remote_path))
        if type(self.collect) is not bool:
            raise TypeError("FileEntry.collect must be a bool")
        if type(self.optional) is not bool:
            raise TypeError("FileEntry.optional must be a bool")
        if type(self.write) is not bool:
            raise TypeError("FileEntry.write must be a bool")
        if self.kind not in ("file", "directory", "pattern", "tree"):
            raise ValueError("FileEntry kind must be file, directory, pattern or tree")
        if self.local_path is None and self.remote_path is None:
            raise ValueError("A file entry must have at least one location")
        if self.availability_state is not None:
            try:
                availability = FileAvailabilityState(self.availability_state)
            except ValueError as exc:
                raise ValueError("Invalid per-file availability state") from exc
            if availability == FileAvailabilityState.AVAILABLE and self.kind in ("pattern", "tree"):
                raise ValueError("Only concrete file entries can be available")
            # Persist JSON-compatible strings, not implementation-specific enums.
            object.__setattr__(self, "availability_state", availability.value)
        if self.availability_message is not None and self.availability_state != FileAvailabilityState.FAILED:
            raise ValueError("An availability error belongs to a failed file")
        if self.version is not None:
            if not isinstance(self.version, FileVersion):
                raise TypeError("FileEntry.version must be a FileVersion or None")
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

    def should_transfer(self, source_digest, destination_digest):
        """Apply the direction-independent transfer rule to file digests.

        The caller handles missing mandatory files separately; a missing
        source is never transferable, including with ALWAYS.
        """
        if self == FileSyncPolicy.NEVER or source_digest is None:
            return False
        if self == FileSyncPolicy.ALWAYS:
            return True
        if self == FileSyncPolicy.MISSING:
            return destination_digest is None
        return source_digest != destination_digest


def _validate_mapping(mapping):
    """Validate filesystem identity independently of transfer policy."""
    if type(mapping.shared_filesystem) is not bool:
        raise TypeError("shared_filesystem must be a bool")
    if mapping.filesystem_id is not None and (not isinstance(mapping.filesystem_id, str) or not mapping.filesystem_id):
        raise ValueError("filesystem_id must be a nonempty string or None")


def _normalize_sync_policy(files, *, shared_filesystem):
    for name in ("input_sync", "output_sync"):
        try:
            value = FileSyncPolicy(getattr(files, name))
        except ValueError as exc:
            raise ValueError(f"Invalid {name} file synchronization policy") from exc
        object.__setattr__(files, name, (FileSyncPolicy.NEVER if shared_filesystem else value).value)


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
    """Output roles and cache membership, frozen once terminal discovery succeeds."""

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
    # Pre-launch remote observations, independent of declaration and alias identity.
    cache_baselines: tuple[tuple[str, tuple], ...] = field(default=(), kw_only=True)
    captured_at: Optional[str] = field(default=None, kw_only=True)

    def __post_init__(self):
        if type(self.cache_baselines) is not tuple or any(
                type(item) is not tuple or len(item) != 2 or not isinstance(item[0], str)
                or type(item[1]) is not tuple for item in self.cache_baselines):
            raise TypeError("Cache baselines must be a tuple of pathname/signature tuples")
        if type(self.failed_declarations) is not tuple:
            raise TypeError("OutputFiles.failed_declarations must be a tuple")
        if any(entry.kind not in ("pattern", "tree")
               or entry.availability_state != "failed" or not entry.collect
               for entry in self.failed_declarations):
            raise ValueError("Failed declarations require failed collectable expansions")
        collections = (self.caches, self.members, self.uncollected)
        if any(type(entries) is not tuple for entries in collections):
            raise TypeError("Output collections must be tuples")
        if self.declarations is None:
            if any(entry.kind not in ("file", "directory")
                   for entry in chain(self.members, self.caches)):
                raise ValueError("File collection requires concrete result members")
        else:
            if type(self.declarations) is not tuple:
                raise TypeError("Output declarations must be a tuple or None")
            if self.members:
                raise ValueError("Pending declarations cannot contain materialized result members")
            if self.captured_at is not None:
                raise ValueError("Final capture requires materialized outputs")
        if any(not entry.collect for entry in chain(self.entries, self.caches)):
            raise ValueError("Uncollected output declarations (collect=False) belong to uncollected")
        if any(entry.collect for entry in self.uncollected):
            raise ValueError("Uncollected output declarations cannot be collected")
        indices = tuple(index for index in (self.stdout_index, self.stderr_index)
                        if index is not None)
        if any(type(index) is not int for index in indices) or set(indices) != set(range(len(set(indices)))):
            raise ValueError("Named stream indices must select the output prefix")
        for index in set(indices):
            if index >= len(self.entries) or self.entries[index].kind != "file":
                raise ValueError("Named streams must identify literal files")
            if not self.entries[index].collect:
                raise ValueError("collect=False is not supported for output streams")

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

    def collected(self):
        """Iterate collected outputs, including remote-only entries and named streams."""
        return iter(self.entries)

    def result_groups(self, *, remote=False):
        """Iterate local result destinations by role; remote collection requires both paths."""
        def selected(entries):
            return (entry for entry in entries if entry.local_path is not None
                    and (not remote or entry.remote_path is not None))

        return (("output", selected(self.collected())),
                ("cache", selected(self.caches)))

    def versions_by_path(self):
        """Last captured output identity for each canonical local name."""
        return {entry.local_path: entry.version for entry in self.collected()
                if entry.version is not None}

    def baseline_only_members(self, caches):
        """Yield target-only cleanup names, without adding them to collection."""
        if self.cache_baselines:
            known = {entry.remote_path for entry in caches if not entry.is_pattern()}
            yield from (FileEntry(remote_path=path,
                                  kind="directory" if signature == ("directory",) else "file")
                        for path, signature in self.cache_baselines if path not in known)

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
        if not statuses or None in statuses or "pending" in statuses:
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
            if entry.collect and entry.local_path is not None:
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
                if pending is not None and state in (None, "pending"):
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
        if captured_at is not None:
            changes.update(captured_at=captured_at, cache_baselines=())
            if retired := tuple(self.baseline_only_members(caches)):
                changes["caches"] = (*caches, *retired)
        return replace(self, **changes,
                       failed_declarations=(*self.failed_declarations, *diagnostics)
                       if diagnostics else self.failed_declarations)

    @property
    def state(self):
        if self.captured_at is None:
            return FileState.CURRENT
        directories = (entry.local_path for entry in self.collected()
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
    """All paths and cache baselines required for transfer and reconnect."""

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

        def declared_entry(value, *, required=False, result=False, stream=False, literal=False):
            path = file_path(value, directory, required=required)
            if path is None:
                return None
            if isinstance(value, FileSpec):
                if (literal or stream) and value.kind == "pattern":
                    raise ValueError("A named file role cannot use a pattern declaration")
                kind = "file" if stream else "tree" if value.kind == "directory" else value.kind
                return FileEntry(local_path=path, optional=value.optional and not stream,
                                 kind=kind, collect=value.collect,
                                 write=value.write,
                                 availability_state="pending" if (result or stream) and value.collect else None)
            from io import IOBase
            writable = not isinstance(value, (str, bytes, os.PathLike))
            kind = ("pattern" if not (literal or stream or writable)
                    and has_file_magic(os.fspath(value)) else "file")
            if isinstance(value, IOBase):
                writable = value.writable()
            return FileEntry(local_path=path, kind=kind, write=writable,
                             availability_state="pending" if result or stream else None)

        inputs, named = {}, {}
        for role, value in chain((("primary", input_file),),
                                 (("input", value) for value in input_files),
                                 (("stdin", stdin),)):
            entry = declared_entry(value, required=role != "stdin", literal=role != "input")
            if entry is None:
                continue
            if role == "primary" and entry.optional:
                raise ValueError(f"Primary input {entry.local_path} cannot be declared optional")
            if not entry.collect:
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

        outputs, caches = {}, {}
        for role, values, members in (("output", output_files, outputs),
                                     ("cache", cache_files, caches)):
            for value in values:
                entry = declared_entry(value, required=True, result=True)
                if entry is None:
                    continue
                key = entry._local_identity()
                if role == "output":
                    if key in stream_keys:
                        if entry.kind == "file" and entry.collect:
                            continue
                        raise ValueError(f"Duplicate file declaration: output stream collision {entry.local_path}")
                    if key in inputs:
                        raise ValueError("Duplicate file declaration: input/output collision")
                else:
                    if not entry.collect:
                        raise ValueError("collect=False is only supported for output_files")
                    if key in inputs or key in stream_keys or key in outputs:
                        raise ValueError(f"Duplicate file declaration: cache {entry.local_path}")
                if key in members:
                    raise ValueError(f"Duplicate file declaration: {role} {entry.local_path}")
                members[key] = entry
        # Keep the named roles first, as in the staging order. A shared role
        # or auxiliary declaration addresses the same entry, not a second copy.
        keys = dict.fromkeys(chain(named.values(), inputs))
        return cls(
            input_path=named.get("primary", (None, False))[0],
            stdin_path=named.get("stdin", (None, False))[0],
            input_declarations=tuple(inputs[key] for key in keys),
            outputs=OutputFiles((*streams.values(), *(entry for entry in outputs.values() if entry.collect)),
                                tuple(caches.values()),
                                uncollected=tuple(entry for entry in outputs.values() if not entry.collect),
                                stdout_index=None if stdout is None else stream_indices[stdout._local_identity()],
                                stderr_index=None if stderr is None else stream_indices[stderr._local_identity()]),
            input_sync=input_sync, output_sync=output_sync,
        )

    @classmethod
    def from_dict(cls, data):
        """Decode current persisted file data into the typed runtime model."""
        def entry(value):
            fields = dict(value)
            if fields.get("version") is not None:
                fields["version"] = FileVersion.from_dict(fields["version"])
            return FileEntry(**fields)

        def entries(values):
            return tuple(map(entry, values))

        fields = dict(data)
        for name in ("input_declarations", "input_members"):
            if fields.get(name) is not None:
                fields[name] = entries(fields[name])
        if "outputs" in fields:
            outputs = dict(fields["outputs"])
            for name in ("declarations", "members", "caches",
                         "uncollected", "failed_declarations"):
                if outputs.get(name) is not None:
                    outputs[name] = entries(outputs[name])
            if "cache_baselines" in outputs:
                observations = outputs["cache_baselines"]
                if not isinstance(observations, (list, tuple)) or any(
                        not isinstance(item, (list, tuple)) or len(item) != 2
                        or not isinstance(item[1], (list, tuple)) for item in observations):
                    raise TypeError("Recorded cache baselines must be pathname/signature arrays")
                outputs["cache_baselines"] = tuple((path, tuple(signature)) for path, signature in observations)
            fields["outputs"] = OutputFiles(**outputs)
        if fields.get("mapping") is not None:
            fields["mapping"] = FileMapping(**fields["mapping"])
        return cls(**fields)

    def __post_init__(self):
        if type(self.input_members) is not tuple:
            raise TypeError("Input members must be a tuple")
        if self.input_declarations is None:
            if any(entry.kind not in ("file", "directory") for entry in self.input_members):
                raise ValueError("Materialized inputs require literal file or directory entries")
        elif type(self.input_declarations) is not tuple or self.input_members:
            raise ValueError("Pending inputs require declarations and no materialized members")
        if not isinstance(self.outputs, OutputFiles):
            raise TypeError("FileManifest.outputs must be OutputFiles")
        for name in ("input_path", "stdin_path"):
            path = getattr(self, name)
            if path is not None:
                object.__setattr__(self, name, normalized_local_path(path))
                if self.input_declarations is not None and self._named_input(getattr(self, name)) is None:
                    raise ValueError(f"{name} must select a literal input declaration")
        if self.mapping is not None and not isinstance(self.mapping, FileMapping):
            raise TypeError("FileManifest.mapping must be a FileMapping or None")
        _normalize_sync_policy(self, shared_filesystem=self.shared_filesystem)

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

    def namespace_entries(self):
        """Iterate all declared or selected names, including remote-only and uncollected entries."""
        return chain(self.inputs, self.outputs.entries, self.outputs.caches,
                     self.outputs.uncollected, self.outputs.baseline_only_members(self.outputs.caches))
