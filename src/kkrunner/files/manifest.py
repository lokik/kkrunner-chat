"""File declarations, transfer policy and captured file availability."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from itertools import chain
from pathlib import Path, PurePosixPath
import os
import posixpath
from typing import Optional

from kkrunner.files.versions import FileState, FileVersion, directory_state
from kkrunner.files.paths import relative_local_path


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
    # Pre-launch observation of this cache's target pathname, not local provenance.
    remote_baseline: Optional[tuple] = None

    def __post_init__(self):
        import os

        for name in ("local_path", "remote_path"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, os.fspath(value))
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
        if self.remote_baseline is not None:
            if self.remote_path is None:
                raise ValueError("A remote baseline requires a remote path")
            object.__setattr__(self, "remote_baseline", tuple(self.remote_baseline))
        if self.version is not None:
            if not isinstance(self.version, FileVersion):
                raise TypeError("FileEntry.version must be a FileVersion or None")
            if (self.kind != "file" or self.local_path is None
                    or (self.local_path != os.fspath(self.version.path)
                        and os.path.abspath(self.local_path) != os.path.abspath(self.version.path))):
                raise ValueError("A file version must identify its concrete local file")


    def is_pattern(self):
        """Whether the entry itself declares a glob, independently of its role."""
        return self.kind == "pattern"

    def _local_identity(self):
        # A pattern is an expression, not a filesystem pathname. Files and
        # directory roots, on the other hand, occupy the same namespace.
        return self.local_path, self.is_pattern()


    def discovered_member(self, path, kind, *, remote=False, map_other=None):
        """Map one discovered member, retaining literal names and declaration semantics.

        Directory members follow their declaration's two roots, even if the
        directory has a different recorded name on the other filesystem.
        Wildcard members follow the workspace mapping. Local-only discovery
        has no opposite-side mapping.
        """
        import os
        from pathlib import Path, PurePosixPath

        path = os.fspath(path)
        root = self.remote_path if remote else self.local_path
        if self.kind == "tree":
            path_type = PurePosixPath if remote else Path
            relative = path_type(path).relative_to(root)
            if ".." in relative.parts:
                raise ValueError(f"Directory member outside declaration: {path}")
            if map_other is not None:
                other_root = self.local_path if remote else self.remote_path
                other_type = Path if remote else PurePosixPath
                other = os.fspath(other_type(other_root).joinpath(*relative.parts))
            else:
                other = None
        else:
            other = map_other(path) if map_other is not None else None
        local, target = (other, path) if remote else (path, other)
        return replace(self, local_path=local, remote_path=target,
                       kind=kind, remote_baseline=None)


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
    canonical absolute roots and must pass validated() on historical use.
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

    def validated(self):
        """Check an established namespace without adopting a retargeted root."""
        if self.local_root is None:
            raise ValueError("Recorded local root must be canonical and absolute")
        local = Path(self.local_root)
        if local.resolve() != local:
            raise ValueError(f"Recorded local root is no longer canonical: {local}")
        if self.remote_root is None or not posixpath.isabs(self.remote_root):
            raise ValueError(f"Recorded remote root must be absolute: {self.remote_root}")
        remote = posixpath.normpath(self.remote_root)
        return self if remote == self.remote_root else replace(self, remote_root=remote)

    def map_local(self, path, *, recorded=None):
        """Validate local containment; preserve an explicitly recorded target name."""
        relative = relative_local_path(path, Path(self.local_root))
        return recorded if recorded is not None else posixpath.join(
            posixpath.normpath(self.remote_root), *relative.parts,
        )

    def map_footprint(self, manifest, directory):
        """Interpret the working directory and declarations in the same namespace."""
        mapped_paths = {}

        def mapped_path(path):
            path = os.fspath(path)
            if path not in mapped_paths:
                mapped_paths[path] = self.map_local(path)
            return mapped_paths[path]

        def mapped(entry):
            if entry is None or entry.local_path is None:
                return entry
            path = mapped_path(entry.local_path)
            return entry if path == entry.remote_path else replace(entry, remote_path=path)

        inputs = tuple(map(mapped, manifest.inputs))
        if isinstance(manifest.inputs, InputFiles):
            inputs = replace(manifest.inputs, entries=inputs)
        files = replace(
            manifest, mapping=self, inputs=inputs,
            outputs=replace(manifest.outputs, entries=tuple(map(mapped, manifest.outputs.entries)),
                            caches=tuple(map(mapped, manifest.outputs.caches)),
                            stdout=mapped(manifest.stdout), stderr=mapped(manifest.stderr)),
            failed_declarations=tuple(map(mapped, manifest.failed_declarations)),
        )
        return files, replace(directory, remote=mapped_path(directory.local))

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
class InputFiles:
    """The concrete input set selected once during preprocessing."""

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self):
        if type(self.entries) is not tuple:
            raise TypeError("InputFiles.entries must be a tuple")
        if any(entry.kind not in ("file", "directory") for entry in self.entries):
            raise ValueError("Materialized inputs require literal file or directory entries")

    def __iter__(self):
        return iter(self.entries)

    @property
    def versions(self):
        versions = {}
        for entry in self.entries:
            if entry.version is not None:
                versions.setdefault(entry.version.path, entry.version)
        return tuple(versions.values())

    def version(self, path):
        normalized = os.path.abspath(os.path.expanduser(path))
        return next((entry.version for entry in self.entries
                     if entry.version is not None and os.path.abspath(entry.version.path) == normalized), None)


@dataclass(frozen=True)
class OutputDeclarations:
    """Mapped output/cache declarations before terminal discovery."""

    entries: tuple[FileEntry, ...] = ()
    caches: tuple[FileEntry, ...] = ()
    stdout: Optional[FileEntry] = None
    stderr: Optional[FileEntry] = None

    def __post_init__(self):
        if type(self.entries) is not tuple or type(self.caches) is not tuple:
            raise TypeError("Output collections must be tuples")
        for name in ("stdout", "stderr"):
            entry = getattr(self, name)
            if entry is not None and not isinstance(entry, FileEntry):
                raise TypeError(f"OutputDeclarations.{name} must be a FileEntry or None")
            if entry is not None:
                if entry.kind != "file":
                    raise ValueError(f"{name} must identify a literal file")
                if not entry.collect:
                    raise ValueError("collect=False is not supported for output streams")

    @property
    def stream_entries(self):
        return tuple(entry for entry in (self.stdout, self.stderr) if entry is not None)

    def collected(self, *, include_streams=True):
        """Iterate collected outputs, including remote-only entries and named streams."""
        return chain(self.stream_entries if include_streams else (),
                     (entry for entry in self.entries if entry.collect))

    def result_groups(self, *, include_streams=True, remote=False):
        """Iterate local result destinations by role; remote collection requires both paths."""
        def selected(entries):
            return (entry for entry in entries if entry.local_path is not None
                    and (not remote or entry.remote_path is not None))

        return (("output", selected(self.collected(include_streams=include_streams))),
                ("cache", selected(entry for entry in self.caches if entry.collect)))

    def literal_versions(self):
        """Last captured output identity for each recorded pathname."""
        return {entry.version.path: entry.version for entry in self.collected()
                if entry.version is not None}

    def normalized_versions(self):
        """Index output evidence directly by absolute path, without sorting."""
        versions = {}
        for entry in self.collected():
            if (version := entry.version) is not None:
                path = os.path.abspath(version.path)
                previous = versions.get(path)
                # Same precedence as normalizing the sorted output_versions
                # projection, including the last entry for identical names.
                if previous is None or version.path >= previous.path:
                    versions[path] = version
        return versions

    def __iter__(self):
        return iter(self.entries)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        return self.entries[index]


@dataclass(frozen=True)
class OutputFiles(OutputDeclarations):
    """Frozen output and cache membership, independent of local publication."""

    captured_at: Optional[str] = None

    def __post_init__(self):
        super().__post_init__()
        if any(entry.collect and entry.kind not in ("file", "directory")
               for entry in chain(self.entries, self.caches)):
            raise ValueError("File collection requires a concrete result manifest")


@dataclass(frozen=True)
class FileManifest:
    """All paths and cache baselines required for transfer and reconnect."""

    # One active input representation. All declarations, including named input
    # roles, are replaced by InputFiles at staging.
    inputs: tuple[FileEntry, ...] | InputFiles = ()
    outputs: OutputDeclarations | OutputFiles = OutputDeclarations()
    mapping: Optional[FileMapping] = None
    input_sync: str = FileSyncPolicy.CHANGED.value
    output_sync: str = FileSyncPolicy.CHANGED.value
    # Terminal expansion diagnostics, never members of the collection plan.
    failed_declarations: tuple[FileEntry, ...] = ()
    # Named roles select local paths; their metadata belongs to the collection.
    # A role may retain its requested path even when staging finds no member.
    input_path: Optional[str] = None
    stdin_path: Optional[str] = None

    @classmethod
    def from_plan(cls, plan, *, directory=None):
        """Build file declarations relative to the selected local working directory.

        A file session supplies its already established absolute directory.
        Standalone manifest construction selects the directory from the plan.
        """
        import os

        from kkrunner.files.paths import file_path, has_file_magic
        from kkrunner.files.file_spec import FileSpec

        if directory is None:
            directory = os.path.abspath(plan.directory)
        elif not os.path.isabs(directory):
            raise ValueError("Manifest working directory must be absolute")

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

        primary = declared_entry(plan.input_file, literal=True)
        if primary is not None and primary.optional:
            raise ValueError(f"Primary input {primary.local_path} cannot be declared optional")

        inputs = {}
        for entry in (primary, *(declared_entry(value, required=True) for value in plan.input_files)):
            if entry is None:
                continue
            if not entry.collect:
                raise ValueError("collect=False is only supported for output_files")
            key = entry._local_identity()
            previous = inputs.get(key)
            if previous is not None:
                if previous.optional != entry.optional:
                    raise ValueError(f"Conflicting optionality for file {entry.local_path}: the same input cannot be both required and optional")
                if previous.kind != entry.kind:
                    raise ValueError(f"Conflicting file kinds for input {entry.local_path}")
                entry = replace(entry, write=previous.write or entry.write)
            inputs[key] = entry

        for value in (plan.output_file, plan.error_file):
            if isinstance(value, FileSpec) and not value.collect:
                raise ValueError("collect=False is not supported for output streams")
        stdout = declared_entry(plan.output_file, stream=True)
        stderr = declared_entry(plan.error_file, stream=True)
        stream_keys = {entry._local_identity() for entry in (stdout, stderr) if entry is not None}

        outputs = {}
        for value in plan.output_files:
            entry = declared_entry(value, required=True, result=True)
            if entry is None:
                continue
            key = entry._local_identity()
            if key in stream_keys:
                if entry.kind == "file":
                    continue
                raise ValueError(f"Duplicate file declaration: output stream collision {entry.local_path}")
            if key in outputs:
                raise ValueError(f"Duplicate file declaration: output {entry.local_path}")
            outputs[key] = entry

        stdin = declared_entry(plan.stdin, literal=True)
        if stdin is not None:
            if not stdin.collect:
                raise ValueError("collect=False is only supported for output_files")
            key = stdin._local_identity()
            previous = inputs.get(key)
            if previous is not None and previous.kind != stdin.kind:
                raise ValueError(f"Conflicting file kinds for input {stdin.local_path}")
            inputs[key] = replace(stdin, optional=False, write=stdin.write or (previous is not None and previous.write))
        read_keys = set(inputs)
        write_keys = outputs.keys() | stream_keys
        if read_keys & write_keys:
            raise ValueError("Duplicate file declaration: input/output collision")

        caches = {}
        for value in plan.cache_files:
            entry = declared_entry(value, required=True, result=True)
            if entry is None:
                continue
            if not entry.collect:
                raise ValueError("collect=False is only supported for output_files")
            key = entry._local_identity()
            if key in caches or key in read_keys or key in write_keys:
                raise ValueError(f"Duplicate file declaration: cache {entry.local_path}")
            caches[key] = entry
        # Keep the named roles first, as in the staging order. A shared role
        # or auxiliary declaration addresses the same entry, not a second copy.
        keys = dict.fromkeys((*[entry._local_identity() for entry in (primary, stdin) if entry is not None], *inputs))
        return cls(
            input_path=None if primary is None else primary.local_path,
            stdin_path=None if stdin is None else stdin.local_path,
            inputs=tuple(inputs[key] for key in keys),
            outputs=OutputDeclarations(tuple(outputs.values()), tuple(caches.values()),
                                       stdout=stdout, stderr=stderr),
            input_sync=plan.input_sync, output_sync=plan.output_sync,
        )

    @classmethod
    def from_dict(cls, data):
        """Decode current persisted file data into the typed runtime model."""
        def entry(value):
            fields = dict(value)
            if fields.get("version") is not None:
                fields["version"] = FileVersion(**fields["version"])
            return FileEntry(**fields)

        def entries(values):
            return tuple(map(entry, values))

        fields = dict(data)
        if "inputs" in fields:
            inputs = fields["inputs"]
            if isinstance(inputs, dict):
                fields["inputs"] = InputFiles(**dict(inputs, entries=entries(inputs["entries"])))
            else:
                fields["inputs"] = entries(inputs)
        if "outputs" in fields:
            outputs = dict(fields["outputs"])
            output_type = OutputFiles if "captured_at" in outputs else OutputDeclarations
            for name in ("entries", "caches"):
                if name in outputs:
                    outputs[name] = entries(outputs[name])
            for name in ("stdout", "stderr"):
                if outputs.get(name) is not None:
                    outputs[name] = entry(outputs[name])
            fields["outputs"] = output_type(**outputs)
        if "failed_declarations" in fields:
            fields["failed_declarations"] = entries(fields["failed_declarations"])
        if fields.get("mapping") is not None:
            fields["mapping"] = FileMapping(**fields["mapping"])
        return cls(**fields)

    def __post_init__(self):
        if type(self.inputs) is not tuple and not isinstance(self.inputs, InputFiles):
            raise TypeError("FileManifest.inputs must be a tuple or InputFiles")
        if not isinstance(self.outputs, OutputDeclarations):
            raise TypeError("FileManifest.outputs must be OutputDeclarations or OutputFiles")
        if type(self.failed_declarations) is not tuple:
            raise TypeError("FileManifest.failed_declarations must be a tuple")
        if any(entry.kind not in ("pattern", "tree")
               or entry.availability_state != "failed" or not entry.collect
               for entry in self.failed_declarations):
            raise ValueError("Failed declarations require failed collectable expansions")
        for name in ("input_path", "stdin_path"):
            path = getattr(self, name)
            if path is not None:
                object.__setattr__(self, name, os.fspath(path))
                if not isinstance(self.inputs, InputFiles) and self._named_input(getattr(self, name)) is None:
                    raise ValueError(f"{name} must select a literal input declaration")
        if self.mapping is not None and not isinstance(self.mapping, FileMapping):
            raise TypeError("FileManifest.mapping must be a FileMapping or None")
        _normalize_sync_policy(self, shared_filesystem=self.shared_filesystem)

    @property
    def shared_filesystem(self):
        return self.mapping is not None and self.mapping.shared_filesystem

    def output_excluded(self, path, *, remote=False):
        """Exclude input/cache namespaces and uncollected outputs from output globs."""
        return self._output_exclusion(remote=remote)(path)

    def _output_exclusion(self, *, remote=False):
        """Resolve the protected namespace once for one discovery pass."""
        import os
        from kkrunner.files.paths import declaration_matches, local_path_identities

        exact = set()
        other = []
        for entry in chain(self.inputs, self.caches,
                           (entry for entry in self.outputs if not entry.collect)):
            declared = entry.remote_path if remote else entry.local_path
            if declared is None:
                continue
            identities = (declared,) if remote else local_path_identities(declared)
            pattern = entry.is_pattern()
            directory = entry.kind in ("tree", "directory")
            if pattern or directory:
                other.extend((identity, pattern, directory) for identity in identities)
            else:
                exact.update(os.path.normpath(identity) for identity in identities)

        def excluded(path):
            if not exact and not other:
                return False
            candidates = (path,) if remote else local_path_identities(path)
            if any(os.path.normpath(candidate) in exact for candidate in candidates):
                return True
            return any(declaration_matches(candidate, identity, pattern=pattern, directory=directory)
                       for identity, pattern, directory in other for candidate in candidates)

        return excluded

    def freeze_outputs(self):
        """Commit concrete output and cache membership before collection."""
        if isinstance(self.outputs, OutputFiles):
            return self
        outputs = self.outputs
        return replace(self, outputs=OutputFiles(outputs.entries, outputs.caches,
                                                 stdout=outputs.stdout, stderr=outputs.stderr))

    @property
    def caches(self):
        return self.outputs.caches

    @property
    def captured_at(self):
        """Publication timestamp belongs to the materialized output set."""
        return self.outputs.captured_at if isinstance(self.outputs, OutputFiles) else None

    @property
    def stdout(self):
        return self.outputs.stdout

    @property
    def stderr(self):
        return self.outputs.stderr

    @property
    def result_files(self):
        """Output streams, outputs and caches, deduplicated by concrete or pattern identity."""
        unique = {entry._local_identity(): entry
                  for _, entries in self.outputs.result_groups() for entry in entries}
        # A failed expression is a diagnostic, not a pathname. In
        # particular it must not replace a literal result of the same spelling.
        return (*unique.values(), *self.failed_declarations)

    def _failed_entries(self):
        return chain(
            (entry for _, entries in self.outputs.result_groups() for entry in entries
             if entry.availability_state == "failed"),
            self.failed_declarations,
        )

    @property
    def first_failed_file(self):
        return next(self._failed_entries(), None)

    @property
    def failed_files(self):
        return tuple(dict.fromkeys(self._failed_entries()))

    @property
    def availability_state(self):
        """Derived summary for callers; never stored independently."""
        if self.failed_declarations:
            return "failed"
        statuses = {entry.availability_state
                    for _, entries in self.outputs.result_groups() for entry in entries}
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

    def skip_pending_files(self):
        """Skip unresolved files without retracting already published files."""
        return self._map_results(
            lambda item, role: replace(item, availability_state="skipped", availability_message=None)
            if item.availability_state in (None, "pending") else item,
        )

    def retry_failed_files(self):
        """Reopen failed transfers without retracting published files."""
        return self._map_results(
            lambda item, role: replace(item, availability_state="pending", availability_message=None)
            if item.availability_state == "failed" else item,
        )

    def fail_pending_files(self, message):
        """Mark unresolved files failed without retracting published files."""
        failed = self._map_results(
            lambda item, role: replace(item, availability_state="failed", availability_message=message)
            if item.availability_state in (None, "pending") else item,
        )
        if isinstance(failed.outputs, OutputFiles):
            return failed
        diagnostics = []
        def selected(entries):
            for entry in entries:
                if (entry.collect and entry.kind in ("pattern", "tree")
                        and entry.availability_state == "failed"):
                    diagnostics.append(entry)
                    if entry.remote_baseline is not None:
                        # Keep the observed target root for explicit cleanup.
                        yield FileEntry(remote_path=entry.remote_path,
                                        kind="directory" if entry.remote_baseline == ("directory",) else "file",
                                        remote_baseline=entry.remote_baseline)
                else:
                    yield entry

        outputs, caches = tuple(selected(failed.outputs)), tuple(selected(failed.caches))
        if not diagnostics:
            return failed
        return replace(failed, outputs=replace(failed.outputs, entries=outputs, caches=caches),
                       failed_declarations=(*failed.failed_declarations, *diagnostics))

    def _map_results(self, transform, *, captured_at=None):
        """Update collected results and, at capture, retire all cache baselines."""
        def mapped(entry, role):
            if entry is None:
                return None
            if entry.collect and entry.local_path is not None:
                entry = transform(entry, role)
            if captured_at is not None and role == "cache" and entry.remote_baseline is not None:
                entry = replace(entry, remote_baseline=None)
            return entry

        def mapped_collection(entries, role):
            transformed = tuple(mapped(entry, role) for entry in entries)
            return entries if all(before is after for before, after in zip(entries, transformed)) else transformed

        stdout, stderr = mapped(self.stdout, "output"), mapped(self.stderr, "output")
        entries = mapped_collection(self.outputs.entries, "output")
        caches = mapped_collection(self.outputs.caches, "cache")
        changes = dict(entries=entries, caches=caches, stdout=stdout, stderr=stderr)
        if captured_at is not None:
            changes["captured_at"] = captured_at
        elif (entries is self.outputs.entries and caches is self.outputs.caches
              and stdout is self.stdout and stderr is self.stderr):
            return self
        return replace(self, outputs=replace(self.outputs, **changes))

    def publish_results(self, *, availability=None, versions=None, captured_at=None):
        """Publish concrete local result facts together.

        Availability changes address exact paths; supplied versions, keyed by
        absolute path, replace the complete output identity set (omitting
        versions leaves it untouched).
        Cache entries never acquire output content identities. Final capture
        publishes its timestamp and retires all cache baselines in this update.
        """
        if captured_at is not None and (versions is None or not isinstance(self.outputs, OutputFiles)):
            raise ValueError("Final capture requires materialized outputs and versions")
        if not availability and versions is None:
            return self
        availability = availability or {}
        matched = set()

        def publish(entry, role):
            if entry.kind in ("pattern", "tree"):
                return entry
            state, message = availability.get(
                entry.local_path, (entry.availability_state, entry.availability_message),
            )
            version = entry.version
            if versions is not None and role == "output" and entry.kind == "file":
                path = os.path.abspath(entry.local_path)
                version = versions.get(path)
                if version is not None:
                    matched.add(path)
            if (state, message) == (entry.availability_state, entry.availability_message) and version is entry.version:
                return entry
            return replace(entry, availability_state=state, availability_message=message, version=version)

        manifest = self._map_results(publish, captured_at=captured_at)
        if versions is not None and matched != versions.keys():
            raise ValueError("An output version requires a concrete collected file")
        return manifest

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

    @property
    def input_file(self):
        return self.input_path

    @property
    def output_file(self):
        return self.stdout.local_path if self.stdout is not None else None

    def stream_paths(self, *, remote=False):
        """Named stdout/stderr paths on the filesystem of the observer."""
        return tuple(
            None if entry is None else (entry.remote_path if remote else entry.local_path)
            for entry in (self.stdout, self.stderr)
        )

    def namespace_entries(self):
        """Iterate all declared or selected names, including remote-only and uncollected entries."""
        return chain(self.inputs, self.outputs.entries, self.outputs.caches, self.outputs.stream_entries)

    @property
    def input_files(self):
        return tuple(dict.fromkeys(entry.local_path for entry in self.inputs if entry.local_path is not None))

    @property
    def input_versions(self):
        """Read-only view of the captured identities owned by the input entries."""
        return self.inputs.versions if isinstance(self.inputs, InputFiles) else ()

    def input_version(self, path):
        """Return the first pre-launch version matching a normalized local pathname."""
        return self.inputs.version(path) if isinstance(self.inputs, InputFiles) else None

    @property
    def output_files(self):
        return tuple(dict.fromkeys(
            entry.local_path
            for entry in self.outputs.collected()
            if entry.local_path is not None
        ))

    @property
    def output_versions(self):
        """Read-only view of the captured identities owned by collected outputs."""
        versions = self.outputs.literal_versions()
        return tuple(versions[path] for path in sorted(versions))

    @property
    def state(self):
        if self.captured_at is None:
            return FileState.CURRENT
        directories = (entry.local_path for entry in self.outputs.collected()
                       if entry.kind == "directory" and entry.availability_state == "available"
                       and entry.local_path is not None)
        state = FileState.CURRENT
        for observed in chain(map(directory_state, directories),
                              (version.state() for version in self.outputs.literal_versions().values())):
            if observed is FileState.OVERWRITTEN:
                return observed
            if observed is FileState.UNAVAILABLE or (
                observed is FileState.MISSING and state is FileState.CURRENT
            ):
                state = observed
        return state
