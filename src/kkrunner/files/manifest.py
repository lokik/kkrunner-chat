"""File declarations, transfer policy and captured file availability."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Optional

from kkrunner.files.versions import FileState, FileVersion


class FileAvailabilityState(str, Enum):
    """Availability of a declared local file."""

    PENDING = "pending"
    AVAILABLE = "available"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class FileEntry:
    """Declared filesystem entry; legacy records default to a regular file."""

    local_path: Optional[str] = None
    remote_path: Optional[str] = None
    availability_state: Optional[str] = None
    availability_message: Optional[str] = None
    source_pattern: Optional[str] = None
    optional: bool = False
    kind: str = "file"
    collect: bool = True
    write: bool = False

    def __post_init__(self):
        import os

        if self.source_pattern is not None:
            object.__setattr__(self, "source_pattern", os.fspath(self.source_pattern))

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
        if self.kind not in ("file", "directory"):
            raise ValueError("FileEntry kind must be file or directory")
        if self.local_path is None and self.remote_path is None:
            raise ValueError("A file entry must have at least one location")
        if self.availability_state is not None:
            try:
                availability = FileAvailabilityState(self.availability_state)
            except ValueError as exc:
                raise ValueError("Invalid per-file availability state") from exc
            # Persist JSON-compatible strings, not implementation-specific enums.
            object.__setattr__(self, "availability_state", availability.value)
        if self.availability_message is not None and self.availability_state != FileAvailabilityState.FAILED:
            raise ValueError("An availability error belongs to a failed file")


    def is_pattern(self):
        """Whether the entry itself declares a glob, independently of its role."""
        from kkrunner.files.paths import has_file_magic

        return (self.local_path is not None and self.source_pattern is None
                and self.kind == "file" and has_file_magic(self.local_path))


@dataclass(frozen=True)
class CacheEntry:
    """Cache identity and its pre-execution remote signature."""

    file: FileEntry
    before: Optional[tuple] = None

    def __post_init__(self):
        if isinstance(self.file, dict):
            object.__setattr__(self, "file", FileEntry(**self.file))
        if not isinstance(self.file, FileEntry):
            raise TypeError("CacheEntry.file must be a FileEntry")
        if self.before is not None:
            object.__setattr__(self, "before", tuple(self.before))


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


def _normalize_mapping_policy(mapping):
    """Normalize the shared fields of declared and resolved file mappings."""
    if type(mapping.shared_filesystem) is not bool:
        raise TypeError("shared_filesystem must be a bool")
    if mapping.filesystem_id is not None and (not isinstance(mapping.filesystem_id, str) or not mapping.filesystem_id):
        raise ValueError("filesystem_id must be a nonempty string or None")
    for name in ("input_sync", "output_sync"):
        try:
            value = FileSyncPolicy(getattr(mapping, name))
        except ValueError as exc:
            raise ValueError(f"Invalid {name} file synchronization policy") from exc
        object.__setattr__(mapping, name, (FileSyncPolicy.NEVER if mapping.shared_filesystem else value).value)


@dataclass(frozen=True)
class FileMapping:
    """Resolved mapping and transfer policy of this run's file manifest."""

    local_root: str
    remote_root: str
    input_sync: str = FileSyncPolicy.CHANGED.value
    output_sync: str = FileSyncPolicy.CHANGED.value
    filesystem_id: Optional[str] = None
    shared_filesystem: bool = False

    def __post_init__(self):
        import os

        object.__setattr__(self, "local_root", os.fspath(self.local_root))
        object.__setattr__(self, "remote_root", os.fspath(self.remote_root))
        _normalize_mapping_policy(self)


@dataclass(frozen=True)
class FileManifest:
    """All paths and cache baselines required for transfer and reconnect."""

    inputs: tuple[FileEntry, ...] = ()
    outputs: tuple[FileEntry, ...] = ()
    caches: tuple[CacheEntry, ...] = ()
    stdout: Optional[FileEntry] = None
    stderr: Optional[FileEntry] = None
    mapping: Optional[FileMapping] = None
    input_versions: tuple[FileVersion, ...] = ()
    output_versions: tuple[FileVersion, ...] = ()
    captured_at: Optional[str] = None
    stdin: Optional[FileEntry] = None
    cache_versions: tuple[FileVersion, ...] = ()
    # None: not attempted; True: complete membership frozen; False: discovery failed.
    remote_patterns_resolved: Optional[bool] = None
    input: Optional[FileEntry] = None

    @classmethod
    def from_spec(cls, spec):
        """Build the local file manifest for an execution specification."""
        import os

        from kkrunner.files.paths import file_path
        from kkrunner.files.task_file import TaskFile

        directory = os.path.abspath(os.fspath(spec.directory))

        def declared_entry(value, *, required=False, result=False):
            path = file_path(value, directory, required=required)
            if path is None:
                return None
            if isinstance(value, TaskFile):
                return FileEntry(local_path=path, optional=value.optional,
                                 kind=value.kind, collect=value.collect, write=value.write,
                                 availability_state="pending" if result and value.collect else None)
            from io import IOBase
            writable = not isinstance(value, (str, bytes, os.PathLike))
            if isinstance(value, IOBase):
                writable = value.writable()
            return FileEntry(local_path=path, write=writable,
                             availability_state="pending" if result else None)

        primary = declared_entry(spec.input_file)
        if primary is not None and primary.optional:
            raise ValueError(f"Primary input {primary.local_path} cannot be declared optional")

        inputs = {}
        for entry in (primary, *(declared_entry(value, required=True) for value in spec.input_files)):
            if entry is None:
                continue
            if not entry.collect:
                raise ValueError("collect=False is only supported for output_files")
            path = entry.local_path
            previous = inputs.get(path)
            if previous is not None:
                if previous.optional != entry.optional:
                    raise ValueError(f"Conflicting optionality for file {path}: the same input cannot be both required and optional")
                if previous.kind != entry.kind:
                    raise ValueError(f"Conflicting file kinds for input {path}")
                entry = replace(entry, write=previous.write or entry.write)
            inputs[path] = entry

        for value in (spec.output_file, spec.error_file):
            if isinstance(value, TaskFile) and not value.collect:
                raise ValueError("collect=False is not supported for output streams")
        stdout_entry = declared_entry(spec.output_file)
        stderr_entry = declared_entry(spec.error_file)
        stdout = None if stdout_entry is None else stdout_entry.local_path
        stderr = None if stderr_entry is None else stderr_entry.local_path
        stream_paths = {path for path in (stdout, stderr) if path is not None}

        outputs = {}
        for value in spec.output_files:
            entry = declared_entry(value, required=True, result=True)
            if entry is None or entry.local_path in stream_paths:
                continue
            path = entry.local_path
            if path in outputs:
                raise ValueError(f"Duplicate file declaration: output {path}")
            outputs[path] = entry

        stdin = declared_entry(spec.stdin)
        read_paths = set(inputs)
        if stdin is not None:
            read_paths.add(stdin.local_path)
        write_paths = outputs.keys() | stream_paths
        if read_paths & write_paths:
            raise ValueError("Duplicate file declaration: input/output collision")

        caches = {}
        for value in spec.cache_files:
            entry = declared_entry(value, required=True, result=True)
            if entry is None:
                continue
            if not entry.collect:
                raise ValueError("collect=False is only supported for output_files")
            path = entry.local_path
            if path in caches:
                raise ValueError(f"Duplicate file declaration: cache {path}")
            if path in read_paths or path in write_paths:
                raise ValueError(f"Duplicate file declaration: cache collision {path}")
            caches[path] = CacheEntry(entry)
        return cls(
            input=None if primary is None else inputs.pop(primary.local_path),
            inputs=tuple(inputs.values()),
            outputs=tuple(outputs.values()),
            caches=tuple(caches.values()),
            stdin=stdin,
            stdout=None if stdout is None else FileEntry(local_path=stdout, write=stdout_entry.write,
                                                         availability_state="pending"),
            stderr=None if stderr is None else FileEntry(local_path=stderr, write=stderr_entry.write,
                                                         availability_state="pending"),
        )

    def __post_init__(self):
        for name, cls in (("inputs", FileEntry), ("outputs", FileEntry), ("caches", CacheEntry)):
            items = getattr(self, name)
            object.__setattr__(
                self,
                name,
                tuple(item if isinstance(item, cls) else cls(**item) for item in items),
            )
        for name in ("input", "stdout", "stderr", "stdin"):
            item = getattr(self, name)
            if isinstance(item, dict):
                object.__setattr__(self, name, FileEntry(**item))
            elif item is not None and not isinstance(item, FileEntry):
                raise TypeError(f"FileManifest.{name} must be a FileEntry or None")
        if isinstance(self.mapping, dict):
            object.__setattr__(self, "mapping", FileMapping(**self.mapping))
        elif self.mapping is not None and not isinstance(self.mapping, FileMapping):
            raise TypeError("FileManifest.mapping must be a FileMapping or None")
        for name in ("input_versions", "output_versions", "cache_versions"):
            object.__setattr__(
                self,
                name,
                tuple(
                    version if isinstance(version, FileVersion) else FileVersion(**version)
                    for version in getattr(self, name)
                ),
            )

    @property
    def shared_filesystem(self):
        return self.mapping is not None and self.mapping.shared_filesystem

    def is_pattern(self, entry):
        """Whether this entry declares a glob rather than a concrete pathname."""
        return entry.is_pattern() and entry not in (self.input, self.stdin, self.stdout, self.stderr)

    def output_excluded(self, path, *, remote=False):
        """Exclude input/cache namespaces and uncollected outputs from output globs."""
        from kkrunner.files.paths import declaration_matches, local_path_identities

        candidates = (path,) if remote else local_path_identities(path)
        entries = (
            *self.input_entries, *(cache.file for cache in self.caches),
            *(entry for entry in self.outputs if not entry.collect),
        )
        for entry in entries:
            declared = entry.remote_path if remote else entry.local_path
            if declared is None:
                continue
            identities = (declared,) if remote else local_path_identities(declared)
            pattern = self.is_pattern(entry)
            if any(declaration_matches(candidate, identity, pattern=pattern,
                                       directory=entry.kind == "directory")
                   for identity in identities for candidate in candidates):
                return True
        return False

    @property
    def result_files(self):
        """Output streams, declared outputs and caches (one status per local file)."""
        entries = (self.stdout, self.stderr, *(x for x in self.outputs if x.collect),
                   *(x.file for x in self.caches))
        unique = {}
        for entry in entries:
            if entry is not None and entry.local_path is not None:
                unique[entry.local_path] = entry
        return tuple(unique.values())

    @property
    def failed_files(self):
        return tuple(x for x in self.result_files if x.availability_state == "failed")

    @property
    def availability_state(self):
        """Derived summary for callers; never stored independently."""
        statuses = tuple(x.availability_state for x in self.result_files)
        if "failed" in statuses:
            return "failed"
        if not statuses or None in statuses or "pending" in statuses:
            return "pending"
        if all(x == "skipped" for x in statuses):
            return "skipped"
        return "available"

    @property
    def availability_message(self):
        failures = self.failed_files
        return None if not failures else failures[0].availability_message

    def merge_result(self, requested):
        """Accept newer file facts without discarding captured evidence."""
        if requested is None:
            return self
        if isinstance(requested, dict):
            requested = FileManifest(**requested)
        if self.captured_at is not None:
            # Immutable historical evidence: an old runner must not replace
            # the captured digests with its uncaptured in-memory manifest.
            return self
        if self.remote_patterns_resolved is not None and requested.remote_patterns_resolved is None:
            # Backend observations may carry the pre-discovery manifest.
            # They cannot discard an already decided result file set.
            return self
        if self.input_versions:
            return replace(requested, input_versions=self.input_versions)
        return requested

    def with_remote_stream_paths(self, *, stdout=None, stderr=None):
        """Update recovered stream locations without changing file identity.

        Missing or empty recovered paths do not replace persisted locations.
        A stream that was not recorded remains absent.
        """
        changes = {}
        for name, remote in (("stdout", stdout), ("stderr", stderr)):
            current = getattr(self, name)
            if remote and current is not None:
                changes[name] = replace(current, remote_path=remote)
        return replace(self, **changes) if changes else self

    def initialize_availability(self):
        """Mark declared downloadable files pending without marking inputs."""
        return self._map_result_files(
            lambda item: replace(item, availability_state="pending") if item.availability_state is None else item
        )

    def skip_pending_files(self):
        """Skip unresolved files without retracting already published files."""
        return self._map_result_files(
            lambda item: replace(item, availability_state="skipped", availability_message=None)
            if item.availability_state in (None, "pending") else item
        )

    def retry_failed_files(self):
        """Reopen failed transfers without retracting published files."""
        if self.remote_patterns_resolved is False:
            return self  # A failed discovery is not a retryable transfer.
        return self._map_result_files(
            lambda item: replace(item, availability_state="pending", availability_message=None)
            if item.availability_state == "failed" else item
        )

    def fail_pending_files(self, message):
        """Mark unresolved files failed without retracting published files."""
        return self._map_result_files(
            lambda item: replace(item, availability_state="failed", availability_message=message)
            if item.availability_state in (None, "pending") else item
        )

    def _map_result_files(self, transform):
        stdout = None if self.stdout is None else transform(self.stdout)
        stderr = None if self.stderr is None else transform(self.stderr)
        outputs = tuple(transform(x) if x.collect else x for x in self.outputs)
        caches = tuple(x if (file := transform(x.file)) is x.file else replace(x, file=file)
                       for x in self.caches)
        if (stdout == self.stdout and stderr == self.stderr
                and outputs == self.outputs and caches == self.caches):
            return self
        return replace(self, stdout=stdout, stderr=stderr, outputs=outputs, caches=caches)

    def with_file_availabilities(self, changes):
        """Update known file paths together in one manifest pass."""
        if not changes:
            return self

        def update(entry):
            if entry.local_path not in changes:
                return entry
            state, message = changes[entry.local_path]
            if (state, message) == (entry.availability_state, entry.availability_message):
                return entry
            return replace(entry, availability_state=state, availability_message=message)

        return self._map_result_files(update)

    def with_file_availability(
        self,
        local_path,
        state,
        message=None,
        *,
        remote_path=None,
        kind="output",
        source_pattern=None,
    ):
        """Update one file, adding each wildcard match as it is discovered.

        The pattern declaration retains its own independent status. A child's
        source_pattern identifies the declaration, including after restart.
        Duplicate stream/output declarations of one path are updated together.
        """
        import os

        path = os.fspath(local_path)
        matches = any(x.local_path == path for x in self.result_files)
        if matches:
            return self.with_file_availabilities({path: (state, message)})
        file = FileEntry(
            local_path=path,
            remote_path=remote_path,
            availability_state=state,
            availability_message=message,
            source_pattern=source_pattern,
        )
        if kind == "output":
            return replace(self, outputs=(*self.outputs, file))
        if kind == "cache":
            return replace(self, caches=(*self.caches, CacheEntry(file)))
        raise ValueError(f"Unknown file kind: {kind!r}")

    @property
    def input_file(self):
        return None if self.input is None else self.input.local_path

    @property
    def output_file(self):
        return self.stdout.local_path if self.stdout is not None else None

    def stream_paths(self, *, remote=False):
        """Named stdout/stderr paths on the filesystem of the observer."""
        return tuple(
            None if entry is None else (entry.remote_path if remote else entry.local_path)
            for entry in (self.stdout, self.stderr)
        )

    @property
    def input_entries(self):
        return (*((self.input,) if self.input is not None else ()), *self.inputs,
                *((self.stdin,) if self.stdin is not None else ()))

    @property
    def entries(self):
        """All manifest entries, including uncollected and remote-only files.

        Unlike result_files, this view does not filter or deduplicate by local
        path. Callers that need a namespace rather than collected results
        must see both sides of every entry.
        """
        return (*self.input_entries, *self.outputs, *(cache.file for cache in self.caches),
                *(entry for entry in (self.stdout, self.stderr) if entry is not None))

    @property
    def concrete_entries(self):
        """Exact pathname declarations and discovered members, not glob declarations."""
        return tuple(entry for entry in self.entries if not self.is_pattern(entry))

    @property
    def input_files(self):
        return tuple(dict.fromkeys(entry.local_path for entry in self.input_entries if entry.local_path is not None))

    def input_version(self, path):
        """Return the version observed before launch for a local manifest path."""
        from pathlib import Path

        normalized = Path(path).expanduser().absolute()
        return next((item for item in self.input_versions if item.path == normalized), None)

    @property
    def output_files(self):
        streams = (self.stdout, self.stderr)
        entries = tuple(entry for entry in streams if entry is not None)
        return tuple(
            dict.fromkeys(entry.local_path for entry in (*entries, *(e for e in self.outputs if e.collect))
                          if entry.local_path is not None)
        )

    @property
    def all_versions(self):
        by_path = {str(item.path): item for item in (
            *self.cache_versions, *self.input_versions, *self.output_versions,
        )}
        return tuple(by_path[key] for key in sorted(by_path))

    @property
    def state(self):
        if self.captured_at is None:
            return FileState.CURRENT
        state = FileState.CURRENT
        for version in self.output_versions:
            observed = version.state()
            if observed is FileState.OVERWRITTEN:
                return observed
            if observed is FileState.UNAVAILABLE or (
                observed is FileState.MISSING and state is FileState.CURRENT
            ):
                state = observed
        return state
