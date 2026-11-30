"""Local file discovery shared by process and PSI/J runners.

No transport or execution state lives here. The caller decides whether the
producer's output streams are safe to consider published.
"""

from __future__ import annotations

import os
import stat
from dataclasses import replace
from datetime import datetime, timezone

from kkrunner.files.versions import FileVersion, FileVersionCaptureError
from kkrunner.files.manifest import CacheEntry, FileEntry
from kkrunner.support.durability import fsync_directory, sync_file_data
from kkrunner.files.paths import directory_entry_path
from kkrunner.files.queries import discover_members
from kkrunner.support.decorators import depends_on, portable


@portable
@depends_on(directory_entry_path)
def prepare_target_outputs(request):
    """Protect target inputs and caches, then clear stale declared outputs.

    Standalone target-side operation with the same rules for direct-local and
    direct-SSH execution. The portable path helper is sent with the operation.
    """
    import glob
    import os
    import shutil
    import stat

    if "input_files" in request or "cache_files" in request:
        raise ValueError("Target cleanup requires protected_files and protected_patterns")
    streams = {p for p in (request.get("output_file"), request.get("error_file")) if p}
    patterns = request.get("output_files", ())
    if not streams and not patterns:
        return
    protected_candidates = [path for path in (request.get("stdin"), request.get("input_file")) if path]
    protected_candidates.extend(request.get("protected_files", ()))
    for pattern in dict.fromkeys(request.get("protected_patterns", ())):
        protected_candidates.extend(glob.glob(pattern, recursive=True))
    def contains(directory, path):
        return path == directory or path.startswith(directory.rstrip(os.sep) + os.sep)

    protected = set()
    protected_inodes = set()
    protected_directories = set()
    for candidate in dict.fromkeys(protected_candidates):
        real = os.path.realpath(candidate)
        protected.update((real, directory_entry_path(candidate)))
        try:
            info = os.stat(candidate)
        except FileNotFoundError:
            continue
        protected_inodes.add((info.st_dev, info.st_ino))
        if stat.S_ISDIR(info.st_mode):
            protected_directories.add(real)

    def is_protected(path):
        if not protected:
            return False
        real = os.path.realpath(path)
        # Also protect the directory entry itself if it is a symlink.
        entry = directory_entry_path(path)
        if real in protected or entry in protected:
            return True
        if any(contains(root, name)
               for root in protected_directories for name in (real, entry)):
            return True
        if not protected_inodes:
            return False
        try:
            info = os.stat(path)
        except FileNotFoundError:
            return False
        return (info.st_dev, info.st_ino) in protected_inodes

    directory_outputs = set(request.get("output_directories", ()))
    execution_dir = os.path.normpath(request.get("directory") or os.getcwd())
    for path in streams:
        if is_protected(path):
            raise ValueError("Output stream conflicts with input/cache: " + path)
    # Validate every declaration before deleting anything: a later collision
    # must not leave a partially cleared directory after a preflight failure.
    removable = {}
    for declaration in dict.fromkeys(patterns):
        if declaration in directory_outputs:
            normalized = os.path.normpath(declaration)
            if (not os.path.isabs(normalized) or normalized == os.sep
                    or os.path.commonpath((normalized, execution_dir)) == normalized):
                raise ValueError("Refusing to clear a root or working directory: " + declaration)
            cursor = normalized
            while cursor != os.path.dirname(cursor):
                if os.path.islink(cursor):
                    raise ValueError("Directory output crosses a symbolic link: " + declaration)
                cursor = os.path.dirname(cursor)
            if os.path.lexists(normalized) and not os.path.isdir(normalized):
                raise ValueError("Declared directory output is not a directory: " + declaration)
            root = os.path.realpath(normalized)
            if any(contains(root, candidate) for candidate in protected):
                raise ValueError("Directory output contains input/cache: " + declaration)
        # The explicit directory declaration determines the pathname kind.
        # Its spelling may contain literal glob metacharacters.
        wildcard = declaration not in directory_outputs and glob.has_magic(declaration)
        matches = glob.glob(declaration, recursive=True) if wildcard else [declaration]
        for path in matches:
            if path in streams or (wildcard and path in removable):
                continue
            if is_protected(path):
                if wildcard:
                    continue
                raise ValueError("Explicit output conflicts with input/cache: " + path)
            if path not in directory_outputs and os.path.exists(path) and not wildcard and not (
                os.path.islink(path) or os.path.isfile(path)
            ):
                raise IsADirectoryError(path)
            removable[path] = None

    for path in removable:
        if path in directory_outputs and os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.islink(path) or os.path.isfile(path):
            os.unlink(path)


def _local_availability(kind, entry, state, required):
    if state == "skipped" and kind == "output" and required and not entry.optional:
        return "failed", f"Required output file is missing: {entry.local_path}"
    return state, None


def record_result_patterns(files, observations, *, remote_to_local=None, require_outputs=True):
    """Turn observed wildcard or directory members into concrete entries and membership.

    Discovery on either filesystem supplies observations in declaration order.
    A concrete file has one entry, but may belong to multiple declarations.
    Local discovery publishes the observed files immediately; remote discovery
    leaves them pending until synchronization. No filesystem discovery occurs
    here, other than mapping and the declaration's exclusion policy.
    """
    remote = remote_to_local is not None
    known = {entry.local_path: entry.availability_state for entry in files.result_files}
    concrete = {
        (kind, entry.local_path): entry.remote_path if remote else entry.local_path
        for kind, entries in files.result_entry_groups()
        for entry in entries
        if entry.collect
        and entry.local_path is not None and (not remote or entry.remote_path is not None)
        and not files.is_pattern(entry)
    }
    member_kinds = {entry.local_path: entry.kind for entry in files.result_files
                    if entry.local_path is not None and not files.is_pattern(entry)}
    mapped = {}
    excluded = {}
    exclude = None
    membership = {(kind, pattern): members
                  for kind, pattern, members in files.result_pattern_members}
    new_outputs, new_caches, changes = [], [], {}
    for kind, declaration, matches in observations:
        pattern = declaration.local_path
        members = {}
        matched = collected = False
        local_available = False
        is_directory = declaration.kind == "directory"
        for path, member_kind in matches:
            matched = True
            if kind == "output" and (not is_directory or path != (
                    declaration.remote_path if remote else declaration.local_path)):
                if path not in excluded:
                    if exclude is None:
                        exclude = files._output_exclusion(remote=remote)
                    excluded[path] = exclude(path)
                if excluded[path]:
                    continue
            collected = True
            if is_directory and remote:
                # A recorded directory may have an explicit remote name.
                # Preserve its local root, not the global inverse mapping.
                import posixpath
                relative = posixpath.relpath(path, declaration.remote_path)
                if relative == ".." or relative.startswith("../"):
                    raise ValueError(f"Directory member outside declaration: {path}")
                local = os.path.normpath(os.path.join(pattern, relative))
            else:
                if path not in mapped:
                    mapped[path] = os.fspath(remote_to_local(path)) if remote else path
                local = mapped[path]
            previous_kind = member_kinds.setdefault(local, member_kind)
            if previous_kind != member_kind:
                raise ValueError(f"Conflicting result member kinds: {local}")
            if local not in known:
                state = "pending" if remote else "available"
                member = FileEntry(local_path=local, remote_path=path if remote else None,
                                   availability_state=state, source_pattern=pattern, kind=member_kind)
                known[local] = state
                concrete[kind, local] = path
                if kind == "output":
                    new_outputs.append(member)
                else:
                    new_caches.append(CacheEntry(member))
            if concrete.get((kind, local)) == path:
                members[local] = None
            if not remote and (known[local] == "available" or is_directory and local == pattern):
                local_available = True

        membership[kind, pattern] = tuple(members)
        if not remote:
            # Excluded matches are not missing mandatory outputs. Preserve
            # existing explicit/stream availability, never republish it here.
            state = "available" if local_available else "skipped"
            result = (("skipped", None) if matched and not collected else
                      _local_availability(kind, declaration, state, require_outputs))
            changes[pattern] = result
            known[pattern] = result[0]

    return replace(
        files, outputs=(*files.outputs, *new_outputs), caches=(*files.caches, *new_caches),
        result_pattern_members=tuple((kind, pattern, members)
                                     for (kind, pattern), members in membership.items()),
    ).with_file_availabilities(changes)


def discover_local_files(files, *, include_streams=True, require_outputs=True):
    """Resolve pending local declarations and retain individual wildcard matches."""
    exact, patterns = [], []
    frozen = {(role, path) for role, path, _ in files.result_pattern_members}
    for kind, entries in files.result_entry_groups(include_streams=include_streams):
        for entry in entries:
            if not entry.collect or entry.local_path is None or entry.source_pattern is not None:
                continue
            tree = entry.kind == "directory"
            if tree and (kind, entry.local_path) not in frozen and entry.availability_state == "available":
                patterns.append((kind, entry))
            elif entry.availability_state in (None, "pending"):
                (patterns if files.is_pattern(entry) or tree else exact).append((kind, entry))

    requests = list(dict.fromkeys(
        (entry.local_path, files.discovery_kind(entry)) for _, entry in (*exact, *patterns)
    ))
    if not requests:
        return files
    discovered = dict(zip(requests, discover_members(requests)))

    # Explicit paths retain their existing priority over expanded members.
    changes = {}
    for kind, entry in exact:
        path = entry.local_path
        changes[path] = _local_availability(
            kind, entry, "available" if discovered[path, files.discovery_kind(entry)] else "skipped",
            require_outputs,
        )
    files = files.with_file_availabilities(changes)
    observations = []
    for kind, entry in patterns:
        matches = discovered[entry.local_path, files.discovery_kind(entry)]
        if entry.kind == "directory" and entry.availability_state == "available" and not matches:
            raise FileNotFoundError(f"Published output directory is missing: {entry.local_path}")
        observations.append((kind, entry, matches))
    return record_result_patterns(files, observations, require_outputs=require_outputs) if observations else files


def local_manifest(files, status):
    """Resolve stream availability, including partial cancelled-run output.

    The supervisor writes streams directly during execution. Cancellation and
    execution failure do not retract already written bytes.
    """
    from kkrunner.execution import FailurePhase, NO_EXECUTION_FAILURES, RunState

    if status.failure_phase in NO_EXECUTION_FAILURES:
        return files.skip_pending_files()

    published = status.state in (RunState.FINISHED, RunState.CANCELLED) or (
        status.state == RunState.FAILED and status.failure_phase == FailurePhase.EXECUTION
    )
    changes = {}
    for path in dict.fromkeys(files.stream_paths()):
        if path is None:
            continue
        if status.failure_phase in (FailurePhase.FILES, FailurePhase.OUTPUT):
            state, message = "failed", status.message or "Output publication failed"
        elif published:
            exists = os.path.isfile(path)
            state, message = (
                ("available", None) if exists else
                ("failed", "Published output file is missing")
                if status.state == RunState.FINISHED and status.return_code == 0
                else ("skipped", None)
            )
        else:
            state, message = "skipped", None
        changes[path] = state, message

    return discover_local_files(
        files.with_file_availabilities(changes), include_streams=False,
        require_outputs=status.state == RunState.FINISHED and status.return_code == 0,
    )


def snapshot_paths(paths, *, sync, previous=None, digest_regular_files=True):
    """Synchronize and capture concrete regular-file paths."""
    versions = []
    directories = set()
    for path in sorted(set(paths)):
        if sync:
            sync_file_data(path)
            directories.add(os.path.dirname(path))
        version = None if previous is None else previous.get(path)
        if version is not None:
            if version.digest is None:
                # A metadata-only receipt has no old digest to compare against.
                # Never replace its identity by hashing subsequently changed bytes.
                if digest_regular_files or not version.is_current():
                    raise FileVersionCaptureError(f"Published output changed before capture: {path}")
                versions.append(version)
            else:
                current = version.current(require_digest=True)
                if current.digest != version.digest:
                    raise FileVersionCaptureError(f"Published output changed before capture: {path}")
                versions.append(current)
        elif not digest_regular_files:
            # A live, untracked consumer needs only a cheap local observation.
            # Do not silently accept a disappeared or wrongly typed file.
            version = FileVersion.capture(path, digest=False)
            if version.fingerprint is None or not stat.S_ISREG(version.fingerprint.mode):
                raise FileVersionCaptureError(f"Expected regular file at {path}")
            versions.append(version)
        else:
            versions.append(FileVersion.capture(path, require_digest=True))
    for directory in sorted(directories):
        fsync_directory(directory)
    return tuple(versions)


def capture_result_files(result_files, *, require_outputs=True):
    """Discover and capture existing local files for an explicit import."""
    if result_files is None or result_files.captured_at is not None:
        return result_files
    if result_files.remote_patterns_resolved is None:
        result_files = discover_local_files(result_files, require_outputs=require_outputs)
    return snapshot_result_files(result_files)


def snapshot_result_files(result_files, *, sync=True, digest_regular_files=True):
    """Capture resolved files without discovering declarations again."""
    if result_files.captured_at is not None or result_files.failed_files:
        return result_files
    # Only the concrete entries selected by discovery or transfer belong to
    # this calculation, regardless of which filesystem they came from.
    paths = {
        os.path.abspath(entry.local_path)
        for entry in result_files.collected_output_entries
        if entry.local_path is not None
        and entry.collect and entry.availability_state == "available"
        and entry.kind == "file" and not result_files.is_pattern(entry)
    }
    for entry in result_files.collected_output_entries:
        if entry.kind == "directory" and entry.local_path is not None and entry.availability_state == "available":
            if not stat.S_ISDIR(os.lstat(entry.local_path).st_mode):
                raise FileVersionCaptureError(f"Expected directory at {entry.local_path}")
    previous = {os.path.abspath(version.path): version for version in result_files.output_versions}
    return replace(
        result_files,
        output_versions=snapshot_paths(paths, sync=sync, previous=previous,
                                       digest_regular_files=digest_regular_files),
        # Baselines are needed only until collection succeeds. Keep the
        # exact cache namespace (including remote-only paths) for deletion.
        caches=tuple(cache if cache.before is None else replace(cache, before=None)
                     for cache in result_files.caches),
        captured_at=datetime.now(timezone.utc).isoformat(),
    )
