"""Local file discovery shared by process and PSI/J runners.

No transport or execution state lives here. The caller decides whether the
producer's output streams are safe to consider published.
"""

from __future__ import annotations

import os
from dataclasses import replace
from datetime import datetime, timezone

from kkrunner.files.versions import FileVersion
from kkrunner.files.manifest import CacheEntry, FileEntry
from kkrunner.support.durability import fsync_directory, sync_file_data
from kkrunner.files.paths import expand_local_candidates
from kkrunner.support.decorators import portable


@portable
def prepare_target_outputs(request):
    """Protect target inputs and caches, then clear stale declared outputs.

    Standalone target-side operation with the same rules for direct-local and
    direct-SSH execution. No kkrunner imports or external helper functions.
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
    def directory_entry(path):
        # Resolve parent aliases but retain the name of the directory entry.
        path = os.path.abspath(path)
        return os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))

    def contains(directory, path):
        return path == directory or path.startswith(directory.rstrip(os.sep) + os.sep)

    protected = set()
    protected_inodes = set()
    protected_directories = set()
    for candidate in dict.fromkeys(protected_candidates):
        real = os.path.realpath(candidate)
        protected.update((real, directory_entry(candidate)))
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
        entry = directory_entry(path)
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


def discover_local_files(files, *, include_streams=True, require_outputs=True):
    """Resolve pending local declarations and retain individual wildcard matches."""
    declarations = []
    if include_streams:
        declarations.extend(("output", entry) for entry in (files.stdout, files.stderr))
    declarations.extend(("output", entry) for entry in files.outputs)
    declarations.extend(("cache", item.file) for item in files.caches)

    exact, patterns = [], []
    for kind, entry in declarations:
        if (entry is not None and entry.collect and entry.local_path is not None
                and entry.source_pattern is None and entry.availability_state in (None, "pending")):
            (patterns if files.is_pattern(entry) else exact).append((kind, entry))

    def availability(kind, entry, state):
        if state == "skipped" and kind == "output" and require_outputs and not entry.optional:
            return "failed", f"Required output file is missing: {entry.local_path}"
        return state, None

    # Publish exact observations together before resolving any wildcard.
    # A wildcard must see the availability of existing concrete declarations.
    changes = {}
    for kind, entry in exact:
        path = entry.local_path
        exists = os.path.isdir(path) if entry.kind == "directory" else os.path.isfile(path)
        changes[path] = availability(kind, entry, "available" if exists else "skipped")
    files = files.with_file_availabilities(changes)

    known = None
    for kind, entry in patterns:
        path = entry.local_path
        matches = tuple(candidate for candidate in expand_local_candidates(path) if os.path.isfile(candidate))
        collected = tuple(
            concrete for concrete in matches
            if kind != "output" or not files.output_excluded(concrete)
        )
        if not collected:
            # Excluded matches are not missing required outputs.
            result = ("skipped", None) if matches else availability(kind, entry, "skipped")
        else:
            # Preserve existing declarations (including failed stdout) and
            # maintain one index of the members discovered by all patterns.
            if known is None:
                known = {item.local_path: item.availability_state for item in files.result_files}
            members = tuple(
                FileEntry(local_path=concrete, availability_state="available", source_pattern=path)
                for concrete in dict.fromkeys(collected) if concrete not in known
            )
            if members:
                if kind == "output":
                    files = replace(files, outputs=(*files.outputs, *members))
                else:
                    files = replace(files, caches=(*files.caches, *(CacheEntry(member) for member in members)))
                known.update((member.local_path, member.availability_state) for member in members)
            state = "available" if members or any(
                known.get(concrete) == "available" for concrete in collected
            ) else "skipped"
            result = availability(kind, entry, state)
        files = files.with_file_availabilities({path: result})
        if known is not None:
            known[path] = result[0]
    return files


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


def snapshot_file_entries(entries, *, sync=False, is_pattern=FileEntry.is_pattern):
    """Capture concrete local files and declared directory contents."""
    paths = {}
    expanded_patterns = set()
    for entry in entries:
        if entry.local_path is None:
            continue
        if is_pattern(entry):
            if entry.local_path in expanded_patterns:
                continue
            expanded_patterns.add(entry.local_path)
            candidates = expand_local_candidates(entry.local_path)
            kind, published = "file", False
        else:
            candidates = (entry.local_path,)
            kind, published = entry.kind, entry.availability_state == "available"
        exists = os.path.isdir if kind == "directory" else os.path.isfile
        for candidate in candidates:
            path = os.path.abspath(candidate)
            # Once selected, the strict capture below owns validation.
            if paths.get(path) == kind:
                continue
            if published or exists(candidate):
                paths[path] = kind
    return _snapshot_paths(paths, sync=sync)


def _snapshot_paths(paths, *, sync):
    versions = []
    directories = set()
    for path, kind in sorted(paths.items()):
        if sync and kind == "file":
            sync_file_data(path)
            directories.add(os.path.dirname(path))
        versions.append(FileVersion.capture(path, require_digest=True, kind=kind))
    for directory in sorted(directories):
        fsync_directory(directory)
    return tuple(versions)


def file_is_current(result_files, path, versions):
    """Check a local file against captured versions, or existence before capture."""
    if result_files is None or path is None:
        return False
    path = os.path.abspath(path)
    if result_files.captured_at is None and not versions:
        return os.path.isfile(path)
    for version in versions:
        if os.path.abspath(os.fspath(version.path)) == path:
            return version.is_current()
    return False


def capture_result_files(result_files, *, require_outputs=True):
    """Discover and capture existing local files for an explicit import."""
    if result_files is None or result_files.captured_at is not None:
        return result_files
    if result_files.remote_patterns_resolved is None:
        result_files = discover_local_files(result_files, require_outputs=require_outputs)
    return snapshot_result_files(result_files)


def snapshot_result_files(result_files, *, sync=True):
    """Capture resolved files without discovering declarations again."""
    if result_files.captured_at is not None or result_files.failed_files:
        return result_files
    # Only the concrete entries selected by discovery or transfer belong to
    # this calculation, regardless of which filesystem they came from.
    paths = {
        os.path.abspath(entry.local_path): entry.kind
        for entry in (result_files.stdout, result_files.stderr, *result_files.outputs)
        if entry is not None and entry.local_path is not None
        and entry.collect and entry.availability_state == "available"
        and not result_files.is_pattern(entry)
    }
    return replace(
        result_files,
        output_versions=_snapshot_paths(paths, sync=sync),
        captured_at=datetime.now(timezone.utc).isoformat(),
    )
