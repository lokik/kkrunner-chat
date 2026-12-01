"""Local file discovery shared by process and PSI/J runners.

Discovery depends only on filesystem observations. The caller decides whether
the producer's output streams are safe to consider published.
"""

from __future__ import annotations

import os
from pathlib import Path
import stat
from dataclasses import replace
from datetime import datetime, timezone
from itertools import chain
from functools import cache, partial

from kkrunner.files.versions import FileVersion, FileVersionCaptureError
from kkrunner.support.durability import sync_directories, sync_file_data
from kkrunner.files.paths import directory_entry_path, discovered_paths, mapped_member_path
from kkrunner.files.queries import discover_members
from kkrunner.support.decorators import depends_on, portable


def output_exclusion(files, *, remote=False):
    """Resolve protected names once for output discovery or snapshot selection."""
    from kkrunner.files.paths import local_path_identities, local_references, reference_projector

    project = reference_projector(None, files, remote=remote)
    references = (project(entry) for entry in chain(
        files.inputs, files.outputs.caches,
        (entry for entry in files.outputs.entries if not entry.collect),
    ))
    protected = {ref for ref in references if ref is not None}
    if not remote:
        protected = local_references(protected, local_path_identities)
    exact = {ref.path for ref in protected if not ref.pattern and not ref.directory}
    other = tuple(ref for ref in protected if ref.pattern or ref.directory)

    def excluded(path):
        if not protected:
            return False
        candidates = (os.path.normpath(path),) if remote else local_path_identities(path)
        return not exact.isdisjoint(candidates) or any(
            ref.matches(candidate) for ref in other for candidate in candidates
        )

    return excluded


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
    if "output_files" in request or "output_directories" in request:
        raise ValueError("Target cleanup requires typed output_declarations")
    declarations = request.get("output_declarations", ())
    if not streams and not declarations:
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

    execution_dir = os.path.normpath(request.get("directory") or os.getcwd())
    for path in streams:
        if is_protected(path):
            raise ValueError("Output stream conflicts with input/cache: " + path)
    # Validate every declaration before deleting anything: a later collision
    # must not leave a partially cleared directory after a preflight failure.
    removable = {}
    for declaration, kind in dict.fromkeys(map(tuple, declarations)):
        if kind not in ("file", "directory", "pattern", "tree"):
            raise ValueError("Invalid output declaration kind")
        directory = kind in ("directory", "tree")
        wildcard = kind == "pattern"
        if directory:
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
        matches = glob.glob(declaration, recursive=True) if wildcard else [declaration]
        for path in matches:
            if path in streams or (wildcard and path in removable):
                continue
            if is_protected(path):
                if wildcard:
                    continue
                raise ValueError("Explicit output conflicts with input/cache: " + path)
            if not directory and os.path.exists(path) and not wildcard and not (
                os.path.islink(path) or os.path.isfile(path)
            ):
                raise IsADirectoryError(path)
            removable[path] = directory

    for path, directory in removable.items():
        if directory and os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.islink(path) or os.path.isfile(path):
            os.unlink(path)


def _result_availability(kind, entry, state, required, *, remote=False):
    if state == "skipped" and kind == "output" and required and not entry.optional:
        if remote:
            reason = ("directory did not exist" if entry.kind == "tree" else
                      "pattern did not match any files")
            return "failed", f"Declared remote output {reason}: {entry.remote_path}"
        return "failed", f"Required output file is missing: {entry.local_path}"
    return state, None


def retain_cache_members(entries, signatures):
    """Retain observed remote-only names for cleanup, not as comparison evidence.

    Literal declarations and resolved members already identify their target
    names. A glob expression never identifies a literal observed name.
    """
    from kkrunner.files.manifest import FileEntry

    named, observed = [], {}
    for entry in entries:
        if entry.local_path is None and entry.remote_path in signatures and not entry.is_pattern():
            observed[entry.remote_path] = entry
        else:
            named.append(entry)
    selected = {entry.remote_path for entry in named if not entry.is_pattern()}
    return (*named, *(observed.get(path) or FileEntry(
        remote_path=path, kind="directory" if signature == ("directory",) else "file",
    ) for path, signature in signatures.items() if path not in selected))


def materialize_member(declaration, local, target, kind, *, required,
                       previous=None, availability=None, write=None):
    """Select a concrete member without observing or transferring its contents.

    The caller owns pathname collision and role policy. Overlapping declarations
    strengthen requiredness and write access without replacing existing evidence.
    """
    write = declaration.write if write is None else write
    if previous is not None:
        optional = previous.optional and not required
        write = previous.write or write
        return previous if (optional, write) == (previous.optional, previous.write) else replace(
            previous, optional=optional, write=write)
    if availability is None:
        availability = declaration.availability_state
        message = declaration.availability_message
    else:
        message = None
    if (local, target, kind, not required, write, availability, message) == (
            declaration.local_path, declaration.remote_path, declaration.kind,
            declaration.optional, declaration.write, declaration.availability_state,
            declaration.availability_message):
        return declaration
    return replace(declaration, local_path=local, remote_path=target, kind=kind,
                   optional=not required, write=write, availability_state=availability,
                   availability_message=message)


def record_result_patterns(files, observations, *, remote_to_local=None, require_outputs=True):
    """Freeze concrete results and decide requiredness before synchronization.

    Successful wildcard declarations are replaced by their concrete members.
    Directory roots remain concrete entries, and absent roots are never created.
    Required declarations promote every selected member to required, independent
    of declaration order. Failed local expansions produce separate diagnostics;
    a failed remote discovery rejects the entire plan before publication.
    """
    remote = remote_to_local is not None
    # A glob expression is not an identity: another glob can match a literal
    # pathname containing exactly the same characters.
    # Existing declarations retain their positions. Only newly discovered
    # members have an append role in this ordered index.
    known = {entry.local_path: (None, entry) for _, entries in files.outputs.result_groups()
             for entry in entries if entry.kind != "pattern"}
    map_other = remote_to_local
    if not remote and files.shared_filesystem:
        map_other = partial(mapped_member_path, local_root=files.mapping.local_root,
                            remote_root=files.mapping.remote_root)
    if map_other is not None:
        map_other = cache(map_other)
    exclude = None
    replacements = {}
    diagnostics = []

    def declaration_key(role, entry):
        # Availability may have been updated since the discovery request.
        # Literal members and declarations can share the same spelling.
        return role, entry.local_path, entry.remote_path, entry.kind

    for kind, declaration, matches in observations:
        pattern = declaration.local_path
        matched = collected = False
        local_available = False
        is_directory = declaration.kind == "tree"
        for path, member_kind in matches:
            matched = True
            if kind == "output" and (not is_directory or path != (
                    declaration.remote_path if remote else declaration.local_path)):
                if exclude is None:
                    exclude = cache(output_exclusion(files, remote=remote))
                if exclude(path):
                    continue
            collected = True
            local, target = discovered_paths(
                declaration, path, remote=remote,
                map_other=map_other if declaration.remote_path is not None else None,
            )
            owner, previous = known.get(local, (kind, None))
            if previous is not None:
                if ("directory" if previous.kind == "tree" else previous.kind) != member_kind:
                    raise ValueError(f"Conflicting result member kinds: {local}")
                if remote and previous.remote_path != target:
                    raise ValueError(f"Conflicting result member sources: {local}")
            previous = materialize_member(
                declaration, local, target, member_kind, previous=previous,
                required=kind == "output" and not declaration.optional,
                availability="pending" if remote else "available", write=False,
            )
            known[local] = owner, previous
            if not remote and (previous.availability_state == "available" or is_directory and local == pattern):
                local_available = True

        if remote and matched:
            # A present directory root still needs local publication.
            result = None
        elif matched and not collected:
            # Excluded matches are not missing mandatory outputs.
            result = ("skipped", None)
        else:
            state = "available" if local_available else "skipped"
            result = _result_availability(kind, declaration, state, require_outputs, remote=remote)
            if remote and result[0] == "failed":
                raise FileNotFoundError(result[1])

        # Retire the expansion. Missing required roots and patterns are
        # diagnostics, not concrete members to be observed again or removed.
        if result is not None and result[0] == "failed":
            diagnostics.append(replace(declaration, availability_state="failed",
                                       availability_message=result[1]))
            replacement = None
        else:
            replacement = None
            if is_directory:
                state, message = result if result is not None else (
                    declaration.availability_state, declaration.availability_message,
                )
                _, selected_root = known.get(pattern, (None, declaration))
                replacement = replace(declaration, kind="directory",
                                      optional=selected_root.optional,
                                      availability_state=state, availability_message=message)
                if result is not None and not remote:
                    known[pattern] = None, replacement
        replacements[declaration_key(kind, declaration)] = replacement

    def resolved_entries(role, entries):
        selected = (replacements.get(declaration_key(role, entry), entry) for entry in entries)
        discovered = (entry for owner, entry in known.values() if owner == role)
        for entry in chain(selected, discovered):
            if entry is None:
                continue
            _, member = known.get(entry.local_path, (None, entry))
            if role == "output" and entry.optional and not member.optional:
                entry = replace(entry, optional=False)
            yield entry

    caches = resolved_entries("cache", files.outputs.caches)
    outputs = tuple(resolved_entries("output", files.outputs.entries))
    return replace(files, outputs=replace(
        files.outputs, entries=outputs,
        caches=retain_cache_members(caches, dict(files.outputs.cache_baselines)) if remote else tuple(caches),
        failed_declarations=(*files.outputs.failed_declarations, *diagnostics),
        materialized=True,
    ))


def observe_members(requests, *, target=None, root=None, reject_file_aliases=False):
    """Fill an ordered map of distinct discovery requests with their observations."""
    if not requests:
        return
    if target is None:
        observations = discover_members(requests, root=root, reject_file_aliases=reject_file_aliases)
    else:
        from kkrunner.targets.contracts import Operation

        observations = target.call(Operation.standalone(discover_members), list(requests), root=root)
    requests.update(zip(requests, observations, strict=True))


def result_discovery_plan(outputs, *, remote=False):
    """Select typed declarations once; deduplicate requests, not their roles.

    Remote discovery freezes only expansions; concrete remote files are
    observed at collection. On a shared filesystem discovery also observes
    pending literal files and directories.
    """
    exact, expansions = [], []
    for role, entries in outputs.result_groups(remote=remote):
        for entry in entries:
            expanded = entry.kind in ("pattern", "tree")
            if remote:
                if not expanded:
                    continue
                path = entry.remote_path
            else:
                if entry.availability_state not in (None, "pending"):
                    continue
                path = entry.local_path
            (expansions if expanded else exact).append((role, entry, (path, entry.kind)))
    requests = dict.fromkeys(request for _, _, request in chain(exact, expansions))
    return exact, expansions, requests


def discover_result_files(files, *, remote_target=None, require_outputs=True):
    """Freeze result membership using local or remote filesystem observations."""
    if files.outputs.materialized:
        return files
    exact, patterns, requests = result_discovery_plan(files.outputs, remote=remote_target is not None)
    if not requests:
        return files.with_outputs(files.outputs.freeze())
    mapping = files.mapping
    root = None if mapping is None else mapping.remote_root if remote_target is not None else mapping.local_root
    observe_members(requests, target=remote_target, root=root)
    remote_to_local = mapping.map_remote if remote_target is not None and mapping is not None else None

    # Explicit paths retain their existing priority over expanded members.
    files = files.with_outputs(files.outputs.publish_results({
        entry.local_path: {"availability": _result_availability(
            role, entry, "available" if requests[request] else "skipped", require_outputs,
        )}
        for role, entry, request in exact
    }))
    if patterns:
        return record_result_patterns(
            files, ((role, entry, requests[request]) for role, entry, request in patterns),
            remote_to_local=remote_to_local, require_outputs=require_outputs,
        )
    return files.with_outputs(files.outputs.freeze())


def snapshot_paths(versions, *, sync, digest_regular_files=True, directories=(), root=None):
    """Capture versions and synchronize the selected directory namespace."""
    directories = {name for path in directories for name in (path, os.path.dirname(path))
                   if root is None or path != root or name == path} if sync else set()
    for path in sorted(versions):
        version = versions[path]
        if version is None:
            version = FileVersion.capture(path, digest=digest_regular_files,
                                          require_digest=digest_regular_files)
            if version.fingerprint is None or not stat.S_ISREG(version.fingerprint.mode):
                raise FileVersionCaptureError(f"Expected regular file at {path}")
        elif version.digest is not None:
            current = FileVersion.capture(version, require_digest=True)
            if current.digest != version.digest:
                raise FileVersionCaptureError(f"Published output changed before capture: {path}")
            version = current
        elif digest_regular_files or not version.is_current():
            # A metadata-only receipt must never acquire a new content identity.
            raise FileVersionCaptureError(f"Published output changed before capture: {path}")
        if sync:
            sync_file_data(path, version.fingerprint)
            directories.add(os.path.dirname(path))
        versions[path] = version
    if sync:
        sync_directories(directories, root=root)
    return versions


def capture_result_files(result_files, *, require_outputs=True):
    """Discover and capture existing local files for an explicit import."""
    if result_files is None or result_files.outputs.captured_at is not None:
        return result_files
    return snapshot_result_files(discover_result_files(result_files, require_outputs=require_outputs))


def snapshot_result_files(result_files, *, sync=True, digest_regular_files=True):
    """Capture resolved files without discovering declarations again."""
    outputs = result_files.outputs
    if outputs.captured_at is not None or outputs.first_failed_file is not None:
        return result_files
    if not outputs.materialized:
        raise ValueError("File capture requires materialized output membership")
    # Only the concrete entries selected by discovery or transfer belong to
    # this calculation, regardless of which filesystem they came from.
    versions = {}
    directories = []
    for entry in outputs.collected():
        path = entry.local_path
        if path is None or entry.availability_state != "available":
            continue
        if entry.kind == "file":
            versions[path] = None
        elif entry.kind == "directory":
            if not stat.S_ISDIR(os.lstat(path).st_mode):
                raise FileVersionCaptureError(f"Expected directory at {path}")
            directories.append(path)
    # Membership and receipt precedence are independent: a later unavailable
    # alias can still carry the last confirmed identity of a selected path.
    for entry in outputs.collected():
        if entry.version is not None and entry.local_path in versions:
            versions[entry.local_path] = entry.version
    snapshot_paths(versions, sync=sync, digest_regular_files=digest_regular_files,
                   directories=directories,
                   root=result_files.mapping.local_root if result_files.mapping is not None else None)
    return result_files.with_outputs(outputs.publish_results({path: {"version": version} for path, version in versions.items()},
                                                captured_at=datetime.now(timezone.utc).isoformat()))
