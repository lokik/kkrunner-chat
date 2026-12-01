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
from kkrunner.files.queries import discover_members, expand_file_patterns
from kkrunner.support.decorators import depends_on, portable


def protected_entries(files, *, selected_entries=None):
    """Share input/cache protection; cleanup uses frozen inputs and live cache declarations."""
    if selected_entries is None:
        return chain(files.inputs, files.outputs.caches,
                     files.outputs.baseline_only_members(files.outputs.caches),
                     files.outputs.uncollected)
    # Named input paths are carried by the execution request separately.
    primary, stdin = files.input, files.stdin
    return chain(selected_entries, (entry for entry in files.inputs
                                    if entry is not primary and entry is not stdin
                                    and not entry.is_pattern()), files.outputs.caches)


def output_exclusion(files, *, remote=False):
    """Resolve protected names once for output discovery or snapshot selection."""
    from kkrunner.files.paths import file_references, local_path_identities, local_references

    protected = file_references(protected_entries(files), remote=remote, manifest=files)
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
@depends_on(directory_entry_path, expand_file_patterns)
def prepare_target_outputs(request):
    """Protect target inputs and caches, then clear stale declared outputs.

    Standalone target-side operation with the same rules for direct-local and
    direct-SSH execution. The portable path helper is sent with the operation.
    """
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
    patterns = request.get("protected_patterns", ())
    expanded = expand_file_patterns((*patterns, *(path for path, kind in declarations if kind == "pattern")))
    for pattern in patterns:
        protected_candidates.extend(expanded[pattern])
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
        matches = expanded[declaration] if wildcard else (declaration,)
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


def select_members(selected, declaration, matches, *, required, remote=False,
                   map_other=None, by_target=False, availability=None, write=None):
    """Apply observed membership to an ordered collection on either filesystem.

    The caller supplies only observations and role policy; no transfer, capture
    or run lifecycle is involved. Literal mappings are never recomputed.
    """
    write = declaration.write if write is None else write
    for path, kind in matches:
        if declaration.kind in ("file", "directory"):
            local, target = declaration.local_path, declaration.remote_path
        else:
            local, target = discovered_paths(declaration, path, remote=remote, map_other=map_other)
        key = target if by_target else local if local is not None else (None, target)
        previous = selected.get(key)
        if previous is not None:
            if (previous.local_path, previous.remote_path, previous.kind) != (local, target, kind):
                raise ValueError(f"Conflicting concrete member identity: {local or target}")
            changes = dict(kind=kind, optional=previous.optional and not required,
                           write=previous.write or write)
            member = previous
        else:
            member = declaration
            changes = dict(local_path=local, remote_path=target, kind=kind,
                           optional=not required, write=write)
            if availability is not None:
                changes.update(availability_state=availability, availability_message=None)
        selected[key] = (replace(member, **changes) if any(
            getattr(member, name) != value for name, value in changes.items()) else member)
        yield key, previous is None


def materialize_results(files, observations, *, remote_to_local=None, require_outputs=True):
    """Freeze result membership; preserve literal positions and append new members."""
    outputs = files.outputs
    if outputs.declarations is None:
        return files
    remote = remote_to_local is not None
    map_other = remote_to_local
    if not remote and files.shared_filesystem:
        map_other = partial(mapped_member_path, local_root=files.mapping.local_root,
                            remote_root=files.mapping.remote_root)
    if map_other is not None:
        map_other = cache(map_other)

    # Literal files and tree roots own their original positions. Use the same
    # index for observations and discovered members, not a second replacement
    # table keyed by declaration syntax.
    known, positions = {}, {"output": {}, "cache": {}}
    for role, entries in (("output", outputs.entries), ("cache", outputs.caches)):
        for entry in entries:
            if entry.kind in ("pattern", "tree") and entry.local_path is None:
                raise ValueError("Collectable expansions require a local destination")
            if entry.kind == "pattern":
                continue
            if entry.kind == "tree":
                entry = replace(entry, kind="directory")
            required = not entry.optional and (role == "cache" or require_outputs)
            for key, added in select_members(
                    known, entry, ((entry.local_path, entry.kind),), required=required):
                if not added and key not in positions[role]:
                    raise ValueError(f"Conflicting result roles: {key}")
                positions[role][key] = None

    diagnostics = []
    exclude = None
    for role, declaration, matches in observations:
        path = declaration.local_path
        required = role == "output" and require_outputs and not declaration.optional
        if declaration.kind in ("file", "directory"):
            state, message = _result_availability(
                role, declaration, "available" if matches else "skipped", require_outputs,
            )
            known[path] = replace(known[path], availability_state=state, availability_message=message)
            continue

        tree = declaration.kind == "tree"
        candidates = matches
        if role == "output":
            root = (declaration.remote_path if remote else path) if tree else None
            if any(name != root for name, _ in matches):
                if exclude is None:
                    exclude = cache(output_exclusion(files, remote=remote))
                candidates = ((name, kind) for name, kind in matches if name == root or not exclude(name))

        collected = available = False
        for key, added in select_members(
                known, declaration, candidates, required=required,
                remote=remote, map_other=map_other if declaration.remote_path is not None else None,
                availability="pending" if remote else "available", write=False):
            collected = True
            if added:
                positions[role][key] = None
            if not remote and (known[key].availability_state == "available" or tree and key == path):
                available = True

        if remote and matches:
            result = None  # Remote members still require local publication.
        elif matches and not collected:
            result = ("skipped", None)  # Only protected members matched.
        else:
            result = _result_availability(
                role, declaration, "available" if available else "skipped",
                require_outputs, remote=remote,
            )
        if result is not None and result[0] == "failed":
            if remote:
                raise FileNotFoundError(result[1])
            diagnostics.append(replace(declaration, availability_state="failed",
                                       availability_message=result[1]))
            if tree:
                positions[role].pop(path)
                known.pop(path)
        elif tree:
            state, message = result if result is not None else (
                declaration.availability_state, declaration.availability_message,
            )
            known[path] = replace(known[path], kind="directory",
                                  availability_state=state, availability_message=message)

    return replace(files, outputs=replace(
        outputs, declarations=None,
        members=tuple(known[key] for key in positions["output"]),
        caches=tuple(known[key] for key in positions["cache"]),
        failed_declarations=(*outputs.failed_declarations, *diagnostics),
    ))


def observe_members(requests, *, target=None, root=None, reject_file_aliases=False, digest=None):
    """Fill an ordered request map, optionally retaining evidence from the same observation."""
    if not requests:
        return {} if digest is not None else None
    options = {} if digest is None else {"digest": digest}
    if target is None:
        reply = discover_members(requests, root=root, reject_file_aliases=reject_file_aliases, **options)
    else:
        from kkrunner.targets.contracts import Operation

        reply = target.call(Operation.standalone(discover_members), list(requests), root=root, **options)
    observations, evidence = (reply, None) if digest is None else reply
    if target is not None:
        from kkrunner.files.paths import FileReference
        from posixpath import isabs, normpath

        # A reply cannot acquire access outside the declarations that were
        # reserved. Check the existing lexical reference semantics, not the
        # filesystem again, before publishing any concrete membership.
        for (path, syntax), members in zip(requests, observations, strict=True):
            reference = FileReference(path, syntax == "pattern", syntax == "tree",
                                      root if syntax == "pattern" else None)
            if any(not isabs(name) or normpath(name) != name or not reference.matches(name)
                   or kind not in (("file", "directory") if syntax == "tree" else
                                   ("file",) if syntax == "pattern" else (syntax,))
                   for name, kind in members):
                raise ValueError(f"Discovery returned a member outside its declaration: {path}")
    requests.update(zip(requests, observations, strict=True))
    return evidence


def materialize_inputs(manifest, *, remote_target=None, separate=False, observations=None):
    """Freeze input and cache members once, after preprocessing.

    The ordered mapping is keyed by execution pathname. Requiredness
    is combined across overlapping declarations. Declaration syntax no
    longer determines delivery grouping.
    """
    from kkrunner.files.manifest import FileSyncPolicy

    if manifest.input_declarations is None:
        raise ValueError("Input declarations have already been materialized")
    is_local = remote_target is None
    policy = FileSyncPolicy(manifest.input_sync) if separate else FileSyncPolicy.NEVER
    local_root = None if is_local else Path(manifest.mapping.local_root)

    declarations = [
        (role, entry)
        for role, entries in (
            ("input", manifest.inputs),
            ("cache", () if is_local else manifest.outputs.caches),
        )
        for entry in entries if entry is not None
    ]
    remote_root = None if is_local else manifest.mapping.remote_root
    map_source = None if is_local else cache(manifest.mapping.map_remote)

    def local_request(entry):
        path = (os.fspath(map_source(entry.remote_path))
                if entry.kind == "pattern" and map_source is not None else entry.local_path)
        return path, entry.kind

    local = observations
    if local is None:
        local = dict.fromkeys(local_request(entry) for _, entry in declarations
                             if not separate or entry.kind == "pattern" or (
                                 entry.kind == "tree" and policy != FileSyncPolicy.NEVER))
        observe_members(local, root=local_root, reject_file_aliases=not is_local)
    remote = dict.fromkeys((entry.remote_path, entry.kind) for _, entry in declarations
                           if separate and entry.kind == "tree")
    observe_members(remote, target=remote_target, root=remote_root)

    map_other = None if is_local else cache(partial(
        mapped_member_path, local_root=local_root, remote_root=remote_root,
    ))

    plan = {}
    input_targets = set()

    def select(entry, role, required, matches, *, on_target=False):
        for path, _ in select_members(
                plan, entry, matches, required=required, remote=on_target,
                by_target=not is_local, map_other=map_source if on_target else map_other,
                availability=None if separate else "available"):
            if role == "input":
                input_targets.add(path)

    for role, entry in declarations:
        syntax = entry.kind
        required = role == "input" and (
            not entry.optional or (not entry.is_pattern() and
                entry.local_path in (manifest.input_path, manifest.stdin_path))
        )
        if syntax in ("file", "directory"):
            if separate or local.get(local_request(entry)):
                select(entry, role, required, ((entry.local_path, syntax),))
            elif required and not is_local:
                raise FileNotFoundError(f"Shared input {entry.kind} does not exist: {entry.local_path}")
            continue
        local_members = local.get(local_request(entry), ())
        remote_members = remote.get((entry.remote_path, syntax), ())
        if required and not is_local and (not separate or policy != FileSyncPolicy.NEVER):
            if syntax == "tree" and (
                    not (local_members or remote_members)
                    or policy == FileSyncPolicy.ALWAYS and not local_members):
                raise FileNotFoundError(f"Required input directory does not exist: {entry.local_path}")
            if syntax == "pattern" and not local_members:
                raise FileNotFoundError(f"Local input pattern did not match any files: {entry.local_path}")

        # Destination-only directory members survive ALWAYS as optional
        # inputs. Local and overlapping required declarations promote them
        # through the same selection rule.
        for observed, on_target in ((local_members, False), (remote_members, True)):
            member_required = required and not (on_target and separate and policy == FileSyncPolicy.ALWAYS)
            select(entry, role, member_required, observed, on_target=on_target)
    return plan, input_targets


def result_discovery_plan(outputs, *, remote=False):
    """Select typed declarations once; deduplicate requests, not their roles.

    Remote discovery freezes only expansions; concrete remote files are
    observed at collection. On a shared filesystem discovery also observes
    pending literal files and directories.
    """
    declarations = []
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
            declarations.append((role, entry, (path, entry.kind)))
    # Exact paths must precede expansion observations, so their confirmed
    # availability and mapping take precedence over overlapping expressions.
    declarations.sort(key=lambda item: item[1].kind in ("pattern", "tree"))
    return declarations, dict.fromkeys(request for _, _, request in declarations)


def discover_result_files(files, *, remote_target=None, require_outputs=True):
    """Freeze result membership using local or remote filesystem observations."""
    if files.outputs.declarations is None:
        return files
    declarations, requests = result_discovery_plan(files.outputs, remote=remote_target is not None)
    mapping = files.mapping
    root = None if mapping is None else mapping.remote_root if remote_target is not None else mapping.local_root
    observe_members(requests, target=remote_target, root=root)
    remote_to_local = mapping.map_remote if remote_target is not None and mapping is not None else None

    return materialize_results(
        files, ((role, entry, requests[request]) for role, entry, request in declarations),
        remote_to_local=remote_to_local, require_outputs=require_outputs,
    )


def snapshot_paths(versions, *, sync, digest_regular_files=True, directories=(), root=None,
                   observations=None):
    """Capture versions and synchronize the selected directory namespace."""
    directories = {name for path in directories for name in (path, os.path.dirname(path))
                   if root is None or path != root or name == path} if sync else set()
    observations = observations or {}
    for path in sorted(versions):
        version = versions[path]
        if version is None:
            before = observations.get(path)
            version = FileVersion.capture(path, digest=digest_regular_files,
                                          require_digest=digest_regular_files, before=before)
            if before is not None and version.fingerprint != before:
                raise FileVersionCaptureError(f"Observed file changed before capture: {path}")
            if version.fingerprint is None or not stat.S_ISREG(version.fingerprint.mode):
                raise FileVersionCaptureError(f"Expected regular file at {path}")
        elif version.digest is not None:
            current = FileVersion.capture(path, previous=version, require_digest=True)
            if current.digest != version.digest:
                raise FileVersionCaptureError(f"Published output changed before capture: {path}")
            if sync:
                sync_file_data(path, current.fingerprint)
                directories.add(os.path.dirname(path))
            continue
        elif digest_regular_files or not version.is_current(path):
            # A metadata-only receipt must never acquire a new content identity.
            raise FileVersionCaptureError(f"Published output changed before capture: {path}")
        if sync:
            sync_file_data(path, version.fingerprint)
            directories.add(os.path.dirname(path))
        versions[path] = version
    if sync:
        sync_directories(directories, root=root)
    return versions


def capture_members(entries, *, sync, digest_regular_files=True, root=None, supplied=None, excluded=()):
    """Capture one concrete membership, using existing receipts or parser observations."""
    supplied = supplied or {}
    entries = tuple(entry for entry in entries if entry.local_path is not None
                    and entry.local_path not in excluded)
    versions, observations, directories = {}, {}, set()
    for entry in entries:
        if entry.availability_state != "available":
            continue
        path = entry.local_path
        if entry.kind == "file":
            versions.setdefault(path, None)
        elif entry.kind == "directory" and path not in directories:
            if not stat.S_ISDIR(os.lstat(path).st_mode):
                raise FileVersionCaptureError(f"Expected directory at {path}")
            directories.add(path)
    for entry in entries:
        path, version = entry.local_path, entry.version
        if path not in versions or version is None:
            continue
        previous = versions[path]
        if previous is not None and previous != version:
            raise FileVersionCaptureError(f"Conflicting captured identity for {path}")
        versions[path] = previous or version
    for path, version in supplied.items():
        if path not in versions:
            continue
        previous = versions[path]
        if previous is not None:
            same = (previous.digest == version.digest
                    if previous.digest is not None and version.digest is not None
                    else previous.fingerprint == version.fingerprint)
            if not same:
                raise FileVersionCaptureError(f"Conflicting captured identity for {path}")
        elif version.digest is not None:
            versions[path] = version
        elif version.fingerprint is not None:
            observations[path] = version.fingerprint
        else:
            raise FileVersionCaptureError(f"No observed identity for {path}")
    return snapshot_paths(versions, sync=sync, digest_regular_files=digest_regular_files,
                          directories=directories, root=root, observations=observations)


def materialize_local_manifest(files, *, require_outputs=False):
    """Select existing local members in one discovery batch, without capturing identities."""
    if files.mapping is not None:
        raise ValueError("External capture requires a local file manifest")
    if files.input_declarations is None and files.outputs.declarations is None:
        return files
    declarations, requests = (result_discovery_plan(files.outputs)
                              if files.outputs.declarations is not None else ((), {}))
    if files.input_declarations is not None:
        requests.update(dict.fromkeys((entry.local_path, entry.kind) for entry in files.input_declarations))
    observe_members(requests)
    if files.input_declarations is not None:
        selected, inputs = materialize_inputs(files, observations=requests)
        files = replace(files, input_declarations=None,
                        input_members=tuple(entry for path, entry in selected.items() if path in inputs))
    return materialize_results(files,
        ((role, entry, requests[request]) for role, entry, request in declarations),
        require_outputs=require_outputs)


def capture_local_manifest(files, *, versions=None, excluded=(), require_outputs=False):
    """Capture selected external members, without inventing execution history."""
    if files.outputs.captured_at is not None:
        return files
    files = materialize_local_manifest(files, require_outputs=require_outputs)
    from kkrunner.files.paths import normalized_local_path
    versions = {} if versions is None else {normalized_local_path(path): version for path, version in versions.items()}
    excluded = {normalized_local_path(path) for path in excluded}
    if any(entry.local_path in excluded and entry.version is not None
           for entry in chain(files.input_members, files.outputs.members)):
        raise FileVersionCaptureError("Cannot exclude a captured member")
    evidence = capture_members(chain(files.input_members, files.outputs.members),
                               supplied=versions, excluded=excluded, sync=False)
    inputs = tuple(
        replace(entry, availability_state="skipped") if entry.local_path in excluded and entry.version is None
        else replace(entry, version=evidence.get(entry.local_path, entry.version))
        for entry in files.input_members
    )
    updates = {entry.local_path: {"version": evidence[entry.local_path]}
               for entry in files.outputs.members if entry.local_path in evidence and entry.kind == "file"}
    for entry in files.outputs.members:
        if entry.local_path in excluded and entry.availability_state == "available":
            updates[entry.local_path] = {"availability": ("skipped", None)}
    outputs = files.outputs.publish_results(updates, captured_at=datetime.now(timezone.utc).isoformat())
    return replace(files, input_members=inputs, outputs=outputs)


def snapshot_result_files(result_files, *, sync=True, digest_regular_files=True):
    """Capture resolved files without discovering declarations again."""
    outputs = result_files.outputs
    if outputs.captured_at is not None or outputs.first_failed_file is not None:
        return result_files
    if outputs.declarations is not None:
        raise ValueError("File capture requires materialized output membership")
    versions = capture_members(outputs.members, sync=sync, digest_regular_files=digest_regular_files,
                               root=result_files.mapping.local_root if result_files.mapping is not None else None)
    return result_files.with_outputs(outputs.publish_results({path: {"version": version} for path, version in versions.items()},
                                                captured_at=datetime.now(timezone.utc).isoformat()))
