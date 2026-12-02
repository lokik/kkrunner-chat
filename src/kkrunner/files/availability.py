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
from kkrunner.support.durability import sync_directories
from kkrunner.files.paths import discovered_paths, local_path_identities
from kkrunner.files.queries import checked_files, discover_members, expand_file_patterns
from kkrunner.support.decorators import depends_on, portable


def output_exclusion(files, inputs, *, remote=False):
    """Resolve protected names once for matching prepared discovery candidates."""
    from kkrunner.files.paths import file_references, local_references

    protected = file_references(chain(inputs, files.outputs.caches, files.outputs.uncollected),
                                remote=remote, manifest=files)
    if not remote:
        protected = set(local_references(protected, local_path_identities))
    exact = {ref.path for ref in protected if not ref.pattern and not ref.directory}
    other = tuple(ref for ref in protected if ref.pattern or ref.directory)

    def excluded(path):
        if not protected:
            return False
        candidates = (path,) if remote else local_path_identities(path)
        return not exact.isdisjoint(candidates) or any(
            ref.matches(candidate) for ref in other for candidate in candidates
        )

    return excluded


@portable
@depends_on(local_path_identities, expand_file_patterns)
def prepare_target_outputs(request):
    """Protect target inputs and caches, then clear stale outputs of a validated request.

    Standalone target-side operation with the same rules for direct-local and
    direct-SSH execution. The portable path helper is sent with the operation.
    """
    import os
    import shutil
    import stat

    streams = {p for p in (request.get("output_file"), request.get("error_file")) if p}
    declarations = request.get("output_declarations", ())
    if not streams and not declarations:
        return
    protection = request.get("protected_declarations", ())
    expanded = expand_file_patterns(path for path, kind in (*protection, *declarations) if kind == "pattern")
    candidates = {request["stdin"]: False} if request.get("stdin") else {}
    for path, kind in protection:
        if kind == "pattern":
            candidates.update((name, candidates.get(name, False)) for name in expanded[path])
        else:
            candidates[path] = candidates.get(path, False) or kind in ("directory", "tree")

    protected, protected_inodes, protected_directories = set(), set(), set()
    for candidate, directory in candidates.items():
        names = local_path_identities(candidate)
        protected.update(names)
        try:
            info = os.stat(candidate)
        except FileNotFoundError:
            pass
        else:
            protected_inodes.add((info.st_dev, info.st_ino))
            directory = directory or stat.S_ISDIR(info.st_mode)
        if directory:
            protected_directories.update(names)

    def is_protected(path):
        if not protected:
            return False
        names = local_path_identities(path)
        if not protected.isdisjoint(names) or any(
                os.path.commonpath((root, name)) == root
                for root in protected_directories for name in names):
            return True
        if not protected_inodes:
            return False
        try:
            info = os.stat(path)
        except FileNotFoundError:
            return False
        return (info.st_dev, info.st_ino) in protected_inodes

    for path in streams:
        if is_protected(path):
            raise ValueError("Output stream conflicts with input/cache: " + path)
    # Validate every declaration before deleting anything: a later collision
    # must not leave a partially cleared directory after a preflight failure.
    removable = {}
    for declaration, kind in dict.fromkeys(map(tuple, declarations)):
        directory = kind in ("directory", "tree")
        wildcard = kind == "pattern"
        if directory:
            root = os.path.commonpath((declaration,))
            if root == os.sep or os.path.commonpath((root, request["directory"])) == root:
                raise ValueError("Refusing to clear a root or working directory: " + declaration)
            cursor = declaration
            while cursor != os.path.dirname(cursor):
                if os.path.islink(cursor):
                    raise ValueError("Directory output crosses a symbolic link: " + declaration)
                cursor = os.path.dirname(cursor)
            if os.path.lexists(declaration) and not os.path.isdir(declaration):
                raise ValueError("Declared directory output is not a directory: " + declaration)
            if any(os.path.commonpath((root, candidate)) == root for candidate in protected):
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
        member = selected.get(key)
        if member is not None:
            if (member.local_path, member.remote_path, member.kind) != (local, target, kind):
                raise ValueError(f"Conflicting concrete member identity: {local or target}")
            changes = dict(optional=member.optional and not required, write=member.write or write)
        else:
            member = declaration
            changes = dict(local_path=local, remote_path=target, kind=kind,
                           optional=not required, write=write)
            if availability is not None:
                changes.update(availability_state=availability, availability_message=None)
        selected[key] = (replace(member, **changes) if any(
            getattr(member, name) != value for name, value in changes.items()) else member)
        yield key


def materialize_results(files, observations, *, inputs, remote_to_local=None, require_outputs=True):
    """Freeze result membership; preserve literal positions and append new members."""
    outputs = files.outputs
    if outputs.declarations is None:
        return outputs
    remote = remote_to_local is not None
    map_other = (remote_to_local if remote or not files.shared_filesystem
                 else partial(files.mapping.map_local, resolve=False))
    if map_other is not None:
        map_other = cache(map_other)

    # Each role owns an ordered index of concrete members. Both literal and
    # expanded selections must remain disjoint.
    members = {"output": {}, "cache": {}}

    def select(role, entry, matches, **policy):
        for key in select_members(members[role], entry, matches, **policy):
            if key in members["cache" if role == "output" else "output"]:
                raise ValueError(f"Conflicting result roles: {key}")
            yield key

    diagnostics = []
    for role, entries in (("output", outputs.entries), ("cache", outputs.caches)):
        for entry in entries:
            if entry.kind in ("pattern", "tree") and entry.local_path is None:
                raise ValueError("Collectable expansions require a local destination")
            if entry.kind == "pattern":
                continue
            if entry.kind == "tree":
                if remote or entry.availability_state == "pending":
                    continue
                if entry.availability_state == "failed":
                    diagnostics.append(entry)
                    continue
                entry = replace(entry, kind="directory")
            required = not entry.optional and (role == "cache" or require_outputs)
            for _ in select(role, entry, ((entry.local_path, entry.kind),), required=required):
                pass

    exclude = None
    for role, declaration, matches in observations:
        path = declaration.local_path
        selected = members[role]
        required = role == "output" and require_outputs and not declaration.optional
        if isinstance(matches, str):
            failed = replace(declaration, availability_state="failed", availability_message=matches)
            if declaration.kind in ("pattern", "tree"):
                diagnostics.append(failed)
            else:
                selected[path] = replace(selected[path], availability_state="failed", availability_message=matches)
            continue
        if declaration.kind in ("file", "directory"):
            entry = selected[path]
            state, message = _result_availability(
                role, entry, "available" if matches else "skipped", require_outputs,
            )
            selected[path] = replace(entry, availability_state=state, availability_message=message)
            continue

        tree = declaration.kind == "tree"
        candidates = matches
        if role == "output":
            root = (declaration.remote_path if remote else path) if tree else None
            if any(name != root for name, _ in matches):
                if exclude is None:
                    exclude = cache(output_exclusion(files, inputs, remote=remote))
                candidates = ((name, kind) for name, kind in matches if name == root or not exclude(name))

        collected = available = False
        for key in select(role, declaration, candidates, required=required,
                remote=remote, map_other=map_other if declaration.remote_path is not None else None,
                availability="pending" if remote else "available", write=False):
            collected = True
            if not remote and (selected[key].availability_state == "available" or tree and key == path):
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
            diagnostics.append(replace(declaration, availability_state="failed",
                                       availability_message=result[1]))
        elif tree:
            required = not declaration.optional and (role == "cache" or require_outputs)
            if path not in selected:
                for _ in select(role, replace(declaration, kind="directory"), ((path, "directory"),),
                                required=required):
                    pass
            entry = selected[path]
            state, message = result if result is not None else (
                declaration.availability_state, declaration.availability_message,
            )
            if result is not None and entry.availability_state == "available":
                state, message = "available", None
            selected[path] = replace(entry, optional=entry.optional and not required,
                                     availability_state=state, availability_message=message)

    return replace(
        outputs, declarations=None,
        members=tuple(members["output"].values()),
        caches=tuple(members["cache"].values()),
        failed_declarations=(*outputs.failed_declarations, *diagnostics),
    )


def observe_members(requests, *, target=None, root=None, reject_file_aliases=False, digest=None, partial=False):
    """Fill an ordered request map, optionally retaining evidence from the same observation."""
    if not requests:
        return {} if digest is not None else None
    options = {} if digest is None else {"digest": digest}
    if partial:
        options["partial"] = True
    if target is None:
        reply = discover_members(requests, root=root, reject_file_aliases=reject_file_aliases, **options)
    else:
        from kkrunner.targets.contracts import Operation

        reply = target.call(Operation.standalone(discover_members), list(requests), root=root, **options)
    observations, evidence = (reply, None) if digest is None else reply
    if target is not None:
        from kkrunner.files.paths import FileReference, is_canonical_path

        # A reply cannot acquire access outside the declarations that were
        # reserved. Check the existing lexical reference semantics, not the
        # filesystem again, before publishing any concrete membership.
        for (path, syntax), members in zip(requests, observations, strict=True):
            if partial and isinstance(members, str):
                continue
            reference = FileReference(path, syntax == "pattern", syntax == "tree",
                                      root if syntax == "pattern" else None)
            if any(not is_canonical_path(name, remote=True) or not reference.matches(name)
                   or kind not in (("file", "directory") if syntax == "tree" else
                                   ("file",) if syntax == "pattern" else (syntax,))
                   for name, kind in members):
                raise ValueError(f"Discovery returned a member outside its declaration: {path}")
    requests.update(zip(requests, observations, strict=True))
    return checked_files(evidence) if evidence is not None else None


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
    policy = manifest.input_sync if separate else FileSyncPolicy.NEVER
    local_root = None if is_local else Path(manifest.mapping.local_root)

    declarations = {"input": manifest.inputs,
                    "cache": () if is_local else manifest.outputs.caches}
    remote_root = None if is_local else manifest.mapping.remote_root
    map_source = None if is_local else cache(manifest.mapping.map_remote)

    def local_request(entry):
        path = (os.fspath(map_source(entry.remote_path))
                if entry.kind == "pattern" and map_source is not None else entry.local_path)
        return path, entry.kind

    local, evidence = observations, None
    if local is None:
        local = dict.fromkeys(local_request(entry) for entries in declarations.values() for entry in entries
                             if not separate or entry.kind == "pattern" or (
                                 entry.kind == "tree" and policy != FileSyncPolicy.NEVER))
        evidence = observe_members(local, root=local_root, reject_file_aliases=not is_local,
                                   digest=None if separate else False)
    # With no input transfer, cache-only trees can be selected at baseline capture.
    remote = dict.fromkeys((entry.remote_path, entry.kind) for role, entries in declarations.items() for entry in entries
                           if separate and entry.kind == "tree" and (
                               role == "input" or policy != FileSyncPolicy.NEVER
                               or manifest.output_sync == FileSyncPolicy.NEVER))
    observe_members(remote, target=remote_target, root=remote_root)

    map_other = None if is_local else cache(partial(manifest.mapping.map_local, resolve=False))

    plan, input_targets = {}, ()
    for role, entries in declarations.items():
        for entry in entries:
            syntax = entry.kind
            required = role == "input" and not entry.optional
            local_members = local.get(local_request(entry), ())
            remote_members = remote.get((entry.remote_path, syntax), ())
            if syntax in ("file", "directory"):
                if separate:
                    local_members = ((entry.local_path, syntax),)
                elif not local_members and required and not is_local:
                    raise FileNotFoundError(f"Shared input {entry.kind} does not exist: {entry.local_path}")
            elif required and not is_local and (not separate or policy != FileSyncPolicy.NEVER):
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
                for _ in select_members(
                        plan, entry, observed, required=member_required, remote=on_target,
                        by_target=not is_local, map_other=map_source if on_target else map_other,
                        availability="pending" if separate else "available"):
                    pass
        if role == "input":
            input_targets = tuple(plan)
    return plan, input_targets, evidence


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
                if entry.availability_state != "pending":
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
        return files, None
    declarations, requests = result_discovery_plan(files.outputs, remote=remote_target is not None)
    mapping = files.mapping
    root = None if mapping is None else mapping.remote_root if remote_target is not None else mapping.local_root
    evidence = observe_members(requests, target=remote_target, root=root,
                               digest=False if remote_target is None else None, partial=True)
    remote_to_local = mapping.map_remote if remote_target is not None and mapping is not None else None

    return files.with_outputs(materialize_results(
        files, ((role, entry, requests[request]) for role, entry, request in declarations),
        inputs=files.inputs, remote_to_local=remote_to_local, require_outputs=require_outputs,
    )), evidence


def capture_members(entries, *, sync, digest_regular_files=True, root=None, supplied=None,
                    excluded=(), observed=None, errors=None):
    """Capture a concrete batch and synchronize its verified filesystem objects."""
    supplied, observed = supplied or {}, observed or {}
    entries = tuple(entry for entry in entries if entry.local_path is not None
                    and entry.local_path not in excluded)
    versions = {entry.local_path: entry.version for entry in entries
                if entry.kind == "file" and entry.availability_state == "available"}
    directories = {entry.local_path for entry in entries
                   if entry.kind == "directory" and entry.availability_state == "available"}
    for path in tuple(directories):
        try:
            if not stat.S_ISDIR(os.lstat(path).st_mode):
                raise FileVersionCaptureError(f"Expected directory at {path}")
        except OSError as exc:
            if errors is None:
                raise
            errors[path] = str(exc)
            directories.remove(path)
    directories = {name for path in directories for name in (path, os.path.dirname(path))
                   if root is None or path != root or name == path} if sync else set()
    for path, receipt in sorted(versions.items()):
        try:
            if receipt is not None and digest_regular_files and receipt.digest is None:
                raise FileVersionCaptureError(f"Published output has no content identity: {path}")
            versions[path] = FileVersion.capture(
                path, digest=digest_regular_files, strict=True,
                expected=receipt if receipt is not None else supplied.get(path),
                fingerprint=None if receipt is not None else observed.get(path, {}).get("fingerprint"), sync=sync,
            )
        except OSError as exc:
            if errors is None:
                raise
            errors[path] = str(exc)
            del versions[path]
            continue
        if sync:
            directories.add(os.path.dirname(path))
    if sync:
        if errors is None:
            sync_directories(directories, root=root)
        else:
            barriers = {}
            sync_directories(directories, root=root, errors=barriers)
            for entry in entries:
                path = entry.local_path
                if entry.availability_state == "available":
                    for directory, message in barriers.items():
                        if Path(path).is_relative_to(directory):
                            errors.setdefault(path, message)
                            break
    if errors is not None:
        for path in errors:
            versions.pop(path, None)
    return versions


def _local_members(files, *, require_outputs, digest=None):
    """Select input and output members together without constructing a manifest."""
    if files.mapping is not None:
        raise ValueError("External capture requires a local file manifest")
    declarations, requests = (result_discovery_plan(files.outputs)
                              if files.outputs.declarations is not None else ((), {}))
    requests.update(dict.fromkeys((entry.local_path, entry.kind) for entry in files.input_declarations or ()))
    observed = observe_members(requests, digest=digest)
    inputs = files.input_members
    if files.input_declarations is not None:
        selected, _, _ = materialize_inputs(files, observations=requests)
        inputs = tuple(selected.values())
    outputs = materialize_results(files,
        ((role, entry, requests[request]) for role, entry, request in declarations),
        inputs=inputs, require_outputs=require_outputs)
    return inputs, outputs, observed


def materialize_local_manifest(files, *, require_outputs=False):
    """Freeze existing local members before a separate read or capture."""
    inputs, outputs, _ = _local_members(files, require_outputs=require_outputs)
    return files if files.input_declarations is None and outputs is files.outputs else replace(
        files, input_declarations=None, input_members=inputs, outputs=outputs)

def capture_local_manifest(files, *, versions=None, excluded=(), require_outputs=False):
    """Capture selected external members, without inventing execution history."""
    if files.outputs.captured_at is not None:
        return files
    if any(entry.version is not None for entry in chain(files.inputs, files.outputs.entries)):
        raise FileVersionCaptureError("External capture requires a new manifest without recorded identities")
    inputs, outputs, observed = _local_members(files, require_outputs=require_outputs, digest=False)
    from kkrunner.files.paths import normalized_local_path
    versions = {} if versions is None else {normalized_local_path(path): version for path, version in versions.items()}
    excluded = {normalized_local_path(path) for path in excluded}
    evidence = capture_members(chain(inputs, outputs.members),
                               supplied=versions, excluded=excluded, observed=observed, sync=False)
    inputs = tuple(
        replace(entry, availability_state="skipped") if entry.local_path in excluded
        else replace(entry, version=evidence[entry.local_path]) if entry.local_path in evidence else entry
        for entry in inputs
    )
    updates = {entry.local_path: {"version": evidence[entry.local_path]}
               for entry in outputs.members if entry.local_path in evidence and entry.kind == "file"}
    for entry in outputs.members:
        if entry.local_path in excluded and entry.availability_state == "available":
            updates[entry.local_path] = {"availability": ("skipped", None)}
    outputs = outputs.publish_results(updates, captured_at=datetime.now(timezone.utc).isoformat())
    return replace(files, input_declarations=None, input_members=inputs, outputs=outputs)


def snapshot_result_files(result_files, *, sync=True, digest_regular_files=True, observed=None,
                          final=True):
    """Capture resolved files without discovering declarations again."""
    outputs = result_files.outputs
    if outputs.captured_at is not None:
        return result_files
    if outputs.declarations is not None:
        raise ValueError("File capture requires materialized output membership")
    errors = {}
    versions = capture_members(outputs.members, sync=sync, digest_regular_files=digest_regular_files, observed=observed,
                               root=result_files.mapping.local_root if result_files.mapping is not None else None,
                               errors=errors)
    updates = {path: {"version": version} for path, version in versions.items()}
    updates.update((path, {"availability": ("failed", message)}) for path, message in errors.items())
    return result_files.with_outputs(outputs.publish_results(
        updates, captured_at=datetime.now(timezone.utc).isoformat() if final else None))
