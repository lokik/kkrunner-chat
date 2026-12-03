"""Collect concrete file members and execute their selected transfers.

Input preparation and terminal collection use the same collector. Only
declaration selection, direction, requiredness and synchronization policy
depend on the phase. Delivery never expands a declaration.
"""

from __future__ import annotations

import os
import stat
from dataclasses import replace
from datetime import datetime, timezone
from functools import cache, partial
from pathlib import Path

from kkrunner.client.file_access import (group_destination, mapped_local_destination,
                                         transfer_selected_files, validate_remote_member)
from kkrunner.files import transport as file_transport
from kkrunner.files.availability import output_exclusion, ancestor_error, member_directory_errors
from kkrunner.files.manifest import FileSyncPolicy
from kkrunner.files.paths import (FileReference, discovered_paths,
                                  is_canonical_path, normalized_local_path, reference_projector)
from kkrunner.files.queries import decode_file, discover_members
from kkrunner.files.versions import FileVersion
from kkrunner.targets.contracts import Operation


def map_submission(target, files, directory, mapping):
    """Resolve the submission namespace before reserving or staging it."""
    if target.is_local:
        return directory, files
    if directory.remote is not None or files.mapping is not None:
        raise ValueError("Submission mapping is already committed")
    if files.input_declarations is None or files.outputs.declarations is None or files.outputs.failed_declarations:
        raise ValueError("Submission mapping requires unmaterialized declarations")
    mapping = mapping.resolve(target)
    mapped_path = cache(mapping.map_local)

    def mapped(entry):
        if entry.local_path is None:
            return entry
        path = mapped_path(entry.local_path)
        return entry if path == entry.remote_path else replace(entry, remote_path=path)

    outputs = files.outputs
    files = replace(files, mapping=mapping, input_declarations=tuple(map(mapped, files.input_declarations)),
                    outputs=replace(outputs, declarations=tuple(map(mapped, outputs.declarations)),
                                    caches=tuple(map(mapped, outputs.caches)),
                                    uncollected=tuple(map(mapped, outputs.uncollected))))
    return replace(directory, remote=mapped_path(directory.local)), files


def _flush_declared_handles(spec):
    """Use live descriptors only after the caller has reserved their paths."""
    seen = set()
    for value in (*spec.flush_handles, spec.stdin, spec.stdout, spec.stderr):
        if value is None or isinstance(value, int) or id(value) in seen:
            continue
        seen.add(id(value))
        value.flush()


def prepare_submission(record, *, spec, sync=True, digest_inputs=True):
    """Prepare the native request and capture inputs in the adopted namespace."""
    execution, manifest = record.execution, record.files
    endpoint, directory = execution.target, execution.directory
    # The caller has reserved the paths and owns the output handles.
    if manifest.mapping is not None:
        manifest.mapping.check_local_root()
    if not endpoint.is_local and (directory.remote is None or manifest.mapping is None):
        raise ValueError("Submission requires a committed file mapping")
    if endpoint.is_local:
        if not execution.backend.implementation.accepts_local_io:
            spec.require_named_files()
    elif (manifest.outputs.stdout is not None and manifest.outputs.stderr is not None
            and manifest.outputs.stdout.local_path == manifest.outputs.stderr.local_path):
        raise ValueError("Remote stdout and stderr must have distinct output files")
    _flush_declared_handles(spec)
    if not endpoint.is_local:
        endpoint.run(("mkdir", "-p", "--", directory.target))

    captured, transfers = collect_files(endpoint, manifest, phase="input", sync=sync,
                                        digest_regular_files=digest_inputs)
    captured, error = transfer_files(endpoint, captured, uploads=transfers, sync=sync)
    if error is not None:
        raise error
    selected = {entry.local_path if endpoint.is_local else entry.remote_path: entry
                for entry in captured.input_members}
    return spec.to_request(record, selected=selected), captured


def validate_collection(target, files):
    """Use only the committed namespace when collecting recorded files."""
    if not target.is_local and files.mapping is None and (
            files.outputs.failed_declarations or any(
                True for _, entries in files.outputs.result_groups() for _ in entries
            )):
        raise ValueError("Remote result collection requires a committed file mapping")
    if files.mapping is not None:
        files.mapping.check_local_root()


def collect_files(target, files, *, phase="output", require_outputs=True, local_stream_decision=None,
                  sync=True, digest_regular_files=True, membership_only=False, versions=None, excluded=()):
    """Select declarations, collect concrete identities, and freeze exact delivery operations.

    The only filesystem traversal is discover_members, once per required
    filesystem. Membership and versions are consumed in the same operation.
    Local/shared files never enter a transfer plan.
    """
    upload = phase == "input"
    external = phase == "external"
    outputs = files.outputs
    if upload and files.input_declarations is None:
        raise ValueError("Inputs have already been collected")
    if not upload and outputs.captured_at is not None:
        raise ValueError("Results have already been collected")
    if not upload:
        validate_collection(target, files)
    separate = file_transport.requires_file_transfer(target, shared_filesystem=files.shared_filesystem)
    mapping = files.mapping
    policy = files.input_sync if upload else files.output_sync
    if separate and mapping is None:
        if upload:
            raise ValueError("Separate file collection requires a committed mapping")
        # An empty or remote-only result namespace has no local transfer.
        separate = False
    source_remote = separate and not upload
    if external and separate:
        raise ValueError("External capture requires a local file manifest")
    if separate and not upload and outputs.declarations is None:
        raise ValueError("Remote collection requires declarations or a frozen download plan")
    require_outputs = require_outputs and (not separate or policy != FileSyncPolicy.NEVER)
    versions = {normalized_local_path(path): version for path, version in (versions or {}).items()}
    excluded = {normalized_local_path(path) for path in excluded}

    # 1. Select the declarations. Cache is the same role in both directions.
    declarations = []
    if upload or external:
        declarations.extend(("input", entry) for entry in files.inputs)
    if not upload:
        streams = set(outputs.stream_paths())
        declarations.extend(("output", entry.with_availability(*local_stream_decision)
                             if not separate and local_stream_decision is not None
                             and entry.local_path in streams else entry) for entry in outputs.entries)
    declarations.extend(("cache", entry) for entry in outputs.caches if not upload or entry.local_path is not None)
    declarations = [(role, entry, not entry.optional and
                     (role == "input" or role == "output" and require_outputs))
                    for role, entry in declarations]
    diagnostics = dict.fromkeys(outputs.failed_declarations)
    members = {}
    observed = ({}, {})  # one identity per concrete pathname on each filesystem
    requests_by_side = ({}, {})
    input_keys = set() if external else None
    prior_inputs = {entry.remote_path: entry for entry in files.input_members} if source_remote else {}
    primary = (reference_projector(files, remote=False)(entry)
               if upload and separate and (entry := files.input) is not None else None)
    exclude_output = None
    map_local = None if mapping is None else cache(partial(mapping.map_local, resolve=False))
    map_remote = None if mapping is None else cache(mapping.map_remote)

    def needs_digest(entry):
        return not entry.cache_only and (digest_regular_files or primary is not None and primary.matches(entry.local_path))

    def add(role, declaration, path, kind, remote, *, required):
        if declaration.kind in ("file", "directory"):
            local, other = declaration.local_path, declaration.remote_path
        else:
            local, other = discovered_paths(declaration, path, remote=remote,
                                            map_other=(map_remote if remote else map_local)
                                            if declaration.remote_path is not None else None)
        key = other if upload and mapping is not None else local if local is not None else (None, other)
        if input_keys is not None and role == "input":
            input_keys.add(key)
        previous = members.get(key)
        cache_only = role == "cache"
        if previous is not None:
            if (previous.local_path, previous.remote_path, previous.kind) != (local, other, kind):
                raise ValueError(f"Conflicting concrete member identity: {local or other}")
            if not upload and previous.cache_only != cache_only:
                raise ValueError(f"Conflicting result roles: {local or other}")
            members[key] = replace(previous, optional=previous.optional and not required,
                                   write=previous.write or declaration.write,
                                   cache_only=previous.cache_only and cache_only)
        else:
            members[key] = replace(declaration, local_path=local, remote_path=other, kind=kind,
                                   optional=not required, cache_only=cache_only,
                                   write=declaration.write if upload or role == "input" or declaration.kind == kind else False)
        return key

    @cache
    def local_destination(path, kind):
        return mapped_local_destination(mapping, path, kind) if separate else path

    # Preserve the named/literal prefix and combine requiredness before observing
    # overlapping expansions. There is only one concrete member map.
    for role, declaration, required in declarations:
        if declaration.kind in ("file", "directory"):
            add(role, declaration, declaration.local_path, declaration.kind, False, required=required)

    def request(remote, path, kind, role, declaration, required=False):
        if path is not None:
            requests_by_side[remote].setdefault((path, kind), []).append((role, declaration, required))

    # 2. Visit the source and, only when needed, the other filesystem. Consume
    # each reply directly into the concrete member map. No intermediate manifest.
    for remote in ((source_remote, not source_remote) if separate else (False,)):
        requests = requests_by_side[remote]
        root = None if mapping is None else mapping.remote_root if remote else mapping.local_root

        if separate and not upload and not remote:
            # The destination is observed only at concrete names, never by glob.
            for entry in members.values():
                if entry.local_path is None or entry.availability_state in ("failed", "skipped"):
                    continue
                if entry.remote_path is None:
                    if entry.availability_state == "available":
                        request(remote, entry.local_path, entry.kind, None, entry)
                elif (policy != FileSyncPolicy.ALWAYS and (not entry.cache_only or
                        policy in (FileSyncPolicy.MISSING, FileSyncPolicy.NEVER) or entry.kind == "directory")
                      and not (entry.availability_state == "available" and entry.version is not None)):
                    request(remote, local_destination(entry.local_path, entry.kind), entry.kind, None, entry)
        else:
            for role, entry, required in declarations:
                if entry.local_path is None or entry.availability_state in ("failed", "skipped"):
                    if entry.kind in ("tree", "pattern") and entry.availability_state == "failed":
                        diagnostics[role, entry] = None
                    continue
                if source_remote and remote and entry.version is not None and entry.availability_state == "available":
                    continue
                if upload and separate and policy == FileSyncPolicy.NEVER and not remote and (
                        entry.kind != "pattern" or role == "cache"):
                    continue
                path = entry.remote_path if remote else entry.local_path
                if upload and entry.kind == "pattern" and not remote and map_remote is not None:
                    path = os.fspath(map_remote(entry.remote_path))
                if (upload and remote and policy == FileSyncPolicy.ALWAYS and entry.kind in ("file", "directory")
                        and observed[False].get(entry.local_path) is not None):
                    continue
                if not (upload and remote and role == "input" and entry.kind == "pattern"):
                    request(remote, path, entry.kind, role, entry, required)

        if not requests:
            continue
        digest = [key for key, items in requests.items() if any(
            (role != "cache" and not entry.cache_only and
             (digest_regular_files or not upload and policy != FileSyncPolicy.ALWAYS
              or primary is not None and primary.matches(entry.local_path)))
            or policy == FileSyncPolicy.NEVER and not upload
            for role, entry, _ in items)] if remote else False
        options = dict(root=root, digest=digest)
        if remote and upload and policy == FileSyncPolicy.CHANGED:
            sizes = {entry.remote_path: item.fingerprint.size for entry in members.values()
                     if (item := observed[False].get(entry.local_path)) is not None
                     and not isinstance(item, OSError) and stat.S_ISREG(item.fingerprint.mode)}
            if sizes:
                options["compare_sizes"] = sizes
        reply = (target.call(Operation.standalone(discover_members), list(requests), **options)
                 if remote else discover_members(requests, reject_file_aliases=upload and mapping is not None,
                                                  **options))
        for (path, kind), (matches, error) in zip(requests, reply, strict=True):
            if remote:
                reference = FileReference(path, kind == "pattern", kind == "tree",
                                          root if kind == "pattern" else None)
                if (kind == "tree" and matches and tuple(matches[0][:2]) != (path, "directory")) or any(
                        not is_canonical_path(name, remote=True) or not reference.matches(name)
                        or concrete not in (("file", "directory") if kind == "tree" else
                                            ("file",) if kind == "pattern" else (kind,))
                        for name, concrete, _ in matches):
                    raise ValueError(f"Discovery returned a member outside its declaration: {path}")
            for name, concrete, item in matches:
                if name not in observed[remote]:
                    observed[remote][name] = decode_file(name, item)
            if error is not None and upload:
                if error["errno"] is None:
                    raise ValueError(error["message"])
                raise OSError(error["errno"], error["message"])
            for role, declaration, required in requests[path, kind]:
                if role is None:  # concrete destination observation, not new membership
                    if error is not None:
                        observed[remote][path] = OSError(error["message"])
                    continue
                expanded = declaration.kind in ("tree", "pattern")
                if error is not None:
                    failed = declaration.with_availability("failed", error["message"])
                    if expanded:
                        diagnostics[role, failed] = None
                    else:
                        key = declaration.remote_path if upload and mapping is not None else declaration.local_path
                        members[key] = members[key].with_availability("failed", error["message"])
                if not matches and expanded and remote == source_remote:
                    if role == "input" and required and (
                            separate and (policy == FileSyncPolicy.ALWAYS or declaration.kind == "pattern"
                                          and policy != FileSyncPolicy.NEVER)
                            or not separate and not target.is_local):
                        raise FileNotFoundError(f"Local input {declaration.kind} did not match any files: {declaration.local_path}")
                    if role == "output" and required and error is None:
                        message = f"Declared {'remote ' if remote else ''}output {declaration.kind} did not match any files: {path}"
                        diagnostics[role, declaration.with_availability("failed", message)] = None
                    elif declaration.kind == "tree" and role == "output" and error is None:
                        key = add(role, declaration, path, "directory", remote, required=False)
                        members[key] = members[key].with_availability("skipped")
                for name, concrete, _ in matches:
                    if role == "output" and expanded and name != (path if declaration.kind == "tree" else None):
                        if exclude_output is None:
                            exclude_output = cache(output_exclusion(files, files.inputs, remote=source_remote))
                        if exclude_output(name):
                            continue
                    key = add(role, declaration, name, concrete, remote, required=required and not (
                        upload and remote and policy == FileSyncPolicy.ALWAYS))
                    # An input wildcard is expanded only on the local side.
                    # Its concrete target names are destination observations,
                    # not a second expansion or membership insertion.
                    if (upload and separate and not remote and role == "input"
                            and declaration.kind == "pattern" and policy != FileSyncPolicy.ALWAYS):
                        member = members[key]
                        request(True, member.remote_path, member.kind, None, member)
        if upload:
            for item in observed[remote].values():
                if isinstance(item, OSError):
                    raise item

    if upload and separate and policy != FileSyncPolicy.NEVER:
        for role, declaration, required in declarations:
            if (role == "input" and required and declaration.kind == "tree"
                    and all(item is None or not stat.S_ISDIR(item.fingerprint.mode)
                            for item in (observed[False].get(declaration.local_path),
                                         observed[True].get(declaration.remote_path)))):
                raise FileNotFoundError(f"Required input directory does not exist: {declaration.local_path}")

    # 3. Decide each concrete destination once. Alias grouping is necessary
    # before comparing or delivering a physical destination, not a second plan.
    transfers = {}
    for key, entry in members.items():
        path = entry.remote_path if upload and separate else entry.local_path
        if path is None or entry.availability_state in ("failed", "skipped"):
            continue
        destination = local_destination(path, entry.kind) if separate and not upload else path
        if separate:
            validate_remote_member(mapping, entry)
        group_destination(transfers, members, key, destination, upload=upload)
    refined = set()
    blocked = {Path(entry.local_path): OSError(entry.availability_message or "Directory unavailable")
               for entry in members.values() if entry.local_path is not None and entry.kind == "directory"
               and entry.availability_state == "failed"}
    # Files first, then directories from the leaves upwards; the same map
    # now retains only the selected operations, in its original member order.
    def delivery_order(pair):
        directory = members[pair[1][0]].kind == "directory"
        return directory, -len(Path(pair[0]).parts) if directory else 0

    for destination, aliases in sorted(transfers.items(), key=delivery_order):
        entry = members[aliases[0]]
        scientific = not entry.cache_only
        required = any(not members[key].optional for key in aliases)
        input_member = upload or external and aliases[0] in input_keys
        path, other = entry.local_path, entry.remote_path
        local_path = destination if separate and not upload and other is not None else path
        local = observed[False].get(local_path)
        remote = observed[True].get(other)
        source, retained = (remote, local) if source_remote else (local, remote)
        version, transfer, state, message = None, False, "available", None
        try:
            if not separate and blocked and (error := ancestor_error(path, blocked)):
                raise error
            published = next((members[key] for key in aliases if not upload
                              and members[key].availability_state == "available"
                              and (source_remote and (members[key].version is not None or members[key].cache_only)
                                   or outputs.declarations is None and members[key].cache_only and source is None)), None)
            if published is not None and published.kind == "file":
                version = published.version
                if version is not None and any(members[key].version is not None
                        and not members[key].version.matches(version) for key in aliases):
                    raise ValueError(f"Conflicting recorded identities at {destination}")
                for key in aliases:
                    members[key] = replace(members[key], availability_state="available", availability_message=None,
                                           version=version)
                del transfers[destination]
                continue
            if isinstance(source, OSError):
                raise source
            if isinstance(retained, OSError):
                raise retained
            valid = stat.S_ISDIR if entry.kind == "directory" else stat.S_ISREG
            source = source if source is not None and valid(source.fingerprint.mode) else None
            retained = retained if retained is not None and valid(retained.fingerprint.mode) else None
            if path in excluded:
                state = "skipped"
            elif not separate or not upload and other is None:
                if source is None and separate:
                    source = local
                if source is None:
                    if required and not input_member and (not separate or other is not None):
                        if external:
                            state, message = "failed", f"Required output file is missing: {path}"
                        else:
                            raise FileNotFoundError(f"Required output file is missing: {path}")
                    if upload and required and not target.is_local:
                        raise FileNotFoundError(f"Shared input {entry.kind} does not exist: {path}")
                    if state != "failed":
                        state = "skipped"
                elif entry.kind == "file" and not membership_only:
                    expected = versions.get(path) or entry.version or source
                    if path not in refined:
                        observed[False][path] = FileVersion.capture(path, expected=expected, fingerprint=source.fingerprint,
                            digest=needs_digest(entry), strict=True, sync=sync and scientific)
                        refined.add(path)
                    version = observed[False][path]
            elif entry.kind == "directory":
                if source is None and not upload and required and policy != FileSyncPolicy.NEVER:
                    raise FileNotFoundError(f"Declared remote directory is missing: {other}")
                if upload and policy == FileSyncPolicy.ALWAYS and source is None and required:
                    raise FileNotFoundError(f"Local input directory does not exist: {path}")
                if source is None or policy == FileSyncPolicy.NEVER:
                    state = "available" if retained is not None else "skipped"
                elif upload or scientific:
                    transfer = retained is None
                else:
                    prior = prior_inputs.get(other)
                    transfer = policy != FileSyncPolicy.NEVER and (prior is None or prior.kind != "directory"
                        or any(name != destination and Path(name).is_relative_to(destination)
                               for name in transfers))
                    state = "available" if retained is not None or transfer else "skipped"
            else:
                if upload and policy == FileSyncPolicy.ALWAYS and source is None and required:
                    raise FileNotFoundError(f"Local input file does not exist: {path}")
                elif source is None and required and (upload and retained is None and policy != FileSyncPolicy.NEVER
                                                       or not upload and policy != FileSyncPolicy.NEVER):
                    raise FileNotFoundError(f"{'Input file exists neither locally nor remotely' if upload else 'Declared remote output file was not created or disappeared'}: {path if upload else other}")
                elif not upload and not scientific and policy != FileSyncPolicy.NEVER:
                    prior = prior_inputs.get(other)
                    transfer = (source is not None and not (policy == FileSyncPolicy.MISSING and retained is not None)
                                and (prior is None or prior.version is None or prior.version.fingerprint != source.fingerprint))
                    state = "pending" if transfer else "skipped"
                    version = source
                else:
                    same = False
                    if source is not None and retained is not None and policy != FileSyncPolicy.ALWAYS and (
                            not upload or policy == FileSyncPolicy.CHANGED):
                        local, remote = (source, retained) if upload else (retained, source)
                        if remote.digest is not None and local.fingerprint.size == remote.fingerprint.size:
                            compare_path = path if upload else destination
                            if compare_path not in refined:
                                try:
                                    observed[False][compare_path] = FileVersion.capture(compare_path, expected=local,
                                        fingerprint=local.fingerprint, sync=sync and not upload and scientific)
                                except FileNotFoundError:
                                    observed[False][compare_path] = None
                                refined.add(compare_path)
                            local = observed[False][compare_path]
                            same = local is not None and local == remote
                            if upload:
                                source = local
                            else:
                                retained = local
                    transfer = policy.should_transfer(source is not None, retained is not None, same_content=same)
                    if transfer and upload and needs_digest(entry) and source.digest is None:
                        if path not in refined:
                            observed[False][path] = FileVersion.capture(path, expected=source, fingerprint=source.fingerprint)
                            refined.add(path)
                        source = observed[False][path]
                    if not transfer:
                        version = retained if upload or same else None
                        state = "available" if version is not None else "skipped"
            if transfer:
                transfers[destination] = tuple(aliases)
                version = (None if entry.kind == "directory" else
                           FileVersion(source.fingerprint) if upload and not needs_digest(entry) else source)
                state = "pending"
        except OSError as exc:
            if upload or external:
                raise
            transfer = False
            state, message = "failed", str(exc)
        if not transfer:
            del transfers[destination]
        for key in aliases:
            member = members[key]
            if input_member and state == "skipped":
                del members[key]
            else:
                members[key] = replace(member, availability_state=state, availability_message=message,
                                       version=(version or member.version) if entry.kind == "file" else None)

    if sync and (not upload or not separate):
        failures = dict(member_directory_errors(((entry.local_path, entry.kind) for entry in members.values()
            if entry.local_path is not None and entry.availability_state == "available" and not entry.cache_only),
            root=mapping.local_root if mapping is not None else None))
        for key, entry in members.items():
            if entry.local_path is not None and entry.availability_state == "available" and not entry.cache_only and (error := ancestor_error(entry.local_path, failures)):
                if upload:
                    raise error
                members[key] = entry.with_availability("failed", str(error))

    if upload:
        return replace(files, input_declarations=None, input_members=tuple(members.values())), transfers
    if external:
        files = replace(files, input_declarations=None,
                        input_members=tuple(entry for key, entry in members.items() if key in input_keys))
    return files.with_outputs(replace(outputs, declarations=None,
        members=tuple(entry for key, entry in members.items() if not entry.cache_only
                      and (input_keys is None or key not in input_keys)),
        caches=tuple(entry for entry in members.values() if entry.cache_only),
        failed_declarations=tuple(diagnostics), captured_at=None if membership_only else datetime.now(timezone.utc).isoformat(),
        pending_downloads=tuple(transfers.items()))), transfers


def transfer_files(target, files, *, uploads=None, sync=True):
    """Execute the frozen file and directory selection in either direction."""
    upload = uploads is not None
    outputs = files.outputs
    pending = uploads if upload else dict(outputs.pending_downloads)
    if not pending:
        return files, None
    members = ({entry.remote_path: entry for entry in files.input_members} if upload else
               {entry.local_path: entry for entry in (*outputs.members, *outputs.caches) if entry.local_path is not None})

    def mark(names, state, message=None, *, version=None):
        for name in names:
            entry = members[name]
            members[name] = replace(entry, availability_state=state, availability_message=message,
                                    version=version if version is not None else entry.version)

    batches = {True: [], False: []}
    error = None
    try:
        if not upload:
            validate_collection(target, files)
        for path, names in pending.items():
            entry = members[names[0]]
            if any((members[name].kind, members[name].cache_only, members[name].remote_path, members[name].version) !=
                   (entry.kind, entry.cache_only, entry.remote_path, entry.version) for name in names) or (
                       entry.kind == "file" and entry.version is None):
                raise ValueError(f"Invalid frozen transfer: {path}")
            if all(members[name].availability_state == "available" for name in names):
                continue
            batches[not upload and not entry.cache_only and sync].append(path)
        for durable, batch in batches.items():
            transfer_selected_files(target, files.mapping, pending, members, selected=batch, upload=upload,
                overwrite=(files.input_sync if upload else files.output_sync) != FileSyncPolicy.MISSING,
                mark=mark, sync=durable)
    except BaseException as exc:
        error = exc
    if upload:
        return replace(files, input_members=tuple(members.values())), error

    if error is None:
        for path, names in tuple(pending.items()):
            if members[names[0]].cache_only:
                del pending[path]
    acquired = [path for path, names in pending.items()
                if all(members[name].availability_state == "available" for name in names)]
    try:
        failures = dict(member_directory_errors(((path, members[names[0]].kind) for path in acquired
            if not members[(names := pending[path])[0]].cache_only), root=files.mapping.local_root)) if sync else {}
        for path in acquired:
            if not members[pending[path][0]].cache_only and (failure := ancestor_error(path, failures)):
                error = error or failure
            else:
                del pending[path]
    except BaseException as exc:
        error = error or exc
    return files.with_outputs(outputs.publish_results(lambda entry: members.get(entry.local_path, entry),
                                                       downloads=tuple(pending.items()))), error


def collect_results(target, files, *, require_outputs=True, local_stream_decision=None,
                    sync=True, digest_regular_files=True, checkpoint=None):
    """Own only the phase boundary and the durable checkpoint."""
    if files.outputs.captured_at is None:
        try:
            files, _ = collect_files(target, files, require_outputs=require_outputs,
                                     local_stream_decision=local_stream_decision, sync=sync,
                                     digest_regular_files=digest_regular_files)
        except Exception as exc:
            return files, exc
        if checkpoint is not None and files.outputs.pending_downloads:
            files = checkpoint(files)
    return transfer_files(target, files, sync=sync)
