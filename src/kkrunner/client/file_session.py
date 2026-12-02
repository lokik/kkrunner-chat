"""Client-side staging and terminal result-file synchronization.

Staging consumes declarations and materializes inputs without holding state.
Result collection returns partial file progress together with any error.
"""

from __future__ import annotations

import os
import stat
from dataclasses import replace
from functools import cache, partial
from pathlib import Path

from kkrunner.client.file_access import (
    download_result_files, plan_result_downloads,
)
from kkrunner.files import transport as file_transport
from kkrunner.files.manifest import FileSyncPolicy
from kkrunner.files.availability import materialize_inputs, observe_members, select_members
from kkrunner.files.queries import ensure_directories, observe_file_contents
from kkrunner.files.fingerprints import FileFingerprint
from kkrunner.files.versions import FileVersion, FileVersionCaptureError
from kkrunner.targets.contracts import Operation


def _local_stat(path, *, regular_only=False):
    try:
        info = os.stat(path)
    except FileNotFoundError:
        return None
    except NotADirectoryError:
        if regular_only:
            raise
        return None
    return FileFingerprint.from_stat(info) if not regular_only or stat.S_ISREG(info.st_mode) else None


def _observe_file_pairs(target, pairs, local_info, *, digest_paths=(), best_effort=False):
    """Observe remote members once, using already observed local metadata.

    Request digests only for possible equality or independent identity consumption.
    """
    sources, digest = {}, {}
    for local, remote in pairs:
        sources[remote] = None
        if (info := local_info.get(local)) is not None and stat.S_ISREG(info.mode):
            size = info.size
            digest[remote] = size if digest.get(remote, size) == size else None
    if not sources:
        return {}
    for remote in digest_paths:
        if remote in sources:
            digest.setdefault(remote, None)
    selection = (True if not local_info and len(digest) == len(sources)
                 else digest or False)
    return file_transport.query_target_files(target, list(sources), digest=selection,
                                            **({"best_effort": True} if best_effort else {}))


def _compare_file_pair(local, remote, info):
    """Return presence on both hosts and a local version only for verified equality."""
    remote_exists = remote["status"] == "ok" and stat.S_ISREG(remote["fingerprint"].mode)
    if info is None or not remote_exists:
        return info is not None, remote_exists, None
    if not stat.S_ISREG(info.mode):
        raise FileVersionCaptureError(f"Expected file at {local}")
    if info.size != remote["fingerprint"].size:
        return True, True, None
    try:
        _, digest = observe_file_contents(local, info)
    except FileNotFoundError:
        return False, True, None
    return True, True, FileVersion(info, digest) if digest is not None and digest == remote["digest"] else None


def map_submission(target, files, directory, mapping, local_root):
    """Resolve the submission namespace before reserving or staging it."""
    if target.is_local:
        return directory, files
    if directory.remote is not None or files.mapping is not None:
        raise ValueError("Submission mapping is already committed")
    if files.input_declarations is None or files.outputs.declarations is None or files.outputs.failed_declarations:
        raise ValueError("Submission mapping requires unmaterialized declarations")
    mapping = mapping.resolve(target, local_root)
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


def _stage_regular_inputs(endpoint, manifest, plan, digests):
    """Stage resolved regular files and remove absent optional members from the plan."""
    policy = manifest.input_sync
    uploads, candidates, local_info = [], [], {}
    for target, entry in plan.items():
        if entry.kind != "file":
            continue
        if policy == FileSyncPolicy.ALWAYS:
            if _local_stat(entry.local_path, regular_only=True) is not None:
                uploads.append(target)
                continue
            if not entry.optional:
                raise FileNotFoundError(f"Local input file does not exist: {entry.local_path}")
        if policy == FileSyncPolicy.CHANGED and entry.local_path not in local_info:
            local_info[entry.local_path] = _local_stat(entry.local_path, regular_only=True)
        candidates.append(target)

    observed = _observe_file_pairs(endpoint, ((plan[path].local_path, path) for path in candidates),
                                   local_info, digest_paths=digests)
    for target in candidates:
        entry, remote = plan[target], observed[target]
        source = entry.local_path
        local_exists, remote_exists, match = _compare_file_pair(source, remote, local_info.get(source))
        if policy == FileSyncPolicy.MISSING and not remote_exists:
            local_exists = _local_stat(source, regular_only=True) is not None
        if not local_exists and not remote_exists:
            if not entry.optional:
                raise FileNotFoundError(f"Input file exists neither locally nor remotely: {source}")
            del plan[target]
            digests.pop(target, None)
            continue
        if policy.should_transfer(local_exists, remote_exists, same_content=match is not None):
            uploads.append(target)
        elif remote_exists and "digest" in remote:
            digests[target] = remote["digest"]

    if uploads:
        # Resolve source aliases only at the transfer boundary.
        received = file_transport.put_files(
            endpoint,
            ((os.path.realpath(plan[target].local_path), target, target in digests) for target in uploads),
            source_directory=manifest.mapping.local_root,
            destination_directory=manifest.mapping.remote_root,
            overwrite=policy != FileSyncPolicy.MISSING,
        )
        digests.update((target, digest) for target, digest in received.items() if digest is not None)


def _stage_inputs(endpoint, manifest, plan, input_targets, *, sync, digest_inputs=True, observed=None):
    """Stage concrete paths and capture the resulting input identities."""
    outputs = manifest.outputs
    if not file_transport.requires_file_transfer(endpoint, shared_filesystem=manifest.shared_filesystem):
        from kkrunner.files.availability import capture_members

        versions = capture_members(
            (plan[target] for target in input_targets),
            sync=sync, digest_regular_files=digest_inputs, observed=observed,
            root=manifest.mapping.local_root if manifest.mapping is not None else None,
        )
        selected = ((entry, versions.get(entry.local_path))
                    for entry in map(plan.__getitem__, input_targets))
    else:
        # The named main input is also part of the immediate ExecutionOutcome.
        # None marks a requested digest until staging or observation supplies it.
        primary = None if digest_inputs else manifest.input
        digests = dict.fromkeys(
            target for target in input_targets if (entry := plan[target]).kind == "file" and (digest_inputs or (
                primary is not None and (primary.local_path == entry.local_path or
                    primary.kind in ("tree", "directory")
                    and Path(entry.local_path).is_relative_to(primary.local_path))
            ))
        )
        verify = manifest.input_sync == FileSyncPolicy.NEVER
        if not verify:
            remote_root = manifest.mapping.remote_root
            directories = [target for target, entry in plan.items() if entry.kind == "directory"]
            if directories:
                endpoint.call(Operation.standalone(ensure_directories), directories, root=remote_root)
            _stage_regular_inputs(endpoint, manifest, plan, digests)

        # Only NEVER leaves input identities to be observed after staging.
        # Other policies already obtained every requested digest.
        observation_paths = [target for target in input_targets if plan[target].kind == "file"] if verify else ()
        if outputs.caches and manifest.output_sync != FileSyncPolicy.NEVER:
            requests = dict.fromkeys((entry.remote_path, entry.kind) for entry in outputs.caches)
            requests.update(((path, "file"), None) for path in observation_paths)
            observations = observe_members(requests, target=endpoint, root=manifest.mapping.remote_root,
                                           digest=digests if verify else {})
            baselines = {}
            for entry in outputs.caches:
                members = requests[entry.remote_path, entry.kind]
                baselines.update((path, observations[path]["fingerprint"]) for path, _ in members)
                if verify and entry.kind == "tree":
                    for _ in select_members(plan, entry, members, required=False, remote=True, by_target=True,
                                            map_other=manifest.mapping.map_remote, availability="pending"):
                        pass
            outputs = replace(outputs, cache_baselines=tuple(baselines.items()))
        elif observation_paths:
            observations = file_transport.query_target_files(
                endpoint, observation_paths, digest=True if len(digests) == len(observation_paths) else digests or False,
            )
        for path in observation_paths:
            item = observations.get(path)
            if item is not None and item["status"] == "ok" and stat.S_ISREG(item["fingerprint"].mode):
                if "digest" in item:
                    digests[path] = item["digest"]
            else:
                del plan[path]
        selected = (
            (plan[target], FileVersion(fingerprint=None, digest=digest)
             if (digest := digests.get(target)) is not None else None)
            for target in input_targets if target in plan
        )

    # Every member is literal, including names with glob metacharacters
    # and directory roots. The original declarations are no longer needed
    # after staging; native request preparation still uses its local manifest.
    members = tuple(replace(entry, availability_state="available",
                            availability_message=None, version=version)
                    for entry, version in selected)
    return replace(manifest, input_declarations=None, input_members=members,
                   outputs=outputs)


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

    plan, input_targets, observed = materialize_inputs(
        manifest, remote_target=None if endpoint.is_local else endpoint,
        separate=file_transport.requires_file_transfer(endpoint, shared_filesystem=manifest.shared_filesystem),
    )
    captured = _stage_inputs(
        endpoint, manifest, plan, input_targets,
        sync=sync, digest_inputs=digest_inputs, observed=observed,
    )
    return spec.to_request(record, selected=plan), captured


def validate_collection(target, files):
    """Use only the committed namespace when collecting recorded files."""
    if not target.is_local and files.mapping is None and (
            files.outputs.failed_declarations or any(
                True for _, entries in files.outputs.result_groups() for _ in entries
            )):
        raise ValueError("Remote result collection requires a committed file mapping")
    if files.mapping is not None:
        files.mapping.check_local_root()


def _collect_result_group(target, mapping, directories, transfers, *, policy, output,
                          mark, baselines, digest_regular_files):
    """Apply one role's policy to its prepared destinations."""
    compare = output or policy == FileSyncPolicy.NEVER
    compare_local = compare and policy != FileSyncPolicy.ALWAYS
    cache_missing = not output and policy == FileSyncPolicy.MISSING
    local_info = {}
    for destination, (_, _, aliases) in tuple(transfers.items()):
        published = any(entry.availability_state == "available" for entry in aliases)
        info = None
        if compare_local or cache_missing or published:
            try:
                info = _local_stat(destination, regular_only=cache_missing)
            except OSError as exc:
                if policy != FileSyncPolicy.NEVER and (compare_local or cache_missing):
                    mark(aliases, "failed", str(exc))
                    del transfers[destination]
                    continue
        regular = info is not None and stat.S_ISREG(info.mode)
        if (published and regular or cache_missing and regular
                or policy == FileSyncPolicy.NEVER and info is None):
            mark(aliases, "available" if published and regular else "skipped")
            del transfers[destination]
        else:
            if any(entry.availability_state != "pending" for entry in aliases):
                mark(aliases, "pending")
            if compare_local and info is not None:
                local_info[destination] = info

    observed = _observe_file_pairs(
        target, ((path, remote) for path, (remote, _, _) in transfers.items()), local_info,
        best_effort=True,
    )
    for destination, (remote, expected, aliases) in tuple(transfers.items()):
        item = observed[remote]
        try:
            if item["status"] == "error":
                raise OSError(item["error"]["message"])
            version = None
            if compare:
                local_exists, remote_exists, version = _compare_file_pair(destination, item, local_info.get(destination))
                transfer = policy.should_transfer(remote_exists, local_exists, same_content=version is not None)
            else:
                signature = (item["fingerprint"]
                             if item["status"] == "ok" and stat.S_ISREG(item["fingerprint"].mode) else None)
                transfer = signature is not None and signature != baselines.get(remote)
            if output:
                for entry in aliases:
                    previous = entry.version
                    if previous is not None and previous.digest is None and (
                            transfer or version is not None and not previous.matches(version)):
                        raise FileVersionCaptureError(f"Published output changed before capture: {entry.local_path}")
                if not transfer and version is not None and expected is not None and version.digest != expected:
                    raise FileVersionCaptureError(f"Published output changed before capture: {destination}")
        except OSError as exc:
            mark(aliases, "failed", str(exc))
            del transfers[destination]
            continue
        if not transfer:
            del transfers[destination]
            message = None
            if output and policy != FileSyncPolicy.NEVER and not remote_exists and any(
                    not entry.optional for entry in aliases):
                message = f"Declared remote output file was not created or disappeared: {remote}"
            state = "failed" if message else "available" if version is not None else "skipped"
            mark(aliases, state, message, version=version)

    root = mapping.local_root
    synchronize = policy != FileSyncPolicy.NEVER
    existing = {}
    if directories:
        create = synchronize
        if synchronize and not output:
            create = [path for path, entry in directories.items()
                      if (baseline := baselines.get(entry.remote_path)) is None or not stat.S_ISDIR(baseline.mode)]
        existing = ensure_directories(directories, root=root, create=create, best_effort=True)
        for path, present in existing.items():
            if isinstance(present, str):
                mark((directories[path],), "failed", present)
            else:
                mark((directories[path],), "available" if present else "pending" if synchronize else "skipped")

    if error := download_result_files(
        target, mapping, transfers, overwrite=policy != FileSyncPolicy.MISSING,
        mark=mark, digest=output and digest_regular_files, best_effort=True,
    ):
        raise error

    # A selected child can create a previously absent directory implicitly.
    if synchronize and (missing := [path for path, present in existing.items() if present is False]):
        for path, present in ensure_directories(missing, root=root, create=False, best_effort=True).items():
            if isinstance(present, str):
                mark((directories[path],), "failed", present)
            else:
                mark((directories[path],), "available" if present else "skipped")


def _collect_remote_results(target, manifest, *, policy, digest_regular_files=True):
    """Prepare disjoint result destinations before executing either role."""
    updates = {}
    version_at = manifest.outputs.versions_by_path().get

    def mark(members, state, message=None, *, version=None, capture=True):
        facts = {"availability": (state, message)}
        if version is not None and capture:
            facts["version"] = version
        updates.update((member.local_path, facts) for member in members)

    error = None
    try:
        groups, claimed = [], set()
        for role, entries in manifest.outputs.result_groups(remote=True):
            selected = tuple(entry for entry in entries if entry.availability_state not in ("skipped", "failed"))
            transfers, errors = plan_result_downloads(
                manifest.mapping,
                ((entry, False) for entry in selected if entry.kind == "file"),
                version_at if role == "output" else None, overwrite=True,
            )
            for entry in selected:
                if entry.local_path in errors:
                    mark((entry,), "failed", str(errors[entry.local_path]))
            names = {entry.local_path for entry in selected} | transfers.keys()
            if conflict := claimed & names:
                raise ValueError(f"Conflicting result roles: {min(conflict)}")
            claimed = names
            directories = {entry.local_path: entry for entry in selected if entry.kind == "directory"}
            groups.append((role, directories, transfers))

        for role, directories, transfers in groups:
            _collect_result_group(
                target, manifest.mapping, directories, transfers, policy=policy, output=role == "output",
                mark=partial(mark, capture=role == "output"),
                baselines=dict(manifest.outputs.cache_baselines) if role == "cache" else {},
                digest_regular_files=digest_regular_files,
            )
    except BaseException as exc:
        error = exc
    return manifest.with_outputs(manifest.outputs.publish_results(
        updates, pending=("skipped", None) if error is None else None)), error


def discover_results(target, files, *, require_outputs, local_stream_decision=None):
    """Resolve membership using the owner's confirmed publication decision."""
    from kkrunner.files.availability import discover_result_files

    if files.outputs.captured_at is not None:
        raise RuntimeError("File finalization requires uncaptured output")
    remote = file_transport.requires_file_transfer(target, shared_filesystem=files.shared_filesystem)
    required = require_outputs and (not remote or files.output_sync != FileSyncPolicy.NEVER)
    try:
        if not remote and local_stream_decision is not None:
            files = files.with_outputs(files.outputs.publish_results({
                path: {"availability": local_stream_decision} for path in files.outputs.stream_paths()
                if path is not None
            }))
        files, observed = discover_result_files(files, remote_target=target if remote else None,
                                      require_outputs=required)
    except Exception as exc:
        return files, exc, None
    return files, None, observed


def collect_results(target, files, *, sync=True, digest_regular_files=True, observed=None):
    """Collect materialized membership, returning partial files and any failure."""
    try:
        if files.outputs.captured_at is not None:
            raise RuntimeError("File finalization requires uncaptured output")
        if files.outputs.declarations is not None:
            raise ValueError("File collection requires materialized output membership")
        error = None
        if file_transport.requires_file_transfer(target, shared_filesystem=files.shared_filesystem):
            files, error = _collect_remote_results(
                target, files, policy=files.output_sync,
                digest_regular_files=digest_regular_files,
            )
            if error is not None and not isinstance(error, Exception):
                return files, error
            if error is None:
                failed = next((entry for _, entries in files.outputs.result_groups()
                               for entry in entries if entry.availability_state == "failed"), None)
                if failed is not None:
                    error = OSError(failed.availability_message or "File collection failed")
        from kkrunner.files.availability import snapshot_result_files

        files = snapshot_result_files(files, sync=sync, digest_regular_files=digest_regular_files,
                                      observed=observed, final=error is None)
        failure = files.outputs.first_failed_file
        return files, error or (OSError(failure.availability_message or "File collection failed") if failure else None)
    except BaseException as exc:
        return files, exc
