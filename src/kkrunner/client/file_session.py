"""Client-side staging and terminal result-file synchronization.

Staging consumes declarations and materializes inputs without holding state.
Result collection returns partial file progress together with any error.
"""

from __future__ import annotations

import os
import stat
from collections import ChainMap
from dataclasses import replace
from functools import cache, partial
from pathlib import Path, PurePosixPath

from kkrunner.client.execution_request import require_named_files, target_request
from kkrunner.client.file_access import (
    download_result_files, plan_result_downloads,
)
from kkrunner.files import transport as file_transport
from kkrunner.files.manifest import (
    FileEntry,
    FileSyncPolicy,
    InputFiles,
    OutputFiles,
)
from kkrunner.files.paths import discovered_paths, rooted_literal_pattern
from kkrunner.files.queries import (
    discover_members, ensure_directories,
)
from kkrunner.files.fingerprints import FileFingerprint
from kkrunner.files.versions import FileVersion, FileVersionCaptureError
from kkrunner.runs.base import RunState, SubmissionNotStarted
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
    return info if not regular_only or stat.S_ISREG(info.st_mode) else None


def _observe_file_pairs(target, entries, *, local_observe=None, digest_paths=()):
    """Observe concrete remote paths and optionally compare their local copies.

    A digest is needed only for a possible content match or independent
    identity consumption. Refresh local metadata after each remote query
    and batch any newly necessary content observations.
    """
    if not entries:
        return {}, {}
    sources = dict.fromkeys(entry.remote_path for entry in entries)

    def observe_local():
        return {path: local_observe(path)
                for path in dict.fromkeys(entry.local_path for entry in entries)}

    local_info = observe_local() if local_observe is not None else {}
    digest = {}
    for entry in entries:
        if (info := local_info.get(entry.local_path)) is not None:
            remote = entry.remote_path
            size = info.st_size if stat.S_ISREG(info.st_mode) else None
            digest[remote] = size if digest.get(remote, size) == size else None
    for remote in digest_paths:
        if remote in sources:
            digest.setdefault(remote, None)
    selection = (True if local_observe is None and len(digest) == len(sources)
                 else digest or False)
    observed = {item["path"]: item for item in
                file_transport.query_target_files(target, list(sources), digest=selection)}
    if local_observe is not None:
        while True:
            local_info = observe_local()
            needed = list(dict.fromkeys(
                remote for entry in entries
                for remote, info in ((entry.remote_path, local_info[entry.local_path]),)
                if observed[remote]["status"] == "ok" and observed[remote]["type"] == "file"
                and info is not None and "digest" not in observed[remote]
                and (not stat.S_ISREG(info.st_mode) or info.st_size == observed[remote]["size"])
            ))
            if not needed:
                break
            observed.update((item["path"], item) for item in
                            file_transport.query_target_files(target, needed, digest=True))
    return observed, local_info


def _file_pair_evidence(local, remote, info):
    """Return comparable local/remote identities and any captured local version."""
    local_value = None if info is None else info.st_size
    remote_value = (remote["size"] if remote is not None and remote["status"] == "ok"
                    and remote["type"] == "file" else None)
    version = None
    if local_value is not None and remote_value is not None and (
            local_value == remote_value or not stat.S_ISREG(info.st_mode)):
        remote_value = remote["digest"]
        try:
            before = FileFingerprint.from_stat(info) if stat.S_ISREG(info.st_mode) else None
            version = FileVersion.capture(local, require_digest=True, before=before)
        except FileNotFoundError:
            pass
        local_value = None if version is None else version.digest
    return local_value, remote_value, version


def map_submission(target, files, directory, mapping):
    """Resolve the submission namespace before reserving or staging it."""
    if target.is_local:
        return directory, files
    if directory.remote is not None or files.mapping is not None:
        raise ValueError("Submission mapping is already committed")
    if isinstance(files.inputs, InputFiles) or isinstance(files.outputs, OutputFiles) or files.outputs.failed_declarations:
        raise ValueError("Submission mapping requires unmaterialized declarations")
    mapping = mapping.resolve(target)
    mapped_path = cache(mapping.map_local)

    def mapped(entry):
        if entry is None or entry.local_path is None:
            return entry
        path = mapped_path(entry.local_path)
        return entry if path == entry.remote_path else replace(entry, remote_path=path)

    policy = {} if target.supports_file_transfer else dict(input_sync="never", output_sync="never")
    outputs = files.outputs
    files = replace(files, mapping=mapping, inputs=tuple(map(mapped, files.inputs)),
                    outputs=replace(outputs, entries=tuple(map(mapped, outputs.entries)),
                                    caches=tuple(map(mapped, outputs.caches)),
                                    stdout=mapped(outputs.stdout), stderr=mapped(outputs.stderr)),
                    **policy)
    return replace(directory, remote=mapped_path(directory.local)), files


def _resolve_inputs(endpoint, manifest):
    """Freeze input and cache members once, after preprocessing.

    The ordered mapping is keyed by execution pathname. Requiredness
    is combined across overlapping declarations. Declaration syntax no
    longer determines delivery grouping.
    """
    is_local = endpoint.is_local
    separate = file_transport.requires_file_transfer(endpoint, shared_filesystem=manifest.shared_filesystem)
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

    local_requests, remote_requests = {}, {}
    for _, entry in declarations:
        if entry.kind == "pattern" or (
                entry.kind == "tree" and (not separate or policy != FileSyncPolicy.NEVER)):
            local_requests[local_request(entry)] = None
        if entry.kind == "tree" and separate:
            remote_requests[entry.remote_path, entry.kind] = None
    local = dict(zip(local_requests, discover_members(
        local_requests, root=local_root,
        reject_file_aliases=not is_local,
    ))) if local_requests else {}
    remote = dict(zip(remote_requests, endpoint.call(
        Operation.standalone(discover_members), list(remote_requests), root=remote_root,
    ))) if remote_requests else {}

    @cache
    def map_target(path):
        return str(PurePosixPath(remote_root).joinpath(
            *Path(path).relative_to(local_root).parts,
        ))

    map_other = None if is_local else map_target

    plan = {}
    input_targets = set()

    def select(entry, role, required, local_path, remote_path, kind):
        path = local_path if is_local else remote_path
        if role == "input":
            input_targets.add(path)
        previous = plan.get(path)
        if previous is not None:
            if previous.local_path != local_path or previous.kind != kind:
                raise ValueError(f"Input target collision: {path}")
            write, optional = previous.write or entry.write, previous.optional and not required
            if (write, optional) != (previous.write, previous.optional):
                plan[path] = replace(previous, write=write, optional=optional)
        elif entry.kind != kind:
            plan[path] = replace(entry, local_path=local_path, remote_path=remote_path,
                                 kind=kind, optional=not required)
        else:
            plan[path] = replace(entry, optional=not required) if entry.optional == required else entry

    for role, entry in declarations:
        syntax = entry.kind
        required = role == "input" and (
            not entry.optional or (not entry.is_pattern() and
                entry.local_path in (manifest.input_path, manifest.stdin_path))
        )
        if syntax in ("file", "directory"):
            select(entry, role, required, entry.local_path, entry.remote_path, syntax)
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
            for observed_path, kind in observed:
                local_path, remote_path = discovered_paths(
                    entry, observed_path, remote=on_target,
                    map_other=map_source if on_target else map_other,
                )
                select(entry, role, member_required, local_path, remote_path, kind)
    if not separate:
        # Discovery already established local member paths and kinds.
        # Only literal declarations not covered by that observation need
        # a separate existence check on this filesystem.
        observed = {member for members in local.values() for member in members}
        for target, entry in tuple(plan.items()):
            exists = os.path.isdir if entry.kind == "directory" else os.path.isfile
            if (entry.local_path, entry.kind) in observed or (
                    entry.local_path is not None and exists(entry.local_path)):
                continue
            if not entry.optional and not is_local:
                raise FileNotFoundError(f"Shared input {entry.kind} does not exist: {entry.local_path}")
            del plan[target]
    return plan, input_targets.intersection(plan)


def _stage_regular_inputs(endpoint, manifest, plan, digests):
    """Stage resolved regular files and remove absent optional members from the plan."""
    policy = FileSyncPolicy(manifest.input_sync)
    uploads = []
    candidates = {}
    for target, entry in plan.items():
        if entry.kind != "file":
            continue
        if policy == FileSyncPolicy.ALWAYS:
            if _local_stat(entry.local_path, regular_only=True) is not None:
                uploads.append((entry.local_path, target))
                continue
            if not entry.optional:
                raise FileNotFoundError(f"Local input file does not exist: {entry.local_path}")
        candidates[target] = entry

    observed, local_info = _observe_file_pairs(
        endpoint, candidates.values(),
        local_observe=partial(_local_stat, regular_only=True) if policy == FileSyncPolicy.CHANGED else None,
        digest_paths=digests,
    )
    for target, entry in candidates.items():
        source = entry.local_path
        remote = observed.get(target)
        local_value, remote_value, _ = _file_pair_evidence(source, remote, local_info.get(source))
        if policy == FileSyncPolicy.MISSING and remote_value is None:
            info = _local_stat(source, regular_only=True)
            local_value = None if info is None else info.st_size
        if local_value is None and remote_value is None:
            if not entry.optional:
                raise FileNotFoundError(f"Input file exists neither locally nor remotely: {source}")
            del plan[target]
            digests.pop(target, None)
            continue
        if policy.should_transfer(local_value, remote_value):
            uploads.append((source, target))
        elif remote_value is not None and "digest" in remote:
            digests[target] = remote["digest"]

    if uploads:
        # Resolve source aliases only at the transfer boundary.
        received = file_transport.put_files(
            endpoint,
            [(os.path.realpath(source), target) for source, target in uploads],
            source_directory=Path(manifest.mapping.local_root),
            destination_directory=manifest.mapping.remote_root,
            digest=[target for _, target in uploads if target in digests],
        )
        digests.update((target, digest) for target, digest in received.items()
                       if digest is not None)


def _observe_staged_files(endpoint, manifest, plan, observation_paths, digest_paths, digests):
    """Consume input identity and cache baseline evidence in one pass."""
    caches = manifest.outputs.caches
    capture_caches = bool(caches) and FileSyncPolicy(manifest.output_sync) != FileSyncPolicy.NEVER
    if capture_caches:
        remote_root = manifest.mapping.remote_root
        cache_sources = dict.fromkeys(entry.remote_path for entry in caches if entry.is_pattern())
        cache_sources.update(
            (rooted_literal_pattern(entry.remote_path, remote_root), None)
            for entry in caches if not entry.is_pattern()
        )
        trees = {PurePosixPath(entry.remote_path) for entry in caches if entry.kind == "tree"}
        tree_directories = set()
        if trees:
            for target, entry in plan.items():
                path = PurePosixPath(target)
                if path in trees or not trees.isdisjoint(path.parents):
                    cache_sources[rooted_literal_pattern(target, remote_root)] = None
                    if entry.kind == "directory":
                        tree_directories.add(target)
        observations = file_transport.query_target_files(
            endpoint, cache_sources, root=remote_root,
            additional_sources=[rooted_literal_pattern(path, remote_root) for path in observation_paths],
            digest=dict.fromkeys(digest_paths) if digest_paths else False,
        )
    elif observation_paths:
        digest = (True if len(digest_paths) == len(observation_paths)
                  else dict.fromkeys(digest_paths) if digest_paths else False)
        observations = file_transport.query_target_files(
            endpoint, observation_paths, digest=digest,
        )
    else:
        return manifest.outputs, set()

    present, signatures = set(), {}
    for item in observations:
        if item["status"] != "ok":
            continue
        path, kind = item["path"], item["type"]
        if observation_paths:
            if kind == "file":
                present.add(path)
            if "digest" in item:
                digests[path] = item["digest"]
        if not capture_caches or not item["matched"]:
            continue
        if kind == "file":
            signatures[path] = tuple(item["fingerprint"])
        elif kind == "directory" and path in tree_directories:
            signatures[path] = ("directory",)
    outputs = manifest.outputs
    if capture_caches:
        from kkrunner.files.availability import retain_cache_members

        outputs = replace(outputs, caches=retain_cache_members(caches, signatures),
                          cache_baselines=tuple(signatures.items()))
    return outputs, present


def _materialize_inputs(endpoint, manifest, plan, input_targets, *, sync, digest_inputs=True):
    """Stage concrete paths and capture the resulting input identities."""
    local = not file_transport.requires_file_transfer(endpoint, shared_filesystem=manifest.shared_filesystem)
    if not local:
        # The named main input is also part of the immediate ExecutionOutcome.
        # None marks a requested digest until staging or observation supplies it.
        primary = manifest.input
        digests = dict.fromkeys(
            target for target, entry in plan.items() if target in input_targets
            and entry.kind == "file" and (digest_inputs or (
                primary is not None and (primary.local_path == entry.local_path or
                    primary.kind in ("tree", "directory")
                    and Path(entry.local_path).is_relative_to(primary.local_path))
            ))
        )
        verify = FileSyncPolicy(manifest.input_sync) == FileSyncPolicy.NEVER
        if not verify:
            remote_root = manifest.mapping.remote_root
            directories = [target for target, entry in plan.items() if entry.kind == "directory"]
            if directories:
                endpoint.call(Operation.standalone(ensure_directories), directories, root=remote_root)
            _stage_regular_inputs(endpoint, manifest, plan, digests)

    outputs = manifest.outputs
    if local:
        from kkrunner.files.availability import snapshot_paths

        versions = snapshot_paths(
            dict.fromkeys(entry.local_path for target, entry in plan.items()
                          if target in input_targets and entry.kind == "file"),
            sync=sync, digest_regular_files=digest_inputs,
        )
        selected = ((entry, versions.get(entry.local_path))
                    for target, entry in plan.items() if target in input_targets)
    else:
        digest_paths = [target for target in plan
                        if target in input_targets and target in digests and digests[target] is None]
        # NEVER suppresses transfer, not observation of the materialized
        # set. A named input may be absent without blocking execution.
        observation_paths = ([target for target, entry in plan.items()
                              if target in input_targets and entry.kind == "file"]
                             if verify else digest_paths)
        outputs, present = _observe_staged_files(
            endpoint, manifest, plan, observation_paths, digest_paths, digests,
        )
        if verify:
            for target in observation_paths:
                if target not in present:
                    del plan[target]
        selected = (
            (entry, FileVersion(entry.local_path, fingerprint=None, digest=digests[target])
             if entry.kind == "file" and digests.get(target) is not None else None)
            for target, entry in plan.items() if target in input_targets
        )

    # Every member is literal, including names with glob metacharacters
    # and directory roots. The original declarations are no longer needed
    # after staging; native request preparation still uses its local manifest.
    members = tuple(replace(entry, availability_state="available",
                            availability_message=None, version=version)
                    for entry, version in selected)
    return replace(manifest, inputs=InputFiles(members),
                   outputs=outputs)


def _flush_declared_handles(plan):
    """Use live descriptors only after the caller has reserved their paths."""
    seen = set()
    for value in (plan.input_file, plan.stdin, plan.output_file,
                  plan.error_file, *plan.input_files, *plan.output_files,
                  *plan.cache_files):
        if value is None or isinstance(value, (str, bytes, os.PathLike, int)) or id(value) in seen:
            continue
        seen.add(id(value))
        value.flush()


def prepare_submission(endpoint, manifest, directory, *, spec, allow_live_streams=False, sync=True, digest_inputs=True):
    """Stage input files and return the native request and captured manifest."""
    # The caller has reserved the paths and owns the output handles.
    if manifest.mapping is not None:
        manifest.mapping.validate()
    try:
        if not endpoint.is_local and (directory.remote is None or manifest.mapping is None):
            raise ValueError("Submission requires a committed file mapping")
        if endpoint.is_local:
            require_named_files(spec.file_plan, manifest, allow_live_streams=allow_live_streams)
        elif (manifest.outputs.stdout is not None and manifest.outputs.stderr is not None
                and manifest.outputs.stdout.local_path == manifest.outputs.stderr.local_path):
            raise ValueError("Remote stdout and stderr must have distinct output files")
        _flush_declared_handles(spec.file_plan)
        if not endpoint.is_local:
            endpoint.run(("mkdir", "-p", "--", directory.target))

        plan, input_targets = _resolve_inputs(endpoint, manifest)
        captured = _materialize_inputs(
            endpoint, manifest, plan, input_targets,
            sync=sync, digest_inputs=digest_inputs,
        )
        request = target_request(
            spec, directory, manifest,
            selected_entries=plan.values(),
        )
        return request, captured
    except Exception as exc:
        # Preserve local validation errors; remote preparation reports
        # failure before a native calculation has been launched.
        if endpoint.is_local and not isinstance(exc, OSError):
            raise
        raise SubmissionNotStarted(str(exc)) from exc


def validate_collection(target, files):
    """Use only the committed namespace when collecting recorded files."""
    if not target.is_local and files.mapping is None and (
            files.outputs.failed_declarations or any(
                True for _, entries in files.outputs.result_groups() for _ in entries
            )):
        raise ValueError("Remote result collection requires a committed file mapping")
    if files.mapping is not None:
        files.mapping.validate()


def _published_locally(entry):
    """A previous collection already published this concrete file."""
    return entry.availability_state == "available" and (
        os.path.isdir(entry.local_path) if entry.kind == "directory"
        else os.path.isfile(entry.local_path)
    )


def _collect_result_group(target, mapping, entries, *, policy, kind,
                          mark, versions, baselines, digest_regular_files):
    """Select, observe and publish one role's materialized results."""
    output = kind == "output"
    regular, directories = {}, {}
    for entry in entries:
        if entry.availability_state == "skipped" or _published_locally(entry):
            continue
        path = entry.local_path
        previous = regular.get(path) or directories.get(path)
        if previous is not None:
            if previous.remote_path != entry.remote_path or previous.kind != entry.kind:
                raise ValueError(f"Conflicting result member: {path}")
            continue
        (regular if entry.kind == "file" else directories)[path] = entry
        mark(path, "pending")

    if policy == FileSyncPolicy.NEVER or kind == "cache" and policy == FileSyncPolicy.MISSING:
        for path, entry in tuple(regular.items()):
            local = entry.local_path
            skip = (not os.path.exists(local) if policy == FileSyncPolicy.NEVER
                    else _local_stat(local, regular_only=True) is not None)
            if skip:
                mark(local, "skipped")
                del regular[path]

    if not regular and not directories:
        return
    compare = output or policy == FileSyncPolicy.NEVER
    observed, local_info = _observe_file_pairs(
        target, regular.values(),
        local_observe=_local_stat if compare and policy != FileSyncPolicy.ALWAYS else None,
    )
    if output and policy != FileSyncPolicy.NEVER:
        failure = None
        for entry in regular.values():
            item = observed.get(entry.remote_path)
            if (not entry.optional and item is not None
                    and (item["status"] != "ok" or item["type"] != "file")):
                message = f"Declared remote output file was not created or disappeared: {entry.remote_path}"
                mark(entry.local_path, "failed", message)
                failure = failure or message
        if failure is not None:
            raise FileNotFoundError(failure)

    root = Path(mapping.local_root)
    synchronize = policy != FileSyncPolicy.NEVER
    existing = {}
    if directories:
        create = synchronize
        if synchronize and not output:
            create = [path for path, entry in directories.items()
                      if baselines.get(entry.remote_path) != ("directory",)]
        existing = ensure_directories(directories, root=root, create=create)

    downloads = {}
    for entry in regular.values():
        local, remote = entry.local_path, entry.remote_path
        item = observed.get(remote)
        if item is None:
            continue
        version = None
        if compare:
            local_value, remote_value, version = _file_pair_evidence(local, item, local_info.get(local))
            transfer = policy.should_transfer(remote_value, local_value)
            # Retaining a different local copy does not publish this result.
            if transfer or local_value != remote_value:
                version = None
            available = transfer or version is not None
        else:
            signature = (tuple(item["fingerprint"])
                         if item["status"] == "ok" and item["type"] == "file" else None)
            available = transfer = signature is not None and signature != baselines.get(remote)
        if transfer:
            downloads[local] = remote
        else:
            mark(local, "available" if available else "skipped",
                 version=version)

    if downloads:
        transfers, errors = plan_result_downloads(
            mapping, downloads, versions if output else {}, overwrite=True,
        )
        if errors:
            raise next(iter(errors.values()))
        download_result_files(
            target, transfers, source_directory=mapping.remote_root,
            destination_directory=root, overwrite=True,
            mark=mark, digest=output and digest_regular_files,
        )

    # A selected child can create a previously absent directory implicitly.
    missing = [path for path, present in existing.items() if not present]
    if synchronize and missing:
        existing.update(ensure_directories(missing, root=root, create=False))
    for path, present in existing.items():
        mark(path, "available" if present else "skipped")


def _collect_remote_results(target, manifest, *, policy, digest_regular_files=True):
    """Observe and transfer concrete results once per role."""
    published = {}
    versions = ChainMap(published, manifest.outputs.versions_by_path())
    availability = {}

    def mark(local, state, message=None, *, version=None, capture=True):
        if version is not None and capture:
            previous = versions.get(local)
            if previous is not None:
                unchanged = (previous.digest == version.digest if previous.digest is not None
                             else previous.fingerprint is not None and previous.fingerprint == version.fingerprint)
                if not unchanged:
                    raise FileVersionCaptureError(f"Published output changed before capture: {local}")
            published[local] = version if os.fspath(version.path) == local else replace(version, path=local)
        availability[local] = state, message

    error = None
    try:
        for kind, entries in manifest.outputs.result_groups(remote=True):
            _collect_result_group(
                target, manifest.mapping, entries, policy=policy, kind=kind,
                mark=partial(mark, capture=kind == "output"),
                versions=versions, baselines=dict(manifest.outputs.cache_baselines) if kind == "cache" else {},
                digest_regular_files=digest_regular_files,
            )
    except BaseException as exc:
        error = exc
    return manifest.with_outputs(manifest.outputs.publish_results(availability=availability, versions=published)), error


def _check_finalization(files, status):
    from kkrunner.execution import NO_EXECUTION_FAILURES

    if (not status.state.is_terminal or status.output_pending or status.file_error is not None
            or status.failure_phase in NO_EXECUTION_FAILURES or files.outputs.captured_at is not None):
        raise RuntimeError("File finalization requires confirmed uncaptured producer output")


def discover_results(target, files, status):
    """Resolve the result set before the owner commits its collection phase."""
    _check_finalization(files, status)
    required = status.state == RunState.FINISHED and status.return_code == 0
    try:
        if not file_transport.requires_file_transfer(target, shared_filesystem=files.shared_filesystem):
            from kkrunner.files.availability import local_manifest
            files = local_manifest(files, status)
        else:
            manifest = files
            required = required and FileSyncPolicy(files.output_sync) != FileSyncPolicy.NEVER
            from kkrunner.files.availability import record_result_patterns, result_discovery_plan

            _, patterns, requests = result_discovery_plan(manifest.outputs, remote=True)
            if requests:
                root = manifest.mapping.remote_root
                discovered = dict(zip(requests, target.call(
                    Operation.standalone(discover_members), requests, root=root,
                )))
                files = record_result_patterns(
                    manifest, ((role, entry, discovered[request])
                               for role, entry, request in patterns),
                    remote_to_local=manifest.mapping.map_remote,
                    require_outputs=required,
                )
            else:
                files = manifest.with_outputs(manifest.outputs.freeze())
        if failure := files.outputs.first_failed_file:
            raise FileNotFoundError(failure.availability_message or "File discovery failed")
        if not required:
            # Materialized entries carry their effective requirement. Later
            # native refinements cannot change the frozen discovery contract.
            outputs = files.outputs

            def optional(entry):
                return replace(entry, optional=True) if entry is not None and entry.collect and not entry.optional else entry

            files = files.with_outputs(replace(
                outputs, entries=tuple(map(optional, outputs.entries)),
                stdout=optional(outputs.stdout), stderr=optional(outputs.stderr),
            ))
    except Exception as exc:
        return files.with_outputs(files.outputs.settle_pending_files(str(exc))), exc
    return files, None


def collect_results(target, files, status, *, sync=True, digest_regular_files=True):
    """Collect the previously selected files; never expand declarations."""
    _check_finalization(files, status)
    if not isinstance(files.outputs, OutputFiles):
        raise ValueError("File collection requires materialized output membership")
    local = not file_transport.requires_file_transfer(target, shared_filesystem=files.shared_filesystem)
    try:
        if not local:
            files, error = _collect_remote_results(
                target, files, policy=FileSyncPolicy(files.output_sync),
                digest_regular_files=digest_regular_files,
            )
            if error is not None:
                if isinstance(error, Exception):
                    files = files.with_outputs(files.outputs.settle_pending_files(str(error)))
                return files, error
            files = files.with_outputs(files.outputs.settle_pending_files())
        if failure := files.outputs.first_failed_file:
            error = FileNotFoundError if local else OSError
            raise error(failure.availability_message or "File collection failed")
        from kkrunner.files.availability import snapshot_result_files

        files = snapshot_result_files(
            files, sync=sync, digest_regular_files=digest_regular_files,
        )
        return files, None
    except Exception as exc:
        return files.with_outputs(files.outputs.settle_pending_files(str(exc))), exc
    except BaseException as exc:
        return files, exc
