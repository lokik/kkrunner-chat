"""Collect concrete file members and execute their selected transfers.

Input preparation and terminal collection use the same collector. Only
declaration selection, direction, requiredness and synchronization policy
depend on the phase. Delivery never expands a declaration.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone
from functools import cache, partial
from pathlib import PurePosixPath

from kkrunner.client.file_access import transfer_selected_files
from kkrunner.files import transport as file_transport
from kkrunner.files.availability import ancestor_error, member_directory_errors
from kkrunner.files.manifest import FileEntry, FileSyncPolicy
from kkrunner.files.paths import is_canonical_path, normalized_local_path, reference_projector
from kkrunner.files.queries import discover_manifest, clear_target_outputs
from kkrunner.files.versions import FileVersion, FileVersionCaptureError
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

    captured = collect_files(endpoint, manifest, phase="input", sync=sync,
                             digest_regular_files=digest_inputs, directory=directory.local)
    selected = {entry.local_path if endpoint.is_local else entry.remote_path: entry
                for entry in captured.input_members if entry.availability_state == "available"}
    request = spec.to_request(record, selected=selected)
    local = endpoint.is_local or manifest.shared_filesystem
    path = lambda entry: entry.local_path if local else entry.remote_path
    outputs = manifest.outputs
    declarations = [(path(entry), entry.kind) for entry in (*outputs.entries, *outputs.uncollected)
                    if entry is not outputs.stdout and entry is not outputs.stderr and path(entry) is not None]
    protected = [(path(entry), entry.kind) for entry in
                 (*captured.input_members, *(entry for entry in manifest.inputs if not entry.is_pattern()), *outputs.caches)
                 if path(entry) is not None]
    cleanup = dict(directory=directory.local if local else directory.target,
                   stdin=None if manifest.stdin is None else path(manifest.stdin),
                   output_file=None if outputs.stdout is None else path(outputs.stdout),
                   error_file=None if outputs.stderr is None else path(outputs.stderr),
                   output_declarations=declarations, protected_declarations=protected,
                   pattern_root=None if manifest.mapping is None else
                       manifest.mapping.local_root if local else manifest.mapping.remote_root)
    if declarations or cleanup["output_file"] or cleanup["error_file"]:
        if local:
            clear_target_outputs(cleanup)
        else:
            endpoint.call(Operation.standalone(clear_target_outputs), cleanup)
    return request, captured


def validate_collection(target, files):
    """Use only the committed namespace when collecting recorded files."""
    if not target.is_local and files.mapping is None and (
            files.outputs.failed_declarations or any(
                True for _, entries in files.outputs.result_groups() for _ in entries
            )):
        raise ValueError("Remote result collection requires a committed file mapping")
    if files.mapping is not None:
        files.mapping.check_local_root()


def discover(target, files, declarations, *, remote, upload=False, separate=False, source=None,
             retain=False, digest_regular=True, primary=None, strict=False, require_inputs=False,
             membership_only=False, versions=None, excluded=(), sync=False, failed_declarations=(), directory=None):
    """Call the same complete discovery operation on either filesystem."""
    path = lambda entry: entry.remote_path if remote else entry.local_path
    protected = (*files.outputs.uncollected, *((entry for entry in files.outputs.entries if entry.local_path is None)
                                             if upload else files.inputs))
    roots = (files.mapping.local_root, files.mapping.remote_root) if files.mapping is not None else None
    options = dict(remote=remote, upload=upload, roots=roots, separate=separate, directory=directory,
        source=None if source is None else [(role, asdict(entry)) for role, entry in source],
        policy=(files.input_sync if upload else files.output_sync).value, retain=retain,
        protected=[(path(entry), entry.kind) for entry in protected],
        uncertain=[(path(entry), entry.kind) for _, entry in failed_declarations],
        cache_protection=[] if upload else [(path(entry), entry.kind) for entry in files.outputs.caches],
        digest_regular=digest_regular, primary=primary, strict=strict, require_inputs=require_inputs,
        membership_only=membership_only, versions={key: asdict(value) for key, value in (versions or {}).items()},
        excluded=list(excluded), sync=sync and not remote)
    wire = [(role, asdict(entry), required) for role, entry, required in declarations]
    try:
        manifest, diagnostics, transfers = (target.call(Operation.standalone(discover_manifest), wire, **options)
                                            if remote else discover_manifest(wire, **options))
    except OSError as exc:
        if versions and "File identity changed before capture" in str(exc):
            raise FileVersionCaptureError(str(exc)) from exc
        raise

    # Validate the remote manifest's namespace, not filesystem contents.
    if remote:
        project = reference_projector(files, remote=True)
        allowed = [(("input" if upload else role), declaration, project(declaration))
                   for role, declaration, _ in declarations]
        exact = {(role, entry.local_path, entry.remote_path, entry.kind) for role, entry in source or ()}

        def allowed_member(role, entry):
            if (role, entry.local_path, entry.remote_path, entry.kind) in exact:
                return True
            for expected_role, declaration, ref in allowed:
                if role != expected_role:
                    continue
                if declaration.kind in ("file", "directory") or entry.kind in ("pattern", "tree"):
                    if (entry.local_path, entry.remote_path, entry.kind) == (
                            declaration.local_path, declaration.remote_path, declaration.kind):
                        return True
                    continue
                if ref is None or entry.remote_path is None or not ref.matches(entry.remote_path):
                    continue
                if declaration.kind == "pattern" and entry.kind != "file":
                    continue
                if declaration.kind == "tree" and entry.remote_path == declaration.remote_path and entry.kind != "directory":
                    continue
                if declaration.local_path is None:
                    continue
                base = declaration.remote_path if declaration.kind == "tree" else files.mapping.remote_root
                local = declaration.local_path if declaration.kind == "tree" else files.mapping.local_root
                if entry.local_path == str(PurePosixPath(local) / PurePosixPath(entry.remote_path).relative_to(base)):
                    return True
            return False

    def decode(entries, *, concrete=True):
        result = []
        for role, fields in entries:
            entry = FileEntry(**(dict(fields, version=FileVersion.from_dict(fields["version"]))
                              if fields.get("version") is not None else fields))
            if remote and (entry.kind not in (("file", "directory") if concrete else ("pattern", "tree"))
                    or any(name is not None and not is_canonical_path(name, remote=side)
                           for side, name in ((False, entry.local_path), (True, entry.remote_path)))
                    or not allowed_member(role, entry)):
                raise ValueError(f"Discovery returned a member outside its declaration: {entry.remote_path}")
            result.append((role, entry))
        return result

    manifest = decode(manifest)
    diagnostics = tuple(decode(diagnostics, concrete=False))
    transfers = {path: tuple(names) for path, names in transfers.items()}
    if remote:
        expected = {entry.remote_path: (entry.remote_path,) for _, entry in manifest
                    if upload and entry.availability_state == "pending" and entry.local_path is not None}
        if transfers != expected:
            raise ValueError("Invalid discovery transfer selection")
    return manifest, diagnostics, transfers


def _sync_available(members, mapping, *, strict=False):
    """Make already acquired scientific namespaces durable without recapture."""
    failures = dict(member_directory_errors(((entry.local_path, entry.kind) for entry in members.values()
        if entry.local_path is not None and entry.availability_state == "available" and not entry.cache_only),
        root=mapping.local_root if mapping is not None else None))
    for key, entry in members.items():
        if entry.local_path is not None and entry.availability_state == "available" and not entry.cache_only:
            if error := ancestor_error(entry.local_path, failures):
                if strict:
                    raise error
                members[key] = entry.with_availability("failed", str(error))


def collect_files(target, files, *, phase="output", require_outputs=True, local_stream_decision=None,
                  sync=True, digest_regular_files=True, membership_only=False, versions=None, excluded=(),
                  directory=None):
    """Discover authoritative members and synchronize separate filesystems."""
    upload, external = phase == "input", phase == "external"
    outputs, mapping = files.outputs, files.mapping
    if upload and files.input_declarations is None:
        raise ValueError("Inputs have already been collected")
    if not upload and outputs.captured_at is not None:
        raise ValueError("Results have already been collected")
    if not upload:
        validate_collection(target, files)
    separate = file_transport.requires_file_transfer(target, shared_filesystem=files.shared_filesystem)
    if separate and mapping is None:
        if upload:
            raise ValueError("Separate file collection requires a committed mapping")
        separate = False
    if external and separate:
        raise ValueError("External capture requires a local file manifest")
    policy = files.input_sync if upload else files.output_sync
    if directory is not None:
        directory = normalized_local_path(directory)
    remote = separate and not upload
    if remote and outputs.declarations is None:
        raise ValueError("Remote collection requires declarations or a frozen download plan")
    primary = files.input.local_path if upload and separate and files.input is not None else None

    declarations = []
    if upload or external:
        declarations.extend(("input", entry, not entry.optional) for entry in files.inputs)
    if not upload:
        streams = set(outputs.stream_paths())
        declarations.extend(("output", entry.with_availability(*local_stream_decision)
            if not separate and local_stream_decision is not None and entry.local_path in streams else entry,
            require_outputs and not entry.optional and (not separate or policy != FileSyncPolicy.NEVER))
            for entry in outputs.entries)
    declarations.extend(("cache", entry, False) for entry in outputs.caches if not upload or entry.local_path is not None)
    local_only = [item for item in declarations if remote and item[1].remote_path is None
                  and item[1].local_path is not None and item[1].availability_state == "available"]
    if local_only:
        declarations = [item for item in declarations if item not in local_only]
    manifest, diagnostics, _ = discover(target, files, declarations, remote=remote, upload=upload,
        separate=separate, strict=upload or external, digest_regular=digest_regular_files, primary=primary,
        membership_only=membership_only,
        require_inputs=upload and not target.is_local and (not separate or policy != FileSyncPolicy.NEVER),
        versions={normalized_local_path(p): v for p, v in (versions or {}).items()},
        excluded={normalized_local_path(p) for p in excluded}, sync=sync and not separate, directory=directory)
    pending = {}
    if separate:
        # Discovery returns a new manifest; the source remains unchanged.
        manifest, destination_errors, pending = discover(target, files, declarations,
            remote=not remote, upload=upload, separate=True, source=manifest,
            retain=upload, digest_regular=digest_regular_files, primary=primary, strict=upload,
            failed_declarations=(*outputs.failed_declarations, *diagnostics), sync=sync, directory=directory)
        diagnostics += destination_errors
    if local_only:
        local_manifest, local_errors, _ = discover(target, files, local_only, remote=False,
            digest_regular=digest_regular_files, sync=sync, directory=directory)
        manifest.extend(local_manifest)
        diagnostics += local_errors
    groups = {role: {} for role in ("input", "output", "cache")}
    for role, entry in manifest:
        key = entry.remote_path if upload and mapping is not None else entry.local_path if entry.local_path is not None else (None, entry.remote_path)
        if key in groups[role]:
            raise ValueError("Conflicting concrete member identity")
        groups[role][key] = entry
    members = groups["input"] if upload else groups["output"] | groups["cache"]
    if sync and (not separate or not upload):
        _sync_available(members, mapping, strict=upload)
        if external:
            _sync_available(groups["input"], mapping, strict=True)
    if upload and separate:
        if error := transfer_files(target, mapping, pending, members, upload=True,
                                   overwrite=policy != FileSyncPolicy.MISSING, sync=False):
            raise error
    if upload:
        return replace(files, input_declarations=None, input_members=tuple(
            entry for entry in members.values() if entry.availability_state != "skipped"))
    if external:
        files = replace(files, input_declarations=None, input_members=tuple(groups["input"].values()))
    existing_keys = (entry.local_path if entry.local_path is not None else (None, entry.remote_path)
                     for entry in outputs.entries)
    output_keys = dict.fromkeys(key for key in existing_keys if key in groups["output"])
    return files.with_outputs(replace(outputs, declarations=None,
        members=tuple(members[key] for key in (output_keys | groups["output"])),
        caches=tuple(members[key] for key in groups["cache"]),
        failed_declarations=tuple(dict.fromkeys((*outputs.failed_declarations, *diagnostics))),
        captured_at=None if membership_only else datetime.now(timezone.utc).isoformat(),
        pending_downloads=tuple(pending.items())))


def _mark_members(members, names, state, message=None, *, version=...):
    for name in names:
        entry = members[name]
        members[name] = replace(entry, availability_state=state, availability_message=message,
                                version=entry.version if version is ... else version)


def transfer_files(target, mapping, pending, members, *, overwrite, upload=False, sync=True):
    """Execute selected concrete transfers in either direction."""
    if not pending:
        return None
    batches = {True: [], False: []}
    error = None
    try:
        for path, names in pending.items():
            if not all(members[name].availability_state == "available" for name in names):
                batches[not upload and not members[names[0]].cache_only and sync].append(path)
        for durable, batch in batches.items():
            if batch:
                transfer_selected_files(target, mapping, pending, members, selected=batch, upload=upload,
                    overwrite=overwrite,
                    mark=partial(_mark_members, members), sync=durable)
    except BaseException as exc:
        error = exc
    if upload:
        return error

    if error is None:
        for path, names in tuple(pending.items()):
            if members[names[0]].cache_only:
                del pending[path]
    acquired = [path for path, names in pending.items()
                if all(members[name].availability_state == "available" for name in names)]
    try:
        failures = dict(member_directory_errors(((path, members[names[0]].kind) for path in acquired
            if not members[(names := pending[path])[0]].cache_only), root=mapping.local_root)) if sync else {}
        for path in acquired:
            if not members[pending[path][0]].cache_only and (failure := ancestor_error(path, failures)):
                error = error or failure
            else:
                del pending[path]
    except BaseException as exc:
        error = error or exc
    return error


def collect_results(target, files, *, require_outputs=True, local_stream_decision=None,
                    sync=True, digest_regular_files=True, checkpoint=None, directory=None):
    """Collect and deliver results; recovery starts at the frozen selection."""
    if files.outputs.captured_at is None:
        try:
            files = collect_files(target, files, require_outputs=require_outputs,
                                  local_stream_decision=local_stream_decision, sync=sync,
                                  digest_regular_files=digest_regular_files, directory=directory)
        except Exception as exc:
            return files, exc
        if checkpoint is not None and files.outputs.pending_downloads:
            files = checkpoint(files)
    outputs = files.outputs
    if not outputs.pending_downloads:
        return files, None
    pending = dict(outputs.pending_downloads)
    members = {entry.local_path: entry for entry in (*outputs.members, *outputs.caches) if entry.local_path is not None}
    try:
        validate_collection(target, files)
    except Exception as exc:
        return files, exc
    error = transfer_files(target, files.mapping, pending, members,
                           overwrite=files.output_sync != FileSyncPolicy.MISSING, sync=sync)
    return files.with_outputs(outputs.publish_results(lambda entry: members.get(entry.local_path, entry),
                                                       downloads=tuple(pending.items()))), error
