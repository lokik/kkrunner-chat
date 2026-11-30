"""Client-side staging and terminal result-file synchronization.

This session works on file declarations and materialized paths. It borrows
application handles for staging but never owns their lifetime.
"""

from __future__ import annotations

import os
import stat
from dataclasses import replace
from functools import cache, partial
from pathlib import Path, PurePosixPath

from kkrunner.client.execution_request import require_named_files, target_request
from kkrunner.files import transport as file_transport
from kkrunner.files.manifest import (
    FileEntry,
    FileSyncPolicy,
)
from kkrunner.files.paths import directory_entry_path, rooted_literal_pattern
from kkrunner.files.queries import (
    checked_files, discover_members, ensure_directories, local_file_signature, query_files,
)
from kkrunner.files.versions import FileVersion, FileVersionCaptureError, file_digest
from kkrunner.runs.base import RunState, SubmissionNotStarted
from kkrunner.targets.contracts import Operation


class FileSession:
    """Work with the mapped files of one staging or collection operation."""

    def __init__(self, context, files, directory):
        self.context = context
        self._files = files
        self._directory = directory

    @property
    def files(self):
        return self._files

    @property
    def is_local(self):
        return self.context.target.is_local

    @property
    def files_are_local(self):
        return not self.context.transfers_files

    async def _resolve_inputs(self, manifest):
        """Freeze input and cache members once, after preprocessing.

        The ordered mapping is keyed by execution pathname. Requiredness
        is combined across overlapping declarations. Declaration syntax no
        longer determines delivery grouping.
        """
        def pathname(entry):
            return entry.local_path if self.is_local else entry.remote_path

        declarations = [
            (role, entry, entry.kind)
            for role, entries in (
                ("input", (manifest.input, manifest.stdin, *manifest.inputs)),
                ("cache", () if self.is_local else manifest.caches),
            )
            for entry in entries if entry is not None
        ]
        separate = self.context.transfers_files
        policy = self.context.input_files
        remote_root = None if self.is_local else manifest.mapping.remote_root
        patterns = {}
        local_requests, remote_requests = {}, {}
        for _, entry, syntax in declarations:
            if syntax == "pattern":
                key = pathname(entry)
                if key not in patterns:
                    patterns[key] = (entry.local_path if self.is_local else
                                     os.fspath(self.context._unmap_path(key, remote_root)), syntax)
                local_requests[patterns[key]] = None
            elif syntax == "tree":
                if not separate or policy != FileSyncPolicy.NEVER:
                    local_requests[entry.local_path, syntax] = None
                if separate:
                    remote_requests[entry.remote_path, syntax] = None
        local = dict(zip(local_requests, discover_members(
            local_requests, root=None if self.is_local else self.context.local_root,
            reject_file_aliases=not self.is_local,
        ))) if local_requests else {}
        remote = dict(zip(remote_requests, await self.context.target.call(
            Operation.standalone(discover_members), list(remote_requests), root=remote_root,
        ))) if remote_requests else {}

        @cache
        def map_target(path):
            return str(PurePosixPath(remote_root).joinpath(
                *Path(path).relative_to(self.context.local_root).parts,
            ))

        map_other = None if self.is_local else map_target
        map_source = partial(self.context._unmap_path, remote_root=remote_root)

        plan = {}
        input_targets = set()
        for role, entry, syntax in declarations:
            required = role == "input" and (
                entry is manifest.input or entry is manifest.stdin or not entry.optional
            )
            if syntax in ("file", "directory"):
                members = {pathname(entry): entry}
                local_paths, remote_paths = (), ()
            else:
                request = patterns[pathname(entry)] if syntax == "pattern" else (entry.local_path, syntax)
                local_members = local.get(request, ())
                remote_members = remote.get((entry.remote_path, syntax), ())
                if required and not self.is_local and (not separate or policy != FileSyncPolicy.NEVER):
                    if syntax == "tree" and (
                            not (local_members or remote_members)
                            or policy == FileSyncPolicy.ALWAYS and not local_members):
                        raise FileNotFoundError(f"Required input directory does not exist: {entry.local_path}")
                    if syntax == "pattern" and not local_members:
                        raise FileNotFoundError(f"Local input pattern did not match any files: {entry.local_path}")

                members = {}
                local_paths, remote_paths = set(), set()
                for observed, on_target, paths in (
                    (local_members, False, local_paths), (remote_members, True, remote_paths),
                ):
                    for observed_path, kind in observed:
                        member = entry.discovered_member(
                            observed_path, kind, remote=on_target,
                            map_other=map_source if on_target else map_other,
                        )
                        path = pathname(member)
                        first = members.setdefault(path, member)
                        if first.local_path != member.local_path or first.kind != member.kind:
                            raise ValueError(f"Conflicting input member kinds or paths: {path}")
                        paths.add(path)
            for path, member in members.items():
                # Destination-only directory members survive ALWAYS as well.
                member_required = required and not (
                    separate and policy == FileSyncPolicy.ALWAYS
                    and path in remote_paths and path not in local_paths
                )
                if role == "input":
                    input_targets.add(path)
                previous = plan.get(path)
                if previous is not None:
                    if previous.local_path != member.local_path or previous.kind != member.kind:
                        raise ValueError(f"Input target collision: {path}")
                    member_required = member_required or not previous.optional
                    member = replace(previous, write=previous.write or member.write)
                plan[path] = replace(member, optional=not member_required)
        if not separate:
            # Discovery already observed local wildcard members. Select
            # named paths here as well; no later staging decision is needed
            # for a filesystem shared with the execution target.
            observed = {path for (_, syntax), members in local.items()
                        if self.is_local and syntax == "pattern" for path, _ in members}
            for target, entry in tuple(plan.items()):
                exists = os.path.isdir if entry.kind == "directory" else os.path.isfile
                if entry.local_path in observed or (
                        entry.local_path is not None and exists(entry.local_path)):
                    continue
                if not entry.optional and not self.is_local:
                    raise FileNotFoundError(f"Shared input {entry.kind} does not exist: {entry.local_path}")
                del plan[target]
        return plan, input_targets.intersection(plan)

    def _input_digest_targets(self, plan, input_targets, digest_inputs):
        # The named main input is also part of the immediate ExecutionOutcome.
        # Its target contents must match the local copy even without history.
        primary = self._files.input
        return {target for target, entry in plan.items() if target in input_targets
                and entry.kind == "file" and (digest_inputs or (
                    primary is not None and (primary.local_path == entry.local_path or
                        primary.kind in ("tree", "directory") and Path(entry.local_path).is_relative_to(primary.local_path))
                ))}

    async def _stage_inputs(self, plan, remote_root, digest_targets):
        """Materialize concrete paths in place and return observed digests."""
        if self.context.input_files == FileSyncPolicy.NEVER:
            return {}

        directories = [target for target, entry in plan.items() if entry.kind == "directory"]
        if directories:
            await self.context.target.call(Operation.standalone(ensure_directories), directories, root=remote_root)
        regular = {target: entry for target, entry in plan.items() if entry.kind == "file"}
        if not regular:
            return {}
        missing, digests = await self._stage_regular_inputs(regular, remote_root, digest_targets)
        for target in missing:
            del plan[target]
        return digests

    async def _stage_regular_inputs(self, group, remote_root, digest_targets):
        """Compare and transfer one group of already resolved regular files."""
        policy = self.context.input_files
        transport = self.context.target
        local_values = {}
        paths = []
        conditional = {}
        for target, entry in group.items():
            # MISSING does not need to observe a source until the target
            # is known to be absent.
            value = None if policy == FileSyncPolicy.MISSING else local_file_signature(entry.local_path)
            local_values[target] = value
            if policy == FileSyncPolicy.ALWAYS:
                if value is not None:
                    continue
                if not entry.optional:
                    raise FileNotFoundError(f"Local input file does not exist: {entry.local_path}")
            # CHANGED can decide from unequal lengths without reading the
            # old remote bytes. A remote-only input needs a digest only
            # when history or the immediate outcome consumes its identity.
            paths.append(target)
            if policy == FileSyncPolicy.CHANGED and value is not None:
                conditional[target] = value[0]
            elif target in digest_targets:
                conditional[target] = None

        remote_files = {}
        if paths:
            digest = conditional
            if policy != FileSyncPolicy.CHANGED:
                digest = len(conditional) == len(paths)
                if conditional and not digest:
                    digest = conditional
            observed = await file_transport.query_target_files(transport, paths, digest=digest)
            remote_files = {
                item["path"]: item for item in observed
                if item["status"] == "ok" and item["type"] == "file"
            }

        uploads, missing, digests = [], [], {}
        for target, entry in group.items():
            source = entry.local_path
            remote = remote_files.get(target)
            if policy == FileSyncPolicy.MISSING:
                if remote is not None:
                    if "digest" in remote:
                        digests[target] = remote["digest"]
                    continue
                local_value = local_file_signature(source)
            else:
                local_value = local_values[target]
            if policy == FileSyncPolicy.CHANGED and local_value is not None and remote is not None:
                if local_value[0] != remote["size"]:
                    # A local rewrite during the query can invalidate the size
                    # decision. Only this race needs a second remote observation.
                    local_value = local_file_signature(source)
                if local_value is not None and local_value[0] == remote["size"]:
                    if "digest" not in remote:
                        observed, = await file_transport.query_target_files(transport, [target], digest=True)
                        remote = (observed if observed["status"] == "ok"
                                  and observed["type"] == "file" else None)
                    if remote is not None and local_value[0] == remote["size"]:
                        local_value = file_digest(source, missing_ok=True)
                # Otherwise unequal sizes already prove distinct contents.
                # If the local file disappeared, final input capture obtains
                # any still-needed digest of the retained remote file.
            remote_value = None if remote is None else remote.get("digest", True)
            if local_value is None and remote_value is None:
                if not entry.optional:
                    raise FileNotFoundError(f"Input file exists neither locally nor remotely: {source}")
                missing.append(target)
                continue
            if policy.should_transfer(local_value, remote_value):
                # Exact declarations may use a local alias. The mapped
                # root and the archive transfer still confine its source.
                uploads.append((os.path.realpath(source), target))
            elif remote is not None and "digest" in remote:
                digests[target] = remote["digest"]

        if uploads:
            received = await file_transport.put_files(
                transport, uploads, source_directory=self.context.local_root,
                destination_directory=remote_root,
                digest=[target for _, target in uploads if target in digest_targets],
            )
            digests.update((target, digest) for target, digest in received.items()
                           if target in group and digest is not None)
        return missing, digests

    async def _cache_observations(self, manifest, plan, observation_paths, digest_paths, digests):
        """Capture cache metadata and remaining input digests in one observation."""
        exact, patterns = [], []
        remote_root = manifest.mapping.remote_root
        trees = set()
        for entry in manifest.caches:
            (patterns if manifest.is_pattern(entry) else exact).append(entry.remote_path)
            if entry.kind == "tree":
                trees.add(PurePosixPath(entry.remote_path))

        tree_members = {target: entry.kind for target, entry in plan.items()
                        if any(
                            PurePosixPath(target).is_relative_to(tree) for tree in trees
                        )}
        cache_sources = dict.fromkeys((*patterns, *(rooted_literal_pattern(path, remote_root)
                                      for path in (*exact, *tree_members))))
        sources = dict.fromkeys((*cache_sources, *(rooted_literal_pattern(path, remote_root)
                                                 for path in observation_paths)))
        observations = await self.context.target.call(
            Operation.standalone(query_files), list(sources), root=remote_root,
            grouped=bool(observation_paths), digest=dict.fromkeys(digest_paths) if digest_paths else False,
        )
        present = set()
        if observation_paths:
            cache_entries = {}
            for source, entries in observations.items():
                for item in checked_files(entries):
                    path = item["path"]
                    if item["status"] == "ok" and item["type"] == "file":
                        present.add(path)
                    if "digest" in item:
                        digests[path] = item["digest"]
                    if source in cache_sources:
                        cache_entries[path] = item
            entries = cache_entries.values()
        else:
            entries = checked_files(observations)
        signatures = {}
        for item in entries:
            if item["status"] != "ok":
                continue
            path = item["path"]
            if item["type"] == "file":
                signatures[path] = tuple(item["fingerprint"])
            elif item["type"] == "directory" and tree_members.get(path) == "directory":
                signatures[path] = ("directory",)
        return set(exact), signatures, present

    def _remote_result_entries(self):
        """Group transferable declarations, excluding remote-only cache observations."""
        for kind, entries in self._files.result_entry_groups():
            yield kind, tuple(entry for entry in entries if entry.collect
                              and entry.local_path is not None and entry.remote_path is not None)

    @staticmethod
    def _published_locally(entry):
        """A previous collection already published this concrete file."""
        return entry.availability_state == "available" and (
            os.path.isdir(entry.local_path) if entry.kind == "directory"
            else os.path.isfile(entry.local_path)
        )

    async def _observe_regular_results(self, entries, *, kind, mark):
        """Observe selected concrete paths, hashing only possible local matches."""
        policy = self.context.output_files
        transport = self.context.target
        candidates = {}
        for entry in entries:
            local = entry.local_path
            if (policy == FileSyncPolicy.NEVER and not os.path.exists(local)
                    or kind == "cache" and policy == FileSyncPolicy.MISSING
                    and local_file_signature(local) is not None):
                mark(local, "skipped")
                continue
            candidates[entry.remote_path] = local
        if not candidates:
            return {}, {}

        compare = (kind == "output" or policy == FileSyncPolicy.NEVER) and policy != FileSyncPolicy.ALWAYS

        def local_stat(path):
            try:
                return os.stat(path)
            except (FileNotFoundError, NotADirectoryError):
                return None

        digest = {}
        if compare:
            for remote, local in candidates.items():
                info = local_stat(local)
                if info is not None:
                    digest[remote] = info.st_size if stat.S_ISREG(info.st_mode) else None

        observed = {item["path"]: item for item in
                    await file_transport.query_target_files(transport, list(candidates), digest=digest or False)}
        local_info = {}
        if compare:
            while True:
                # A local copy can appear or change size during a query.
                # Refresh the local observation and hash only new matches.
                local_info = {
                    remote: local_stat(local) for remote, local in candidates.items()
                    if observed[remote]["status"] == "ok" and observed[remote]["type"] == "file"
                }
                needed = [
                    remote for remote, info in local_info.items()
                    if info is not None and "digest" not in observed[remote]
                    and (not stat.S_ISREG(info.st_mode) or info.st_size == observed[remote]["size"])
                ]
                if not needed:
                    break
                observed.update((item["path"], item) for item in
                                await file_transport.query_target_files(transport, needed, digest=True))
        return observed, local_info

    async def _collect_regular_files(self, candidates, observed, local_info, *,
                                     kind, mark, digest_regular_files=True):
        """Synchronize observed regular files without interpreting declarations."""
        transport = self.context.target
        compare = kind == "output" or self.context.output_files == FileSyncPolicy.NEVER

        downloads = []
        for entry in candidates:
            local, remote = entry.local_path, entry.remote_path
            item = observed.get(remote)
            if item is None:
                continue
            version = None
            if compare:
                transfer, version = self._output_file_action(
                    local, item, info=local_info.get(remote),
                )
                available = transfer or version is not None
            else:
                signature = (tuple(item["fingerprint"])
                             if item["status"] == "ok" and item["type"] == "file" else None)
                available = transfer = signature is not None and signature != entry.remote_baseline
            if transfer:
                downloads.append((remote, local))
            else:
                mark(local, "available" if available else "skipped",
                     version=version if kind == "output" else None)

        if not downloads:
            return
        root = self._files.mapping.remote_root
        # Preserve the explicit destination's parent alias semantics while
        # publishing only within the established local mapping root.
        destinations = {local: directory_entry_path(local) for _, local in downloads}
        received = {}
        try:
            await file_transport.get_files(
                transport, [(remote, destinations[local]) for remote, local in downloads],
                source_directory=root, destination_directory=self.context.local_root,
                published=received, digest=kind == "output" and digest_regular_files,
            )
        finally:
            # Even a failed batch may have published verified files.
            # Never infer success from a destination's mere existence.
            for _, local in downloads:
                version = received.get(destinations[local])
                if version is not None:
                    mark(local, "available", version=version if kind == "output" else None)
        if received.keys() != set(destinations.values()):
            raise OSError("Incomplete result publication receipt")

    async def _collect_remote_results(self, required, *, digest_regular_files=True):
        """Observe and transfer concrete results once per role."""
        required = required and self.context.output_files != FileSyncPolicy.NEVER
        manifest = self._files
        progress = {path: {"version": version}
                    for path, version in manifest.normalized_output_versions().items()}

        def mark(local, state, message=None, *, version=None):
            if version is not None:
                path = os.path.abspath(local)
                evidence = progress.setdefault(path, {})
                previous = evidence.get("version")
                if previous is not None:
                    unchanged = (previous.digest == version.digest if previous.digest is not None
                                 else previous.fingerprint is not None and previous.fingerprint == version.fingerprint)
                    if not unchanged:
                        raise FileVersionCaptureError(f"Published output changed before capture: {path}")
                evidence["version"] = replace(version, path=local)
            progress.setdefault(local, {})["availability"] = (state, message)

        try:
            for kind, entries in self._remote_result_entries():
                # The committed result set contains only concrete paths.
                candidates = {}
                for entry in entries:
                    if entry.availability_state == "skipped" or self._published_locally(entry):
                        continue
                    if entry.remote_path in candidates:
                        continue
                    candidates[entry.remote_path] = entry
                    mark(entry.local_path, "pending")

                regular = [member for member in candidates.values() if member.kind == "file"]
                directories = [member for member in candidates.values() if member.kind == "directory"]
                observed, local_info = await self._observe_regular_results(
                    regular, kind=kind, mark=mark,
                )
                if required and kind == "output":
                    failures = []
                    for entry in regular:
                        item = observed.get(entry.remote_path)
                        if (not entry.optional and item is not None
                                and (item["status"] != "ok" or item["type"] != "file")):
                            error = f"Declared remote output file was not created or disappeared: {entry.remote_path}"
                            mark(entry.local_path, "failed", error)
                            failures.append(error)
                    if failures:
                        raise FileNotFoundError(failures[0])

                paths = [member.local_path for member in directories]
                if paths:
                    create = self.context.output_files != FileSyncPolicy.NEVER
                    if create and kind == "cache":
                        create = [member.local_path for member in directories
                                  if member.remote_baseline != ("directory",)]
                    ensure_directories(paths, root=self.context.local_root, create=create)
                await self._collect_regular_files(
                    regular, observed, local_info, kind=kind,
                    mark=mark, digest_regular_files=digest_regular_files,
                )
                if paths:
                    for path, present in ensure_directories(
                            paths, root=self.context.local_root, create=False).items():
                        mark(path, "available" if present else "skipped")
        finally:
            def publish(entry, *, output=False):
                if entry is None or entry.local_path is None:
                    return entry
                state, message = progress.get(entry.local_path, {}).get(
                    "availability", (entry.availability_state, entry.availability_message),
                )
                version = entry.version
                if output and entry.collect and entry.kind == "file":
                    version = progress.get(os.path.abspath(entry.local_path), {}).get("version")
                if (state, message) == (entry.availability_state, entry.availability_message) and version is entry.version:
                    return entry
                return replace(entry, availability_state=state, availability_message=message, version=version)

            # Preserve declaration roles and exact availability paths; only
            # collected regular outputs own the normalized content evidence.
            self._files = replace(
                manifest, stdout=publish(manifest.stdout, output=True),
                stderr=publish(manifest.stderr, output=True),
                outputs=tuple(publish(entry, output=True) if entry.collect else entry
                              for entry in manifest.outputs),
                caches=tuple(publish(entry) for entry in manifest.caches),
            )

    def _output_file_action(self, local, entry, *, info):
        """Return whether to transfer and the identity of a matching retained file."""
        if entry["status"] != "ok" or entry["type"] != "file":
            return False, None
        policy = self.context.output_files
        source, destination = entry["size"], None
        version = None
        if policy != FileSyncPolicy.ALWAYS and info is not None:
            destination = info.st_size
            # Unequal lengths are already sufficient comparison evidence.
            if not stat.S_ISREG(info.st_mode) or source == destination:
                source = entry["digest"]
                try:
                    version = FileVersion.capture(local, require_digest=True)
                except FileNotFoundError:
                    pass
                destination = None if version is None else version.digest
        transfer = policy.should_transfer(source, destination)
        # A retained but different local copy is not this calculation's output.
        return transfer, version if not transfer and source == destination else None

    async def _capture_staged_files(self, manifest, plan, input_targets, digest_targets, digests, *,
                                    sync, digest_inputs=True):
        """Publish concrete input members separately from their declarations."""
        inputs = {target: entry for target, entry in plan.items() if target in input_targets}
        caches = manifest.caches
        if not self.context.transfers_files:
            from kkrunner.files.availability import snapshot_paths

            versions = snapshot_paths(
                {os.path.abspath(entry.local_path) for entry in inputs.values() if entry.kind == "file"},
                sync=sync, digest_regular_files=digest_inputs,
            )
        else:
            capture_caches = bool(caches) and self.context.output_files != FileSyncPolicy.NEVER
            digest_paths = [target for target in inputs if target in digest_targets and target not in digests]
            # NEVER suppresses transfer, not observation of the materialized
            # set. A named input may be absent without blocking execution.
            verify = self.context.input_files == FileSyncPolicy.NEVER
            observation_paths = ([target for target, entry in inputs.items() if entry.kind == "file"]
                                 if verify else digest_paths)
            if capture_caches:
                exact, signatures, present = await self._cache_observations(
                    manifest, plan, observation_paths, digest_paths, digests,
                )
                caches = (
                    *(replace(entry, remote_baseline=signatures.get(entry.remote_path))
                      if entry.remote_path in exact and entry.kind != "pattern" else entry
                      for entry in caches),
                    *(FileEntry(remote_path=remote, remote_baseline=before,
                                kind="directory" if before == ("directory",) else "file")
                      for remote, before in signatures.items() if remote not in exact),
                )
            elif observation_paths:
                digest = (True if len(digest_paths) == len(observation_paths)
                          else dict.fromkeys(digest_paths) if digest_paths else False)
                observed = await file_transport.query_target_files(
                    self.context.target, observation_paths, digest=digest,
                )
                present = {item["path"] for item in observed
                           if item["status"] == "ok" and item["type"] == "file"}
                digests.update((item["path"], item["digest"]) for item in observed if "digest" in item)
            else:
                present = set()
            if verify:
                for target in observation_paths:
                    if target not in present:
                        del inputs[target]
                        del plan[target]
            versions = tuple(
                FileVersion(entry.local_path, fingerprint=None, digest=digests[target])
                for target, entry in inputs.items() if entry.kind == "file" and target in digests
            )

        # Every member is literal, including names with glob metacharacters
        # and directory roots. Keep declarations untouched for reservations.
        captured = {os.path.abspath(version.path): version for version in versions}
        members = tuple(replace(entry, availability_state="available",
                                availability_message=None,
                                version=captured.get(os.path.abspath(entry.local_path))
                                if entry.local_path is not None else None)
                        for entry in inputs.values())
        return replace(manifest, input_members=members, caches=caches)

    def _flush_declared_handles(self, spec):
        """Use live descriptors only after the caller has reserved their paths."""
        seen = set()
        for value in (spec.input_file, spec.stdin, spec.output_file,
                      spec.error_file, *spec.input_files, *spec.output_files,
                      *spec.cache_files):
            if value is None or isinstance(value, (str, bytes, os.PathLike, int)) or id(value) in seen:
                continue
            seen.add(id(value))
            value.flush()

    @classmethod
    def from_attachment(cls, target, execution, files):
        """Restore file declarations and their mapping without target I/O."""
        from kkrunner.client.file_context import FileContext
        if not target.is_local:
            if execution.directory.remote is None:
                raise ValueError("Remote run lacks working directory")
            if files.mapping is None and files.result_files:
                raise ValueError("Remote result collection requires a committed file mapping")
        directory = execution.directory
        if target.is_local and directory.remote is not None:
            directory = replace(directory, remote=None)
        return cls(FileContext(target, files.mapping), files, directory)

    @property
    def working_directory(self):
        return self._directory

    async def submission_footprint_async(self):
        """Resolve names once, without creating or transferring files."""
        if not self.is_local and self._directory.remote is None:
            self._files, self._directory = await self.context.map_footprint(
                self._files, self._directory,
            )
        return self.working_directory, self._files

    async def prepare_submission_async(self, *, spec, allow_live_streams=False, sync=True, digest_inputs=True):
        """Stage the declared inputs and prepare a native request for this submission."""
        # The caller has reserved the paths and owns the output handles.
        try:
            directory, manifest = await self.submission_footprint_async()
            if self.is_local:
                require_named_files(spec, manifest, allow_live_streams=allow_live_streams)
            elif (manifest.stdout is not None and manifest.stderr is not None
                    and manifest.stdout.local_path == manifest.stderr.local_path):
                raise ValueError("Remote stdout and stderr must have distinct output files")
            self._flush_declared_handles(spec)
            if not self.is_local:
                await self.context.target.run(("mkdir", "-p", "--", directory.target))

            plan, input_targets = await self._resolve_inputs(manifest)
            remote_root = None if self.is_local else manifest.mapping.remote_root
            digest_targets = self._input_digest_targets(plan, input_targets, digest_inputs)
            digests = await self._stage_inputs(plan, remote_root, digest_targets)
            captured = await self._capture_staged_files(
                manifest, plan, input_targets, digest_targets, digests,
                sync=sync, digest_inputs=digest_inputs,
            )
            request = target_request(
                spec, directory, manifest,
                staged_paths={target: entry.local_path for target, entry in plan.items()},
                allow_live_streams=allow_live_streams,
            )
            self._files = captured
            return request
        except Exception as exc:
            # Preserve local validation errors; remote preparation reports
            # failure before a native calculation has been launched.
            if self.is_local and not isinstance(exc, OSError):
                raise
            raise SubmissionNotStarted(str(exc)) from exc

    def _check_finalization(self, status):
        from kkrunner.execution import NO_EXECUTION_FAILURES

        if (not status.state.is_terminal or status.output_pending or status.file_error is not None
                or status.failure_phase in NO_EXECUTION_FAILURES or self._files.captured_at is not None):
            raise RuntimeError("File finalization requires confirmed uncaptured producer output")

    async def discover_async(self, status):
        """Resolve the result set before the owner commits its collection phase."""
        self._check_finalization(status)
        required = status.state == RunState.FINISHED and status.return_code == 0
        try:
            if self.files_are_local:
                from kkrunner.files.availability import local_manifest
                self._files = local_manifest(self._files, status)
            else:
                manifest = self._files
                from kkrunner.files.availability import record_result_patterns, result_discovery_plan

                _, patterns, requests = result_discovery_plan(manifest, remote=True)
                if requests:
                    root = manifest.mapping.remote_root
                    discovered = dict(zip(requests, await self.context.target.call(
                        Operation.standalone(discover_members), requests, root=root,
                    )))
                    self._files = record_result_patterns(
                        manifest, ((role, entry, discovered[request])
                                   for role, entry, request in patterns),
                        remote_to_local=lambda path: self.context._unmap_path(path, root),
                        require_outputs=required and self.context.output_files != FileSyncPolicy.NEVER,
                    )
            if failures := self._files.failed_files:
                raise FileNotFoundError(failures[0].availability_message or "File discovery failed")
        except Exception as exc:
            self._files = self._files.fail_pending_files(str(exc))
            raise
        return self._files

    async def finalize_async(self, status, *, sync=True, digest_regular_files=True):
        """Collect the previously selected files; never expand declarations."""
        self._check_finalization(status)
        if not self.files_are_local and any(
                entry.kind in ("pattern", "tree")
                for _, entries in self._remote_result_entries() for entry in entries):
            raise ValueError("File collection requires a concrete result manifest")
        try:
            required = status.state == RunState.FINISHED and status.return_code == 0
            if not self.files_are_local:
                await self._collect_remote_results(required, digest_regular_files=digest_regular_files)
                self._files = self._files.skip_pending_files()
            if failures := self._files.failed_files:
                error = FileNotFoundError if self.files_are_local else OSError
                raise error(failures[0].availability_message or "File collection failed")
            from kkrunner.files.availability import snapshot_result_files

            self._files = snapshot_result_files(
                self._files, sync=sync, digest_regular_files=digest_regular_files,
            )
            return self._files
        except Exception as exc:
            self._files = self._files.fail_pending_files(str(exc))
            raise


