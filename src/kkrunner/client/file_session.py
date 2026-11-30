"""Client-side staging and terminal result-file synchronization.

This session never submits, observes, waits for, or cancels a backend job. A
Run owns the session and invokes it before and after a distinct Job.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass, replace

from pathlib import Path, PurePosixPath

from kkrunner.client.execution_request import target_request
from kkrunner.files import transport as file_transport
from kkrunner.files.manifest import (
    CacheEntry,
    FileEntry,
    FileSyncPolicy,
)
from kkrunner.files.paths import directory_entry_path, file_path, rooted_literal_pattern
from kkrunner.files.queries import (
    checked_files, discover_members, ensure_directories, local_file_signature, query_files,
)
from kkrunner.files.streams import _close_distinct
from kkrunner.files.versions import FileVersion, FileVersionCaptureError, file_digest
from kkrunner.runs.base import RunState, SubmissionNotStarted
from kkrunner.targets.contracts import Operation


@dataclass
class _StagedInput:
    """One concrete target path, its declaration and its staging receipt."""

    entry: FileEntry
    required: bool
    is_input: bool
    selected: bool = False
    digest: str | None = None


class FileSession:
    """Own mapped files and local streams for exactly one client Run."""

    def __init__(self, context, files, directory):
        self.context = context
        self._files = files
        self._directory = directory
        self._streams = None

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
            (role, entry, manifest.discovery_kind(entry))
            for role, entries in (
                ("input", (manifest.input, manifest.stdin, *manifest.inputs)),
                ("cache", () if self.is_local else manifest.cache_entries),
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
            elif syntax == "directory":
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

        plan = {}
        for role, entry, syntax in declarations:
            required = role == "input" and (
                entry is manifest.input or entry is manifest.stdin or not entry.optional
            )
            if entry.kind == "directory":
                local_members = local.get((entry.local_path, syntax), ())
                remote_members = remote.get((entry.remote_path, syntax), ())
                if required and not self.is_local and (
                        not (local_members or remote_members)
                        or policy == FileSyncPolicy.ALWAYS and not local_members):
                    raise FileNotFoundError(f"Required input directory does not exist: {entry.local_path}")
                members_by_name = {}
                remote_names, local_names = set(), set()
                for items, root, on_target in (
                    (local_members, entry.local_path, False),
                    (remote_members, entry.remote_path, True),
                ):
                    for path, kind in items:
                        relative = PurePosixPath(path).relative_to(root)
                        previous = members_by_name.setdefault(relative, kind)
                        if previous != kind:
                            raise ValueError(f"Conflicting input member kinds: {path}")
                        (remote_names if on_target else local_names).add(relative)
                members = tuple(replace(
                    entry, local_path=os.path.join(entry.local_path, *name.parts),
                    remote_path=None if self.is_local else str(PurePosixPath(entry.remote_path).joinpath(*name.parts)),
                    kind=kind, source_pattern=entry.local_path if name.parts else None,
                ) for name, kind in members_by_name.items())
            elif syntax == "pattern":
                members = tuple(replace(
                    entry, local_path=path,
                    remote_path=None if self.is_local else str(PurePosixPath(remote_root).joinpath(
                        *Path(path).relative_to(self.context.local_root).parts)),
                    availability_state="available" if self.is_local else entry.availability_state,
                    source_pattern=entry.local_path,
                ) for path, _ in local[patterns[pathname(entry)]])
                if not self.is_local and required and not members:
                    raise FileNotFoundError(f"Local input pattern did not match any files: {entry.local_path}")
            else:
                members = (entry,)
            for member in members:
                path = pathname(member)
                member_required = required
                selected = False
                if entry.kind == "directory":
                    relative = PurePosixPath(member.local_path).relative_to(entry.local_path)
                    selected = member.kind == "directory" and relative in remote_names
                    if separate and policy == FileSyncPolicy.ALWAYS and relative in remote_names:
                        # Destination-only members remain in the calculation namespace.
                        member_required = required and relative in local_names
                previous = plan.get(path)
                if previous is None:
                    plan[path] = _StagedInput(member, member_required, role == "input", selected=selected)
                    continue
                first = previous.entry
                if first.local_path != member.local_path or first.kind != member.kind:
                    raise ValueError(f"Input target collision: {path}")
                previous.required |= member_required
                previous.is_input |= role == "input"
                previous.selected |= selected
                if first.source_pattern is None and member.source_pattern is not None:
                    previous.entry = replace(first, source_pattern=member.source_pattern)
        return plan

    def _needs_input_digest(self, item, digest_inputs):
        # The named main input is also part of the immediate ExecutionOutcome.
        # Its target contents must match the local copy even without history.
        primary = self._files.input
        return item.is_input and (digest_inputs or (
            primary is not None and (primary.local_path == item.entry.local_path or
                primary.kind == "directory" and Path(item.entry.local_path).is_relative_to(primary.local_path))
        ))

    async def _stage_inputs(self, plan, remote_root, *, digest_inputs=True):
        """Apply one staging policy to all concrete input and cache files."""
        policy = self.context.input_files
        if policy == FileSyncPolicy.NEVER:
            for item in plan.values():
                entry, required = item.entry, item.required
                if not self.context.transfers_files:
                    # Local named inputs retain their existing missing-file
                    # contract; shared remote inputs require local presence.
                    if self.is_local and entry.availability_state == "available":
                        item.selected = True
                        continue
                    exists = os.path.isdir if entry.kind == "directory" else os.path.isfile
                    if entry.local_path is None or not exists(entry.local_path):
                        if required and not self.is_local:
                            raise FileNotFoundError(f"Shared input {entry.kind} does not exist: {entry.local_path}")
                        continue
                item.selected = True
            return

        directories = {target: item for target, item in plan.items() if item.entry.kind == "directory"}
        if directories:
            await self.context.target.call(Operation.standalone(ensure_directories), list(directories), root=remote_root)
            for item in directories.values():
                item.selected = True
        regular = {target: item for target, item in plan.items() if item.entry.kind == "file"}
        if regular:
            await self._stage_regular_inputs(regular, remote_root, digest_inputs=digest_inputs)

    async def _stage_regular_inputs(self, group, remote_root, *, digest_inputs=True):
        """Compare and transfer one group of already resolved regular files."""
        policy = self.context.input_files
        transport = self.context.target
        local_values = {}
        paths = []
        conditional = {}
        for target, item in group.items():
            entry, required = item.entry, item.required
            needs_digest = self._needs_input_digest(item, digest_inputs)
            # MISSING does not need to observe a source until the target
            # is known to be absent.
            value = None if policy == FileSyncPolicy.MISSING else local_file_signature(entry.local_path)
            local_values[target] = value
            if policy == FileSyncPolicy.ALWAYS:
                if value is not None:
                    continue
                if required:
                    raise FileNotFoundError(f"Local input file does not exist: {entry.local_path}")
            # CHANGED can decide from unequal lengths without reading the
            # old remote bytes. A remote-only input needs a digest only
            # when history or the immediate outcome consumes its identity.
            paths.append(target)
            if policy == FileSyncPolicy.CHANGED and value is not None:
                conditional[target] = value[0]
            elif needs_digest:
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

        uploads = []
        for target, item in group.items():
            entry, required = item.entry, item.required
            source = entry.local_path
            remote = remote_files.get(target)
            if policy == FileSyncPolicy.MISSING:
                if remote is not None:
                    item.digest = remote.get("digest")
                    item.selected = True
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
                if required:
                    raise FileNotFoundError(f"Input file exists neither locally nor remotely: {source}")
                continue
            if policy.should_transfer(local_value, remote_value):
                # Exact declarations may use a local alias. The mapped
                # root and the archive transfer still confine its source.
                uploads.append((os.path.realpath(source), target))
            else:
                item.digest = remote.get("digest") if remote is not None else None
            item.selected = True

        if uploads:
            received = await transport.put_files(
                uploads, source_directory=self.context.local_root,
                destination_directory=remote_root,
                digest=[target for _, target in uploads
                        if self._needs_input_digest(group[target], digest_inputs)],
            )
            for target, digest in received.items():
                if target in group:
                    group[target].digest = digest

    async def _cache_observations(self, manifest, plan, digest_paths):
        """Capture cache metadata and remaining input digests in one observation."""
        exact, patterns = [], []
        remote_root = manifest.mapping.remote_root
        trees = set()
        for cache in manifest.caches:
            entry = cache.file
            (patterns if manifest.is_pattern(entry) else exact).append(entry.remote_path)
            if entry.kind == "directory":
                trees.add(PurePosixPath(entry.remote_path))

        tree_members = {target: item.entry.kind for target, item in plan.items()
                        if item.selected and any(
                            PurePosixPath(target).is_relative_to(tree) for tree in trees
                        )}
        cache_sources = dict.fromkeys((*patterns, *(rooted_literal_pattern(path, remote_root)
                                      for path in (*exact, *tree_members))))
        sources = dict.fromkeys((*cache_sources, *(rooted_literal_pattern(path, remote_root)
                                                 for path in digest_paths)))
        observations = await self.context.target.call(
            Operation.standalone(query_files), list(sources), root=remote_root,
            grouped=bool(digest_paths), digest=dict.fromkeys(digest_paths) if digest_paths else False,
        )
        if digest_paths:
            cache_entries = {}
            for source, entries in observations.items():
                for item in checked_files(entries):
                    path = item["path"]
                    if "digest" in item:
                        plan[path].digest = item["digest"]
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
        return set(exact), signatures

    def _remote_result_entries(self):
        """Group transferable declarations, excluding remote-only cache observations."""
        for kind, entries in self._files.result_entry_groups():
            yield kind, tuple(entry for entry in entries if entry.collect
                              and entry.local_path is not None and entry.remote_path is not None)

    async def _resolve_result_patterns(self, required, on_resolved):
        """Freeze remote result declaration membership before any download."""
        state = self._files.remote_patterns_resolved
        if state is False:
            raise OSError(self._files.availability_message or "Remote pattern discovery failed")
        if state is True:
            return  # The collection plan validates all recorded members before I/O.
        patterns = [(kind, entry) for kind, entries in self._remote_result_entries()
                    for entry in entries if self._files.is_pattern(entry)
                    or entry.kind == "directory" and entry.source_pattern is None]
        if not patterns:
            return
        from kkrunner.files.availability import record_result_patterns

        manifest = self._files
        try:
            root = (manifest.mapping.remote_root if manifest.mapping is not None
                    else await self.context._resolved_remote_root())
            requests = list(dict.fromkeys(
                (entry.remote_path, manifest.discovery_kind(entry)) for _, entry in patterns
            ))
            discovered = dict(zip(requests, await self.context.target.call(
                Operation.standalone(discover_members), requests, root=root,
            )))
            observations = []
            for kind, declaration in patterns:
                pattern = declaration.remote_path
                syntax = manifest.discovery_kind(declaration)
                matches = discovered[pattern, syntax]
                if not matches and kind == "output" and required and not declaration.optional:
                    reason = ("pattern did not match any files" if syntax == "pattern" else
                              "directory did not exist")
                    raise FileNotFoundError(f"Declared remote output {reason}: {pattern}")
                observations.append((kind, declaration, matches))
            manifest = record_result_patterns(
                manifest, observations, remote_to_local=lambda path: self.context._unmap_path(path, root),
            )
        except Exception as exc:
            # Do not publish a partial expansion or perform any transfers.
            self._files = replace(self._files.fail_pending_files(str(exc)),
                                  remote_patterns_resolved=False)
            if on_resolved is not None:
                on_resolved(self._files)
            raise
        self._files = replace(manifest, remote_patterns_resolved=True)
        if on_resolved is not None:
            on_resolved(self._files)

    @staticmethod
    def _published_locally(entry):
        """A previous collection already published this concrete file."""
        return entry.availability_state == "available" and (
            os.path.isdir(entry.local_path) if entry.kind == "directory"
            else os.path.isfile(entry.local_path)
        )

    async def _observe_regular_results(self, entries, *, kind, changes):
        """Observe concrete candidates without interpreting their declarations."""
        policy = self.context.output_files
        transport = self.context.target
        candidates = []
        for entry in entries:
            local = entry.local_path
            if (policy == FileSyncPolicy.NEVER and not os.path.exists(local)
                    or kind == "cache" and policy == FileSyncPolicy.MISSING
                    and local_file_signature(local) is not None):
                changes[local] = ("skipped", None)
                continue
            candidates.append(entry)
            changes[local] = ("pending", None)

        compare = kind == "output" or policy == FileSyncPolicy.NEVER
        if compare:
            observed, local_info = await self._query_output_candidates(
                [(entry.local_path, entry.remote_path) for entry in candidates],
            )
        else:
            observed = await file_transport.query_target_files(
                transport,                 [entry.remote_path for entry in candidates],
            ) if candidates else ()
            local_info = {}
        return {item["path"]: item for item in observed}, local_info

    async def _collect_regular_files(self, candidates, observed, local_info, *,
                                     kind, before, changes, versions, digest_regular_files=True):
        """Synchronize observed regular files without interpreting declarations."""
        policy = self.context.output_files
        transport = self.context.target
        compare = kind == "output" or policy == FileSyncPolicy.NEVER

        def record_version(local, version):
            if kind != "output":
                return
            path = os.path.abspath(local)
            previous = versions.get(path)
            if previous is not None:
                unchanged = (previous.digest == version.digest if previous.digest is not None
                             else previous.fingerprint is not None and previous.fingerprint == version.fingerprint)
                if not unchanged:
                    raise FileVersionCaptureError(f"Published output changed before capture: {path}")
            versions[path] = replace(version, path=local)

        downloads = []
        for entry in candidates:
            local, remote = entry.local_path, entry.remote_path
            item = observed[remote]
            if compare:
                transfer, version = self._output_file_action(
                    local, item, info=local_info.get(remote),
                )
                available = transfer or version is not None
                if version is not None:
                    record_version(local, version)
            else:
                signature = (tuple(item["fingerprint"])
                             if item["status"] == "ok" and item["type"] == "file" else None)
                available = transfer = signature is not None and signature != before.get(remote)
            if transfer:
                downloads.append((remote, local))
            else:
                changes[local] = ("available" if available else "skipped", None)

        if not downloads:
            return
        root = (self._files.mapping.remote_root if self._files.mapping is not None
                else await self.context._resolved_remote_root())
        # Preserve the explicit destination's parent alias semantics while
        # publishing only within the established local mapping root.
        destinations = {local: directory_entry_path(local) for _, local in downloads}
        received = {}
        try:
            await transport.get_files(
                [(remote, destinations[local]) for remote, local in downloads],
                source_directory=root, destination_directory=self.context.local_root,
                published=received, digest=kind == "output" and digest_regular_files,
            )
        finally:
            # Even a failed batch may have published verified files.
            # Never infer success from a destination's mere existence.
            for _, local in downloads:
                version = received.get(destinations[local])
                if version is not None:
                    record_version(local, version)
                    changes[local] = ("available", None)
        if received.keys() != set(destinations.values()):
            raise OSError("Incomplete result publication receipt")

    def _result_collection_plan(self):
        """Validate declarations and build the concrete transfer plan before I/O."""
        manifest = self._files
        membership = {(role, pattern): members
                      for role, pattern, members in manifest.result_pattern_members}
        if len(membership) != len(manifest.result_pattern_members):
            raise ValueError("Duplicate frozen result pattern")
        plan = []
        for kind, entries in self._remote_result_entries():
            concrete, patterns = {}, []
            for entry in entries:
                if manifest.is_pattern(entry):
                    patterns.append(entry)
                else:
                    concrete[entry.local_path] = entry
                    if entry.kind == "directory" and entry.source_pattern is None:
                        patterns.append(entry)
            exact = tuple(entry for entry in concrete.values()
                          if entry.source_pattern is None and entry.kind == "file")
            groups = [(entry, None) for entry in exact]
            candidates = {}
            for entry in exact:
                candidates.setdefault(entry.remote_path, (entry, False))
            covered = set()
            for pattern in patterns:
                paths = membership.pop((kind, pattern.local_path), None)
                if paths is None:
                    raise ValueError("Frozen result plan lacks recorded pattern membership")
                members = tuple(concrete.get(path) for path in paths)
                if any(member is None or (pattern.kind != "directory" and member.kind != "file")
                       for member in members):
                    raise ValueError(f"Invalid concrete member of frozen result pattern: {pattern.local_path}")
                groups.append((pattern, members))
                covered.update(paths)
                for member in members:
                    candidates.setdefault(member.remote_path, (member, True))
            if any(entry.source_pattern is not None and path not in covered
                   for path, entry in concrete.items()):
                raise ValueError("Frozen result plan has a member without a declaration")
            plan.append((kind, groups, tuple(candidates.values())))
        if membership:
            raise ValueError("Frozen result plan has undeclared patterns")
        return plan

    async def _collect_remote_results(self, required, *, digest_regular_files=True):
        """Observe and transfer concrete results once per role."""
        required = required and self.context.output_files != FileSyncPolicy.NEVER
        manifest = self._files
        before = {cache.file.remote_path: cache.before for cache in manifest.caches
                  if cache.file.remote_path is not None and cache.file.source_pattern is None}
        progress = {}
        versions = {os.path.abspath(version.path): version for version in manifest.output_versions}

        try:
            for kind, groups, concrete in self._result_collection_plan():
                candidates = []
                for member, expanded in concrete:
                    if self._published_locally(member) or (
                        expanded and member.availability_state == "skipped"
                    ):
                        continue
                    candidates.append(member)
                    progress[member.local_path] = ("pending", None)

                regular = [member for member in candidates if member.kind == "file"]
                directories = [member for member in candidates if member.kind == "directory"]
                try:
                    observed, local_info = await self._observe_regular_results(
                        regular, kind=kind, changes=progress,
                    )
                    unavailable = {
                        path: item["status"] for path, item in observed.items()
                        if item["status"] != "ok" or item["type"] != "file"
                    }
                    # Requiredness belongs to the original declaration, not
                    # the concrete transfer plan. Validate before publication.
                    if required and kind == "output":
                        for entry, pattern_members in groups:
                            if entry.optional or entry.kind == "directory":
                                continue
                            members = (entry,) if pattern_members is None else pattern_members
                            error = None
                            if pattern_members is not None and members and all(
                                    unavailable.get(member.remote_path) == "missing"
                                    for member in members):
                                error = f"Declared remote output pattern no longer has any files: {entry.remote_path}"
                            else:
                                for member in members:
                                    state = unavailable.get(member.remote_path)
                                    if state is not None and (pattern_members is None or state != "missing"):
                                        error = f"Declared remote output file was not created: {member.remote_path}"
                                        break
                            if error is not None:
                                for member in members:
                                    if member.remote_path in unavailable:
                                        progress[member.local_path] = ("failed", error)
                                progress[entry.local_path] = ("failed", error)
                                raise FileNotFoundError(error)

                    paths = [member.local_path for member in directories]
                    if paths:
                        ensure_directories(paths, root=self.context.local_root, create=False)
                        if self.context.output_files != FileSyncPolicy.NEVER:
                            ensure_directories(
                                [member.local_path for member in directories if kind != "cache"
                                 or before.get(member.remote_path) != ("directory",)],
                                root=self.context.local_root,
                            )
                    await self._collect_regular_files(
                        [member for member in regular if member.remote_path in observed],
                        observed, local_info, kind=kind, before=before,
                        changes=progress, versions=versions, digest_regular_files=digest_regular_files,
                    )
                    if paths:
                        for path, present in ensure_directories(
                                paths, root=self.context.local_root, create=False).items():
                            progress[path] = ("available" if present else "skipped", None)
                finally:
                    # Derive declaration summaries from the concrete states.
                    # On transfer failure unresolved groups remain pending
                    # for the outer failure handler; completed groups survive.
                    for entry, members in groups:
                        if members is None:
                            continue
                        path = entry.local_path
                        if progress.get(path, (None, None))[0] == "failed":
                            continue
                        if entry.kind == "directory":
                            if not members:
                                progress[path] = ("skipped", None)
                            continue
                        states = {
                            progress.get(member.local_path, (member.availability_state, None))[0]
                            for member in members
                        }
                        if states - {"available", "skipped"}:
                            progress[path] = ("pending", None)
                        else:
                            progress[path] = ("available" if "available" in states else "skipped", None)
        finally:
            self._files = replace(self._files.with_file_availabilities(progress),
                                  output_versions=tuple(versions.values()))

    async def _query_output_candidates(self, candidates):
        """Hash only outputs that can match a local copy."""
        policy = self.context.output_files
        if not candidates:
            return (), {}

        def local_stat(path):
            try:
                return os.stat(path)
            except (FileNotFoundError, NotADirectoryError):
                return None

        paths = [remote for _, remote in candidates]
        digest = {}
        if policy != FileSyncPolicy.ALWAYS:
            for local, remote in candidates:
                info = local_stat(local)
                if info is not None:
                    digest[remote] = info.st_size if stat.S_ISREG(info.st_mode) else None

        transport = self.context.target
        observed = {item["path"]: item for item in
                    await file_transport.query_target_files(transport, paths, digest=digest or False)}
        local_info = {}
        if policy != FileSyncPolicy.ALWAYS:
            while True:
                # A local copy can appear or change size during a query.
                # Refresh the local observation and hash only new matches.
                local_info = {
                    remote: local_stat(local) for local, remote in candidates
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
        return tuple(observed[path] for path in paths), local_info

    def _output_file_action(self, local, entry, *, info):
        """Return whether to transfer and the identity of a matching retained file."""
        if entry["status"] != "ok" or entry["type"] != "file":
            return False, None
        policy = self.context.output_files
        if policy == FileSyncPolicy.ALWAYS:
            return True, None
        if info is None:
            return policy != FileSyncPolicy.NEVER, None
        if stat.S_ISREG(info.st_mode) and info.st_size != entry["size"]:
            # Different lengths prove different contents. CHANGED
            # replaces the file; MISSING and NEVER must not publish it.
            return policy == FileSyncPolicy.CHANGED, None
        remote_digest = entry["digest"]
        try:
            version = FileVersion.capture(local, require_digest=True)
        except FileNotFoundError:
            version = None
        local_digest = None if version is None else version.digest
        if policy.should_transfer(remote_digest, local_digest):
            return True, None
        # MISSING can preserve a stale copy which must not become an output.
        return False, version if local_digest == remote_digest else None

    async def _capture_staged_files(self, manifest, plan, *, sync, digest_inputs=True):
        """Complete the receipts of selected inputs and capture cache baselines."""
        inputs = {target: item for target, item in plan.items() if item.selected and item.is_input}
        if not self.context.transfers_files:
            from kkrunner.files.availability import snapshot_paths

            # Both local and shared staging have already selected the exact
            # members. The capture owns durability and strict validation.
            return manifest.caches, snapshot_paths(
                {os.path.abspath(item.entry.local_path)
                 for item in inputs.values()
                 if item.entry.kind == "file"},
                sync=sync, digest_regular_files=digest_inputs,
            )

        capture_caches = bool(manifest.caches) and self.context.output_files != FileSyncPolicy.NEVER
        files = [target for target, item in inputs.items()
                 if item.entry.kind == "file" and item.digest is None
                 and self._needs_input_digest(item, digest_inputs)]
        if capture_caches:
            exact, signatures = await self._cache_observations(manifest, plan, files)
        elif files:
            observed = await file_transport.query_target_files(self.context.target, files, digest=True)
            for item in observed:
                if "digest" in item:
                    inputs[item["path"]].digest = item["digest"]

        caches = manifest.caches
        if capture_caches:
            caches = (
                *(replace(cache, before=signatures.get(cache.file.remote_path))
                  if cache.file.remote_path in exact else cache for cache in caches),
                *(CacheEntry(FileEntry(remote_path=remote,
                                      kind="directory" if before == ("directory",) else "file"), before)
                  for remote, before in signatures.items() if remote not in exact),
            )

        versions = tuple(
            FileVersion(item.entry.local_path, fingerprint=None, digest=item.digest)
            for item in inputs.values() if item.entry.kind == "file" and item.digest is not None
        )
        return caches, versions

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
        if not target.is_local and execution.directory.remote is None:
            raise ValueError("Remote run lacks working directory")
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
        # Run has acquired its reservation before entering this method.
        # Borrowed output handles become owned together, before any flush
        # or other file use. Named paths are opened by the backend.
        if self._streams is None:
            self._streams = tuple(
                None if isinstance(value, (str, bytes, os.PathLike)) else value
                for value in (spec.output_file, spec.error_file)
            )
        try:
            directory, manifest = await self.submission_footprint_async()
            if self.is_local:
                request = target_request(
                    spec, directory, manifest,
                    allow_live_streams=allow_live_streams,
                )
            elif (manifest.stdout is not None and manifest.stderr is not None
                    and manifest.stdout.local_path == manifest.stderr.local_path):
                raise ValueError("Remote stdout and stderr must have distinct output files")
            self._flush_declared_handles(spec)
            if not self.is_local:
                await self.context.target.run(("mkdir", "-p", "--", directory.target))

            plan = await self._resolve_inputs(manifest)
            remote_root = None if self.is_local else manifest.mapping.remote_root
            await self._stage_inputs(
                plan, remote_root, digest_inputs=digest_inputs,
            )
            caches, versions = await self._capture_staged_files(
                manifest, plan, sync=sync, digest_inputs=digest_inputs,
            )
            if not self.is_local:
                request = target_request(
                    spec, directory, manifest,
                    staged_paths={target: item.entry.local_path for target, item in plan.items()
                                  if item.selected},
                )
            selected = {item.entry.local_path: item.entry for item in plan.values()
                        if item.selected and item.is_input}

            def presence(entry):
                if entry is None or entry.kind != "directory":
                    return entry
                return replace(entry, availability_state="available" if entry.local_path in selected else "skipped")

            known = {entry.local_path for entry in manifest.input_entries
                     if not manifest.is_pattern(entry)}
            members = tuple(replace(entry, availability_state="available")
                            for path, entry in selected.items()
                            if path not in known)
            self._files = replace(manifest, input=presence(manifest.input), stdin=presence(manifest.stdin),
                                  inputs=(*map(presence, manifest.inputs), *members),
                                  caches=caches, input_versions=versions)
            return request
        except Exception as exc:
            # Preserve local validation errors; remote preparation reports
            # failure before a native calculation has been launched.
            if self.is_local and not isinstance(exc, OSError):
                raise
            raise SubmissionNotStarted(str(exc)) from exc

    def local_call_io(self, spec, detached=False, *, use_stdin=True):
        """Borrow local live streams for an in-process backend invocation."""
        if detached:
            for value in (spec.output_file, spec.error_file):
                if value is None or isinstance(value, (str, bytes, os.PathLike)):
                    continue
                file_path(value, self._directory.local, required=True)
                try:
                    os.fstat(value.fileno())
                except (AttributeError, OSError, ValueError, TypeError) as exc:
                    raise ValueError("Detached output requires a named file with a file descriptor") from exc
        files = {kind: stream for kind, stream in zip(("out", "err"), self._streams)
                 if stream is not None}
        stdin = spec.stdin
        if not use_stdin or isinstance(stdin, (str, bytes, os.PathLike)):
            stdin = None  # Disabled or opened by the backend from its pathname.
        return files, stdin

    @property
    def stream_paths(self):
        return self._files.stream_paths(remote=not self.is_local)

    def observation(self, *, starting=False):
        """Replay named streams; unnamed streams have no recoverable history."""
        paths = self.stream_paths
        return {
            "stream_offsets": {
                kind: 0 if starting or path is not None else None
                for kind, path in zip(("out", "err"), paths)
            },
            "stream_paths": paths,
        }

    async def finalize_async(self, status, *, on_resolved=None, sync=True, digest_regular_files=True):
        """Finalize owned files on the existing event loop, if any."""
        if not status.state.is_terminal or status.output_pending:
            raise RuntimeError("Cannot finalize files before backend output is ready")
        from kkrunner.execution import NO_EXECUTION_FAILURES

        if status.file_error is not None:
            self._files = self._files.fail_pending_files(status.file_error)
            try:
                self.close()
            finally:
                raise OSError(status.file_error)

        try:
            self.close()
            if self._files.captured_at is not None:
                # Finalization is not historical restoration. Never modify
                # files whose provenance has already been captured.
                return self._files
            if status.failure_phase in NO_EXECUTION_FAILURES:
                self._files = self._files.skip_pending_files()
                return self._files
            required = status.state == RunState.FINISHED and status.return_code == 0
            local = self.files_are_local
            if local:
                from kkrunner.files.availability import local_manifest
                self._files = local_manifest(self._files, status)
            else:
                await self._resolve_result_patterns(
                    required and self.context.output_files != FileSyncPolicy.NEVER, on_resolved,
                )
                await self._collect_remote_results(required, digest_regular_files=digest_regular_files)
                # A previously discovered wildcard child may have disappeared
                # before a retry. Only a synchronization decision can publish it.
                self._files = self._files.skip_pending_files()
            failures = self._files.failed_files
            if failures:
                error = FileNotFoundError if local else OSError
                raise error(failures[0].availability_message or "File collection failed")
            from kkrunner.files.availability import snapshot_result_files

            self._files = snapshot_result_files(
                self._files, sync=sync, digest_regular_files=digest_regular_files,
            )
            return self._files
        except Exception as exc:
            self._files = self._files.fail_pending_files(str(exc))
            raise

    def close(self):
        """Release owned streams once, even if cleanup itself raises."""
        streams, self._streams = self._streams, None
        if streams is not None:
            _close_distinct(stream for stream in streams if not isinstance(stream, int))

