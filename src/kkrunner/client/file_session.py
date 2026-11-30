"""Client-side staging and terminal result-file synchronization.

This session never submits, observes, waits for, or cancels a backend job. A
Run owns the session and invokes it before and after a distinct Job.
"""

from __future__ import annotations

import os
import stat
from dataclasses import replace
from pathlib import PurePosixPath

from kkrunner.client.execution_request import local_request, require_named_files, target_request
from kkrunner.files.manifest import (
    CacheEntry,
    FileEntry,
    FileManifest,
    FileSyncPolicy,
)
from kkrunner.files.paths import expand_local_candidates, file_path, rooted_literal_pattern
from kkrunner.files.queries import directory_digest, directory_digests, local_file_signature
from kkrunner.files.streams import _close_distinct
from kkrunner.files.versions import FileVersion, FileVersionCaptureError, file_digest
from kkrunner.runs.base import RunState, SubmissionNotStarted
from kkrunner.targets.contracts import Operation


def _local_directory_exists(path, *, role):
    """Observe a literal local directory without following its final symlink."""
    try:
        mode = os.lstat(path).st_mode
    except (FileNotFoundError, NotADirectoryError):
        return False
    if not stat.S_ISDIR(mode):
        raise ValueError(f"Local directory {role} is not a directory: {path}")
    return True


class FileSession:
    """Own mapped files and local streams for exactly one client Run."""

    def __init__(
        self, context, spec, *, files=None, local_directory=None, remote_directory=None,
        allow_live_streams=False,
    ):
        self.context = context
        self.spec = spec
        self._allow_live_streams = allow_live_streams
        if spec is None:
            if files is None or local_directory is None:
                raise ValueError("An observation session requires saved files and working directory")
        else:
            local_directory = spec.directory
        self._local_directory = local_directory
        self._files = FileManifest.from_spec(spec) if files is None else files
        self._remote_directory = remote_directory
        self._streams = None
        if spec is not None and not context.target.is_local:
            require_named_files(spec, self._files, message="Remote execution requires named files")

    @property
    def files(self):
        return self._files

    @property
    def remote_directory(self):
        return self._remote_directory

    @property
    def is_local(self):
        return self.context.target.is_local

    @property
    def files_are_local(self):
        return not self.context.transfers_files

    def _resolve_inputs(self, manifest):
        """Freeze input and cache members once, after preprocessing.

        The ordered mapping is keyed by execution pathname. Requiredness
        is combined across overlapping declarations; the first declaration
        determines delivery grouping, never the identity of the file.
        """
        plan = {}
        expanded = {}
        for role, entries in (
            ("input", (manifest.input, manifest.stdin, *manifest.inputs)),
            ("cache", () if self.is_local else (cache.file for cache in manifest.caches)),
        ):
            for entry in entries:
                if entry is None:
                    continue
                required = role == "input" and (
                    entry is manifest.input or entry is manifest.stdin or not entry.optional
                )
                pattern = manifest.is_pattern(entry)
                if pattern:
                    pattern_path = entry.local_path if self.is_local else entry.remote_path
                    if pattern_path not in expanded:
                        if self.is_local:
                            expanded[pattern_path] = tuple(
                                replace(entry, local_path=path, availability_state="available")
                                for path in expand_local_candidates(entry.local_path)
                                if os.path.isfile(path)
                            )
                        else:
                            expanded[pattern_path] = self.context.expand_input(
                                entry, manifest.mapping.remote_root,
                            )
                    members = expanded[pattern_path]
                    if not self.is_local and required and not members:
                        raise FileNotFoundError(f"Local input pattern did not match any files: {entry.local_path}")
                else:
                    members = (entry,)
                for member in members:
                    path = member.local_path if self.is_local else member.remote_path
                    previous = plan.get(path)
                    if previous is None:
                        plan[path] = (member, required, role == "input", pattern)
                        continue
                    first, mandatory, is_input, batch = previous
                    if first.local_path != member.local_path or first.kind != member.kind:
                        raise ValueError(f"Input target collision: {path}")
                    plan[path] = (first, mandatory or required, is_input or role == "input", batch)
        return plan

    async def _stage_inputs(self, plan, remote_root):
        """Apply one staging policy to all concrete input and cache files."""
        policy = self.context.input_files
        used = {}
        if policy == FileSyncPolicy.NEVER:
            for target, (entry, required, _, _) in plan.items():
                if not self.context.transfers_files:
                    # Local named inputs retain their existing missing-file
                    # contract; shared remote inputs require local presence.
                    if self.is_local and entry.availability_state == "available":
                        used[target] = None
                        continue
                    exists = os.path.isdir if entry.kind == "directory" else os.path.isfile
                    if entry.local_path is None or not exists(entry.local_path):
                        if required and not self.is_local:
                            raise FileNotFoundError(f"Shared input {entry.kind} does not exist: {entry.local_path}")
                        continue
                used[target] = None
            return used

        # A disjoint directory does not affect pending regular-file work.
        # Flush only when the directory and a pending path overlap.
        regular = {}
        for target, declaration in plan.items():
            entry, required, _, _ = declaration
            if entry.kind == "file":
                regular[target] = declaration
                continue
            directory = PurePosixPath(target)
            if any(directory in PurePosixPath(path).parents
                   or PurePosixPath(path) in directory.parents
                   for path in regular):
                await self._stage_regular_inputs(regular, remote_root, used)
                regular.clear()
            exists, transferred, digest = await self._stage_directory(entry, required=required)
            if transferred:
                # Publication invalidates observations of containing trees
                # and of members replaced by this tree.
                for path, previous_digest in used.items():
                    if previous_digest is not None and (
                        directory in PurePosixPath(path).parents
                        or PurePosixPath(path) in directory.parents
                    ):
                        used[path] = None
            if exists:
                used[target] = digest
        if regular:
            await self._stage_regular_inputs(regular, remote_root, used)
        return {target: used[target] for target in plan if target in used}

    async def _stage_regular_inputs(self, plan, remote_root, used):
        """Compare and transfer one group of already resolved regular files."""
        policy = self.context.input_files
        transport = self.context.target
        local_values = {}
        queries = {False: [], True: []}
        for target, (entry, required, is_input, _) in plan.items():
            value = local_file_signature(entry.local_path)
            local_values[target] = value
            if policy == FileSyncPolicy.ALWAYS:
                if value is not None:
                    continue
                if required:
                    raise FileNotFoundError(f"Local input file does not exist: {entry.local_path}")
            # A retained input needs its digest anyway. Cache-only entries
            # need it only for content-based transfer decisions.
            queries[is_input or (policy == FileSyncPolicy.CHANGED and value is not None)].append(target)

        remote_files = {}
        for digest, paths in queries.items():
            if paths:
                observed = await transport.query_files(paths, digest=digest)
                remote_files.update(
                    (item["path"], item) for item in observed
                    if item["status"] == "ok" and item["type"] == "file"
                )

        uploads = []
        for target, (entry, required, _, batch) in plan.items():
            source = entry.local_path
            local_value = local_values[target]
            remote = remote_files.get(target)
            remote_value = None if remote is None else remote.get("digest", True)
            if policy == FileSyncPolicy.CHANGED and local_value is not None and remote_value is not None:
                if local_value[0] != remote["size"]:
                    # Refresh a size mismatch after the remote observation.
                    # A disappeared source still permits retaining the remote
                    # input, and a now equal size requires content comparison.
                    local_value = local_file_signature(source)
                if local_value is not None and local_value[0] == remote["size"]:
                    local_value = file_digest(source, missing_ok=True)
                # Otherwise the unequal size already proves distinct contents;
                # the signature cannot compare equal to a remote digest.
            if local_value is None and remote_value is None:
                if required:
                    raise FileNotFoundError(f"Input file exists neither locally nor remotely: {source}")
                continue
            if policy.should_transfer(local_value, remote_value):
                # Only a transfer, not a retained overlapping declaration,
                # invalidates an earlier containing directory digest.
                for parent in PurePosixPath(target).parents:
                    if str(parent) in used:
                        used[str(parent)] = None
                if batch:
                    uploads.append((source, target))
                    used[target] = None
                else:
                    used[target] = await transport.put_file(source, target)
            else:
                used[target] = remote.get("digest") if remote is not None else None

        if uploads:
            used.update(await transport.put_files(
                uploads, source_directory=self.context.local_root,
                destination_directory=remote_root,
            ))

    async def _stage_directory(self, entry, *, required):
        """Apply the input transfer policy to complete directory contents."""
        source, target = entry.local_path, entry.remote_path
        policy = self.context.input_files
        local_exists = _local_directory_exists(source, role="input")
        transport = self.context.target
        transferred = False
        digest = None
        if policy == FileSyncPolicy.ALWAYS and local_exists:
            # Publication validates the destination; no preliminary query
            # can change an unconditional upload decision.
            remote_exists = False
        else:
            if required and policy == FileSyncPolicy.ALWAYS:
                raise FileNotFoundError(f"Local input directory does not exist: {source}")
            observed = (await transport.query_files([target]))[0]
            remote_exists = observed["status"] == "ok" and observed["type"] == "directory"
            if observed["status"] == "ok" and not remote_exists:
                raise ValueError(f"Target directory input is not a directory: {target}")
        if local_exists:
            # ALWAYS/MISSING depend only on existence; CHANGED also needs
            # content identity when both trees exist.
            local_digest, remote_digest = True, True if remote_exists else None
            if policy == FileSyncPolicy.CHANGED and remote_exists:
                local_digest = directory_digest(source)
                remote_digest = await transport.call(Operation.standalone(directory_digest), target)
                if local_digest is None or remote_digest is None:
                    raise ValueError(f"Cannot compare directory input contents: {source} -> {target}")
            if policy.should_transfer(local_digest, remote_digest):
                await transport.put_directory(source, target)
                remote_exists = transferred = True
            elif policy == FileSyncPolicy.CHANGED and remote_exists:
                digest = remote_digest
        if not remote_exists and required:
            raise FileNotFoundError(f"Required directory exists neither locally nor on target: {source}")
        return remote_exists, transferred, digest

    async def _cache_observations(self, manifest):
        """Observe the pre-run cache namespace without hashing directory trees."""
        exact, patterns = [], []
        remote_root = manifest.mapping.remote_root
        for cache in manifest.caches:
            entry = cache.file
            (patterns if manifest.is_pattern(entry) else exact).append(entry.remote_path)

        entries = await self.context.target.query_files(
            [*patterns, *(rooted_literal_pattern(path, remote_root) for path in exact)],
            root=remote_root,
        )
        signatures = {
            item["path"]: (item["size"], item["mtime_ns"])
            for item in entries
            if item["status"] == "ok" and item["type"] == "file"
        }
        directories = {item["path"] for item in entries
                       if item["status"] == "ok" and item["type"] == "directory"}
        cache_directories = [
            cache.file.remote_path for cache in manifest.caches
            if cache.file.kind == "directory" and cache.file.remote_path in directories
        ]
        return set(exact), signatures, cache_directories

    def _remote_result_entries(self):
        """Group transferable declarations, excluding remote-only cache observations."""
        for kind, entries in self._files.result_entry_groups():
            yield kind, tuple(entry for entry in entries if entry.collect
                              and entry.local_path is not None and entry.remote_path is not None)

    async def _resolve_result_patterns(self, required, on_resolved):
        """Freeze all remote output/cache glob members before any download."""
        state = self._files.remote_patterns_resolved
        if state is False:
            raise OSError(self._files.availability_message or "Remote pattern discovery failed")
        if state is True:
            return  # The collection plan validates all recorded members before I/O.
        patterns = [(kind, entry) for kind, entries in self._remote_result_entries()
                    for entry in entries if self._files.is_pattern(entry)]
        if not patterns:
            return
        from kkrunner.files.availability import record_result_patterns

        manifest = self._files
        try:
            root = (manifest.mapping.remote_root if manifest.mapping is not None
                    else await self.context._resolved_remote_root())
            observations = []
            by_pattern = {}
            for kind, declaration in patterns:
                pattern = declaration.remote_path
                if pattern not in by_pattern:
                    observed = await self.context.target.query_files([pattern], root=root)
                    by_pattern[pattern] = tuple(item["path"] for item in observed
                                                if item["status"] == "ok" and item["type"] == "file")
                matches = by_pattern[pattern]
                if not matches and kind == "output" and required and not declaration.optional:
                    raise FileNotFoundError(f"Declared remote output pattern did not match any files: {pattern}")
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

    async def _collect_regular_files(self, entries, *, kind, required, before, changes,
                                     declaration=None, all_members=True, versions):
        """Observe, decide and transfer concrete files, independent of declaration syntax.

        A wildcard group permits individual missing members and batches its
        downloads. Exact entries use the same policy with their own required
        flag. The caller owns progress publication, including on failure.
        """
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
            observed, digest = await self._query_output_candidates(
                [(entry.local_path, entry.remote_path) for entry in candidates],
            )
        else:
            observed = await transport.query_files(
                [entry.remote_path for entry in candidates],
            ) if candidates else ()
        by_path = {item["path"]: item for item in observed}
        if (declaration is not None and required and candidates and all_members
                and len(candidates) == len(entries)
                and all(item["status"] == "missing" for item in observed)):
            raise FileNotFoundError(
                f"Declared remote output pattern no longer has any files: {declaration.remote_path}"
            )

        def record_version(local, version):
            if kind != "output":
                return
            path = os.path.abspath(local)
            previous = versions.get(path)
            if previous is not None and previous.digest != version.digest:
                raise FileVersionCaptureError(f"Published output changed before capture: {path}")
            versions[path] = replace(version, path=local)

        downloads = []
        for entry in candidates:
            local, remote = entry.local_path, entry.remote_path
            item = by_path[remote]
            if compare:
                transfer, version = self._output_file_action(
                    local, remote,
                    required and (declaration is None or item["status"] != "missing"),
                    item, compare=digest,
                )
                available = transfer or version is not None
                if version is not None:
                    record_version(local, version)
            else:
                signature = ((item["size"], item["mtime_ns"])
                             if item["status"] == "ok" and item["type"] == "file" else None)
                available = transfer = signature is not None and signature != before.get(remote)
            if transfer:
                downloads.append((remote, local))
            else:
                changes[local] = ("available" if available else "skipped", None)

        if downloads:
            if declaration is None:
                for remote, local in downloads:
                    version = await transport.get_file(remote, local)
                    record_version(local, version)
                    changes[local] = ("available", None)
            else:
                received = await transport.get_files(
                    downloads, source_directory=(self._files.mapping.remote_root
                        if self._files.mapping is not None else await self.context._resolved_remote_root()),
                    destination_directory=self.context.local_root,
                )
                if kind == "output":
                    for _, local in downloads:
                        record_version(local, received[os.path.abspath(local)])
                changes.update((local, ("available", None)) for _, local in downloads)

    async def _collect_directory(self, entry, *, kind, required, before):
        """Directory-specific observation and transfer under the same role policy."""
        local, remote = entry.local_path, entry.remote_path
        policy = self.context.output_files
        cache = kind == "cache" and policy != FileSyncPolicy.NEVER
        if policy == FileSyncPolicy.NEVER and not os.path.exists(local):
            return False
        if cache and policy == FileSyncPolicy.MISSING and os.path.isdir(local):
            return False
        transport = self.context.target
        observed = (await transport.query_files([remote]))[0]
        if observed["status"] == "missing":
            if required:
                raise FileNotFoundError(f"Required directory output not created: {remote}")
            return False
        if observed["status"] != "ok" or observed["type"] != "directory":
            raise ValueError(f"Declared directory {kind} is not a directory: {remote}")
        digest = None
        if cache:
            digest = await transport.call(Operation.standalone(directory_digest), remote)
            if digest is None:
                raise ValueError(f"Cannot identify cache directory contents: {remote}")
            if ("directory", digest) == before.get(remote):
                return False

        if _local_directory_exists(local, role="output"):
            if policy != FileSyncPolicy.ALWAYS:
                if digest is None:
                    digest = await transport.call(
                        Operation.standalone(directory_digest), remote,
                    )
                local_digest = directory_digest(local)
                if digest is not None and digest == local_digest:
                    return True
            if policy in (FileSyncPolicy.MISSING, FileSyncPolicy.NEVER):
                return False
        if policy == FileSyncPolicy.NEVER:
            return False
        await transport.get_directory(remote, local)
        return True

    def _result_collection_plan(self):
        """Resolve the frozen manifest into ordered groups before any transfer."""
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
            groups = [(entry, None) for entry in concrete.values()
                      if entry.source_pattern is None]
            for pattern in patterns:
                paths = membership.pop((kind, pattern.local_path), None)
                if paths is None:
                    raise ValueError("Frozen result plan lacks recorded pattern membership")
                members = tuple(concrete.get(path) for path in paths)
                if any(member is None or member.kind != "file" for member in members):
                    raise ValueError(f"Invalid concrete member of frozen result pattern: {pattern.local_path}")
                groups.append((pattern, members))
            plan.append((kind, groups))
        if membership:
            raise ValueError("Frozen result plan has undeclared patterns")
        return plan

    async def _collect_remote_results(self, required):
        """Collect each concrete result once; declarations only group the work."""
        required = required and self.context.output_files != FileSyncPolicy.NEVER
        manifest = self._files
        before = {cache.file.remote_path: cache.before for cache in manifest.caches
                  if cache.file.remote_path is not None and cache.file.source_pattern is None}
        progress = {}
        versions = {os.path.abspath(version.path): version for version in manifest.output_versions}
        initially_available = {entry.local_path for entry in manifest.result_files
                               if entry.availability_state == "available"}

        def available(path):
            if path in progress:
                return progress[path][0] == "available"
            return path in initially_available

        try:
            for kind, groups in self._result_collection_plan():
                seen = set()
                for entry, pattern_members in groups:
                    declaration = entry if pattern_members is not None else None
                    members = (entry,) if declaration is None else pattern_members
                    mandatory = required and kind == "output" and not entry.optional
                    candidates = []
                    for member in members:
                        if member.remote_path in seen:
                            continue
                        seen.add(member.remote_path)
                        if self._published_locally(member) or (
                            declaration is not None and member.availability_state == "skipped"
                        ):
                            continue
                        candidates.append(member)
                    if declaration is None and not candidates:
                        continue
                    try:
                        if candidates and candidates[0].kind == "directory":
                            member = candidates[0]
                            published = await self._collect_directory(
                                member, kind=kind, required=mandatory, before=before,
                            )
                            progress[member.local_path] = ("available" if published else "skipped", None)
                        else:
                            await self._collect_regular_files(
                                candidates, kind=kind, before=before, changes=progress,
                                required=mandatory, declaration=declaration,
                                all_members=len(candidates) == len(members), versions=versions,
                            )
                        if declaration is not None:
                            progress[entry.local_path] = (
                                "available" if any(available(member.local_path) for member in members)
                                else "skipped", None,
                            )
                    except Exception as exc:
                        progress[entry.local_path] = ("failed", str(exc))
                        raise
        finally:
            # Persist the identities of already published regular outputs
            # alongside partial availability, including when a later transfer fails.
            self._files = replace(self._files.with_file_availabilities(progress),
                                  output_versions=tuple(versions.values()))

    async def _query_output_candidates(self, candidates):
        """Hash a batch only when a local comparison can affect its decision."""
        policy = self.context.output_files
        if not candidates:
            return (), False
        compare = policy == FileSyncPolicy.NEVER or (
            policy != FileSyncPolicy.ALWAYS
            and any(os.path.lexists(local) for local, _ in candidates)
        )
        paths = [remote for _, remote in candidates]
        observed = await self.context.target.query_files(paths, digest=compare)
        if not compare and policy != FileSyncPolicy.ALWAYS:
            # If a local file appeared during discovery, compare the batch
            # before deciding which copies to preserve.
            existing = {item["path"] for item in observed
                        if item["status"] == "ok" and item["type"] == "file"}
            if any(remote in existing and os.path.lexists(local) for local, remote in candidates):
                compare = True
                observed = await self.context.target.query_files(paths, digest=True)
        return observed, compare

    def _output_file_action(self, local, remote, required, entry, *, compare=True):
        """Return whether to transfer and the identity of a matching retained file."""
        if entry["status"] != "ok" or entry["type"] != "file":
            if required:
                raise FileNotFoundError(f"Declared remote output file was not created: {remote}")
            return False, None
        policy = self.context.output_files
        if policy == FileSyncPolicy.ALWAYS or not compare:
            return True, None
        remote_digest = entry["digest"]
        try:
            info = os.stat(local)
            if stat.S_ISREG(info.st_mode) and info.st_size != entry["size"]:
                # Different lengths prove different contents. CHANGED
                # replaces the file; MISSING and NEVER must not publish it.
                return policy == FileSyncPolicy.CHANGED, None
            version = FileVersion.capture(local, require_digest=True)
        except FileNotFoundError:
            version = None
        local_digest = None if version is None else version.digest
        if policy.should_transfer(remote_digest, local_digest):
            return True, None
        # MISSING can preserve a stale copy which must not become an artifact.
        return False, version if local_digest == remote_digest else None

    @staticmethod
    def _sync_upload_sources(plan):
        """Synchronize local upload sources before contacting the target."""
        from kkrunner.support.durability import fsync_directory, sync_file_data

        directories = set()
        for entry, _, is_input, _ in plan.values():
            if is_input and entry.kind == "file" and os.path.isfile(entry.local_path):
                sync_file_data(entry.local_path)
                directories.add(os.path.dirname(entry.local_path))
        for directory in sorted(directories):
            fsync_directory(directory)

    async def _capture_staged_files(self, manifest, plan, used, *, sync):
        """Capture input provenance and cache baselines at one staging boundary."""
        paths = {
            target: (plan[target][0].local_path, plan[target][0].kind)
            for target in used if plan[target][2]
        }
        if not self.context.transfers_files:
            from kkrunner.files.availability import snapshot_paths

            # Both local and shared staging have already selected the exact
            # members. The capture owns durability and strict validation.
            return manifest.caches, snapshot_paths(
                {os.path.abspath(local): kind for local, kind in paths.values()},
                sync=sync,
            )

        capture_caches = bool(manifest.caches) and self.context.output_files != FileSyncPolicy.NEVER
        cache_directories = ()
        if capture_caches:
            exact, signatures, cache_directories = await self._cache_observations(manifest)
        transport = self.context.target
        digests = {target: digest for target, digest in used.items() if digest is not None}
        files = [target for target, (_, kind) in paths.items()
                 if kind == "file" and target not in digests]
        if files:
            observed = await transport.query_files(files, digest=True)
            digests.update((item["path"], item["digest"]) for item in observed if "digest" in item)
        directories = list(dict.fromkeys((
            *(target for target, (_, kind) in paths.items()
              if kind == "directory" and target not in digests),
            *(target for target in cache_directories if target not in digests),
        )))
        if directories:
            digests.update(await transport.call(Operation.standalone(directory_digests), directories))

        caches = manifest.caches
        if capture_caches:
            for path in cache_directories:
                digest = digests[path]
                if digest is None:
                    raise ValueError(f"Cannot identify cache directory contents: {path}")
                signatures[path] = ("directory", digest)
            caches = (
                *(replace(cache, before=signatures.get(cache.file.remote_path))
                  if cache.file.remote_path in exact else cache for cache in caches),
                *(CacheEntry(FileEntry(remote_path=remote), before)
                  for remote, before in signatures.items() if remote not in exact),
            )

        versions = tuple(
            FileVersion(local, fingerprint=None, digest=digest, kind=kind)
            for target, (local, kind) in paths.items()
            if (digest := digests.get(target)) is not None
        )
        return caches, versions

    def _flush_declared_handles(self):
        """Use live descriptors only after the caller has reserved their paths."""
        seen = set()
        for value in (self.spec.input_file, self.spec.stdin, self.spec.output_file,
                      self.spec.error_file, *self.spec.input_files, *self.spec.output_files,
                      *self.spec.cache_files):
            if value is None or isinstance(value, (str, bytes, os.PathLike, int)) or id(value) in seen:
                continue
            seen.add(id(value))
            value.flush()

    async def _prepare_async(self, *, sync):
        try:
            directory, manifest = await self.submission_footprint_async()
            if self.is_local:
                request = local_request(
                    self.spec, directory.local, manifest,
                    allow_live_streams=self._allow_live_streams,
                )
            elif (manifest.stdout is not None and manifest.stderr is not None
                    and manifest.stdout.local_path == manifest.stderr.local_path):
                raise ValueError("Remote stdout and stderr must have distinct output files")
            self._flush_declared_handles()
            if not self.is_local:
                await self.context.target.run(("mkdir", "-p", "--", directory.target))

            plan = self._resolve_inputs(manifest)
            if sync and self.context.transfers_files:
                self._sync_upload_sources(plan)
            remote_root = None if self.is_local else manifest.mapping.remote_root
            used = await self._stage_inputs(plan, remote_root)
            caches, versions = await self._capture_staged_files(manifest, plan, used, sync=sync)
            if not self.is_local:
                request = target_request(
                    self.spec, directory.target, manifest,
                    path=lambda entry: entry.remote_path,
                    staged_paths={target: plan[target][0].local_path for target in used},
                )
            return request, replace(manifest, caches=caches, input_versions=versions)
        except Exception as exc:
            # Preserve local validation errors; remote preparation reports
            # failure before a native calculation has been launched.
            if self.is_local and not isinstance(exc, OSError):
                raise
            raise SubmissionNotStarted(str(exc)) from exc

    @classmethod
    def from_attachment(cls, target, execution, files):
        """Restore file declarations and their mapping without target I/O."""
        from kkrunner.client.file_context import FileContext
        if not target.is_local and execution.directory.remote is None:
            raise ValueError("Remote run lacks working directory")
        context = FileContext(target, files.mapping)
        return cls(context, None, files=files, local_directory=execution.directory.local,
                   remote_directory=execution.directory.target)

    @property
    def working_directory(self):
        from kkrunner.runs.model import WorkingDirectory
        return WorkingDirectory(os.path.abspath(self._local_directory),
                                None if self.is_local else self._remote_directory)

    async def submission_footprint_async(self):
        """Resolve names once, without creating or transferring files."""
        if self._remote_directory is None:
            self._files, self._remote_directory = await self.context.map_footprint(
                self._files, self._local_directory,
            )
        return self.working_directory, self._files

    async def prepare_submission_async(self, *, sync=True):
        """Stage files and return the request to the caller; retain only file state."""
        if self.spec is None:
            raise SubmissionNotStarted("An observation-only file session cannot submit")
        # Run has acquired its reservation before entering this method.
        # Borrowed output handles become owned together, before any flush
        # or other file use. Named paths are opened by the backend.
        if self._streams is None:
            self._streams = tuple(
                None if isinstance(value, (str, bytes, os.PathLike)) else value
                for value in (self.spec.output_file, self.spec.error_file)
            )
        request, manifest = await self._prepare_async(sync=sync)
        self._files = manifest
        return request

    def local_call_io(self, detached=False, *, use_stdin=True):
        """Borrow local live streams for an in-process backend invocation."""
        if detached:
            for value in (self.spec.output_file, self.spec.error_file):
                if value is None or isinstance(value, (str, bytes, os.PathLike)):
                    continue
                file_path(value, self.spec.directory, required=True)
                try:
                    os.fstat(value.fileno())
                except (AttributeError, OSError, ValueError, TypeError) as exc:
                    raise ValueError("Detached output requires a named file with a file descriptor") from exc
        files = {kind: stream for kind, stream in zip(("out", "err"), self._streams)
                 if stream is not None}
        stdin = self.spec.stdin
        if not use_stdin or isinstance(stdin, (str, bytes, os.PathLike)):
            stdin = None  # Disabled or opened by the backend from its pathname.
        return files, stdin

    @property
    def stream_paths(self):
        return self._files.stream_paths(remote=not self.is_local)

    def observation(self):
        """A new observer replays named streams independently of local files."""
        paths = self.stream_paths
        return {
            "stream_offsets": {
                kind: None if self.spec is None and path is None else 0
                for kind, path in zip(("out", "err"), paths)
            },
            "stream_paths": paths,
        }

    async def finalize_async(self, status, *, on_resolved=None, sync=True):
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
                await self._collect_remote_results(required)
                # A previously discovered wildcard child may have disappeared
                # before a retry. Only a synchronization decision can publish it.
                self._files = self._files.skip_pending_files()
            failures = self._files.failed_files
            if failures:
                error = FileNotFoundError if local else OSError
                raise error(failures[0].availability_message or "File collection failed")
            from kkrunner.files.availability import snapshot_result_files

            self._files = snapshot_result_files(self._files, sync=sync)
            return self._files
        except Exception as exc:
            self._files = self._files.fail_pending_files(str(exc))
            raise

    def close(self):
        """Release owned streams once, even if cleanup itself raises."""
        streams, self._streams = self._streams, None
        if streams is not None:
            _close_distinct(stream for stream in streams if not isinstance(stream, int))

