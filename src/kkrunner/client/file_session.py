"""Client-side staging and terminal result-file synchronization.

This session never submits, observes, waits for, or cancels a backend job. A
Run owns the session and invokes it before and after a distinct Job.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path, PurePosixPath

from kkrunner.client.execution_request import require_named_files, target_request
from kkrunner.files.manifest import (
    CacheEntry,
    FileEntry,
    FileManifest,
    FileSyncPolicy,
)
from kkrunner.files.paths import expand_local_candidates, file_path, rooted_literal_pattern
from kkrunner.files.queries import directory_digest, directory_digests, directory_members, local_file_signature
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

    def __init__(
        self, context, spec, *, files=None, directory=None,
        allow_live_streams=False,
    ):
        self.context = context
        self.spec = spec
        self._allow_live_streams = allow_live_streams
        from kkrunner.runs.model import WorkingDirectory

        if spec is None and (files is None or directory is None):
            raise ValueError("An observation session requires saved files and working directory")
        self._directory = WorkingDirectory(spec.directory) if directory is None else directory
        self._files = (FileManifest.from_spec(spec, directory=self._directory.local)
                       if files is None else files)
        self._streams = None
        if spec is not None and not context.target.is_local:
            require_named_files(spec, self._files, message="Remote execution requires named files")

    @property
    def files(self):
        return self._files

    @property
    def is_local(self):
        return self.context.target.is_local

    @property
    def files_are_local(self):
        return not self.context.transfers_files

    def _resolve_inputs(self, manifest):
        """Freeze input and cache members once, after preprocessing.

        The ordered mapping is keyed by execution pathname. Requiredness
        is combined across overlapping declarations. Declaration syntax no
        longer determines delivery grouping.
        """
        def pathname(entry):
            return entry.local_path if self.is_local else entry.remote_path

        declarations = [
            (role, entry, manifest.is_pattern(entry))
            for role, entries in (
                ("input", (manifest.input, manifest.stdin, *manifest.inputs)),
                ("cache", () if self.is_local else manifest.cache_entries),
            )
            for entry in entries if entry is not None
        ]
        patterns = {}
        for _, entry, pattern in declarations:
            if pattern:
                patterns.setdefault(pathname(entry), entry)
        if self.is_local:
            is_file = cache(os.path.isfile)
            expanded = {
                path: tuple(
                    replace(entry, local_path=member, availability_state="available")
                    for member in expand_local_candidates(path) if is_file(member)
                )
                for path, entry in patterns.items()
            }
        else:
            expanded = self.context.expand_inputs(patterns, manifest.mapping.remote_root) if patterns else {}

        plan = {}
        for role, entry, pattern in declarations:
            required = role == "input" and (
                entry is manifest.input or entry is manifest.stdin or not entry.optional
            )
            members = expanded[pathname(entry)] if pattern else (entry,)
            if pattern and not self.is_local and required and not members:
                raise FileNotFoundError(f"Local input pattern did not match any files: {entry.local_path}")
            for member in members:
                path = pathname(member)
                previous = plan.get(path)
                if previous is None:
                    plan[path] = _StagedInput(member, required, role == "input")
                    continue
                first = previous.entry
                if first.local_path != member.local_path or first.kind != member.kind:
                    raise ValueError(f"Input target collision: {path}")
                previous.required |= required
                previous.is_input |= role == "input"
        return plan

    def _needs_input_digest(self, item, digest_inputs):
        # The named main input is also part of the immediate ExecutionOutcome.
        # Its target contents must match the local copy even without history.
        primary = self._files.input
        return item.is_input and (digest_inputs or (
            primary is not None and primary.local_path == item.entry.local_path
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

        # A disjoint directory does not affect pending regular-file work.
        # Flush only when the directory and a pending path overlap.
        regular = {}
        for target, declaration in plan.items():
            entry, required = declaration.entry, declaration.required
            if entry.kind == "file":
                regular[target] = declaration
                continue
            directory = PurePosixPath(target)
            if any(directory in PurePosixPath(path).parents
                   or PurePosixPath(path) in directory.parents
                   for path in regular):
                await self._stage_regular_inputs(
                    regular, remote_root, plan, digest_inputs=digest_inputs,
                )
                regular.clear()
            exists, transferred, digest = await self._stage_directory(entry, required=required)
            if transferred:
                # Publication invalidates observations of containing trees
                # and of members replaced by this tree.
                for path, item in plan.items():
                    if item.digest is not None and (
                        directory in PurePosixPath(path).parents
                        or PurePosixPath(path) in directory.parents
                    ):
                        item.digest = None
            declaration.selected = exists
            declaration.digest = digest
        if regular:
            await self._stage_regular_inputs(
                regular, remote_root, plan, digest_inputs=digest_inputs,
            )

    async def _stage_regular_inputs(self, group, remote_root, plan, *, digest_inputs=True):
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
            observed = await transport.query_files(paths, digest=digest)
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
                        observed, = await transport.query_files([target], digest=True)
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
                # Only a transfer, not a retained overlapping declaration,
                # invalidates an earlier containing directory digest.
                for parent in PurePosixPath(target).parents:
                    if str(parent) in plan:
                        plan[str(parent)].digest = None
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
            )
            for target, digest in received.items():
                if target in group:
                    group[target].digest = digest

    async def _stage_directory(self, entry, *, required):
        """Apply the input transfer policy to complete directory contents."""
        source, target = entry.local_path, entry.remote_path
        policy = self.context.input_files
        local_exists = (False if policy == FileSyncPolicy.MISSING
                        else _local_directory_exists(source, role="input"))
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
        if policy == FileSyncPolicy.MISSING:
            if remote_exists:
                return True, False, None
            local_exists = _local_directory_exists(source, role="input")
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
                digest = await transport.put_directory(source, target)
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
            item["path"]: tuple(item["fingerprint"])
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
                    for entry in entries if self._files.is_pattern(entry)
                    or kind == "output" and entry.kind == "directory" and entry.source_pattern is None]
        if not patterns:
            return
        from kkrunner.files.availability import record_result_patterns

        manifest = self._files
        try:
            root = (manifest.mapping.remote_root if manifest.mapping is not None
                    else await self.context._resolved_remote_root())
            observations = []
            globs = [entry.remote_path for _, entry in patterns if entry.kind != "directory"]
            grouped = await self.context.target.query_file_groups(globs, root=root) if globs else {}
            by_pattern = {pattern: tuple(item["path"] for item in observed
                                         if item["status"] == "ok" and item["type"] == "file")
                          for pattern, observed in grouped.items()}
            # Reject missing required globs before walking unrelated trees.
            for kind, entry in patterns:
                if (entry.kind != "directory" and kind == "output" and required
                        and not entry.optional and not by_pattern[entry.remote_path]):
                    raise FileNotFoundError(f"Declared remote output pattern did not match any files: {entry.remote_path}")
            trees = [entry.remote_path for _, entry in patterns if entry.kind == "directory"]
            if trees:
                by_pattern.update(await self.context.target.call(
                    Operation.standalone(directory_members), trees, root=root,
                ))
            for kind, declaration in patterns:
                pattern = declaration.remote_path
                matches = by_pattern[pattern]
                if not matches and kind == "output" and required and not declaration.optional:
                    raise FileNotFoundError(f"Declared remote output did not exist: {pattern}")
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
                                     declaration, member_count, versions):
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
            observed, local_info = await self._query_output_candidates(
                [(entry.local_path, entry.remote_path) for entry in candidates],
            )
        else:
            observed = await transport.query_files(
                [entry.remote_path for entry in candidates],
            ) if candidates else ()
        by_path = {item["path"]: item for item in observed}
        if (declaration is not None and required and candidates
                and len(candidates) == member_count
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
                    item, info=local_info.get(remote),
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

        if downloads:
            root = self._files.mapping.remote_root if self._files.mapping is not None else None
            if declaration is None:
                for remote, local in downloads:
                    version = await transport.get_file(remote, local, source_directory=root)
                    record_version(local, version)
                    changes[local] = ("available", None)
            else:
                received = await transport.get_files(
                    downloads, source_directory=root if root is not None else await self.context._resolved_remote_root(),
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
        baseline = before.get(remote) if cache else None
        if baseline is not None:
            digest = await transport.call(Operation.standalone(directory_digest), remote)
            if digest is None:
                raise ValueError(f"Cannot identify cache directory contents: {remote}")
            if ("directory", digest) == baseline:
                return False

        if _local_directory_exists(local, role="output"):
            if policy != FileSyncPolicy.ALWAYS:
                if digest is None:
                    digest = await transport.call(
                        Operation.standalone(directory_digest), remote,
                    )
                if cache and digest is None:
                    raise ValueError(f"Cannot identify cache directory contents: {remote}")
                local_digest = directory_digest(local)
                if digest is not None and digest == local_digest:
                    return True
            if policy in (FileSyncPolicy.MISSING, FileSyncPolicy.NEVER):
                return False
        if policy == FileSyncPolicy.NEVER:
            return False
        await transport.get_directory(
            remote, local,
            source_directory=self._files.mapping.remote_root if self._files.mapping is not None else None,
        )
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
                    if kind == "output" and entry.kind == "directory" and entry.source_pattern is None:
                        patterns.append(entry)
            groups = [(entry, None) for entry in concrete.values()
                      if entry.source_pattern is None and entry not in patterns]
            for pattern in patterns:
                paths = membership.pop((kind, pattern.local_path), None)
                if paths is None:
                    raise ValueError("Frozen result plan lacks recorded pattern membership")
                members = tuple(concrete.get(path) for path in paths)
                if any(member is None or (pattern.kind != "directory" and member.kind != "file")
                       for member in members):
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
                        if declaration is not None and declaration.kind == "directory":
                            # Directory members carry existence only. Create the
                            # frozen empty directories and collect all regular
                            # members with the existing wildcard transfer path.
                            for member in candidates:
                                if member.kind != "directory":
                                    continue
                                path = Path(member.local_path)
                                path.absolute().relative_to(self.context.local_root)
                                if path.parent.resolve() != path.parent:
                                    raise ValueError(f"Local directory output crosses a symbolic link: {path}")
                                present = _local_directory_exists(path, role="output")
                                if not present and self.context.output_files != FileSyncPolicy.NEVER:
                                    path.mkdir(parents=True, exist_ok=True)
                                    present = True
                                progress[member.local_path] = ("available" if present else "skipped", None)
                            regular = [member for member in candidates if member.kind == "file"]
                            await self._collect_regular_files(
                                regular, kind=kind, before=before, changes=progress,
                                required=False, declaration=declaration,
                                member_count=len(regular), versions=versions,
                            )
                        elif candidates and candidates[0].kind == "directory":
                            member = candidates[0]
                            published = await self._collect_directory(
                                member, kind=kind, required=mandatory, before=before,
                            )
                            progress[member.local_path] = ("available" if published else "skipped", None)
                        else:
                            await self._collect_regular_files(
                                candidates, kind=kind, before=before, changes=progress,
                                required=mandatory, declaration=declaration,
                                member_count=len(members), versions=versions,
                            )
                        if declaration is not None:
                            if declaration.kind == "directory":
                                if not members:
                                    progress[entry.local_path] = ("skipped", None)
                            else:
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
                    await transport.query_files(paths, digest=digest or False)}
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
                                await transport.query_files(needed, digest=True))
        return tuple(observed[path] for path in paths), local_info

    def _output_file_action(self, local, remote, required, entry, *, info):
        """Return whether to transfer and the identity of a matching retained file."""
        if entry["status"] != "ok" or entry["type"] != "file":
            if required:
                raise FileNotFoundError(f"Declared remote output file was not created: {remote}")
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

    @staticmethod
    def _sync_upload_sources(plan):
        """Synchronize local upload sources before contacting the target."""
        from kkrunner.support.durability import fsync_directory, sync_file_data

        directories = set()
        for item in plan.values():
            entry = item.entry
            if item.is_input and entry.kind == "file" and os.path.isfile(entry.local_path):
                sync_file_data(entry.local_path)
                directories.add(os.path.dirname(entry.local_path))
        for directory in sorted(directories):
            fsync_directory(directory)

    async def _capture_staged_files(self, manifest, plan, *, sync, digest_inputs=True):
        """Complete the receipts of selected inputs and capture cache baselines."""
        inputs = {target: item for target, item in plan.items() if item.selected and item.is_input}
        if not self.context.transfers_files:
            from kkrunner.files.availability import snapshot_paths

            # Both local and shared staging have already selected the exact
            # members. The capture owns durability and strict validation.
            return manifest.caches, snapshot_paths(
                {os.path.abspath(item.entry.local_path): item.entry.kind
                 for item in inputs.values()
                 if item.entry.kind == "file" or self._needs_input_digest(item, digest_inputs)},
                sync=sync, digest_regular_files=digest_inputs,
            )

        capture_caches = bool(manifest.caches) and self.context.output_files != FileSyncPolicy.NEVER
        cache_directories = ()
        if capture_caches:
            exact, signatures, cache_directories = await self._cache_observations(manifest)
        transport = self.context.target
        files = [target for target, item in inputs.items()
                 if item.entry.kind == "file" and item.digest is None
                 and self._needs_input_digest(item, digest_inputs)]
        if files:
            observed = await transport.query_files(files, digest=True)
            for item in observed:
                if "digest" in item:
                    inputs[item["path"]].digest = item["digest"]

        def staged_digest(path):
            item = plan.get(path)
            return item.digest if item is not None and item.selected else None

        directories = list(dict.fromkeys((
            *(target for target, item in inputs.items()
              if item.entry.kind == "directory" and item.digest is None
              and self._needs_input_digest(item, digest_inputs)),
            *(target for target in cache_directories if staged_digest(target) is None),
        )))
        receipts = (await transport.call(Operation.standalone(directory_digests), directories)
                    if directories else {})
        for target, digest in receipts.items():
            if target in inputs:
                inputs[target].digest = digest

        caches = manifest.caches
        if capture_caches:
            for path in cache_directories:
                digest = staged_digest(path) or receipts[path]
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
            FileVersion(item.entry.local_path, fingerprint=None, digest=item.digest, kind=item.entry.kind)
            for item in inputs.values() if item.digest is not None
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

    @classmethod
    def from_attachment(cls, target, execution, files, *, spec=None):
        """Restore file declarations and their mapping without target I/O."""
        from kkrunner.client.file_context import FileContext
        if not target.is_local and execution.directory.remote is None:
            raise ValueError("Remote run lacks working directory")
        directory = execution.directory
        if target.is_local and directory.remote is not None:
            directory = replace(directory, remote=None)
        return cls(FileContext(target, files.mapping), spec, files=files, directory=directory)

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

    async def prepare_submission_async(self, *, sync=True, digest_inputs=True):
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
        try:
            directory, manifest = await self.submission_footprint_async()
            if self.is_local:
                request = target_request(
                    self.spec, directory, manifest,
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
            await self._stage_inputs(
                plan, remote_root, digest_inputs=digest_inputs,
            )
            caches, versions = await self._capture_staged_files(
                manifest, plan, sync=sync, digest_inputs=digest_inputs,
            )
            if not self.is_local:
                request = target_request(
                    self.spec, directory, manifest,
                    staged_paths={target: item.entry.local_path for target, item in plan.items()
                                  if item.selected},
                )
            self._files = replace(manifest, caches=caches, input_versions=versions)
            return request
        except Exception as exc:
            # Preserve local validation errors; remote preparation reports
            # failure before a native calculation has been launched.
            if self.is_local and not isinstance(exc, OSError):
                raise
            raise SubmissionNotStarted(str(exc)) from exc

    def local_call_io(self, detached=False, *, use_stdin=True):
        """Borrow local live streams for an in-process backend invocation."""
        if detached:
            for value in (self.spec.output_file, self.spec.error_file):
                if value is None or isinstance(value, (str, bytes, os.PathLike)):
                    continue
                file_path(value, self._directory.local, required=True)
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
                await self._collect_remote_results(required)
                # A previously discovered wildcard child may have disappeared
                # before a retry. Only a synchronization decision can publish it.
                self._files = self._files.skip_pending_files()
            failures = self._files.failed_files
            if failures:
                error = FileNotFoundError if local else OSError
                raise error(failures[0].availability_message or "File collection failed")
            from kkrunner.files.availability import snapshot_result_files

            self._files = snapshot_result_files(
                self._files, sync=sync, digest_regular_files=digest_regular_files or not local,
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

