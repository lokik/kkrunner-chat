"""Client-side staging and terminal result-file synchronization.

This session never submits, observes, waits for, or cancels a backend job. A
Run owns the session and invokes it before and after a distinct Job.
"""

from __future__ import annotations

import os
import stat
from dataclasses import replace

from kkrunner.client.execution_request import local_request, target_request
from kkrunner.files.manifest import (
    CacheEntry,
    FileEntry,
    FileManifest,
    FileSyncPolicy,
)
from kkrunner.files.paths import file_path, rooted_literal_pattern
from kkrunner.files.queries import directory_digest, directory_digests, local_file_signature
from kkrunner.files.streams import _close_distinct
from kkrunner.files.versions import FileVersion, file_digest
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
            for value, entry in (
                (spec.input_file, self._files.input),
                (spec.stdin, self._files.stdin),
                (spec.output_file, self._files.stdout),
                (spec.error_file, self._files.stderr),
            ):
                if value is not None and (entry is None or entry.local_path is None):
                    raise ValueError("Remote execution requires named files")

    @property
    def files(self):
        return self._files

    @property
    def remote_directory(self):
        return self._remote_directory

    def _set_file_availability(self, local, state, message=None):
        self._files = self._files.with_file_availabilities({local: (state, message)})

    @property
    def is_local(self):
        return self.context.target.is_local

    @property
    def files_are_local(self):
        return not self.context.transfers_files

    async def _stage_file(self, entry, used, *, required=True, uploads=None, remote_values=None):
        if entry is None:
            return
        source, target = entry.local_path, entry.remote_path
        previous = used.get(target)
        if previous is not None:
            if previous != source:
                raise ValueError(f"Remote input target collision: {target}")
            return

        if not self.context.transfers_files and not os.path.isfile(source):
            if required:
                raise FileNotFoundError(f"Shared input file does not exist: {source}")
            return
        policy = self.context.input_files
        if policy == FileSyncPolicy.NEVER:
            used[target] = source
            return

        # Only CHANGED needs content identity to decide whether to upload.
        # ALWAYS with a local source does not need to inspect the target at all.
        # The authoritative input digest is captured after staging.
        compare = policy == FileSyncPolicy.CHANGED
        local_value = local_file_signature(source)
        if policy == FileSyncPolicy.ALWAYS and local_value is None and required:
            raise FileNotFoundError(f"Local input file does not exist: {source}")
        if policy == FileSyncPolicy.ALWAYS and local_value is not None:
            remote_value = None
        elif remote_values is not None:
            remote_value = remote_values.get(target)
        elif compare and local_value is not None:
            remote_value = await self.context.target.file_digest(target)
        else:
            # Without a local source only existence matters. Capture the
            # authoritative target digest after staging, not twice.
            remote_value = await self.context.target.file_signature(target)

        # A digest only affects CHANGED when both copies exist. The final
        # target identity is captured separately after staging.
        if compare and local_value is not None and remote_value is not None:
            local_value = file_digest(source, missing_ok=True)

        if local_value is None and remote_value is None:
            if required:
                raise FileNotFoundError(f"Input file exists neither locally nor remotely: {source}")
            return

        if policy.should_transfer(local_value, remote_value):
            if uploads is None:
                await self.context.target.put_file(source, target)
            else:
                uploads.append((source, target))

        used[target] = source

    async def _stage_directory(self, entry, used, *, required=True):
        """Apply the input transfer policy to complete directory contents."""
        source, target = entry.local_path, entry.remote_path
        previous = used.get(target)
        if previous is not None:
            if previous != source:
                raise ValueError(f"Remote input target collision: {target}")
            return
        if not self.context.transfers_files and not os.path.isdir(source):
            if required:
                raise FileNotFoundError(f"Shared input directory does not exist: {source}")
            return
        policy = self.context.input_files
        if policy == FileSyncPolicy.NEVER:
            used[target] = source
            return
        local_exists = _local_directory_exists(source, role="input")
        transport = self.context.target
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
                remote_exists = True
        if remote_exists:
            used[target] = source
        elif required:
            raise FileNotFoundError(f"Required directory exists neither locally nor on target: {source}")

    async def _stage_input_pattern(self, matches, used, remote_root, *, required=True):
        """Stage a concrete, previously resolved local input set."""
        if not matches:
            return
        policy = self.context.input_files
        pending = [match.remote_path for match in matches if match.remote_path not in used]
        values = None
        if pending and policy in (FileSyncPolicy.CHANGED, FileSyncPolicy.MISSING):
            compare = policy == FileSyncPolicy.CHANGED
            observed = await self.context.target.query_files(pending, digest=compare)
            values = {
                item["path"]: item.get("digest") if compare else True
                for item in observed if item["status"] == "ok" and item["type"] == "file"
            }
        uploads = []
        for match in matches:
            await self._stage_file(match, used, required=required, uploads=uploads,
                                   remote_values=values)
        if uploads:
            await self.context.target.put_files(
                uploads, source_directory=self.context.local_root,
                destination_directory=remote_root,
            )

    async def _prepare_cache_files(self, used, manifest, input_patterns):
        exact = []
        patterns = []
        remote_root = manifest.mapping.remote_root

        for cache in manifest.caches:
            entry = cache.file
            if manifest.is_pattern(entry):
                patterns.append(entry.remote_path)
                await self._stage_input_pattern(
                    input_patterns[entry.local_path], used, remote_root, required=False,
                )
            else:
                if entry.kind == "directory":
                    await self._stage_directory(entry, used, required=False)
                else:
                    await self._stage_file(entry, used, required=False)
                # The declaration remains even when no existing cache was staged.
                exact.append(entry.remote_path)

        signatures = {}
        if self.context.output_files != FileSyncPolicy.NEVER and (patterns or exact):
            # Capture pre-run baselines after staging in one metadata request.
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
            if cache_directories:
                digests = await self.context.target.call(
                    Operation.standalone(directory_digests), cache_directories,
                )
                for path in cache_directories:
                    digest = digests[path]
                    if digest is None:
                        raise ValueError(f"Cannot identify cache directory contents: {path}")
                    signatures[path] = ("directory", digest)

        exact = set(exact)
        return (
            *(replace(cache, before=signatures.get(cache.file.remote_path))
              if cache.file.remote_path in exact else cache for cache in manifest.caches),
            *(CacheEntry(FileEntry(remote_path=remote), before)
              for remote, before in signatures.items() if remote not in exact),
        )

    async def _sync_output_entry(self, local, remote, required, *, kind="file"):
        """Synchronize one concrete output and record its availability."""
        try:
            available = await self._sync_one_output(local, remote, required, kind=kind)
        except Exception as exc:
            self._set_file_availability(local, "failed", str(exc))
            raise
        self._set_file_availability(local, "available" if available else "skipped")

    def _pattern_declarations(self, kind):
        entries = (
            (cache.file for cache in self._files.caches) if kind == "cache"
            else self._files.outputs
        )
        return tuple(entry for entry in entries if entry.collect
                     and entry.local_path is not None and entry.remote_path is not None
                     and self._files.is_pattern(entry))

    async def _resolve_result_patterns(self, required, on_resolved):
        """Freeze all remote output/cache glob members before any download."""
        state = self._files.remote_patterns_resolved
        if state is False:
            raise OSError(self._files.availability_message or "Remote pattern discovery failed")
        patterns = [(kind, entry) for kind in ("output", "cache")
                    for entry in self._pattern_declarations(kind)]
        if state is True:
            if {(kind, entry.local_path) for kind, entry in patterns} != {
                (kind, pattern) for kind, pattern, _ in self._files.result_pattern_members
            }:
                raise ValueError("Frozen result plan lacks recorded pattern membership")
            return
        if not patterns:
            return
        manifest = self._files
        known_paths = {entry.local_path for entry in manifest.result_files}
        concrete = {
            (kind, entry.local_path): entry.remote_path
            for kind, entries in (
                ("output", (manifest.stdout, manifest.stderr, *manifest.outputs)),
                ("cache", (cache.file for cache in manifest.caches)),
            )
            for entry in entries
            if entry is not None and entry.collect and entry.kind == "file"
            and entry.local_path is not None and entry.remote_path is not None
            and not manifest.is_pattern(entry)
        }
        new_outputs, new_caches, membership = [], [], []
        mapped = {}
        try:
            root = (manifest.mapping.remote_root if manifest.mapping is not None
                    else await self.context._resolved_remote_root())
            for kind, declaration in patterns:
                pattern = declaration.remote_path
                observed = await self.context.target.query_files([pattern], root=root)
                matches = [item["path"] for item in observed
                           if item["status"] == "ok" and item["type"] == "file"]
                if not matches and kind == "output" and required and not declaration.optional:
                    raise FileNotFoundError(f"Declared remote output pattern did not match any files: {pattern}")
                members = {}
                for remote in matches:
                    if kind == "output" and manifest.output_excluded(remote, remote=True):
                        continue
                    if remote not in mapped:
                        mapped[remote] = os.fspath(self.context._unmap_path(remote, root))
                    local = mapped[remote]
                    if local not in known_paths:
                        known_paths.add(local)
                        member = FileEntry(
                            local_path=local, remote_path=remote, availability_state="pending",
                            source_pattern=declaration.local_path,
                        )
                        concrete[kind, local] = remote
                        if kind == "output":
                            new_outputs.append(member)
                        else:
                            new_caches.append(CacheEntry(member))
                    if concrete.get((kind, local)) == remote:
                        members[local] = None
                membership.append((kind, declaration.local_path, tuple(members)))
        except Exception as exc:
            # Do not publish a partial expansion or perform any transfers.
            self._files = replace(self._files.fail_pending_files(str(exc)),
                                  remote_patterns_resolved=False)
            if on_resolved is not None:
                on_resolved(self._files)
            raise
        self._files = replace(
            manifest, outputs=(*manifest.outputs, *new_outputs),
            caches=(*manifest.caches, *new_caches), remote_patterns_resolved=True,
            result_pattern_members=tuple(membership),
        )
        if on_resolved is not None:
            on_resolved(self._files)

    async def _sync_patterns(self, declarations, *, kind, required=False, seen_remote):
        """Transfer only previously discovered concrete members; never expand."""
        mapping = self._files.mapping
        remote_root = mapping.remote_root if mapping is not None else await self.context._resolved_remote_root()
        cache_before = ({cache.file.remote_path: cache.before for cache in self._files.caches
                         if cache.file.local_path is None} if kind == "cache" else {})
        entries = (
            tuple(cache.file for cache in self._files.caches) if kind == "cache"
            else (self._files.stdout, self._files.stderr, *self._files.outputs)
        )
        concrete = {entry.local_path: entry for entry in entries
                    if entry is not None and entry.local_path is not None}
        membership = {pattern: members for role, pattern, members in self._files.result_pattern_members
                      if role == kind}
        transport = self.context.target
        policy = self.context.output_files
        compare = kind == "output" or policy == FileSyncPolicy.NEVER
        available_paths = {entry.local_path for entry in self._files.result_files
                           if entry.availability_state == "available"}
        for declaration in declarations:
            pattern = declaration.remote_path
            local_pattern = declaration.local_path
            mandatory = required and not declaration.optional
            members = tuple(concrete[path] for path in membership[local_pattern])
            availability = {}
            try:
                candidates = []
                for entry in members:
                    remote = entry.remote_path
                    if remote in seen_remote:
                        continue
                    seen_remote.add(remote)
                    if self._published_locally(entry) or entry.availability_state == "skipped":
                        continue
                    if policy == FileSyncPolicy.NEVER and not os.path.exists(entry.local_path):
                        availability[entry.local_path] = ("skipped", None)
                        continue
                    if (kind == "cache" and policy == FileSyncPolicy.MISSING
                            and local_file_signature(entry.local_path) is not None):
                        availability[entry.local_path] = ("skipped", None)
                        continue
                    availability[entry.local_path] = ("pending", None)
                    candidates.append(entry)
                # No root argument: query_files treats these names as literals.
                if compare:
                    observed, digest = await self._query_output_candidates(
                        [(entry.local_path, entry.remote_path) for entry in candidates],
                    )
                else:
                    observed = await transport.query_files(
                        [entry.remote_path for entry in candidates],
                    ) if candidates else ()
                by_path = {item["path"]: item for item in observed}
                # A required pattern requires a match, not every individual
                # member. A disappeared member must not publish stale local data.
                if (mandatory and members and len(candidates) == len(members)
                        and all(item["status"] == "missing" for item in observed)):
                    raise FileNotFoundError(f"Declared remote output pattern no longer has any files: {pattern}")
                downloads = []
                for entry in candidates:
                    local, remote = entry.local_path, entry.remote_path
                    item = by_path[remote]
                    if compare:
                        available, transfer = self._output_file_action(
                            local, remote, mandatory and item["status"] != "missing", item,
                            compare=digest,
                        )
                    else:
                        signature = ((item["size"], item["mtime_ns"])
                                     if item["status"] == "ok" and item["type"] == "file" else None)
                        available = transfer = signature is not None and signature != cache_before.get(remote)
                    if transfer:
                        downloads.append((remote, local))
                    else:
                        availability[local] = ("available" if available else "skipped", None)
                if downloads:
                    await transport.get_files(downloads, source_directory=remote_root,
                                              destination_directory=self.context.local_root)
                for _, local in downloads:
                    availability[local] = ("available", None)
                available_paths.difference_update(availability)
                available_paths.update(path for path, (state, _) in availability.items()
                                       if state == "available")
                available = any(entry.local_path in available_paths for entry in members)
                availability[local_pattern] = ("available" if available else "skipped", None)
                if available:
                    available_paths.add(local_pattern)
                else:
                    available_paths.discard(local_pattern)
            except Exception as exc:
                availability[local_pattern] = ("failed", str(exc))
                raise
            finally:
                self._files = self._files.with_file_availabilities(availability)

    @staticmethod
    def _published_locally(entry):
        """A previous collection already published this concrete artifact."""
        return entry.availability_state == "available" and (
            os.path.isdir(entry.local_path) if entry.kind == "directory"
            else os.path.isfile(entry.local_path)
        )

    async def _sync_output_files(self, required):
        # Primary streams are ordinary output files, not a reconstruction
        # of the live FOLLOW stream. NEVER disables transfers for all outputs;
        # existing identical copies (including shared mounts) remain usable.
        required = required and self.context.output_files != FileSyncPolicy.NEVER
        manifest = self._files
        patterns = []
        seen_remote = set()
        for entry in (manifest.stdout, manifest.stderr, *manifest.outputs):
            if (entry is None or not entry.collect or entry.source_pattern is not None
                    or entry.remote_path is None or entry.local_path is None):
                continue
            if manifest.is_pattern(entry):
                patterns.append(entry)
                continue
            if entry.remote_path in seen_remote:
                continue
            seen_remote.add(entry.remote_path)
            # A completed transfer belongs to this run even if its remote
            # source is no longer available on a later collection attempt.
            if self._published_locally(entry):
                continue
            await self._sync_output_entry(
                entry.local_path, entry.remote_path, required and not entry.optional,
                kind=entry.kind,
            )

        if patterns:
            await self._sync_patterns(
                patterns, kind="output", required=required, seen_remote=seen_remote,
            )

    async def _sync_one_output(self, local, remote, required, *, kind="file"):
        policy = self.context.output_files
        if policy == FileSyncPolicy.NEVER and not os.path.exists(local):
            return False
        if kind == "directory":
            entry = (await self.context.target.query_files([remote]))[0]
            if entry["status"] == "missing":
                if required:
                    raise FileNotFoundError(f"Required directory output not created: {remote}")
                return False
            if entry["status"] != "ok" or entry["type"] != "directory":
                raise ValueError(f"Declared directory output is not a directory: {remote}")
            return await self._sync_directory_output(local, remote)
        (entry,), compare = await self._query_output_candidates([(local, remote)])
        available, transfer = self._output_file_action(local, remote, required, entry, compare=compare)
        if transfer:
            await self.context.target.get_file(remote, local)
        return available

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

    async def _sync_directory_output(self, local, remote, *, remote_digest=None):
        """Synchronize an existing target directory; reuse an observed digest."""
        policy = self.context.output_files
        if _local_directory_exists(local, role="output"):
            if policy != FileSyncPolicy.ALWAYS:
                if remote_digest is None:
                    remote_digest = await self.context.target.call(
                        Operation.standalone(directory_digest), remote,
                    )
                local_digest = directory_digest(local)
                if remote_digest is not None and remote_digest == local_digest:
                    return True
            if policy in (FileSyncPolicy.MISSING, FileSyncPolicy.NEVER):
                return False
        if policy == FileSyncPolicy.NEVER:
            return False
        await self.context.target.get_directory(remote, local)
        return True

    def _output_file_action(self, local, remote, required, entry, *, compare=True):
        """Decide availability and transfer using the same exact/pattern policy."""
        if entry["status"] != "ok" or entry["type"] != "file":
            if required:
                raise FileNotFoundError(f"Declared remote output file was not created: {remote}")
            return False, False
        policy = self.context.output_files
        if policy == FileSyncPolicy.ALWAYS or not compare:
            return True, True
        remote_digest = entry["digest"]
        local_digest = file_digest(local, missing_ok=True)
        if policy.should_transfer(remote_digest, local_digest):
            return True, True
        # MISSING can preserve a stale copy which must not become an artifact.
        return local_digest is not None and local_digest == remote_digest, False

    async def _sync_cache_entry(self, local, remote, before, *, kind="file"):
        """Synchronize one concrete cache using its pre-run signature."""
        policy = self.context.output_files
        available = False
        try:
            if policy == FileSyncPolicy.NEVER:
                available = await self._sync_one_output(local, remote, False, kind=kind)
            elif kind == "directory":
                if not (policy == FileSyncPolicy.MISSING and os.path.isdir(local)):
                    entry = (await self.context.target.query_files([remote]))[0]
                    if entry["status"] != "missing":
                        if entry["status"] != "ok" or entry["type"] != "directory":
                            raise ValueError(f"Declared directory cache is not a directory: {remote}")
                        digest = await self.context.target.call(
                            Operation.standalone(directory_digest), remote,
                        )
                        if digest is None:
                            raise ValueError(f"Cannot identify cache directory contents: {remote}")
                        if ("directory", digest) != before:
                            available = await self._sync_directory_output(local, remote, remote_digest=digest)
            elif not (policy == FileSyncPolicy.MISSING and local_file_signature(local) is not None):
                after = await self.context.target.file_signature(remote)
                if after is not None and after != before:
                    await self.context.target.get_file(remote, local)
                    available = True
        except Exception as exc:
            self._set_file_availability(local, "failed", str(exc))
            raise
        self._set_file_availability(local, "available" if available else "skipped")

    async def _sync_cache_files(self):
        exact = set()
        patterns = []
        for cache in self._files.caches:
            entry = cache.file
            if entry.remote_path is None or entry.local_path is None or entry.source_pattern is not None:
                continue
            if self._files.is_pattern(entry):
                patterns.append(entry)
            else:
                exact.add(entry.remote_path)
                if self._published_locally(entry):
                    continue
                await self._sync_cache_entry(
                    entry.local_path, entry.remote_path, cache.before, kind=entry.kind,
                )

        if patterns:
            await self._sync_patterns(patterns, kind="cache", seen_remote=exact)

    async def _prepare_request(self, remote_directory, manifest, *, sync):
        from kkrunner.support.durability import fsync_directory, sync_file_data

        used = {}
        # Resolve all local source patterns before the first upload. The
        # staging routines below consume only these exact source/target pairs.
        input_patterns = {}
        for entries, required in ((manifest.inputs, True),
                                  ((cache.file for cache in manifest.caches), False)):
            for entry in entries:
                if not manifest.is_pattern(entry):
                    continue
                if entry.local_path not in input_patterns:
                    input_patterns[entry.local_path] = self.context.expand_input(
                        entry, manifest.mapping.remote_root,
                    )
                if required and not entry.optional and not input_patterns[entry.local_path]:
                    raise FileNotFoundError(f"Local input pattern did not match any files: {entry.local_path}")

        if sync:
            local_inputs = dict.fromkeys(
                path for entry in manifest.input_entries
                for path in (
                    tuple(match.local_path for match in input_patterns[entry.local_path])
                    if entry.local_path in input_patterns else (entry.local_path,)
                )
            )
            directories = set()
            for path in local_inputs:
                if os.path.isfile(path):
                    sync_file_data(path)
                    directories.add(os.path.dirname(path))
            for directory in sorted(directories):
                fsync_directory(directory)
        await self._stage_file(manifest.input, used)
        await self._stage_file(manifest.stdin, used)
        for entry in manifest.inputs:
            required = not entry.optional
            if manifest.is_pattern(entry):
                await self._stage_input_pattern(
                    input_patterns[entry.local_path], used, manifest.mapping.remote_root,
                    required=required,
                )
            elif entry.kind == "directory":
                await self._stage_directory(entry, used, required=required)
            else:
                await self._stage_file(entry, used, required=required)

        # Only cache staging can add non-input paths to the staging map.
        inputs = dict(used) if manifest.caches else used
        caches = (await self._prepare_cache_files(used, manifest, input_patterns)
                  if manifest.caches else ())

        request = target_request(
            self.spec, remote_directory, manifest,
            path=lambda entry: entry.remote_path, staged_paths=used,
        )
        versions = await self._input_versions(manifest, inputs)
        return request, replace(manifest, caches=caches, input_versions=versions)

    async def _input_versions(self, manifest, inputs):
        directories = {entry.local_path for entry in manifest.input_entries if entry.kind == "directory"}
        paths = {
            target: (local, "directory" if local in directories else "file")
            for target, local in inputs.items()
        }
        if not self.context.transfers_files:
            # Shared input staging already selected and validated exact members.
            # Do not expand the original declarations again after synchronization.
            return tuple(FileVersion.capture(local, kind=kind, require_digest=True)
                         for local, kind in sorted(paths.values()))

        transport = self.context.target
        files = [target for target, (_, kind) in paths.items() if kind == "file"]
        observed = await transport.query_files(files, digest=True) if files else ()
        digests = {item["path"]: item["digest"] for item in observed if "digest" in item}
        directories = [target for target, (_, kind) in paths.items() if kind == "directory"]
        if directories:
            digests.update(await transport.call(Operation.standalone(directory_digests), directories))
        return tuple(
            FileVersion(local, fingerprint=None, digest=digest, kind=kind)
            for target, (local, kind) in paths.items()
            if (digest := digests.get(target)) is not None
        )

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
        from kkrunner.files.availability import snapshot_file_entries

        if self.is_local:
            directory, manifest = await self.submission_footprint_async()
            request = local_request(
                self.spec, directory.local, manifest,
                allow_live_streams=self._allow_live_streams,
            )
            try:
                self._flush_declared_handles()
                versions = snapshot_file_entries(
                    manifest.input_entries, sync=sync,
                    is_pattern=manifest.is_pattern,
                )
                return request, replace(manifest, input_versions=versions)
            except OSError as exc:
                raise SubmissionNotStarted(str(exc)) from exc

        try:
            directory, manifest = await self.submission_footprint_async()
            if (manifest.stdout is not None and manifest.stderr is not None
                    and manifest.stdout.local_path == manifest.stderr.local_path):
                raise ValueError("Remote stdout and stderr must have distinct output files")
            self._flush_declared_handles()
            await self.context.target.run(("mkdir", "-p", "--", directory.target))
            return await self._prepare_request(directory.target, manifest, sync=sync)
        except Exception as exc:
            # No native calculation has been launched.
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
            if self.is_local:
                self._remote_directory = os.path.abspath(self._local_directory)
            else:
                manifest = await self.context.map_manifest(self._files)
                self._remote_directory = self.context._map_path(
                    self._local_directory, manifest.mapping.remote_root,
                )
                self._files = manifest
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
                await self._sync_output_files(required=required)
                await self._sync_cache_files()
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

