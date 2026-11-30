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
    InputFiles,
)
from kkrunner.files.paths import directory_entry_path, rooted_literal_pattern
from kkrunner.files.queries import (
    checked_files, discover_members, ensure_directories, local_file_signature, query_files,
)
from kkrunner.files.versions import FileVersion, FileVersionCaptureError
from kkrunner.runs.base import RunState, SubmissionNotStarted
from kkrunner.support.async_utils import run_blocking
from kkrunner.support.client_loop import run_on_client_loop_sync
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


async def _observe_file_pairs(target, candidates, *, local_observe=None, digest_paths=()):
    """Observe concrete remote paths and optionally compare their local copies.

    A digest is needed only for a possible content match or independent
    identity consumption. Refresh local metadata after each remote query
    and batch any newly necessary content observations.
    """
    if not candidates:
        return {}, {}
    def observe_local():
        return {remote: local_observe(entry.local_path) for remote, entry in candidates.items()}

    local_info = await run_blocking(observe_local) if local_observe is not None else {}
    digest = {remote: info.st_size if stat.S_ISREG(info.st_mode) else None
              for remote, info in local_info.items() if info is not None}
    for remote in digest_paths:
        if remote in candidates:
            digest.setdefault(remote, None)
    selection = (True if local_observe is None and len(digest) == len(candidates)
                 else digest or False)
    observed = {item["path"]: item for item in
                await file_transport.query_target_files(target, list(candidates), digest=selection)}
    if local_observe is not None:
        while True:
            comparable = await run_blocking(observe_local)
            local_info = comparable
            needed = [
                remote for remote, info in comparable.items()
                if observed[remote]["status"] == "ok" and observed[remote]["type"] == "file"
                and info is not None and "digest" not in observed[remote]
                and (not stat.S_ISREG(info.st_mode) or info.st_size == observed[remote]["size"])
            ]
            if not needed:
                break
            observed.update((item["path"], item) for item in
                            await file_transport.query_target_files(target, needed, digest=True))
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
            version = FileVersion.capture(local, require_digest=True)
        except FileNotFoundError:
            pass
        local_value = None if version is None else version.digest
    return local_value, remote_value, version


class FileSession:
    """Work with the mapped files of one staging or collection operation."""

    def __init__(self, target, files, directory, *, mapping=None):
        self.target = target
        if files.mapping is not None:
            if mapping is not None:
                raise ValueError("A committed mapping cannot have a new mapping declaration")
            committed = files.mapping.validated()
            if committed is not files.mapping:
                files = replace(files, mapping=committed)
        self._files = files
        self._directory = directory
        self._mapping = mapping

    @property
    def input_policy(self):
        if self.files_are_local or self.files.mapping is None:
            return FileSyncPolicy.NEVER
        return FileSyncPolicy(self.files.input_sync)

    @property
    def output_policy(self):
        if self.files_are_local or self.files.mapping is None:
            return FileSyncPolicy.NEVER
        return FileSyncPolicy(self.files.output_sync)

    @property
    def local_root(self):
        return Path(self.files.mapping.local_root)

    @property
    def files(self):
        return self._files

    @property
    def is_local(self):
        return self.target.is_local

    @property
    def files_are_local(self):
        return not file_transport.requires_file_transfer(
            self.target, shared_filesystem=self.files.shared_filesystem,
        )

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
        separate = not self.files_are_local
        policy = self.input_policy
        remote_root = None if self.is_local else manifest.mapping.remote_root
        patterns = {}
        local_requests, remote_requests = {}, {}
        for _, entry, syntax in declarations:
            if syntax == "pattern":
                key = pathname(entry)
                if key not in patterns:
                    patterns[key] = (entry.local_path if self.is_local else
                                     os.fspath(manifest.mapping.map_remote(key)), syntax)
                local_requests[patterns[key]] = None
            elif syntax == "tree":
                if not separate or policy != FileSyncPolicy.NEVER:
                    local_requests[entry.local_path, syntax] = None
                if separate:
                    remote_requests[entry.remote_path, syntax] = None
        local = dict(zip(local_requests, await run_blocking(
            discover_members, local_requests, root=None if self.is_local else self.local_root,
            reject_file_aliases=not self.is_local,
        ))) if local_requests else {}
        remote = dict(zip(remote_requests, await self.target.call_async(
            Operation.standalone(discover_members), list(remote_requests), root=remote_root,
        ))) if remote_requests else {}

        @cache
        def map_target(path):
            return str(PurePosixPath(remote_root).joinpath(
                *Path(path).relative_to(self.local_root).parts,
            ))

        map_other = None if self.is_local else map_target
        map_source = None if self.is_local else manifest.mapping.map_remote

        plan = {}
        input_targets = set()

        def select(member, role, required):
            path = pathname(member)
            if role == "input":
                input_targets.add(path)
            previous = plan.get(path)
            if previous is not None:
                if previous.local_path != member.local_path or previous.kind != member.kind:
                    raise ValueError(f"Input target collision: {path}")
                required = required or not previous.optional
                member = replace(previous, write=previous.write or member.write)
            plan[path] = replace(member, optional=not required)

        for role, entry, syntax in declarations:
            required = role == "input" and (
                entry is manifest.input or entry is manifest.stdin or not entry.optional
            )
            if syntax in ("file", "directory"):
                select(entry, role, required)
                continue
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

            # Destination-only directory members survive ALWAYS as optional
            # inputs. Local and overlapping required declarations promote them
            # through the same selection rule.
            for observed, on_target in ((local_members, False), (remote_members, True)):
                member_required = required and not (on_target and separate and policy == FileSyncPolicy.ALWAYS)
                for observed_path, kind in observed:
                    select(entry.discovered_member(
                        observed_path, kind, remote=on_target,
                        map_other=map_source if on_target else map_other,
                    ), role, member_required)
        if not separate:
            # Discovery already observed local wildcard members. Select
            # named paths here as well; no later staging decision is needed
            # for a filesystem shared with the execution target.
            observed = {path for (_, syntax), members in local.items()
                        if self.is_local and syntax == "pattern" for path, _ in members}
            def select_existing():
                for target, entry in tuple(plan.items()):
                    exists = os.path.isdir if entry.kind == "directory" else os.path.isfile
                    if entry.local_path in observed or (
                            entry.local_path is not None and exists(entry.local_path)):
                        continue
                    if not entry.optional and not self.is_local:
                        raise FileNotFoundError(f"Shared input {entry.kind} does not exist: {entry.local_path}")
                    del plan[target]

            await run_blocking(select_existing)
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
        if self.input_policy == FileSyncPolicy.NEVER:
            return {}

        directories = [target for target, entry in plan.items() if entry.kind == "directory"]
        if directories:
            await self.target.call_async(Operation.standalone(ensure_directories), directories, root=remote_root)
        regular = {target: entry for target, entry in plan.items() if entry.kind == "file"}
        if not regular:
            return {}
        missing, digests = await self._stage_regular_inputs(regular, remote_root, digest_targets)
        for target in missing:
            del plan[target]
        return digests

    async def _stage_regular_inputs(self, group, remote_root, digest_targets):
        """Compare and transfer one group of already resolved regular files."""
        policy = self.input_policy
        transport = self.target
        uploads, missing, digests = [], [], {}
        def select_candidates():
            candidates = group
            if policy == FileSyncPolicy.ALWAYS:
                candidates = {}
                for target, entry in group.items():
                    if local_file_signature(entry.local_path) is not None:
                        uploads.append((entry.local_path, target))
                    elif not entry.optional:
                        raise FileNotFoundError(f"Local input file does not exist: {entry.local_path}")
                    else:
                        candidates[target] = entry
            return candidates

        candidates = await run_blocking(select_candidates) if policy == FileSyncPolicy.ALWAYS else group

        observed, local_info = await _observe_file_pairs(
            transport, candidates,
            local_observe=partial(_local_stat, regular_only=True) if policy == FileSyncPolicy.CHANGED else None,
            digest_paths=digest_targets,
        )
        def compare_inputs():
            for target, entry in candidates.items():
                source = entry.local_path
                remote = observed.get(target)
                if remote is not None and (remote["status"] != "ok" or remote["type"] != "file"):
                    remote = None
                if policy == FileSyncPolicy.CHANGED:
                    local_value, remote_value, _ = _file_pair_evidence(source, remote, local_info[target])
                else:
                    remote_value = None if remote is None else remote["size"]
                    signature = (local_file_signature(source)
                                 if policy == FileSyncPolicy.MISSING and remote is None else None)
                    local_value = None if signature is None else signature[0]
                if local_value is None and remote_value is None:
                    if not entry.optional:
                        raise FileNotFoundError(f"Input file exists neither locally nor remotely: {source}")
                    missing.append(target)
                    continue
                if policy.should_transfer(local_value, remote_value):
                    uploads.append((source, target))
                elif remote is not None and "digest" in remote:
                    digests[target] = remote["digest"]

        await run_blocking(compare_inputs)

        if uploads:
            # Resolve source aliases only at the transfer boundary.
            received = await file_transport.put_files(
                transport, await run_blocking(
                    lambda: [(os.path.realpath(source), target) for source, target in uploads],
                ),
                source_directory=self.local_root,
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
            (patterns if entry.is_pattern() else exact).append(entry.remote_path)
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
        observations = await self.target.call_async(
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
        return signatures, present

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
        policy = self.output_policy
        transport = self.target
        def select_candidates():
            candidates = {}
            for entry in entries:
                local = entry.local_path
                if (policy == FileSyncPolicy.NEVER and not os.path.exists(local)
                        or kind == "cache" and policy == FileSyncPolicy.MISSING
                        and local_file_signature(local) is not None):
                    mark(local, "skipped")
                    continue
                candidates[entry.remote_path] = entry
            return candidates

        candidates = await run_blocking(select_candidates)

        compare = (kind == "output" or policy == FileSyncPolicy.NEVER) and policy != FileSyncPolicy.ALWAYS
        return await _observe_file_pairs(
            transport, candidates, local_observe=_local_stat if compare else None,
        )

    async def _collect_regular_files(self, candidates, observed, local_info, *,
                                     kind, mark, progress, digest_regular_files=True):
        """Synchronize observed regular files without interpreting declarations."""
        transport = self.target
        compare = kind == "output" or self.output_policy == FileSyncPolicy.NEVER

        def compare_outputs():
            downloads = []
            for entry in candidates:
                local, remote = entry.local_path, entry.remote_path
                item = observed.get(remote)
                if item is None:
                    continue
                version = None
                if compare:
                    local_value, remote_value, version = _file_pair_evidence(local, item, local_info.get(remote))
                    transfer = self.output_policy.should_transfer(remote_value, local_value)
                    # Retaining a different local copy does not publish this result.
                    if transfer or local_value != remote_value:
                        version = None
                    available = transfer or version is not None
                else:
                    signature = (tuple(item["fingerprint"])
                                 if item["status"] == "ok" and item["type"] == "file" else None)
                    available = transfer = signature is not None and signature != entry.remote_baseline
                if transfer:
                    # Preserve the explicit destination's parent alias semantics.
                    downloads.append((remote, local, directory_entry_path(local)))
                else:
                    mark(local, "available" if available else "skipped",
                         version=version if kind == "output" else None)
            return downloads

        downloads = await run_blocking(compare_outputs)

        if not downloads:
            return
        root = self._files.mapping.remote_root
        conditions = {}
        if kind == "output":
            for _, local, destination in downloads:
                previous = progress.get(os.path.abspath(local), {}).get("version")
                if previous is not None and previous.digest is not None:
                    conditions[destination] = (True, previous.digest)
        received = {}
        receipt_error = None
        options = dict(results=received, digest=kind == "output" and digest_regular_files)
        if conditions:
            options["conditions"] = conditions
            if not options["digest"]:
                options["digest"] = tuple(conditions)
        try:
            await file_transport.get_files(
                transport, [(remote, destination) for remote, _, destination in downloads],
                source_directory=root, destination_directory=self.local_root,
                **options,
            )
        finally:
            # Even a failed batch may have published verified files.
            # Reject inconsistent evidence independently of later receipts.
            for _, local, destination in downloads:
                version = received.get(destination)
                if version is not None:
                    try:
                        mark(local, "available", version=version if kind == "output" else None)
                    except FileVersionCaptureError as exc:
                        mark(local, "failed", str(exc))
                        if receipt_error is None:
                            receipt_error = exc
        if receipt_error is not None:
            raise receipt_error
        if received.keys() != {destination for _, _, destination in downloads}:
            raise OSError("Incomplete result publication receipt")

    async def _collect_remote_results(self, required, *, digest_regular_files=True):
        """Observe and transfer concrete results once per role."""
        required = required and self.output_policy != FileSyncPolicy.NEVER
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
                def select_candidates():
                    candidates = {}
                    for entry in entries:
                        if entry.availability_state == "skipped" or self._published_locally(entry):
                            continue
                        if entry.remote_path in candidates:
                            continue
                        candidates[entry.remote_path] = entry
                        mark(entry.local_path, "pending")
                    return candidates

                candidates = await run_blocking(select_candidates)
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
                    create = self.output_policy != FileSyncPolicy.NEVER
                    if create and kind == "cache":
                        create = [member.local_path for member in directories
                                  if member.remote_baseline != ("directory",)]
                    await run_blocking(ensure_directories, paths, root=self.local_root, create=create)
                await self._collect_regular_files(
                    regular, observed, local_info, kind=kind,
                    mark=mark, progress=progress, digest_regular_files=digest_regular_files,
                )
                if paths:
                    existing = await run_blocking(
                        ensure_directories, paths, root=self.local_root, create=False,
                    )
                    for path, present in existing.items():
                        mark(path, "available" if present else "skipped")
        finally:
            def publish(entry, role):
                if entry.local_path is None or entry.kind in ("pattern", "tree"):
                    return entry
                state, message = progress.get(entry.local_path, {}).get(
                    "availability", (entry.availability_state, entry.availability_message),
                )
                version = entry.version
                if role == "output" and entry.collect and entry.kind == "file":
                    version = progress.get(os.path.abspath(entry.local_path), {}).get("version")
                if (state, message) == (entry.availability_state, entry.availability_message) and version is entry.version:
                    return entry
                return replace(entry, availability_state=state, availability_message=message, version=version)

            # Preserve declaration roles and exact availability paths; only
            # collected regular outputs own the normalized content evidence.
            self._files = manifest.map_entries(publish, results_only=True)

    async def _capture_staged_files(self, manifest, plan, input_targets, digest_targets, digests, *,
                                    sync, digest_inputs=True):
        """Publish concrete input members separately from their declarations."""
        def selected_inputs():
            return ((target, entry) for target, entry in plan.items() if target in input_targets)

        def publish(entry, version):
            return replace(entry, availability_state="available",
                           availability_message=None, version=version)

        initial_caches = ()
        if self.files_are_local:
            from kkrunner.files.availability import snapshot_paths

            versions = await run_blocking(
                snapshot_paths, {os.path.abspath(entry.local_path) for _, entry in selected_inputs()
                                 if entry.kind == "file"},
                sync=sync, digest_regular_files=digest_inputs,
            )
            captured = {os.path.abspath(version.path): version for version in versions}
            members = tuple(publish(entry, captured.get(os.path.abspath(entry.local_path)))
                            for _, entry in selected_inputs())
        else:
            capture_caches = bool(manifest.caches) and self.output_policy != FileSyncPolicy.NEVER
            digest_paths = [target for target, _ in selected_inputs()
                            if target in digest_targets and target not in digests]
            # NEVER suppresses transfer, not observation of the materialized
            # set. A named input may be absent without blocking execution.
            verify = self.input_policy == FileSyncPolicy.NEVER
            observation_paths = ([target for target, entry in selected_inputs() if entry.kind == "file"]
                                 if verify else digest_paths)
            if capture_caches:
                signatures, present = await self._cache_observations(
                    manifest, plan, observation_paths, digest_paths, digests,
                )
                initial_caches = tuple(
                    FileEntry(remote_path=remote, remote_baseline=before,
                              kind="directory" if before == ("directory",) else "file")
                    for remote, before in signatures.items()
                )
            elif observation_paths:
                digest = (True if len(digest_paths) == len(observation_paths)
                          else dict.fromkeys(digest_paths) if digest_paths else False)
                observed = await file_transport.query_target_files(
                    self.target, observation_paths, digest=digest,
                )
                present = {item["path"] for item in observed
                           if item["status"] == "ok" and item["type"] == "file"}
                digests.update((item["path"], item["digest"]) for item in observed if "digest" in item)
            else:
                present = set()
            if verify:
                for target in observation_paths:
                    if target not in present:
                        del plan[target]
            members = tuple(
                publish(entry, FileVersion(entry.local_path, fingerprint=None, digest=digests[target])
                        if entry.kind == "file" and target in digests else None)
                for target, entry in selected_inputs()
            )

        # Every member is literal, including names with glob metacharacters
        # and directory roots. The original declarations are no longer needed
        # after staging; native request preparation still uses its local manifest.
        return replace(manifest, inputs=InputFiles(members), initial_caches=initial_caches)

    def _flush_declared_handles(self, plan):
        """Use live descriptors only after the caller has reserved their paths."""
        seen = set()
        for value in (plan.input_file, plan.stdin, plan.output_file,
                      plan.error_file, *plan.input_files, *plan.output_files,
                      *plan.cache_files):
            if value is None or isinstance(value, (str, bytes, os.PathLike, int)) or id(value) in seen:
                continue
            seen.add(id(value))
            value.flush()

    @classmethod
    def from_attachment(cls, target, files):
        """Collect recorded absolute file paths, without a submission directory."""
        if not target.is_local and files.mapping is None and files.result_files:
            raise ValueError("Remote result collection requires a committed file mapping")
        return cls(target, files, None)

    @property
    def working_directory(self):
        return self._directory

    async def submission_footprint_async(self):
        """Resolve names once, without creating or transferring files."""
        if self._directory is None:
            raise RuntimeError("Result collection cannot prepare a submission")
        if not self.is_local and self._directory.remote is None:
            if self._mapping is None:
                raise RuntimeError("Submission requires a file mapping declaration")
            mapping = await self._mapping.resolve(self.target)
            transfer = file_transport.requires_file_transfer(
                self.target, shared_filesystem=mapping.shared_filesystem,
            )
            files = self._files if transfer else replace(
                self._files, input_sync=FileSyncPolicy.NEVER.value, output_sync=FileSyncPolicy.NEVER.value,
            )
            self._files, self._directory = await run_blocking(
                mapping.map_footprint, files, self._directory,
            )
        self._mapping = None
        return self.working_directory, self._files

    async def prepare_submission_async(self, *, spec, allow_live_streams=False, sync=True, digest_inputs=True):
        """Stage the declared inputs and prepare a native request for this submission."""
        # The caller has reserved the paths and owns the output handles.
        try:
            directory, manifest = await self.submission_footprint_async()
            if self.is_local:
                require_named_files(spec.file_plan, manifest, allow_live_streams=allow_live_streams)
            elif (manifest.stdout is not None and manifest.stderr is not None
                    and manifest.stdout.local_path == manifest.stderr.local_path):
                raise ValueError("Remote stdout and stderr must have distinct output files")
            await run_blocking(self._flush_declared_handles, spec.file_plan)
            if not self.is_local:
                await self.target.run(("mkdir", "-p", "--", directory.target))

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
                selected_entries=plan.values(),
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

    def discover(self, status):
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
                if requests or manifest.initial_caches:
                    root = manifest.mapping.remote_root
                    discovered = dict(zip(requests, self.target.call(
                        Operation.standalone(discover_members), requests, root=root,
                    ))) if requests else {}
                    self._files = record_result_patterns(
                        manifest, ((role, entry, discovered[request])
                                   for role, entry, request in patterns),
                        remote_to_local=manifest.mapping.map_remote,
                        require_outputs=required and self.output_policy != FileSyncPolicy.NEVER,
                    )
                self._files = self._files.freeze_outputs()
            if failures := self._files.failed_files:
                raise FileNotFoundError(failures[0].availability_message or "File discovery failed")
        except Exception as exc:
            self._files = self._files.fail_pending_files(str(exc))
            raise
        return self._files

    def finalize(self, status, *, sync=True, digest_regular_files=True):
        """Collect the previously selected files; never expand declarations."""
        self._check_finalization(status)
        if not self.files_are_local and (
                self._files.initial_caches or any(
                    entry.kind in ("pattern", "tree")
                    for entry in self._files.caches
                    if entry.collect and entry.local_path is not None and entry.remote_path is not None)):
            raise ValueError("File collection requires a concrete result manifest")
        # No discovery or transfer is allowed to change output membership here.
        self._files = self._files.freeze_outputs()
        try:
            required = status.state == RunState.FINISHED and status.return_code == 0
            if not self.files_are_local:
                run_on_client_loop_sync(
                    self._collect_remote_results, required, digest_regular_files=digest_regular_files,
                )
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


