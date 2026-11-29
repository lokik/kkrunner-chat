"""File versions, snapshots and verified retrieval for tracked runs.

RunFiles receives the authoritative RunStore and uses each record's target.
It updates file availability, while RunManager owns run lifecycle transitions.
"""

from __future__ import annotations

import os
from dataclasses import replace
from datetime import datetime, timezone
from subprocess import SubprocessError

from kkrunner.client.file_access import FileAccess
from kkrunner.files.availability import file_is_current
from kkrunner.files.manifest import ArtifactAvailabilityState
from kkrunner.files.paths import expand_local_candidates
from kkrunner.files.versions import file_digest
from kkrunner.runs.stores import resolve_record, store_for
from kkrunner.execution import FailurePhase, NO_EXECUTION_FAILURES, RunFileState, RunState
from kkrunner.support.async_utils import run_coro_sync


class HistoricalFileMismatchError(OSError):
    """Restored contents differ from a run's captured SHA-256 digest."""


def receipt_ready_to_acknowledge(run):
    """Retain receipts while output is pending or a download can be retried."""
    if not run.state.is_terminal:
        return False
    if not run.file_state.is_terminal and not (
        run.file_state in (RunFileState.READY, RunFileState.POSTPROCESSING)
        and run.files.captured_at is not None
    ):
        return False
    return run.file_failure_phase != FailurePhase.DOWNLOAD or run.files.remote_patterns_resolved is False


def _unique(values):
    return tuple(dict.fromkeys(value for value in values if value is not None))


def _missing_result_files(result_files, *, include_outputs=True):
    # Submission captures inputs independently of terminal output capture.
    # Never expand a historical input glob again once its versions are known.
    captured = result_files.captured_at is not None
    versions = result_files.input_versions
    entries = () if captured or versions else result_files.input_entries
    if include_outputs and result_files.remote_patterns_resolved is not False:
        if captured:
            versions += result_files.output_versions
        else:
            entries += (
                result_files.stdout, result_files.stderr,
                *(entry for entry in result_files.outputs if entry.collect and entry.local_path is not None
                  and (result_files.remote_patterns_resolved is not True
                       or not result_files.is_pattern(entry))),
            )

    # Retrieval needs existence, not content identity. Only verify the
    # contents of files actually being restored.
    missing = []
    for version in versions:
        if version.kind != "file":
            continue
        try:
            version.path.stat()
        except FileNotFoundError:
            missing.append(os.fspath(version.path))
        except OSError:
            continue
    missing.extend(
        entry.local_path for entry in entries
        if entry is not None and entry.kind == "file" and entry.local_path is not None
        and not any(
            os.path.isfile(path) and not (
                entry in result_files.outputs and result_files.is_pattern(entry)
                and result_files.output_excluded(path)
            )
            for path in (expand_local_candidates(entry.local_path) if result_files.is_pattern(entry)
                         else (entry.local_path,))
        )
    )
    return _unique(missing)


class RunFiles:
    """File operations on tracked runs, independent of lifecycle orchestration."""

    def __init__(self, *, store):
        self.store = store

    def input_file_is_current(self, run):
        record = resolve_record(run, self.store)
        files = record.files
        return file_is_current(files, files.input_file, files.input_versions)

    def output_file_is_current(self, run):
        record = resolve_record(run, self.store)
        if record.state == RunState.NEW or record.failure_phase in NO_EXECUTION_FAILURES:
            return False
        files = record.files
        return file_is_current(files, files.output_file, files.output_versions)

    def update_artifact_availability(self, record, path, state, message=None):
        """Persist availability of one artifact without changing the run outcome."""
        return self._update_artifact_availabilities(
            record, ((path, ArtifactAvailabilityState(state), message),),
        )

    def _update_artifact_availabilities(self, record, changes):
        if not changes:
            return record

        def update(latest):
            if latest.is_active and latest.files.captured_at is None:
                raise RuntimeError("Uncaptured file progress belongs to the collection owner")
            files = latest.files
            for path, state, message in changes:
                files = files.with_file_availability(path, state.value, message)
            if files == latest.files:
                return latest
            return replace(latest, updated_at=datetime.now(timezone.utc).isoformat(), files=files)

        return store_for(record, self.store).update(record, update)

    def snapshot_file(self, run, file, *, destination=None):
        """Read current bytes of a declared output/cache, regardless of run state.

        The calculation may be writing concurrently: this is an observational
        copy, not a consistent version. Destination copies never replace run
        files or affect persistent artifact metadata.
        """
        record = resolve_record(run, self.store)
        if record.execution.backend_id is None and record.files.captured_at is None:
            raise RuntimeError(f"Run {record.id} has not been submitted and has no captured artifacts")
        return FileAccess(record.execution.target).snapshot_file(record, file, destination=destination)

    def retrieve_result_files(self, record, *, reserve):
        """Restore files of the current record under its caller's history ownership."""
        if record.is_active or not record.state.is_terminal:
            raise RuntimeError(f"Run {record.id} is not finished")

        if not record.execution.target.transfers_files(shared_filesystem=record.files.shared_filesystem):
            return record  # There is no separate target copy to restore.
        if not record.execution.target.available:
            return record
        if record.execution.backend_id is None and record.files.captured_at is None:
            return record
        missing = _missing_result_files(
            record.files, include_outputs=record.failure_phase not in NO_EXECUTION_FAILURES,
        )
        if not missing:
            return record

        access = FileAccess(record.execution.target)

        versions = {os.path.abspath(os.fspath(version.path)): version
                    for version in record.files.all_versions}
        # Input identity is tracked by input_versions, not output availability.
        artifact_paths = {entry.local_path for entry in record.files.artifacts}
        artifact_paths.update(os.fspath(version.path) for version in record.files.output_versions)

        expected = {}

        def verify(target, temporary):
            digest = expected.get(target)
            if digest is not None and file_digest(temporary) != digest:
                raise HistoricalFileMismatchError(f"Historical result files have been overwritten: {target}")

        # Resolve all concrete pairs before reserving anything. Expansion is
        # read-only; the exact same pairs are passed to the transfer below.
        planned = {}
        errors = {}
        by_destination = {}
        try:
            groups = access.resolve_result_groups(record, missing)
        except (OSError, SubprocessError) as exc:
            # A context-level failure affects every requested declaration.
            groups = dict.fromkeys(missing, exc)
        for path in missing:
            try:
                entries = groups.get(path, ())
                if isinstance(entries, (OSError, SubprocessError)):
                    raise entries
                if not entries:
                    raise FileNotFoundError(f"Historical artifact was not retrieved: {path}")
                for entry in entries:
                    previous = by_destination.setdefault(entry.local_path, entry)
                    if previous.remote_path != entry.remote_path:
                        raise ValueError(f"Different historical sources map to {entry.local_path}")
                    # An exact declaration may retain an alias, whereas a
                    # wildcard resolves to a canonical transfer destination.
                    # Every route to that destination must enforce its digest.
                    for version in (versions.get(path), versions.get(entry.local_path)):
                        if version is None or version.digest is None:
                            continue
                        prior = expected.setdefault(entry.local_path, version.digest)
                        if prior != version.digest:
                            raise ValueError(f"Conflicting historical versions map to {entry.local_path}")
                planned[path] = entries
            except (OSError, SubprocessError) as exc:
                errors[path] = str(exc)

        async def restore():
            # Transfer each reserved destination once, regardless of how
            # many declarations refer to it. One failed member must not
            # prevent the remaining members of a wildcard from being restored.
            failures = {}
            for entry in by_destination.values():
                path = entry.local_path
                try:
                    if not await access.download_result_file(entry, verify=verify):
                        raise FileExistsError(f"Historical artifact was not retrieved: {path} already exists")
                except (OSError, SubprocessError, RuntimeError) as exc:
                    failures[path] = str(exc)
            return failures

        from contextlib import nullcontext
        scope = reserve(record, tuple(by_destination.values())) if by_destination else nullcontext()
        with scope:
            failures = run_coro_sync(restore()) if by_destination else {}
            for path, entries in planned.items():
                message = next((failures[entry.local_path] for entry in entries
                                if entry.local_path in failures), None)
                if message is not None:
                    errors[path] = message
            changes = tuple(
                (path, ArtifactAvailabilityState.FAILED if path in errors
                 else ArtifactAvailabilityState.AVAILABLE, errors.get(path))
                for path in dict.fromkeys((*errors, *planned))
                if path in artifact_paths
            )
            return self._update_artifact_availabilities(record, changes)
