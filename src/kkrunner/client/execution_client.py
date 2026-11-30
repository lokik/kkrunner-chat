"""Configured client access to a selected backend through a transport."""

from __future__ import annotations

from kkrunner.backends import configured_backend
from kkrunner.backends.config import BackendConfig
from kkrunner.backends.contracts import decode_job_status
from kkrunner.client.backend_execution import (
    cancel_native_async, cancel_native, query_native_status_async, query_native_status,
    require_submission_recovery,
)
from kkrunner.targets.contracts import Operation
from kkrunner.client.file_session import FileSession
from kkrunner.files.manifest import FileMapping, FileSyncPolicy
from kkrunner.support.client_loop import run_on_client_loop


class ExecutionClient:
    """Compose backend access, transport and per-run client resources.

    Instances can serve many runs. Execution lifetime belongs to backend
    bindings, file mapping/staging to file services, persistence to RunManager.
    """

    def __init__(self, backend=None, *, target=None, backend_options=None):
        self.backend = configured_backend(backend, options=backend_options)
        if target is None:
            from kkrunner.targets import LocalTarget
            target = LocalTarget()
        elif isinstance(target, str):
            from kkrunner.targets import SshTarget
            target = SshTarget(target)
        self.target = target
        if not self.target.available:
            raise ValueError(f"Unsupported transport {self.target.kind!r}; only local history is available")

    def create_run(
        self, spec, *, tracked=False, detached=None, process_result=None,
        callback=None, output_listener=None, preprocess=None,
        metadata=None, processing_required=None, run_id=None, project_id=None,
    ):
        """Create an unstarted Run using this configured client."""
        from kkrunner.runs.run import Run

        return Run._create(
            self, spec,
            tracked=tracked, detached=detached, process_result=process_result,
            callback=callback, output_listener=output_listener,
            preprocess=preprocess, metadata=metadata, processing_required=processing_required,
            run_id=run_id, project_id=project_id,
        )

    def run(
        self, argv, *, directory=".", input_file=None, output_file=None,
        stdin=None, error_file=None, input_files=(), output_files=(), cache_files=(),
        mpi_argv=None, mpi=None, mapping=FileMapping(),
        input_sync=FileSyncPolicy.CHANGED, output_sync=FileSyncPolicy.CHANGED, mpi_uses_stdin=True,
        tracked=False, detached=None, project_id=None, process_result=None, output_listener=None,
    ):
        """Run a command and wait; Direct attached displays unredirected output."""
        runner = self._command_run(
            argv, directory=directory, input_file=input_file, output_file=output_file,
            stdin=stdin, error_file=error_file, input_files=input_files,
            output_files=output_files, cache_files=cache_files, mpi_argv=mpi_argv,
            mpi=mpi, mapping=mapping, input_sync=input_sync, output_sync=output_sync,
            mpi_uses_stdin=mpi_uses_stdin,
            tracked=tracked, detached=detached, project_id=project_id, process_result=process_result,
            output_listener=output_listener,
        )
        return runner.run()

    def submit(
        self, argv, *, directory=".", input_file=None, output_file=None,
        stdin=None, error_file=None, input_files=(), output_files=(), cache_files=(),
        mpi_argv=None, mpi=None, mapping=FileMapping(),
        input_sync=FileSyncPolicy.CHANGED, output_sync=FileSyncPolicy.CHANGED, mpi_uses_stdin=True,
        tracked=False, detached=None, project_id=None, process_result=None, output_listener=None,
    ):
        """Submit a command and return its Run; managed output requires a listener."""
        runner = self._command_run(
            argv, directory=directory, input_file=input_file, output_file=output_file,
            stdin=stdin, error_file=error_file, input_files=input_files,
            output_files=output_files, cache_files=cache_files, mpi_argv=mpi_argv,
            mpi=mpi, mapping=mapping, input_sync=input_sync, output_sync=output_sync,
            mpi_uses_stdin=mpi_uses_stdin,
            tracked=tracked, detached=detached, project_id=project_id, process_result=process_result,
            output_listener=output_listener,
        )
        runner.submit()
        return runner

    def _command_run(
        self, argv, *, directory, input_file, output_file, stdin, error_file,
        input_files, output_files, cache_files, mpi_argv, mpi, mapping, input_sync, output_sync,
        mpi_uses_stdin, tracked, detached, project_id, process_result, output_listener,
    ):
        import sys

        from kkrunner.files.plan import FilePlan
        from kkrunner.runs.base import ExecutionSpec

        plan = FilePlan(
            directory=directory, input_file=input_file, output_file=output_file,
            stdin=stdin, error_file=error_file, input_files=input_files,
            output_files=output_files, cache_files=cache_files,
            mapping=mapping, input_sync=input_sync, output_sync=output_sync,
        )
        spec = ExecutionSpec(argv, file_plan=plan, mpi_argv=mpi_argv,
                             mpi=mpi, mpi_uses_stdin=mpi_uses_stdin)
        # Managed jobs and detached Direct do not implicitly subscribe to
        # files. Only a native attached Direct session has console streams.
        effective_detached = self.backend.implementation.default_detached if detached is None else detached
        if (output_listener is None and hasattr(self.backend.implementation, "stream")
                and not effective_detached and (plan.output_file is None or plan.error_file is None)):
            def output_listener(text, kind):
                if kind == "out" and plan.output_file is None:
                    sys.stdout.write(text)
                    sys.stdout.flush()
                elif kind == "err" and plan.error_file is None:
                    sys.stderr.write(text)
                    sys.stderr.flush()

        return self.create_run(
            spec, tracked=tracked, detached=detached, project_id=project_id,
            process_result=process_result, output_listener=output_listener,
        )

    @classmethod
    def from_config(cls, target, backend):
        """Reconstruct a client from supported stored connection/backend data."""
        from kkrunner.targets import require_persistable_target, target_from_dict
        if isinstance(target, dict):
            target = target_from_dict(target)
        if isinstance(backend, dict):
            backend = BackendConfig(**backend)
        require_persistable_target(target)
        if not target.available or not backend.available:
            raise ValueError("Unsupported backend or transport; only local history is available")
        return cls(backend, target=target)

    @property
    def default_detached(self):
        return self.backend.implementation.default_detached

    async def _invoke(self, name, *args, **kwargs):
        operation = Operation.for_backend(self.backend.implementation, name)
        return await run_on_client_loop(self.target.call_async, operation, *args, **kwargs)

    def _validate_execution(self, execution):
        if (execution.target != self.target
                or execution.backend != self.backend):
            raise ValueError("Run belongs to a different transport or backend")

    def _can_acknowledge(self, execution, operation, identity):
        if not hasattr(self.backend.implementation, operation):
            return False
        self._validate_execution(execution)
        return identity is not None

    def _acknowledge(self, execution, operation, identity):
        if not self._can_acknowledge(execution, operation, identity):
            return False
        return self.target.call(Operation.for_backend(self.backend.implementation, operation), identity)

    def acknowledge_submission(self, execution):
        """Release the receipt identified by the original execution metadata."""
        return self._acknowledge(execution, "acknowledge_submission", execution.submission_key)

    def acknowledge(self, execution):
        """Release a delivered receipt for an accepted native execution."""
        return self._acknowledge(execution, "acknowledge", execution.backend_id)

    async def _acknowledge_async(self, execution, operation, identity):
        if not self._can_acknowledge(execution, operation, identity):
            return False
        return await self._invoke(operation, identity)

    async def acknowledge_submission_async(self, execution):
        """Release the receipt identified by the original execution metadata."""
        return await self._acknowledge_async(execution, "acknowledge_submission", execution.submission_key)

    async def acknowledge_async(self, execution):
        """Release a delivered receipt for an accepted native execution."""
        return await self._acknowledge_async(execution, "acknowledge", execution.backend_id)

    def _status_identities(self, executions):
        for execution in executions:
            self._validate_execution(execution)
            if not execution.backend_id:
                raise ValueError("Run lacks a backend identity")
        identities = [execution.backend_id for execution in executions]
        return identities, list(dict.fromkeys(identities))

    @staticmethod
    def _ordered_statuses(identities, unique, replies):
        observed = dict(zip(unique, map(decode_job_status, replies)))
        return tuple(observed[identity] for identity in identities)

    def status(self, *executions):
        """Query each distinct native job once, returning facts in caller order."""
        identities, unique = self._status_identities(executions)
        replies = query_native_status(self.backend.implementation, self.target, unique)
        return self._ordered_statuses(identities, unique, replies)

    async def status_async(self, *executions):
        """Query native status from an asynchronous observation."""
        identities, unique = self._status_identities(executions)
        replies = await query_native_status_async(self.backend.implementation, self.target, unique)
        return self._ordered_statuses(identities, unique, replies)

    def cancel(self, execution):
        """Cancel an accepted execution and return the native facts."""
        self._validate_execution(execution)
        return cancel_native(self.backend, self.target, execution.backend_id)

    async def cancel_async(self, execution):
        """Cancel an accepted job using its persisted native reference.

        Return backend facts, not a synthetic terminal cancellation status.
        """
        self._validate_execution(execution)
        return await run_on_client_loop(cancel_native_async, self.backend, self.target, execution.backend_id)

    def recover_submission(self, execution, *, submitted_at=None):
        """Return the recovered receipt, None if not found, or raise UnsupportedCapability."""
        from kkrunner.backends.contracts import UnsupportedCapability

        self._validate_execution(execution)
        require_submission_recovery(self.backend, execution.submission_key)
        try:
            state = self.target.call(
                Operation.for_backend(self.backend.implementation, "recover"),
                execution.submission_key, dict(self.backend.options),
                submitted_at=submitted_at,
            )
        except NotImplementedError as exc:
            raise UnsupportedCapability(str(exc)) from exc
        if state is None:
            return None
        remote_id = state.get("remote_id")
        if not isinstance(remote_id, str) or not remote_id:
            raise RuntimeError("Recovered submission has no valid remote_id")
        return state

    def _submission_files(self, plan):
        from kkrunner.client.execution_request import require_named_files
        from kkrunner.files.manifest import FileManifest
        from kkrunner.runs.model import WorkingDirectory

        directory = WorkingDirectory(plan.directory)
        files = FileManifest.from_plan(plan, directory=directory.local)
        if not self.target.is_local:
            require_named_files(plan, files, message="Remote execution requires named files")
        return directory, files

    def file_session(self, plan):
        """Create a standalone file session from a file declaration."""
        directory, files = self._submission_files(plan)
        return FileSession(self.target, files, directory,
                           mapping=plan.mapping.canonicalized(self.target))
