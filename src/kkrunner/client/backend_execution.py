"""Bind native backend operations to a transport for one client execution.

Job uses this single interface. Session-bound execution retains a live call;
managed execution receives an opaque reference and may observe its initial
submission through a live call. Neither implementation owns Run persistence
or file synchronization.
"""

from __future__ import annotations

import warnings
from functools import partial
from subprocess import SubprocessError

from kkrunner.backends.contracts import (
    BackendCapability, ObservationUnavailable,
    SubmissionNotStarted, UnsupportedCapability, decode_job_status,
)
from kkrunner.targets.contracts import Operation
from kkrunner.execution import ExecutionStatus, FailurePhase, MpiNotFoundWarning, RunState


async def status_or_unknown(reply):
    """Decode a native status reply, treating transport failure as unknown."""
    try:
        facts = await reply
    except (OSError, SubprocessError) as exc:
        return ExecutionStatus(RunState.UNKNOWN, message=f"Cannot query execution status: {exc}")
    return decode_job_status(facts)


async def cancel_native(backend, target, backend_id):
    """Cancel by native identity without creating an observation binding."""
    if backend_id is None or BackendCapability.CANCEL not in backend.supports:
        raise UnsupportedCapability("No independent cancellation is available for this execution")
    try:
        facts = await target.call(Operation.for_backend(backend.implementation, "cancel"), backend_id)
    except NotImplementedError as exc:
        raise UnsupportedCapability(f"This backend cannot cancel this run: {exc}") from exc
    return decode_job_status(facts)


async def follow_native(backend, target, backend_id, on_output, *, subscription=None, **options):
    """Observe one backend; Slurm completion is shared on the client."""
    operation = Operation.for_backend(backend, "follow")
    if backend.name == "slurm":
        from kkrunner.client.slurm import follow_slurm
        return await follow_slurm(target, operation, backend_id, on_output,
                                  subscription=subscription, **options)
    if subscription is not None:
        options["subscription"] = subscription
    return await target.follow(operation, backend_id, on_output, **options)


class _Execution:
    def __init__(self, backend, transport, *, attachment=False, submission_key=None):
        self.backend = backend
        self.target = transport
        self._submission_key = submission_key
        # An observer of an existing job does not own its lifetime.
        self._detached = attachment or backend.implementation.default_detached
        self.output_error = None
        self._follow_options = {
            "stdout_offset": 0, "stderr_offset": 0,
            "stdout_path": None, "stderr_path": None,
        }
        self._call = None

    def _submission_request(self, prepared):
        """Add the selected native execution configuration to staged files."""
        return dict(
            prepared, submission_key=self._submission_key,
            backend_options=dict(self.backend.options), detached=self._detached,
        )

    def _operation(self, name):
        return Operation.for_backend(self.backend.implementation, name)

    def _accept_submission(self, facts, *, rejection_phase=None, rejected, missing):
        """Accept native identity, or distinguish confirmed rejection from uncertainty."""
        token = facts.get("remote_id")
        try:
            status = decode_job_status(facts)
        except (TypeError, ValueError) as exc:
            if token:
                raise ObservationUnavailable(str(exc), backend_id=str(token)) from exc
            raise
        if token:
            return str(token), status
        if status.state == RunState.FAILED and (
            rejection_phase is None or status.failure_phase == rejection_phase
        ):
            raise SubmissionNotStarted(status.message or rejected, status=status)
        raise ObservationUnavailable(missing)

    def configure_detached(self, detached):
        if (detached != self.backend.implementation.default_detached
                and BackendCapability.FLEXIBLE_DETACHMENT not in self.backend.supports):
            raise ValueError("Detached policy is fixed by the selected backend")
        self._detached = detached

    @property
    def can_stop_observation(self):
        # Attached calls must continue draining their output.
        return self._detached

    def configure_observation(self, *, stream_offsets, stream_paths):
        self._follow_options = {
            "stdout_offset": stream_offsets.get("out"), "stderr_offset": stream_offsets.get("err"),
            "stdout_path": stream_paths[0], "stderr_path": stream_paths[1],
        }

    def _output_receiver(self, on_output):
        def receive(data, kind):
            key = f"std{kind}_offset"
            offset = self._follow_options[key]
            if offset is not None:
                self._follow_options[key] = offset + len(data)
            on_output(data, kind)
        return receive

    async def _open_call(self, operation, request, on_output, **options):
        self._call = await self.target.open_call(
            self._operation(operation), request, self._output_receiver(on_output), **options,
        )
        return await self._call.submission()

    async def observe(self, backend_id, on_output, *, output_requested=None):
        if self._call is None:
            facts = await follow_native(
                self.backend.implementation, self.target, backend_id,
                self._output_receiver(on_output), **self._follow_options,
                subscription=output_requested,
            )
        elif output_requested is None:
            facts = await self._call.wait()
        else:
            facts = await self._call.wait_with_output(output_requested)
        status = decode_job_status(facts)
        if facts.get("output_error") is not None:
            self.output_error = OSError(facts["output_error"])
            return status
        # A late request can cross the terminal frame. Complete named-stream
        # replay from the bytes already delivered, without another backend wait.
        if (output_requested is not None and output_requested.enabled
                and output_requested.enabled_late and status.state.is_terminal
                and facts.get("output_drained") is not True
                and status.failure_phase not in (FailurePhase.LAUNCH, FailurePhase.SUBMISSION)):
            if self._follow_options["stdout_path"] or self._follow_options["stderr_path"]:
                from kkrunner.support.growing_file_tail import replay_named_output
                try:
                    replay = await self.target.follow(
                        Operation.standalone(replay_named_output), facts, self._output_receiver(on_output),
                        **self._follow_options, subscription=output_requested,
                    )
                except Exception as exc:
                    self.output_error = exc
                else:
                    if replay.get("output_error") is not None:
                        self.output_error = OSError(replay["output_error"])
        return status

    async def status(self, backend_id):
        """Query native facts only when independently observable."""
        if backend_id is None or BackendCapability.STATUS not in self.backend.supports:
            return None
        return decode_job_status(await self.target.call(self._operation("status"), backend_id))

    async def cancel(self, backend_id):
        """Cancel an independently addressable job through its native identity."""
        return await cancel_native(self.backend, self.target, backend_id)

    async def close(self):
        call, self._call = self._call, None
        if call is not None:
            await call.close()


class DirectExecution(_Execution):
    """Backend binding for session-owned execution and its native status messages."""

    def __init__(self, backend, transport, *, local_io=None, submission_key=None):
        super().__init__(backend, transport, submission_key=submission_key)
        self._local_io = local_io

    def configure_observation(self, *, stream_offsets, stream_paths):
        if any(offset not in (None, 0) for offset in stream_offsets.values()):
            raise ValueError("Session-bound execution requires empty output streams")
        super().configure_observation(stream_offsets=stream_offsets, stream_paths=stream_paths)

    async def submit(self, request, on_output, *, output_requested=None, submit_only=False):
        request = self._submission_request(request)
        try:
            use_stdin = True
            if request.get("mpi_argv") is not None:
                prepared = await self.target.call(self._operation("prepare_mpi"), request)
                if prepared["warning"] is not None:
                    warnings.warn(prepared["warning"], MpiNotFoundWarning, stacklevel=2)
                request = prepared["request"]
                use_stdin = prepared["use_stdin"]
            # Attached Direct streams retain their native session semantics.
            # Detached processes write files; tail only on explicit request.
            output = (
                not self._detached or (
                    not submit_only and (output_requested is None or output_requested.enabled)
                )
            )
            facts = await self._open_call(
                "stream", request, on_output, output=output,
                local_io=None if self._local_io is None else partial(
                    self._local_io, self._detached, use_stdin=use_stdin,
                ),
            )
        except BaseException as exc:
            if self._call is None and isinstance(exc, Exception):
                status = ExecutionStatus(RunState.FAILED, failure_phase=FailurePhase.LAUNCH, message=str(exc))
                raise SubmissionNotStarted(str(exc), status=status) from exc
            raise
        return self._accept_submission(
            facts, rejected="Backend rejected execution",
            missing="Execution call ended without acceptance confirmation",
        )

    async def observe(self, backend_id, on_output, *, output_requested=None):
        # Attached Direct uses native session streams, not subscriptions.
        return await super().observe(
            backend_id, on_output, output_requested=output_requested if self._detached else None,
        )

    async def cancel(self, backend_id):
        call = self._call
        if call is None:
            return await super().cancel(backend_id)
        if not self._detached:
            return await call.cancel()
        # A detached caller may close this invocation immediately after
        # cancellation returns. Keep it alive until the process-owning
        # operation has handled the request and produced its native outcome.
        # This also works when independent PID-based cancellation is unavailable.
        try:
            await call.cancel()
        except (ConnectionError, OSError):
            # The process may already have completed. Read its reply rather
            # than reporting a failed write as a failed cancellation.
            pass
        return decode_job_status(await call.wait())


class ManagedExecution(_Execution):
    """Backend binding for independently observable supervisor/scheduler jobs."""

    async def submit(self, request, on_output, *, output_requested=None, submit_only=False):
        request = self._submission_request(request)
        if not submit_only and BackendCapability.SUBMIT_AND_FOLLOW in self.backend.supports:
            facts = await self._open_call(
                "submit_and_follow", request, on_output, observe_only=True,
                output=output_requested is None or output_requested.enabled,
            )
        else:
            facts = await self.target.call(self._operation("submit"), request)
        return self._accept_submission(
            facts, rejection_phase=FailurePhase.SUBMISSION,
            rejected="Backend rejected submission", missing="Backend accepted no execution identity",
        )


def bind_execution(backend, transport, *, local_io=None, attachment=False, submission_key=None):
    """Choose backend semantics once, outside the generic client Job."""
    mode = backend.implementation.execution_mode
    if mode == "direct":
        if not attachment:
            return DirectExecution(backend, transport, local_io=local_io, submission_key=submission_key)
        # A direct attachment observes saved files; it never submits a job.
        submission_key = None
    elif mode != "managed":
        raise ValueError(f"Unknown backend execution mode: {mode!r}")
    return ManagedExecution(backend, transport, attachment=attachment, submission_key=submission_key)
