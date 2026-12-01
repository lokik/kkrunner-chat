"""Native PSI/J submission, state, follow and recovery contract tests.

The backend implements static target operations. Client sessions, persistence
and file transfers are covered by their own suites; none of those mechanisms
requires a legacy PSI/J executor wrapper.
"""

from kkrunner import FilePlan
import asyncio
import io
from types import SimpleNamespace

import pytest

from kkrunner import ExecutionSpec, RunState
from kkrunner.backends import PsijBackend
from kkrunner.backends.contracts import SubmissionNotStarted
from kkrunner.execution import FailurePhase
from kkrunner.backends.support.messages import status_reply
from kkrunner.backends.implementations.psij import backend as operations
from kkrunner.backends.support.scheduler import prepare_outputs
from kkrunner.backends.implementations.psij.backend import psij_status
from tests._helpers import local_execution_request
from kkrunner.execution import MpiSpec
from kkrunner.remote.handles import decode_handle, encode_handle


class NativeStatus:
    def __init__(self, name="NEW", exit_code=None, message=None):
        self.state = SimpleNamespace(name=name)
        self.exit_code = exit_code
        self.message = message


class NativeJobSpec:
    def __init__(self, **values):
        self.__dict__.update(values)


class NativeJobAttributes:
    def __init__(self, **values):
        self.__dict__.update(values)


class NativeResources:
    def __init__(self, **values):
        self.__dict__.update(values)


class NativeJob:
    def __init__(self, spec=None):
        self.spec = spec
        self.native_id = None
        self.status = NativeStatus()
        self.callback = None

    def set_job_status_callback(self, callback):
        self.callback = callback

    def update(self, state, code=None, message=None):
        self.status = NativeStatus(state, code, message)
        if self.callback is not None:
            self.callback(self, self.status)

    def cancel(self):
        self.update("CANCELED", 1)


PSIJ = SimpleNamespace(
    Job=NativeJob, JobSpec=NativeJobSpec,
    JobAttributes=NativeJobAttributes, ResourceSpecV1=NativeResources,
)


class NativeExecutor:
    def __init__(self, *, error=None):
        self.error = error
        self.submitted = []
        self.attached = []

    def submit(self, job):
        self.submitted.append(job)
        if self.error is not None:
            raise self.error
        job.native_id = "123"
        job.update("QUEUED")

    def attach(self, job, native_id):
        self.attached.append((job, native_id))
        job.native_id = native_id
        job.update("ACTIVE")


def request_at(tmp_path, *, spec=None):
    if spec is None:
        spec = ExecutionSpec(
            ("program",),
            file_plan=FilePlan(directory=str(tmp_path), output_file=str(tmp_path / "run.out")),
        )
    return local_execution_request(spec)


def submit_native(monkeypatch, request):
    executor = NativeExecutor()
    monkeypatch.setattr(operations, "_create_executor", lambda options: (PSIJ, executor))
    PsijBackend.submit(request)
    job, = executor.submitted
    return job


def handle(native_id="123", executor_name="slurm", url=None):
    return encode_handle({
        "kind": "psij", "native_id": native_id,
        "executor_name": executor_name, "url": url,
    })


@pytest.mark.parametrize(
    "native, code, attached, expected",
    [
        ("COMPLETED", 7, False, RunState.FAILED),
        ("COMPLETED", 0, False, RunState.FINISHED),
        ("COMPLETED", None, False, RunState.FINISHED),
        ("FAILED", 0, False, RunState.FAILED),
        ("CANCELED", 1, False, RunState.CANCELLED),
        ("NEW", None, False, RunState.NEW),
        ("NEW", None, True, RunState.UNKNOWN),
        ("ACTIVE", None, True, RunState.RUNNING),
        (None, None, True, RunState.UNKNOWN),
    ],
)
def test_native_status_normalization(native, code, attached, expected):
    native_status = None if native is None else NativeStatus(native, code, "native message")
    assert psij_status(native_status, attached=attached) == status_reply(
        expected, return_code=code,
        failure_phase=FailurePhase.EXECUTION if expected == RunState.FAILED else None,
        error=None if native is None else "native message",
    )


@pytest.mark.parametrize("code", [True, 1.5, "7"])
def test_native_status_rejects_non_integer_exit_code(code):
    with pytest.raises(TypeError, match="return_code must be an integer"):
        psij_status(NativeStatus("COMPLETED", code))


def test_native_status_unknown_state_preserves_exit_code():
    assert psij_status(NativeStatus("FUTURE_STATE", 7)) == status_reply(
        RunState.UNKNOWN, return_code=7,
    )


@pytest.mark.parametrize("executor_name", ["pbs", "slurm"])
def test_status_uses_native_attach_for_every_psij_executor(monkeypatch, executor_name):
    native = NativeJob()
    native.update("COMPLETED", 9, "native failure")
    calls = []

    def attach(ref):
        calls.append(decode_handle(ref, expected_kind="psij"))
        return native

    monkeypatch.setattr(operations, "_attach_job", attach)
    facts = PsijBackend.status([handle("123", executor_name)])[0]
    assert calls == [{
        "kind": "psij", "native_id": "123",
        "executor_name": executor_name, "url": None,
    }]
    assert facts["state"] == "failed"
    assert facts["return_code"] == 9
    assert facts["failure_phase"] == "execution"
    assert facts["error"] == "native failure"


def test_attached_native_new_status_remains_unknown(monkeypatch):
    native = NativeJob()
    native.update("NEW", None, None)
    monkeypatch.setattr(operations, "_attach_job", lambda _: native)
    assert PsijBackend.status([handle("pbs-123", "pbs")])[0]["state"] == "unknown"


@pytest.mark.parametrize("kind", ("status", "cancel"))
def test_native_operations_reject_other_backend_handles(kind):
    with pytest.raises(ValueError):
        getattr(PsijBackend, kind)(["not-a-valid-handle"] if kind == "status" else "not-a-valid-handle")


def test_submit_returns_native_identity_without_creating_client_monitor(monkeypatch, tmp_path):
    executor = NativeExecutor()
    monkeypatch.setattr(operations, "_create_executor", lambda options: (PSIJ, executor))
    facts = PsijBackend.submit(request_at(tmp_path))
    assert len(executor.submitted) == 1
    native = executor.submitted[0].spec
    assert not hasattr(native, "environment")
    assert not hasattr(native, "attributes")
    assert decode_handle(facts["remote_id"])["native_id"] == "123"
    assert facts["state"] == "queued"
    assert native.directory == str(tmp_path)
    assert native.stdout_path == str(tmp_path / "run.out")
    assert (tmp_path / "run.out").read_bytes() == b""


@pytest.mark.parametrize("code", [7, "7"])
def test_immediate_native_failure_preserves_submission_identity_and_diagnostic(monkeypatch, tmp_path, code):
    from kkrunner.client.backend_execution import confirm_submission

    class FailedExecutor(NativeExecutor):
        def submit(self, job):
            super().submit(job)
            job.update("FAILED", code, "native failure")

    executor = FailedExecutor()
    monkeypatch.setattr(operations, "_create_executor", lambda options: (PSIJ, executor))
    identity, status = confirm_submission(PsijBackend.submit(request_at(tmp_path)))
    assert decode_handle(identity)["native_id"] == "123"
    assert len(executor.submitted) == 1
    if isinstance(code, int):
        assert status.state == RunState.FAILED
        assert status.return_code == code
        assert status.failure_phase == FailurePhase.EXECUTION
        assert status.message == "native failure"
    else:
        assert status.state == RunState.UNKNOWN
        assert status.return_code is None
        assert status.failure_phase is None
        assert "return_code must be an integer" in status.message


def test_scheduler_submission_error_is_uncertain_after_boundary(monkeypatch, tmp_path):
    executor = NativeExecutor(error=OSError("scheduler reply lost"))
    monkeypatch.setattr(operations, "_create_executor", lambda options: (PSIJ, executor))
    with pytest.raises(OSError, match="scheduler reply lost") as caught:
        PsijBackend.submit(request_at(tmp_path))
    assert not isinstance(caught.value, SubmissionNotStarted)
    assert len(executor.submitted) == 1


def test_preparation_error_is_definitively_not_submitted(monkeypatch, tmp_path):
    executor = NativeExecutor()
    monkeypatch.setattr(operations, "_create_executor", lambda options: (PSIJ, executor))
    monkeypatch.setattr(operations, "prepare_outputs",
                        lambda request: (_ for _ in ()).throw(OSError("cannot prepare output")))
    with pytest.raises(SubmissionNotStarted, match="cannot prepare output"):
        PsijBackend.submit(request_at(tmp_path))
    assert executor.submitted == []


@pytest.mark.parametrize("process_count", (None, 16))
def test_psij_mpi_job_uses_scheduler_launcher_and_resources(tmp_path, process_count, monkeypatch):
    spec = ExecutionSpec(
        ("serial",),
        mpi_argv=("parallel", "input.inp"),
        mpi=MpiSpec(required=True, autodetect=True, process_count=process_count),
        file_plan=FilePlan(directory=str(tmp_path), stdin="input.inp"),
    )
    job = submit_native(monkeypatch, request_at(tmp_path, spec=spec))
    native = job.spec
    assert native.executable == "parallel"
    assert native.arguments == ["input.inp"]
    assert native.launcher == "mpirun"
    assert native.stdin_path == str(tmp_path / "input.inp")
    assert (native.resources is None) is (process_count is None)
    if process_count is not None:
        assert native.resources.process_count == process_count


def test_mpi_stdin_can_be_disabled_independently(tmp_path, monkeypatch):
    spec = ExecutionSpec(
        ("serial",),
        mpi_argv=("parallel",),
        mpi=MpiSpec(required=True, autodetect=True, process_count=2),
        mpi_uses_stdin=False,
        file_plan=FilePlan(stdin="input.inp", directory=str(tmp_path)),
    )
    native = submit_native(monkeypatch, request_at(tmp_path, spec=spec)).spec
    assert native.stdin_path is None


@pytest.mark.parametrize("launcher, count, flags", [
    ("mpirun", None, []),
    ("mpirun", 4, ["-np", "4"]),
    ("srun", 4, ["-n", "4"]),
])
def test_scheduler_explicit_launcher_does_not_probe_compute_node_binary(tmp_path, launcher, count, flags, monkeypatch):
    spec = ExecutionSpec(
        ("serial",),
        mpi_argv=("/compute-only/programMPI", "input.inp"),
        mpi=MpiSpec(required=True, launcher=(f"/compute-only/{launcher}",), process_count=count),
        file_plan=FilePlan(directory=str(tmp_path)),
    )
    job = submit_native(monkeypatch, request_at(tmp_path, spec=spec))
    assert job.spec.executable == f"/compute-only/{launcher}"
    assert job.spec.arguments == [*flags, "/compute-only/programMPI", "input.inp"]


def test_psij_output_preparation_preserves_cache_and_cleans_stale_results(tmp_path):
    cache = tmp_path / "restart.pot"
    stale = tmp_path / "old.pot"
    stdout = tmp_path / "run.out"
    stderr = tmp_path / "run.err"
    for file in (cache, stale, stdout, stderr):
        file.write_text("previous")
    request = request_at(tmp_path, spec=ExecutionSpec(
        ("program",),
        file_plan=FilePlan(
        directory=str(tmp_path),
        output_file=str(stdout),
        error_file=str(stderr),
        output_files=("*.pot",),
        cache_files=("restart.pot",),
    ),
    ))
    prepare_outputs(request)
    assert cache.read_text() == "previous"
    assert not stale.exists()
    assert stdout.read_bytes() == b""
    assert stderr.read_bytes() == b""


@pytest.mark.parametrize("immediate", [False, True])
def test_cancel_observes_existing_native_job(monkeypatch, immediate):

    native = NativeJob()
    native.update("ACTIVE")
    cancelled = []
    attachments = []

    def cancel():
        cancelled.append(True)
        if immediate:
            native.update("CANCELED", 1)

    def attach(identity):
        attachments.append(decode_handle(identity, expected_kind="psij")["native_id"])
        return native

    monkeypatch.setattr(native, "cancel", cancel)
    monkeypatch.setattr(operations, "_attach_job", attach)
    facts = PsijBackend.cancel(handle("pbs-1", "pbs"))
    assert cancelled == [True]
    assert attachments == ["pbs-1"]
    assert facts["state"] == ("cancelled" if immediate else "running")
    assert facts["return_code"] == (1 if immediate else None)


@pytest.mark.parametrize("output", [False, True])
def test_target_follow_reads_scheduler_files_only_on_request(monkeypatch, tmp_path, output):
    stdout = tmp_path / "stdout.txt"
    stdout.write_bytes(b"hello\n")
    native = NativeJob()
    native.update("COMPLETED", 0)
    monkeypatch.setattr("kkrunner.backends.implementations.psij.backend._attach_job", lambda identity: native)
    out, err = io.BytesIO(), io.BytesIO()
    if not output:
        def unexpected(*args, **kwargs):
            pytest.fail("A status-only wait must not open a file tail")
        monkeypatch.setattr("kkrunner.support.growing_file_tail.follow_growing_files", unexpected)
    async def observe():
        return await PsijBackend.follow(
            handle(executor_name="pbs"), out, err, stdout_path=str(stdout),
            stderr_path=None, output=output, control=asyncio.StreamReader(),
        )
    facts = asyncio.run(observe())
    assert facts["output_drained"] is output
    assert out.getvalue() == (b"hello\n" if output else b"")
    assert err.getvalue() == b""
    assert facts["state"] == "finished"


def test_psij_backend_is_not_a_client_session():
    assert not hasattr(PsijBackend, "create_job")
    assert not hasattr(PsijBackend, "create_run_parts")


def test_psij_subscription_changes_do_not_attach_to_scheduler_again(monkeypatch, tmp_path):

    async def exercise():
        native = NativeJob()
        native.update("ACTIVE")
        attachments = []
        attached = asyncio.Event()
        stopped = asyncio.Event()
        received = asyncio.Event()
        stdout = tmp_path / "stdout"
        stdout.write_bytes(b"first\n")
        control = asyncio.StreamReader()
        from kkrunner.support.growing_file_tail import follow_growing_files
        original = follow_growing_files

        def attach(identity):
            attachments.append(identity)
            attached.set()
            return native

        async def tail(*args, **kwargs):
            try:
                return await original(*args, **kwargs)
            finally:
                stopped.set()

        class Sink(io.BytesIO):
            def write(self, data):
                count = super().write(data)
                received.set()
                return count

        monkeypatch.setattr(operations, "_attach_job", attach)
        monkeypatch.setattr("kkrunner.support.growing_file_tail.follow_growing_files", tail)
        out = Sink()
        task = asyncio.create_task(PsijBackend.follow(
            handle(executor_name="pbs"), out, io.BytesIO(), stdout_path=str(stdout),
            output=False, control=control,
        ))
        try:
            await asyncio.wait_for(attached.wait(), 2)
            assert out.getvalue() == b""
            control.feed_data(b"follow\n")
            await asyncio.wait_for(received.wait(), 2)
            assert out.getvalue() == b"first\n"
            control.feed_data(b"unfollow\n")
            await asyncio.wait_for(stopped.wait(), 2)
            stdout.write_bytes(b"first\nsecond\n")
            native.update("COMPLETED", 0)
            facts = await asyncio.wait_for(task, 2)
            assert facts["return_code"] == 0
            assert facts["output_drained"] is False
            assert out.getvalue() == b"first\n"
            assert len(attachments) == 1
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())



def test_failed_optional_psij_tail_can_be_restarted_without_reattaching(monkeypatch, tmp_path):

    async def check():
        native = NativeJob()
        native.update("ACTIVE")
        failed = asyncio.Event()
        received = asyncio.Event()
        attempts = []
        attachments = []
        from kkrunner.support.growing_file_tail import follow_growing_files
        original = follow_growing_files
        path = tmp_path / "out"
        path.write_bytes(b"output")

        def attach(identity):
            attachments.append(identity)
            return native

        async def tail(*args, **kwargs):
            attempts.append(True)
            if len(attempts) == 1:
                failed.set()
                raise PermissionError("cannot read output")
            return await original(*args, **kwargs)

        class Sink(io.BytesIO):
            def write(self, data):
                count = super().write(data)
                received.set()
                return count

        monkeypatch.setattr(operations, "_attach_job", attach)
        monkeypatch.setattr("kkrunner.support.growing_file_tail.follow_growing_files", tail)
        control = asyncio.StreamReader()
        out = Sink()
        task = asyncio.create_task(PsijBackend.follow(
            handle(executor_name="pbs"), out, io.BytesIO(), stdout_path=str(path), control=control,
        ))
        try:
            await asyncio.wait_for(failed.wait(), 2)
            assert not task.done()
            control.feed_data(b"unfollow\nfollow\n")
            await asyncio.wait_for(received.wait(), 2)
            native.update("COMPLETED", 0)
            facts = await asyncio.wait_for(task, 2)
            assert facts["state"] == "finished"
            assert facts["return_code"] == 0
            assert facts["output_error"] == "cannot read output"
            assert out.getvalue() == b"output"
            assert len(attachments) == 1
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


@pytest.mark.parametrize("executor_name, url", [("pbs", None), ("slurm", None), ("slurm", "remote")])
def test_psij_follow_interprets_native_terminal_callback_without_worker_thread(monkeypatch, executor_name, url):
    async def observe():
        native = NativeJob()
        native.update("COMPLETED", 7, "native failure")
        monkeypatch.setattr(operations, "_attach_job", lambda identity: native)

        def unexpected(*args, **kwargs):
            pytest.fail("Native terminal callback already supplies authoritative status")

        monkeypatch.setattr(operations.asyncio, "to_thread", unexpected)
        return await PsijBackend.follow(
            handle(executor_name=executor_name, url=url), io.BytesIO(), io.BytesIO(),
            output=False,
        )

    assert asyncio.run(observe()) == {
        "state": "failed", "return_code": 7,
        "failure_phase": "execution", "error": "native failure",
    }



@pytest.mark.parametrize("controlled", [False, True])
def test_psij_output_delivery_error_preserves_native_completion(monkeypatch, tmp_path, controlled):

    native = NativeJob()
    native.update("COMPLETED", 7, "native failure")
    monkeypatch.setattr(operations, "_attach_job", lambda identity: native)
    path = tmp_path / "stdout"
    path.write_bytes(b"output")

    class Sink(io.BytesIO):
        def write(self, data):
            raise OSError("receiver unavailable")

    async def observe():
        return await asyncio.wait_for(PsijBackend.follow(
            handle(executor_name="pbs"), Sink(), io.BytesIO(), stdout_path=str(path),
            control=asyncio.StreamReader() if controlled else None,
        ), 3)

    expected = {"state": "failed", "return_code": 7,
                "failure_phase": "execution", "error": "native failure",
                "output_error": "receiver unavailable"}
    if controlled:
        expected["output_drained"] = False
    assert asyncio.run(observe()) == expected


@pytest.mark.parametrize("mpi, parallel, use_stdin, expected_parallel", [
    (True, None, False, False),
    ("auto", None, False, False),
    (("custom-mpi",), None, False, False),
    (False, ("parallel",), False, False),
    ("auto", ("parallel",), True, True),
    (4, ("parallel",), False, True),
    (("custom-mpi",), ("parallel",), False, True),
])
def test_schedulers_agree_on_payload_and_stdin(tmp_path, mpi, parallel, use_stdin, expected_parallel, monkeypatch):
    import shlex
    from kkrunner.backends.implementations.slurm.backend import _submission
    from kkrunner.backends.support.messages import normalize_request

    spec = ExecutionSpec(
        ("serial",),
        mpi_argv=parallel,
        mpi=MpiSpec.from_value(mpi),
        mpi_uses_stdin=use_stdin,
        file_plan=FilePlan(stdin="input", directory=str(tmp_path)),
    )
    request = request_at(tmp_path, spec=spec)
    native = submit_native(monkeypatch, request).spec
    args, script = _submission(normalize_request(request), {"cluster": None}, "kkrunner:test")
    expected = "parallel" if expected_parallel else "serial"
    assert [native.executable, *native.arguments][-1] == expected
    assert shlex.split(script.splitlines()[1])[-1] == expected
    stdin = str(tmp_path / "input") if not expected_parallel or use_stdin else None
    assert native.stdin_path == stdin
    assert "--input=" + (stdin or "/dev/null") in args
    if not expected_parallel:
        assert native.executable == "serial"
        assert native.launcher is None
        assert native.resources is None
        assert shlex.split(script.splitlines()[1]) == ["exec", "serial"]
        assert "--ntasks=1" in args


def test_psij_first_terminal_callback_wins_across_threads(monkeypatch):

    async def exercise():
        registered = asyncio.Event()

        class Job(NativeJob):
            def set_job_status_callback(self, callback):
                super().set_job_status_callback(callback)
                registered.set()

        native = Job()
        native.update("ACTIVE")
        monkeypatch.setattr(operations, "_attach_job", lambda _: native)
        task = asyncio.create_task(PsijBackend.follow(
            handle(), io.BytesIO(), io.BytesIO(), output=False,
        ))
        try:
            await asyncio.wait_for(registered.wait(), 2)
            callback = native.callback

            def deliver():
                callback(native, NativeStatus("ACTIVE"))
                callback(native, NativeStatus("COMPLETED", 7, "first"))
                callback(native, NativeStatus("CANCELED", 1, "second"))

            await asyncio.to_thread(deliver)
            assert await asyncio.wait_for(task, 2) == {
                "state": "failed", "return_code": 7,
                "failure_phase": "execution", "error": "first",
            }
            assert native.callback is not callback
            # A callback already captured by the native thread may arrive
            # even after deregistration; it must not replace the outcome.
            await asyncio.to_thread(callback, native, NativeStatus("COMPLETED", 0))
            await asyncio.sleep(0)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())


@pytest.mark.parametrize("psij_state, slurm_state, code, expected", [
    ("COMPLETED", "COMPLETED", None, RunState.FINISHED),
    ("COMPLETED", "COMPLETED", 0, RunState.FINISHED),
    ("COMPLETED", "COMPLETED", 7, RunState.FAILED),
    ("COMPLETED", "COMPLETED", -9, RunState.FAILED),
    ("FAILED", "FAILED", 0, RunState.FAILED),
    ("CANCELED", "CANCELLED", 7, RunState.CANCELLED),
])
def test_schedulers_share_terminal_outcome_policy(psij_state, slurm_state, code, expected):
    from kkrunner.backends.implementations.slurm import scheduler

    raw = None if code is None else f"{max(code, 0)}:{max(-code, 0)}"
    facts = status_reply(
        expected, code, failure_phase=FailurePhase.EXECUTION if expected == RunState.FAILED else None,
    )
    assert psij_status(NativeStatus(psij_state, code)) == facts
    assert scheduler._facts(slurm_state, raw) == facts


@pytest.mark.parametrize("operation", ["status", "cancel", "follow"])
def test_psij_operations_share_validated_native_attachment(monkeypatch, operation):
    executor = NativeExecutor()
    calls = []

    def create(options):
        calls.append(options)
        return PSIJ, executor

    monkeypatch.setattr(operations, "_create_executor", create)
    original_attach = executor.attach

    def attach(job, native_id):
        original_attach(job, native_id)
        job.update("COMPLETED", 0)

    monkeypatch.setattr(executor, "attach", attach)

    def invoke(identity):
        if operation == "follow":
            return asyncio.run(PsijBackend.follow(identity, io.BytesIO(), io.BytesIO(), output=False))
        if operation == "status":
            return PsijBackend.status([identity])[0]
        return PsijBackend.cancel(identity)

    with pytest.raises(ValueError):
        invoke("not-a-valid-handle")
    assert calls == []
    facts = invoke(handle("pbs-123", "pbs", "remote"))
    assert calls == [{"kind": "psij", "native_id": "pbs-123", "executor_name": "pbs", "url": "remote"}]
    assert len(executor.attached) == 1
    assert executor.attached[0][1] == "pbs-123"
    assert facts["state"] == ("cancelled" if operation == "cancel" else "finished")


@pytest.mark.parametrize("initial", [False, True])
def test_psij_invalid_native_observation_reaches_waiting_client(monkeypatch, initial):
    async def exercise():
        registered = asyncio.Event()

        class Job(NativeJob):
            def set_job_status_callback(self, callback):
                super().set_job_status_callback(callback)
                registered.set()

        native = Job()
        if initial:
            native.update("COMPLETED", "7")
        else:
            native.update("ACTIVE")
        monkeypatch.setattr(operations, "_attach_job", lambda identity: native)
        task = asyncio.create_task(PsijBackend.follow(
            handle(), io.BytesIO(), io.BytesIO(), output=False,
        ))
        try:
            await asyncio.wait_for(registered.wait(), 2)
            callback = native.callback
            if not initial:
                await asyncio.to_thread(callback, native, NativeStatus("COMPLETED", "7"))
            with pytest.raises(TypeError, match="return_code must be an integer"):
                await asyncio.wait_for(task, 2)
            assert native.callback is not callback
            # A late callback must not re-decode or replace the failed observation.
            await asyncio.to_thread(callback, native, NativeStatus("COMPLETED", "8"))
            await asyncio.sleep(0)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())

