"""Native PSI/J submission, state, follow and recovery contract tests.

The backend implements static target operations. Client sessions, persistence
and file transfers are covered by their own suites; none of those mechanisms
requires a legacy PSI/J executor wrapper.
"""

import asyncio
import io
import subprocess
from types import SimpleNamespace

import pytest

from kkrunner import ExecutionSpec, RunState
from kkrunner.backends import PsijBackend
from kkrunner.backends.contracts import BackendCapability, SubmissionNotStarted
from kkrunner.execution import FailurePhase, ExecutionStatus
from kkrunner.backends.implementations.psij import backend as operations
from kkrunner.backends.implementations.psij import slurm
from kkrunner.backends.implementations.psij.submission import prepare_job, prepare_outputs
from kkrunner.backends.implementations.psij.support import psij_status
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
        spec = ExecutionSpec(("program",), directory=str(tmp_path),
                             output_file=str(tmp_path / "run.out"))
    return local_execution_request(spec)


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
    assert psij_status(native_status, attached=attached) == ExecutionStatus(
        expected, return_code=code,
        failure_phase=FailurePhase.EXECUTION if expected == RunState.FAILED else None,
        message=None if native is None else "native message",
    )


def test_native_status_unknown_state_preserves_exit_code():
    assert psij_status(NativeStatus("FUTURE_STATE", 7)) == ExecutionStatus(
        RunState.UNKNOWN, return_code=7,
    )


def test_status_uses_native_attach_for_non_slurm_scheduler(monkeypatch):
    native = NativeJob()
    native.update("COMPLETED", 9, "native failure")
    calls = []

    def attach(ref):
        calls.append(ref)
        return native

    monkeypatch.setattr("kkrunner.backends.implementations.psij.support._attach_job", attach)
    facts = PsijBackend.status(handle("pbs-123", "pbs"))
    assert calls == [{
        "kind": "psij", "native_id": "pbs-123",
        "executor_name": "pbs", "url": None,
    }]
    assert facts["state"] == "failed"
    assert facts["return_code"] == 9
    assert facts["failure_phase"] == "execution"
    assert facts["error"] == "native failure"


def test_attached_native_new_status_remains_unknown(monkeypatch):
    native = NativeJob()
    native.update("NEW", None, None)
    monkeypatch.setattr("kkrunner.backends.implementations.psij.support._attach_job", lambda _: native)
    assert PsijBackend.status(handle("pbs-123", "pbs"))["state"] == "unknown"


def test_local_slurm_status_does_not_need_psij_installation(monkeypatch):
    calls = []
    def scheduler_status(native_id):
        calls.append(native_id)
        return ExecutionStatus(
            RunState.FAILED, return_code=7,
            failure_phase=FailurePhase.EXECUTION,
        )
    monkeypatch.setattr(slurm, "status", scheduler_status)
    facts = PsijBackend.status(handle("native-7"))
    assert calls == ["native-7"]
    assert facts == {
        "state": "failed", "return_code": 7,
        "failure_phase": "execution", "error": None,
    }


@pytest.mark.parametrize("kind", ("status", "cancel"))
def test_native_operations_reject_other_backend_handles(kind):
    with pytest.raises(ValueError):
        getattr(PsijBackend, kind)("not-a-valid-handle")


def test_submit_returns_native_identity_without_creating_client_monitor(monkeypatch, tmp_path):
    executor = NativeExecutor()
    monkeypatch.setattr(operations, "_create_executor", lambda options: (PSIJ, executor))
    facts = PsijBackend.submit(request_at(tmp_path))
    assert len(executor.submitted) == 1
    native = executor.submitted[0].spec
    key = native.environment["KKRunner_RUN_ID"]
    assert isinstance(key, str) and key
    assert native.attributes.custom_attributes == {"slurm.comment": slurm.submission_marker(key)}
    assert decode_handle(facts["remote_id"])["native_id"] == "123"
    assert facts["state"] == "queued"
    assert native.directory == str(tmp_path)
    assert native.stdout_path == str(tmp_path / "run.out")
    assert (tmp_path / "run.out").read_bytes() == b""


def test_immediate_native_failure_preserves_submission_diagnostic(monkeypatch, tmp_path):
    class FailedExecutor(NativeExecutor):
        def submit(self, job):
            super().submit(job)
            job.update("FAILED", 7, "native failure")

    executor = FailedExecutor()
    monkeypatch.setattr(operations, "_create_executor", lambda options: (PSIJ, executor))
    facts = PsijBackend.submit(request_at(tmp_path))
    assert decode_handle(facts["remote_id"])["native_id"] == "123"
    assert facts["state"] == "failed"
    assert facts["return_code"] == 7
    assert facts["failure_phase"] == "execution"
    assert facts["error"] == "native failure"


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
def test_psij_mpi_job_uses_scheduler_launcher_and_resources(tmp_path, process_count):
    spec = ExecutionSpec(
        ("serial",), mpi_argv=("parallel", "input.inp"),
        mpi=MpiSpec(required=True, autodetect=True, process_count=process_count),
        directory=str(tmp_path), stdin="input.inp",
    )
    job = prepare_job(PSIJ, request_at(tmp_path, spec=spec),
                      executor_name="slurm", submission_key="run-123")
    native = job.spec
    assert native.executable == "parallel"
    assert native.arguments == ["input.inp"]
    assert native.launcher == "srun"
    assert native.stdin_path == str(tmp_path / "input.inp")
    assert (native.resources is None) is (process_count is None)
    if process_count is not None:
        assert native.resources.process_count == process_count
    assert native.environment["KKRunner_RUN_ID"] == "run-123"


def test_mpi_stdin_can_be_disabled_independently(tmp_path):
    spec = ExecutionSpec(
        ("serial",), mpi_argv=("parallel",),
        mpi=MpiSpec(required=True, autodetect=True, process_count=2),
        mpi_uses_stdin=False, stdin="input.inp", directory=str(tmp_path),
    )
    native = prepare_job(PSIJ, request_at(tmp_path, spec=spec),
                         executor_name="slurm", submission_key="run-123").spec
    assert native.stdin_path is None


@pytest.mark.parametrize("launcher, count, flags", [
    ("mpirun", None, []),
    ("mpirun", 4, ["-np", "4"]),
    ("srun", 4, ["-n", "4"]),
])
def test_scheduler_explicit_launcher_does_not_probe_compute_node_binary(tmp_path, launcher, count, flags):
    spec = ExecutionSpec(
        ("serial",), mpi_argv=("/compute-only/programMPI", "input.inp"),
        mpi=MpiSpec(required=True, launcher=(f"/compute-only/{launcher}",), process_count=count),
        directory=str(tmp_path),
    )
    job = prepare_job(PSIJ, request_at(tmp_path, spec=spec),
                      executor_name="slurm", submission_key="run-123")
    assert job.spec.executable == f"/compute-only/{launcher}"
    assert job.spec.arguments == [*flags, "/compute-only/programMPI", "input.inp"]


@pytest.mark.parametrize("executor_name,launcher", (("slurm", "srun"), ("pbs", "mpirun")))
def test_scheduler_selection_changes_mpi_launcher(tmp_path, executor_name, launcher):
    spec = ExecutionSpec(
        ("serial",), mpi_argv=("parallel",),
        mpi=MpiSpec(required=True, autodetect=True), directory=str(tmp_path),
    )
    job = prepare_job(PSIJ, request_at(tmp_path, spec=spec),
                      executor_name=executor_name, submission_key="run-123")
    assert job.spec.launcher == launcher
    assert (job.spec.attributes is None) is (executor_name != "slurm")


def test_psij_output_preparation_preserves_cache_and_cleans_stale_results(tmp_path):
    cache = tmp_path / "restart.pot"
    stale = tmp_path / "old.pot"
    stdout = tmp_path / "run.out"
    stderr = tmp_path / "run.err"
    for file in (cache, stale, stdout, stderr):
        file.write_text("previous")
    request = request_at(tmp_path, spec=ExecutionSpec(
        ("program",), directory=str(tmp_path),
        output_file=str(stdout), error_file=str(stderr),
        output_files=("*.pot",), cache_files=("restart.pot",),
    ))
    prepare_outputs(request)
    assert cache.read_text() == "previous"
    assert not stale.exists()
    assert stdout.read_bytes() == b""
    assert stderr.read_bytes() == b""


@pytest.mark.parametrize("immediate", [False, True])
def test_cancel_observes_existing_native_job(monkeypatch, immediate):
    from kkrunner.backends.implementations.psij import support

    native = NativeJob()
    native.update("ACTIVE")
    cancelled = []
    attachments = []

    def cancel():
        cancelled.append(True)
        if immediate:
            native.update("CANCELED", 1)

    def attach(identity):
        attachments.append(identity["native_id"])
        return native

    monkeypatch.setattr(native, "cancel", cancel)
    monkeypatch.setattr(operations, "_attach_job", attach)
    monkeypatch.setattr(support, "_attach_job", attach)
    facts = PsijBackend.cancel(handle("pbs-1", "pbs"))
    assert cancelled == [True]
    assert attachments == ["pbs-1"]
    assert facts["state"] == ("cancelled" if immediate else "running")
    assert facts["return_code"] == (1 if immediate else None)


def test_slurm_cancel_preserves_scheduler_status_authority(monkeypatch):
    native = NativeJob()
    native.update("ACTIVE")
    monkeypatch.setattr(operations, "_attach_job", lambda identity: native)
    queried = []

    def status(native_id):
        queried.append(native_id)
        return ExecutionStatus(RunState.RUNNING)

    monkeypatch.setattr(slurm, "status", status)
    facts = PsijBackend.cancel(handle("123"))
    assert native.status.state.name == "CANCELED"
    assert facts["state"] == "running"
    assert queried == ["123"]


@pytest.mark.parametrize(
    "options, expected",
    [
        ({"executor_name": "slurm", "url": None}, True),
        ({"executor_name": "SLURM", "url": None}, True),
        ({"executor_name": "pbs", "url": None}, False),
        ({"executor_name": "slurm", "url": "remote://pbs"}, False),
    ],
)
def test_recovery_capability_is_explicit(options, expected):
    assert (BackendCapability.RECOVER in PsijBackend.supports_options(options)) is expected


def test_recover_live_submission_exposes_native_job_and_files(monkeypatch, tmp_path):
    calls = []
    def scheduler_recover(run_id, directory, *, submitted_at=None):
        calls.append((run_id, directory, submitted_at))
        return {
            "native_id": "456", "directory": directory,
            "stdout": str(tmp_path / "run.out"), "stderr": str(tmp_path / "run.err"),
        }
    monkeypatch.setattr(slurm, "recover", scheduler_recover)
    reply = PsijBackend.recover("run-456", {
        "directory": str(tmp_path), "backend_options": {"executor_name": "slurm"},
    })
    assert calls == [("run-456", str(tmp_path), None)]
    assert reply["remote_id"] == handle("456", "slurm")
    assert "state" not in reply
    assert "return_code" not in reply
    assert reply["output_file"] == str(tmp_path / "run.out")
    assert reply["error_file"] == str(tmp_path / "run.err")


def test_recovery_without_reliable_scheduler_facts_is_unsupported(monkeypatch, tmp_path):
    monkeypatch.setattr(slurm, "recover",
                        lambda *a, **k: (_ for _ in ()).throw(NotImplementedError("accounting unavailable")))
    with pytest.raises(NotImplementedError, match="accounting unavailable"):
        PsijBackend.recover("run-id", {"directory": str(tmp_path)})


def test_nonlocal_scheduler_cannot_use_local_slurm_recovery(monkeypatch, tmp_path):
    monkeypatch.setattr(slurm, "recover",
                        lambda *a, **k: pytest.fail("must not query local scheduler"))
    with pytest.raises(NotImplementedError, match="local Slurm executor"):
        PsijBackend.recover("run-id", {
            "directory": str(tmp_path),
            "backend_options": {"executor_name": "slurm", "url": "ssh://scheduler"},
        })


def test_slurm_live_recovery(monkeypatch, tmp_path):
    calls = []
    def output(argv):
        calls.append(tuple(argv))
        if argv[0] == "squeue":
            return "123|" + slurm.submission_marker("run-1") + "|" + str(tmp_path) + "\n"
        if argv[:4] == ("scontrol", "--oneliner", "show", "job"):
            return "JobId=123 WorkDir=" + str(tmp_path) + " StdOut=" + str(tmp_path / "run.out") + " StdErr=" + str(tmp_path / "run.err")
        raise AssertionError(argv)
    monkeypatch.setattr(slurm, "_scheduler_output", output)
    facts = slurm.recover("run-1", str(tmp_path))
    assert facts["native_id"] == "123"
    assert facts["directory"] == str(tmp_path)
    assert facts["stdout"] == str(tmp_path / "run.out")
    assert calls[0][0] == "squeue"


@pytest.mark.parametrize("stderr", ["err", ""])
def test_slurm_accounting_recovers_identity_and_files(monkeypatch, tmp_path, stderr):
    def output(argv):
        if argv[0] == "squeue":
            return ""
        if argv[0] == "sacct":
            return "456|" + slurm.submission_marker("run-2") + "|" + str(tmp_path) + "|out|" + stderr + "|\n"
        raise AssertionError(argv)
    monkeypatch.setattr(slurm, "_scheduler_output", output)
    facts = slurm.recover("run-2", str(tmp_path), submitted_at="2026-10-13T08:00:00+02:00")
    assert facts["native_id"] == "456"
    assert facts == {"native_id": "456", "directory": str(tmp_path),
                     "stdout": "out", "stderr": stderr or None}


def test_slurm_accounting_absence_is_not_proof_of_no_submission(monkeypatch, tmp_path):
    def output(argv):
        if argv[0] == "squeue":
            return ""
        if argv[0] == "sacct":
            return ""
        raise AssertionError(argv)
    monkeypatch.setattr(slurm, "_scheduler_output", output)
    assert slurm.recover("run", str(tmp_path), submitted_at="2026-10-13T08:00:00+02:00") is None


def test_slurm_recovery_rejects_ambiguous_live_jobs(monkeypatch, tmp_path):
    marker = slurm.submission_marker("duplicate")
    monkeypatch.setattr(slurm, "_scheduler_output", lambda argv:
                        "123|" + marker + "|/one\n124|" + marker + "|/two\n")
    with pytest.raises(RuntimeError, match="Multiple live Slurm jobs"):
        slurm.recover("duplicate", str(tmp_path))


def test_slurm_recovery_handles_job_disappearing_before_details(monkeypatch, tmp_path):
    marker = slurm.submission_marker("run-race")
    def output(argv):
        if argv[0] == "squeue":
            return "123|" + marker + "|" + str(tmp_path) + "\n"
        if argv[:4] == ("scontrol", "--oneliner", "show", "job"):
            raise subprocess.CalledProcessError(1, argv)
        if argv[0] == "sacct":
            return "123|" + marker + "|" + str(tmp_path) + "|out|err|\n"
        raise AssertionError(argv)
    monkeypatch.setattr(slurm, "_scheduler_output", output)
    facts = slurm.recover("run-race", str(tmp_path),
                          submitted_at="2026-10-13T08:00:00+02:00")
    assert facts == {"native_id": "123", "directory": str(tmp_path),
                     "stdout": "out", "stderr": "err"}


def test_slurm_status_nonzero_completion_is_failed(monkeypatch):
    monkeypatch.setattr(slurm, "_slurm_details", lambda native_id: {
        "JobState": "COMPLETED", "ExitCode": "7:0",
    })
    facts = slurm.status("123")
    assert facts.state is RunState.FAILED
    assert facts.return_code == 7
    assert facts.failure_phase is FailurePhase.EXECUTION


@pytest.mark.parametrize("output", [False, True])
def test_target_follow_reads_scheduler_files_only_on_request(monkeypatch, tmp_path, output):
    stdout = tmp_path / "stdout.txt"
    stdout.write_bytes(b"hello\n")
    native = NativeJob()
    native.update("COMPLETED", 0)
    monkeypatch.setattr("kkrunner.backends.implementations.psij.support._attach_job", lambda identity: native)
    out, err = io.BytesIO(), io.BytesIO()
    if not output:
        def unexpected(*args, **kwargs):
            pytest.fail("A status-only wait must not open a file tail")
        monkeypatch.setattr("kkrunner.backends.implementations.psij.support.follow_growing_files", unexpected)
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


def test_slurm_follow_uses_scheduler_facts_when_native_exit_code_is_missing(monkeypatch, tmp_path):
    """PSI/J supplies the notification; Slurm supplies the job facts."""
    stdout = tmp_path / "stdout.txt"
    stdout.write_bytes(b"hello\n")
    native = NativeJob()
    native.update("COMPLETED")
    monkeypatch.setattr("kkrunner.backends.implementations.psij.support._attach_job", lambda identity: native)
    queries = []

    def scheduler_status(native_id):
        queries.append(native_id)
        return ExecutionStatus(RunState.FINISHED, return_code=0)

    monkeypatch.setattr(slurm, "status", scheduler_status)
    out, err = io.BytesIO(), io.BytesIO()
    facts = asyncio.run(PsijBackend.follow(
        handle("123"), out, err, stdout_path=str(stdout), stderr_path=None,
    ))
    assert queries == ["123"]
    assert facts["state"] == "finished"
    assert facts["return_code"] == 0
    assert out.getvalue() == b"hello\n"


def test_slurm_follow_resolves_ambiguous_completion_as_scheduler_failure(monkeypatch):
    native = NativeJob()
    native.update("COMPLETED")
    monkeypatch.setattr("kkrunner.backends.implementations.psij.support._attach_job", lambda identity: native)
    monkeypatch.setattr(
        slurm, "status",
        lambda native_id: ExecutionStatus(RunState.FAILED, 7, FailurePhase.EXECUTION),
    )
    facts = asyncio.run(PsijBackend.follow(handle(), io.BytesIO(), io.BytesIO()))
    assert facts["state"] == "failed"
    assert facts["return_code"] == 7
    assert facts["failure_phase"] == "execution"


@pytest.mark.parametrize("native_state, code, message, expected", [
    ("COMPLETED", 0, None, RunState.FINISHED),
    ("COMPLETED", 7, None, RunState.FAILED),
    ("FAILED", 7, "native failure", RunState.FAILED),
    ("FAILED", None, "Failed to poll for job status: unavailable", RunState.UNKNOWN),
    ("FAILED", 7, "Failed to update job status: unavailable", RunState.UNKNOWN),
    ("FAILED", None, "Error updating job statuses unavailable", RunState.UNKNOWN),
])
def test_slurm_follow_does_not_query_known_psij_outcome_or_poll_failure(
        monkeypatch, native_state, code, message, expected):
    native = NativeJob()
    native.update(native_state, code, message)
    monkeypatch.setattr("kkrunner.backends.implementations.psij.support._attach_job",
                        lambda identity: native)
    monkeypatch.setattr(slurm, "status", lambda _: pytest.fail("redundant scheduler query"))
    facts = asyncio.run(PsijBackend.follow(handle(), io.BytesIO(), io.BytesIO(), output=False))
    assert facts["state"] == expected.value
    assert facts["return_code"] == (None if expected == RunState.UNKNOWN else code)
    assert facts["failure_phase"] == ("execution" if expected == RunState.FAILED else None)
    assert facts["error"] == message


@pytest.mark.parametrize("state", [RunState.RUNNING, RunState.UNKNOWN])
def test_unconfirmed_slurm_completion_does_not_repeat_status_through_job(monkeypatch, state):
    from kkrunner.client.backend_execution import ManagedExecution
    from kkrunner.client.job import Job
    from kkrunner.targets import LocalTarget

    native = NativeJob()
    native.update("COMPLETED")
    monkeypatch.setattr("kkrunner.backends.implementations.psij.support._attach_job",
                        lambda identity: native)
    queries = []

    def scheduler_status(native_id):
        queries.append(native_id)
        return ExecutionStatus(state)

    monkeypatch.setattr(slurm, "status", scheduler_status)
    job = Job(ManagedExecution(PsijBackend(), LocalTarget(), backend_id=handle()),
              initial_status=ExecutionStatus(RunState.RUNNING))
    facts = asyncio.run(asyncio.wait_for(job.wait_async(), 2))
    assert queries == ["123"]
    assert facts.state == RunState.UNKNOWN
    assert facts.return_code is None
    assert facts.failure_phase is None
    assert "not confirmed by Slurm" in facts.message
    assert job.output_error is None


@pytest.mark.parametrize("native_state, code, message", [
    ("COMPLETED", None, None),
    ("FAILED", None, "Failed to poll for job status: unavailable"),
])
def test_slurm_submission_does_not_publish_unverified_exit(monkeypatch, tmp_path, native_state, code, message):
    class TerminalExecutor(NativeExecutor):
        def submit(self, job):
            super().submit(job)
            job.update(native_state, code, message)

    monkeypatch.setattr(operations, "_create_executor", lambda options: (PSIJ, TerminalExecutor()))
    monkeypatch.setattr(slurm, "status", lambda _: pytest.fail("submission must not query scheduler twice"))
    facts = PsijBackend.submit(request_at(tmp_path))
    assert decode_handle(facts["remote_id"])["native_id"] == "123"
    assert facts["state"] == "unknown"
    assert facts["return_code"] is None
    assert facts["failure_phase"] is None


@pytest.mark.parametrize("exit_code, state, code", [
    (None, RunState.FINISHED, None),
    ("0:0", RunState.FINISHED, 0),
    ("7:0", RunState.FAILED, 7),
    ("0:9", RunState.FAILED, -9),
    ("invalid", RunState.FINISHED, None),
])
def test_slurm_completion_reports_only_known_exit_code(monkeypatch, exit_code, state, code):
    monkeypatch.setattr(slurm, "_slurm_details", lambda _: {
        "JobState": "COMPLETED", "ExitCode": exit_code,
    })
    facts = slurm.status("123")
    assert facts.state is state
    assert facts.return_code == code


def test_slurm_status_uses_same_authority_as_follow(monkeypatch):
    queried = []

    def scheduler_status(native_id):
        queried.append(native_id)
        return ExecutionStatus(RunState.FINISHED, return_code=0)

    monkeypatch.setattr(slurm, "status", scheduler_status)
    assert PsijBackend.status(handle()) == {
        "state": "finished", "return_code": 0, "failure_phase": None, "error": None,
    }
    assert queried == ["123"]


def test_psij_backend_is_not_a_client_session():
    assert not hasattr(PsijBackend, "create_job")
    assert not hasattr(PsijBackend, "create_run_parts")


def test_psij_subscription_changes_do_not_attach_to_scheduler_again(monkeypatch, tmp_path):
    from kkrunner.backends.implementations.psij import support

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
        original = support.follow_growing_files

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

        monkeypatch.setattr(support, "_attach_job", attach)
        monkeypatch.setattr(support, "follow_growing_files", tail)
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
    from kkrunner.backends.implementations.psij import support

    async def check():
        native = NativeJob()
        native.update("ACTIVE")
        failed = asyncio.Event()
        received = asyncio.Event()
        attempts = []
        attachments = []
        original = support.follow_growing_files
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

        monkeypatch.setattr(support, "_attach_job", attach)
        monkeypatch.setattr(support, "follow_growing_files", tail)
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


@pytest.mark.parametrize("executor_name, url", [("pbs", None), ("slurm", "remote")])
def test_psij_follow_interprets_native_terminal_callback_without_worker_thread(monkeypatch, executor_name, url):
    from kkrunner.backends.implementations.psij import support
    async def observe():
        native = NativeJob()
        native.update("COMPLETED", 7, "native failure")
        monkeypatch.setattr(support, "_attach_job", lambda identity: native)

        def unexpected(*args, **kwargs):
            pytest.fail("Native terminal callback already supplies authoritative status")

        monkeypatch.setattr(support, "job_status", unexpected)
        monkeypatch.setattr(support.asyncio, "to_thread", unexpected)
        return await PsijBackend.follow(
            handle(executor_name=executor_name, url=url), io.BytesIO(), io.BytesIO(),
            output=False,
        )

    assert asyncio.run(observe()) == {
        "state": "failed", "return_code": 7,
        "failure_phase": "execution", "error": "native failure",
    }


def test_slurm_recovery_propagates_accounting_query_error(monkeypatch, tmp_path):
    def output(argv):
        if argv[0] == "squeue":
            return ""
        if argv[0] == "sacct":
            raise subprocess.CalledProcessError(1, argv)
        raise AssertionError(argv)

    monkeypatch.setattr(slurm, "_scheduler_output", output)
    with pytest.raises(subprocess.CalledProcessError):
        slurm.recover("run", str(tmp_path), submitted_at="2026-10-13T08:00:00+02:00")
