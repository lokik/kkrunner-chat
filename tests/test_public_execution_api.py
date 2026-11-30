"""User-facing construction paths share the same execution contracts."""

from kkrunner import FilePlan
import sys

import pytest

from ._helpers import dated_id, save_snapshot

import kkrunner
from kkrunner import (
    DirectBackend, ExecutionClient, ExecutionSpec, LocalTarget, MemoryRunStore,
    ProjectRepository, Run, RunManager, RunStore, SshTarget, SupervisedBackend,
)


def test_one_shot_run_displays_available_unredirected_output(capsys):
    result = kkrunner.run([sys.executable, "-c", "import sys; print(42); print('err', file=sys.stderr)"])
    assert result.return_code == 0
    captured = capsys.readouterr()
    assert captured.out == "42\n"
    assert captured.err == "err\n"


def test_reusable_client_and_named_streams(tmp_path, capsys):
    client = ExecutionClient()
    assert isinstance(client.target, LocalTarget)
    assert client.backend.implementation is DirectBackend
    result = client.run(
        [sys.executable, "-c", "print(42)"], directory=tmp_path, output_file="out",
    )
    assert result.return_code == 0
    assert (tmp_path / "out").read_text() == "42\n"
    assert capsys.readouterr().out == ""
    run = client.create_run([sys.executable, "-c", "pass"])
    assert run.client is client
    assert run.record.store is None
    assert run.run().return_code == 0


@pytest.mark.parametrize("submit", [
    lambda argv, **kwargs: kkrunner.submit(argv, backend=SupervisedBackend, **kwargs),
    ExecutionClient(SupervisedBackend).submit,
])
def test_submit_returns_started_run_without_waiting(tmp_path, submit):
    manager = RunManager(MemoryRunStore())
    received = []
    command = """
import time
from pathlib import Path
deadline = time.monotonic() + 10
while not Path("resume").exists():
    if time.monotonic() > deadline:
        raise SystemExit(99)
    time.sleep(0.01)
print(42)
"""
    job = submit(
        [sys.executable, "-c", command], directory=tmp_path,
        output_file="out", tracked=manager,
        output_listener=lambda text, kind: received.append((text, kind)),
    )
    try:
        assert isinstance(job, Run)
        assert not job.state.is_terminal
        assert manager.store.get(job.id).id == job.id
        assert received == []
    finally:
        (tmp_path / "resume").touch()
        outcome = job.wait()
    assert outcome.return_code == 0
    assert (tmp_path / "out").read_text() == "42\n"
    assert "".join(text for text, kind in received if kind == "out") == "42\n"
    assert manager.store.get(job.id).state == kkrunner.RunState.FINISHED


def test_create_without_explicit_client():
    run = Run.create(sys.executable)
    assert run.spec.argv == (sys.executable,)
    assert isinstance(run.client.target, LocalTarget)
    assert run.client.backend.implementation is DirectBackend
    assert run.record.store is None
    run.close()


def test_remote_target_and_backend_are_independent(tmp_path):
    spec = ExecutionSpec("program", file_plan=FilePlan(directory=tmp_path))
    direct = ExecutionClient(target="user@cluster")
    assert direct.target == SshTarget("user@cluster")
    assert direct.backend.name == "direct"
    client = ExecutionClient("psij", target="user@cluster")
    assert client.target == direct.target
    assert dict(client.backend.options)["executor_name"] == "slurm"


@pytest.mark.parametrize("backend, detached", [
    ("direct", False), ("direct", True), ("kkrunner", True), ("psij", True),
])
@pytest.mark.parametrize("tracked", [False, True])
def test_tracking_is_opt_in_independent_of_backend_and_detachment(backend, detached, tracked):
    manager = RunManager(MemoryRunStore())
    client = ExecutionClient(backend)
    kwargs = {"detached": detached}
    if tracked:
        kwargs["tracked"] = manager
    jobs = [
        Run.create("program", backend=backend, **kwargs),
        client.create_run("program", **kwargs),
    ]
    for job in jobs:
        try:
            assert job.id == job.record.id
            assert job.record.store is None
            assert (job.manager is manager) is tracked
            assert job.detached is detached
        finally:
            job.close()


def test_explicit_store_and_default_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    default = RunManager.get_default()
    assert default.store.directory == tmp_path / "state" / "kkrunner" / "runs"
    manager = RunManager(MemoryRunStore())
    spec = ExecutionSpec([sys.executable, "-c", "pass"], file_plan=FilePlan(directory=tmp_path))
    for create in (Run.create, ExecutionClient().create_run):
        for tracked, expected in ((True, default), (manager, manager)):
            run = create(spec, tracked=tracked)
            if tracked is True:
                assert run.manager.store.lock_key == expected.store.lock_key
            else:
                assert run.manager is expected
            assert run.id is not None
            assert run.record.state == kkrunner.RunState.NEW
            assert run.run().return_code == 0
            assert expected.store.get(run.id).state == kkrunner.RunState.FINISHED
    assert RunManager.get_default().store.lock_key == default.store.lock_key
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "other-state"))
    assert RunManager.get_default().store.directory == tmp_path / "other-state" / "kkrunner" / "runs"
    assert default.store.directory == tmp_path / "state" / "kkrunner" / "runs"


def test_project_binding_and_version_one_serialization(tmp_path):
    projects = ProjectRepository(tmp_path / "projects")
    project = projects.create("Example")
    manager = RunManager(project_repository=projects)
    client = ExecutionClient()
    run = client.create_run(
        ExecutionSpec(
            [sys.executable, "-c", "print(42)"],
            file_plan=FilePlan(directory=tmp_path, output_file="project.out"),
        ),
        tracked=manager, project_id=project.id,
    )
    assert run.record.project_id == project.id
    assert run.record.files.output_file == str(tmp_path / "project.out")
    assert run.record.files == run.files
    assert run.record.to_dict()["execution"]["transport"] == {"kind": "local"}
    assert "target" not in run.record.to_dict()["execution"]
    assert run.run().return_code == 0
    assert manager.store.get(run.id).execution.target == LocalTarget()
    assert (tmp_path / "project.out").read_text() == "42\n"


def test_factory_output_listener(tmp_path):
    received = []
    run = Run.create(
        ExecutionSpec([sys.executable, "-c", "print(42)"], file_plan=FilePlan(directory=tmp_path)),
        output_listener=lambda text, kind: received.append((text, kind)),
    )
    assert run.run().return_code == 0
    assert "".join(text for text, kind in received if kind == "out") == "42\n"


def test_untracked_record_metadata_does_not_require_tracking():
    identity = dated_id("standalone")
    run = Run.create("program", tracked=False, run_id=identity,
                     metadata={"test": {"name": "example"}})
    try:
        assert run.id == identity
        assert run.record.metadata["test"]["name"] == "example"
        assert run.record.store is None
        assert run.manager is None
    finally:
        run.close()
    with pytest.raises(ValueError, match="Project membership"):
        Run.create("program", project_id="project")


def test_removed_entry_points_are_not_aliases():
    assert not hasattr(Run, "untracked")
    assert not hasattr(RunManager, "create_run")
    assert not hasattr(ExecutionClient(), "computer")


@pytest.mark.parametrize("primary", [None, "main.inp"])
def test_execution_outcome_uses_manifest_roles(tmp_path, primary):
    (tmp_path / "main.inp").write_text("primary")
    (tmp_path / "aux.dat").write_text("auxiliary")
    run = ExecutionClient().create_run(ExecutionSpec(
        [sys.executable, "-c", "pass"],
        file_plan=FilePlan(
        directory=tmp_path,
        input_file=primary,
        input_files=("aux.dat",),
        output_file="stdout.log",
        error_file="stderr.log",
    ),
    ))
    outcome = run.run()
    assert outcome.input_file == (None if primary is None else str(tmp_path / primary))
    assert outcome.input_file == run.files.input_file
    assert outcome.output_file == run.files.output_file == str(tmp_path / "stdout.log")
    assert outcome.error_file == run.files.stderr.local_path == str(tmp_path / "stderr.log")


@pytest.mark.parametrize("asynchronous", [False, True])
def test_run_callbacks_use_internal_loop_and_workers(tmp_path, asynchronous):
    import asyncio
    import threading
    seen = []
    caller = threading.current_thread()

    threads = {}

    def output(text, kind):
        threads["output"] = threading.current_thread()
        seen.append(text)

    def process(outcome):
        threads["process"] = threading.current_thread()
        return outcome

    run = ExecutionClient().create_run(
        ExecutionSpec((sys.executable, "-c", "print('caller')"), file_plan=FilePlan(directory=tmp_path)),
        process_result=process, output_listener=output,
    )
    accepted = []
    if asynchronous:
        async def drive():
            def submitted(current):
                assert current.backend_id is not None
                accepted.append(current)

            return await run.run_async(on_submitted=submitted)
        result = asyncio.run(drive())
    else:
        result = run.run(on_submitted=accepted.append)

    assert result.return_code == 0
    assert "".join(seen) == "caller\n"
    assert accepted == [run]
    assert run.result == result
    assert threads['output'] is not caller
    assert threads['process'] is not caller
    assert threads['output'] is not threads['process']


def test_independent_submit_does_not_observe_until_wait(tmp_path, monkeypatch):
    from kkrunner.client.backend_execution import ExecutionBinding

    original = ExecutionBinding.observe
    observations = []

    async def observe(self, backend_id, *args, **kwargs):
        observations.append(backend_id)
        return await original(self, backend_id, *args, **kwargs)

    monkeypatch.setattr(ExecutionBinding, "observe", observe)
    run = ExecutionClient(SupervisedBackend).create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print(42)"),
            file_plan=FilePlan(directory=tmp_path, output_file="out"),
        ),
    )
    async def unexpected_call(*args, **kwargs):
        pytest.fail("Standalone submission must not open a live FOLLOW call")

    with monkeypatch.context() as patch:
        patch.setattr(LocalTarget, "open_call", unexpected_call)
        run.submit()
    assert run.backend_id is not None
    assert observations == []
    assert run.wait().return_code == 0
    assert observations == [run.backend_id]


def test_attached_direct_submit_requires_caller_driven_run(tmp_path):
    from kkrunner.backends.contracts import UnsupportedCapability

    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec((sys.executable, "-c", "print(42)"), file_plan=FilePlan(directory=tmp_path)),
    )
    with pytest.raises(UnsupportedCapability, match="requires run"):
        run.submit()
    assert run.state is kkrunner.RunState.NEW
    assert run.run().return_code == 0


@pytest.mark.parametrize("backend", [DirectBackend, SupervisedBackend])
def test_run_and_submit_share_native_launch(tmp_path, monkeypatch, backend):
    from kkrunner.client.backend_execution import ExecutionBinding

    launch = ExecutionBinding.submit
    calls = []
    run = None

    async def submit(self, request, on_output, *, output_requested=None, submit_only=False, local_io=None, follow_options=None, detached=None):
        assert run.state == kkrunner.RunState.SUBMITTING
        assert detached is run.record.detached
        assert not hasattr(self, "_detached")
        assert run.return_code is None
        assert run.failure_phase is None
        assert run.failure_message is None
        calls.append((self, None if output_requested is None else output_requested.enabled))
        return await launch(self, request, on_output, output_requested=output_requested,
                            submit_only=submit_only, local_io=local_io, follow_options=follow_options, detached=detached)

    monkeypatch.setattr(ExecutionBinding, "submit", submit)
    client = ExecutionClient(backend)
    seen = []
    for submit_only in (False, True):
        directory = tmp_path / str(submit_only)
        directory.mkdir()
        spec = ExecutionSpec(
            (sys.executable, "-c", "print(42)"),
            file_plan=FilePlan(directory=directory, output_file="out", error_file="err"),
        )
        run = client.create_run(spec, detached=True,
                                output_listener=lambda text, kind: seen.append(text))
        if submit_only:
            run.submit()
            assert run.backend_id is not None
            assert calls[-1][0]._call is None
            assert seen == []
            result = run.wait()
        else:
            result = run.run()
            assert result.return_code == 0
            seen.clear()
        assert (directory / "out").read_text() == "42\n"
    assert [enabled for _, enabled in calls] == [True, None]
    assert "".join(seen) == "42\n"


@pytest.mark.parametrize("processed", [False, True])
def test_wait_uses_already_published_terminal_record(tmp_path, monkeypatch, processed):
    from kkrunner.runs.processing import ProcessingPending

    manager = RunManager(MemoryRunStore())
    client = ExecutionClient(SupervisedBackend)
    parser = (lambda outcome: "parsed") if processed else None
    run = client.create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print(42)"),
            file_plan=FilePlan(directory=tmp_path, output_file="out"),
        ),
        tracked=manager, process_result=parser,
    )
    run.submit()
    other = manager.attach(run.record, process_result=parser)
    try:
        with pytest.raises(RuntimeError, match="A live client owns this run"):
            run.wait()
        other.wait()
    finally:
        other.close()
    published = manager.store.get(run.id)
    assert published.state is kkrunner.RunState.FINISHED

    async def unexpected(*args, **kwargs):
        pytest.fail("A published terminal Run must not be observed or finalized again")

    def unexpected_configuration(*args, **kwargs):
        pytest.fail("A published terminal Run needs no observation configuration or file session")

    monkeypatch.setattr(run._binding, "observe", unexpected)
    from kkrunner.client.file_session import FileSession
    monkeypatch.setattr(FileSession, "observation", unexpected_configuration)
    monkeypatch.setattr(FileSession, "from_attachment", unexpected_configuration)
    monkeypatch.setattr(FileSession, "finalize_async", unexpected)
    if processed:
        with pytest.raises(ProcessingPending, match="Another observer processed"):
            run.wait()
    else:
        assert run.wait().return_code == 0
    assert run.files == published.files
    assert manager.store.get(run.id) == published
    assert (tmp_path / "out").read_text() == "42\n"


def test_tracked_async_receipts_use_internal_loop(tmp_path, monkeypatch):
    import asyncio
    import threading


    client = ExecutionClient(SupervisedBackend)
    manager = RunManager(MemoryRunStore())
    run = client.create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print(42)"),
            file_plan=FilePlan(directory=tmp_path, output_file="out"),
        ),
        tracked=manager,
    )
    original = client._invoke
    caller = threading.current_thread()
    receipts = []

    async def exercise():
        loop = asyncio.get_running_loop()

        async def invoke(name, *args, **kwargs):
            if name in ("acknowledge_submission", "acknowledge"):
                assert asyncio.get_running_loop() is not loop
                assert threading.current_thread() is not caller
                record = manager.store.get(run.id)
                assert record.execution.backend_id is not None
                if name == "acknowledge":
                    assert record.state == kkrunner.RunState.FINISHED
                else:
                    assert not record.state.is_terminal
                receipts.append(name)
            return await original(name, *args, **kwargs)

        monkeypatch.setattr(client, "_invoke", invoke)
        return await run.run_async()

    assert asyncio.run(exercise()).return_code == 0
    assert receipts == ["acknowledge_submission", "acknowledge"]


@pytest.mark.parametrize("stale_submission", [False, True])
def test_async_run_recovers_conflicting_reservation_on_its_own_loop(
    tmp_path, monkeypatch, stale_submission,
):
    import asyncio
    from kkrunner.files import FileManifest

    backend = SupervisedBackend if stale_submission else DirectBackend
    client = ExecutionClient(backend)
    manager = RunManager(MemoryRunStore())
    from ._helpers import use_test_client
    use_test_client(manager, client)
    spec = ExecutionSpec(
        (sys.executable, "-c", "print('new')"),
        file_plan=FilePlan(directory=tmp_path, output_file="out"),
    )
    (tmp_path / "out").write_text("previous result\n")
    old = manager.reserve(manager.new_record(
        directory=tmp_path, target=client.target, backend=client.backend,
        files=FileManifest.from_plan(spec.file_plan), submission_key="old-submission",
    ))
    if not stale_submission:
        old = save_snapshot(
            old, state=kkrunner.RunState.RUNNING,
            execution=old.execution.submitted("old-native"),
        )
    run = client.create_run(spec, tracked=manager)
    original = client._invoke
    operations = []

    async def exercise():
        loop = asyncio.get_running_loop()

        async def invoke(name, *args, **kwargs):
            assert asyncio.get_running_loop() is not loop
            if name == "recover" and args[0] == "old-submission":
                operations.append(name)
                return {"remote_id": "old-native", "directory": str(tmp_path)}
            if name == "status" and args[0] == ["old-native"]:
                operations.append(name)
                return [{"state": "finished", "return_code": None}]
            if name in ("acknowledge_submission", "acknowledge") and args[0] in (
                "old-submission", "old-native",
            ):
                operations.append(name)
                return True
            return await original(name, *args, **kwargs)

        def forbid_sync(*args, **kwargs):
            pytest.fail("Conflict recovery must not invoke a synchronous network adapter")

        monkeypatch.setattr(client, "_invoke", invoke)
        monkeypatch.setattr(client, "status", forbid_sync)
        monkeypatch.setattr(client, "recover_submission", forbid_sync)
        monkeypatch.setattr(manager, "refresh", forbid_sync)
        return await run.run_async()

    assert asyncio.run(exercise()).return_code == 0
    assert manager.store.get(old.id).state is kkrunner.RunState.FINISHED
    assert manager.store.get(run.id).state is kkrunner.RunState.FINISHED
    assert (tmp_path / "out").read_text() == "new\n"
    if stale_submission:
        assert operations == ["recover", "acknowledge_submission", "status", "acknowledge"]
    else:
        assert operations == ["status"]

def test_untracked_preflight_failure_remains_a_client_file_failure(tmp_path):
    from kkrunner import RunFileState
    from kkrunner.runs import FailurePhase

    def preprocess():
        raise ValueError("invalid input")

    run = Run.create(ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=tmp_path)),
                     preprocess=preprocess)
    with pytest.raises(ValueError, match="invalid input"):
        run.run()
    assert run.state == kkrunner.RunState.NEW
    assert run.file_state == RunFileState.FAILED
    assert run.file_failure_phase == FailurePhase.PREPROCESSING
    assert run.failure_phase is None
    assert run.backend_id is None


@pytest.mark.parametrize("tracked", [False, True])
def test_failed_native_launch_preserves_backend_diagnostic(tmp_path, tracked):
    from kkrunner import RunFileState
    from kkrunner.runs import FailurePhase
    from kkrunner.backends.contracts import SubmissionNotStarted

    manager = RunManager(MemoryRunStore()) if tracked else False
    run = Run.create(ExecutionSpec((str(tmp_path / "missing-program"),), file_plan=FilePlan(directory=tmp_path)),
                     tracked=manager)
    with pytest.raises(SubmissionNotStarted):
        run.run()
    assert run.state == kkrunner.RunState.FAILED
    assert run.failure_phase == FailurePhase.LAUNCH
    assert run.failure_message
    assert run.backend_id is None
    assert run.file_state == RunFileState.DONE
    if tracked:
        record = manager.store.get(run.id)
        assert record.failure_phase == FailurePhase.LAUNCH
        assert record.message == run.failure_message


def test_untracked_refresh_can_refine_an_exit_without_return_code(tmp_path, monkeypatch):
    from kkrunner.backends import PsijBackend

    calls = []

    def submit(request):
        return {"remote_id": "native-job", "state": "finished", "return_code": None}

    def status(remote_ids):
        assert remote_ids == ["native-job"]
        calls.extend(remote_ids)
        return [{"state": "failed", "return_code": 7, "failure_phase": "execution"}]

    monkeypatch.setattr(PsijBackend, "submit", staticmethod(submit))
    monkeypatch.setattr(PsijBackend, "status", staticmethod(status))
    run = ExecutionClient(PsijBackend).create_run(
        ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=tmp_path)),
    )
    try:
        run.submit()
        assert run.state == kkrunner.RunState.FINISHED
        assert run.return_code is None
        assert run.refresh() == kkrunner.RunState.FAILED
        assert run.return_code == 7
        assert run.refresh() == kkrunner.RunState.FAILED
        assert calls == ["native-job"]
    finally:
        run.close()


@pytest.mark.parametrize("observe", [False, True])
def test_submission_publishes_identity_without_changing_prepared_manifest(tmp_path, observe):
    from kkrunner import RunFileState
    from kkrunner.files import FileSpec

    (tmp_path / "input").write_text("prepared input")
    manager = RunManager(MemoryRunStore())
    run = ExecutionClient(SupervisedBackend).create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print(42)"),
            file_plan=FilePlan(directory=tmp_path, input_files=(FileSpec("input"),), output_file="out"),
        ),
        tracked=manager,
    )
    staged = []
    accepted = []

    def validate(files):
        staged.append(manager.store.get(run.id))

    def submitted(current):
        accepted.append(manager.store.get(current.id))

    try:
        if observe:
            run.run(validate_inputs=validate, on_submitted=submitted)
        else:
            run.submit(validate_inputs=validate, on_submitted=submitted)
            run.wait()
        before, = staged
        after, = accepted
        assert after.file_state == RunFileState.WAITING
        assert after.execution.backend_id == run.backend_id
        assert after.execution == before.execution.submitted(run.backend_id)
        assert after.files == before.files
    finally:
        run.close()


@pytest.mark.parametrize("memory", [False, True])
def test_untracked_custom_target_needs_no_persistent_representation(tmp_path, memory):
    class CustomTarget(LocalTarget):
        pass

    target = CustomTarget()
    client = ExecutionClient(target=target)
    spec = ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=tmp_path))
    run = client.create_run(spec)
    assert run.record.execution.target is target
    assert run.record.store is None
    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    with pytest.raises(TypeError, match="Persistent runs require"):
        store.save(run.record)
    with pytest.raises(TypeError, match="Persistent runs require"):
        client.create_run(spec, tracked=RunManager(store))
    assert run.run().return_code == 0
    assert not store.runs()
    assert run.record.store is None


def test_detached_supervisor_replays_named_and_only_new_live_output(tmp_path, monkeypatch):
    import time

    command = """
import sys, time
from pathlib import Path
print("named-before", flush=True)
print("live-before", file=sys.stderr, flush=True)
Path("started").touch()
deadline = time.monotonic() + 10
while not Path("resume").exists():
    if time.monotonic() > deadline:
        raise SystemExit(99)
    time.sleep(0.01)
print("live-after", file=sys.stderr, flush=True)
"""
    received = []

    def listener(text, kind):
        received.append((text, kind))
        if kind == "out" and "named-before" in "".join(
            chunk for chunk, channel in received if channel == "out"
        ):
            (tmp_path / "resume").touch()

    spec = ExecutionSpec(
        (sys.executable, "-c", command),
        file_plan=FilePlan(directory=tmp_path, output_file="out"),
    )
    run = ExecutionClient(SupervisedBackend).create_run(
        spec, detached=True, output_listener=listener,
    )
    configured = []
    from kkrunner import Run
    original = Run._configure_observation

    def configure(self, **kwargs):
        options = original(self, **kwargs)
        configured.append({kind: options[f"std{kind}_offset"] for kind in ("out", "err")})
        return options

    monkeypatch.setattr(Run, "_configure_observation", configure)
    run.submit()
    try:
        deadline = time.monotonic() + 5
        while not (tmp_path / "started").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert (tmp_path / "started").exists()
        assert not hasattr(run, "_file_session")
        assert run.wait().return_code == 0
        # The cursor assertion is independent of when the supervisor drains
        # the initial stderr bytes from the child pipe.
        assert configured == [{"out": 0, "err": 0}, {"out": 0, "err": None}]
        assert run.spec is spec
        assert "".join(text for text, kind in received if kind == "out") == "named-before\n"
        assert "live-after\n" in "".join(text for text, kind in received if kind == "err")
    finally:
        (tmp_path / "resume").touch()


def test_application_resources_are_not_part_of_attachment_contract():
    import inspect

    for operation in (RunManager.attach, RunManager.attach_async):
        assert "owned_resources" not in inspect.signature(operation).parameters
