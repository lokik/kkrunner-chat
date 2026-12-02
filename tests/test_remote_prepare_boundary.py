"""Staging and persistence contracts at the backend submission boundary."""

from kkrunner import RunFileState
from kkrunner.execution import FailurePhase
from tests._helpers import ordinary_outputs
from tests._helpers import execution_configuration, configured_run

from dataclasses import replace

from ._helpers import mapped_file_session
import kkrunner.client.file_session as file_session_module
from kkrunner.files import OutputFiles
import asyncio

import pytest

from kkrunner import ExecutionSpec, RunState, RunStore
from kkrunner.targets import SshTarget
from kkrunner.files import FileMapping
from kkrunner.files import FileManifest
from kkrunner.runs.base import SubmissionNotStarted
from kkrunner.runs.manager import RunManager
from kkrunner.runs.model import WorkingDirectory
from kkrunner.runs.run import Run



@pytest.mark.parametrize("method, tracked, mode, root", [
    ("submit", False, "cancel", "~"), ("run", True, "cancel", "~"),
    ("run", False, "unstarted", "~"), ("submit", True, "reject", None),
    ("submit", True, "reject", "/remote"),
])
def test_remote_mapping_does_not_commit_rejected_or_cancelled_submission(tmp_path, monkeypatch, method, tracked, mode, root):
    from types import SimpleNamespace
    from kkrunner.runs import DuplicateSubmissionError

    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else False
    spec = ExecutionSpec.from_declarations(("ignored",), directory=tmp_path, output_file="out",
        mapping=FileMapping(tmp_path, root, shared_filesystem=mode == "unstarted"))
    target = SshTarget("cluster")
    calls = []

    def home(self, command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=b"/remote\n")

    reserved = None
    if mode == "reject":
        monkeypatch.setattr(SshTarget, "run", home)
        owner = Run.create(spec, target=target, backend="kkrunner", tracked=manager)
        directory, files = file_session_module.map_submission(
            target, owner.record.files, owner.record.execution.directory, spec.mapping, owner._submission_root)
        assert directory.remote == "/remote" and files.outputs.stdout.remote_path == "/remote/out"
        reserved = manager.reserve(replace(owner.record, files=files,
            execution=replace(owner.record.execution, directory=directory)))

    run = Run.create(spec, target=target, backend="kkrunner", tracked=manager)

    def unexpected(*args, **kwargs):
        pytest.fail("An aborted submission must not stage files or launch a producer")

    def resolve(self, path):
        run.cancel()
        return "/remote"

    if mode != "reject":
        monkeypatch.setattr(SshTarget, "resolve_path", unexpected if mode == "unstarted" else resolve)
        monkeypatch.setattr(SshTarget, "call", unexpected)
    monkeypatch.setattr(file_session_module, "prepare_submission", unexpected)
    monkeypatch.setattr(run, "_submit_native", unexpected)
    if mode == "unstarted":
        assert run.record.files.mapping is None
        run.cancel()
        cancelled = run.record
        assert cancelled.finished_at is not None
    with pytest.raises(DuplicateSubmissionError if mode == "reject" else asyncio.CancelledError):
        getattr(run, method)()
    assert run.state is (RunState.NEW if mode == "reject" else RunState.CANCELLED)
    assert run.file_state is (RunFileState.FAILED if mode == "reject" else RunFileState.DONE)
    assert run.backend_id is None and run.record.store is None
    mapped = mode == "cancel" and not tracked
    assert run.record.execution.directory.remote == ("/remote" if mapped else None)
    assert run.record.files.outputs.stdout.remote_path == ("/remote/out" if mapped else None)
    assert run.record.files.outputs.stdout.availability_state == "skipped"
    if not mapped:
        assert run.record.files.mapping is None
    if mode == "unstarted":
        assert run.record is cancelled
    if tracked:
        assert manager.store.runs() == ((reserved,) if reserved else ())
        if reserved:
            assert len(calls) == int(root is None)
            assert manager.store.get(reserved.id) == reserved


@pytest.mark.parametrize("home", [False, True])
def test_reserved_manifest_is_the_only_mapping_used_for_staging(tmp_path, monkeypatch, home):
    from kkrunner.runs.records import resolve_reference
    from .transfer_helpers import LoopbackSshTransport
    import sys

    root, target = tmp_path / "local", tmp_path / "remote"
    local, remote = root / "work", target / "work"
    local.mkdir(parents=True)
    (local / "input").write_text("data")
    (local / "extra.dat").write_text("auxiliary")
    monkeypatch.chdir(root)
    monkeypatch.setenv("HOME", str(root))
    monkeypatch.setattr(SshTarget, "_command", LoopbackSshTransport._command)
    client = execution_configuration(target=SshTarget("loopback", python_command=(sys.executable, "-I", "-S")))
    spec = ExecutionSpec.from_declarations(("unused",), directory="~/work" if home else "work",
        input_file="~/work/input" if home else "input", stdin="input", input_files=("extra.dat",),
        output_file="out", error_file="err", output_files=("result-*.dat",), cache_files=("cache.dat",),
        mapping=FileMapping(".", target))

    class ReloadingStore(RunStore):
        def save(self, record, **kwargs):
            return resolve_reference(self.get(super().save(record, **kwargs).id), record)

    manager = RunManager(ReloadingStore(tmp_path / "runs"))
    run = configured_run(client, spec, tracked=manager)
    monkeypatch.chdir(tmp_path)

    def stop(*args, **kwargs):
        saved = manager.store.get(run.id)
        assert saved.state == RunState.SUBMITTING and saved.execution.backend_id is None
        assert saved.execution.directory.local == str(local) and saved.execution.directory.remote == str(remote)
        assert saved.files.mapping.local_root == str(root) and saved.files.mapping.remote_root == str(target)
        assert saved.files.input_declarations is None
        expected = ("input", "extra.dat", "out", "err", "result-*.dat", "cache.dat")
        assert {entry.local_path for entry in saved.files.namespace_entries()} == {str(local / name) for name in expected}
        assert {entry.remote_path for entry in saved.files.namespace_entries()} == {str(remote / name) for name in expected}
        assert saved.files.input.remote_path == str(remote / "input")
        assert saved.files.outputs.stdout.remote_path == str(remote / "out")
        assert (remote / "input").read_text() == "data"
        assert (remote / "extra.dat").read_text() == "auxiliary"
        raise SubmissionNotStarted("stop before native execution")

    monkeypatch.setattr(run, "_submit_native", stop)
    with pytest.raises(SubmissionNotStarted, match="stop before native"):
        run.run()
    assert manager.store.get(run.id).state is RunState.FAILED


def test_submission_keeps_original_canonical_local_root(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    root = tmp_path / "root"
    root.symlink_to(first, target_is_directory=True)
    spec = ExecutionSpec.from_declarations(
        ("ignored",),
        directory=root,
        output_file="out",
        mapping=FileMapping(local_root=root, remote_root="/remote"),
    )
    client = execution_configuration("kkrunner", target=SshTarget("cluster"))
    run = configured_run(client, spec)
    root.unlink()
    root.symlink_to(second, target_is_directory=True)

    def unexpected(*args, **kwargs):
        pytest.fail("A changed mapping must not reach remote execution or staging")

    monkeypatch.setattr(SshTarget, "run", unexpected)
    monkeypatch.setattr(run, "_submit_native", unexpected)
    with pytest.raises(ValueError, match="outside mapped root"):
        run.submit()
    assert run.spec is None


