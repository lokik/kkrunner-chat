"""Staging and persistence contracts at the backend submission boundary."""

from kkrunner import RunFileState
from tests._helpers import execution_configuration, configured_run, forbidden

from dataclasses import replace

import kkrunner.client.file_session as file_session_module
import asyncio

import pytest

from kkrunner import ExecutionSpec, RunState, RunStore
from kkrunner.targets import SshTarget
from kkrunner.files import FileMapping
from kkrunner.runs.base import SubmissionNotStarted
from kkrunner.runs.manager import RunManager
from kkrunner.runs.run import Run



@pytest.mark.parametrize("method, tracked, mode, root", [
    ("submit", False, "cancel", "~"), ("run", True, "cancel", "~"),
    ("run", False, "unstarted", "~"), ("submit", True, "reject", None),
    ("submit", True, "reject", "/remote"),
    ("run", False, "local_direct", None),
])
def test_remote_mapping_does_not_commit_rejected_or_cancelled_submission(tmp_path, monkeypatch, method, tracked, mode, root):
    from types import SimpleNamespace
    from kkrunner.runs import DuplicateSubmissionError
    from kkrunner.targets import LocalTarget
    from tests._helpers import ordinary_outputs

    local = mode.startswith("local_")
    unstarted = local or mode == "unstarted"
    backend = "direct" if local else "kkrunner"
    source, output = tmp_path / "input", tmp_path / "out"
    source.write_text("data")
    output.write_text("previous output")
    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else False
    spec = ExecutionSpec.from_declarations(("ignored",), directory=tmp_path, output_file="out",
        input_file=source, output_files=("missing.out", "*.result"),
        mapping=FileMapping(tmp_path, root, shared_filesystem=mode == "unstarted"))
    target = LocalTarget() if local else SshTarget("cluster")
    calls = []

    def home(self, command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=b"/remote\n")

    reserved = None
    if mode == "reject":
        monkeypatch.setattr(SshTarget, "run", home)
        owner = Run.create(spec, target=target, backend="kkrunner", tracked=manager)
        directory, files = file_session_module.map_submission(
            target, owner.record.files, owner.record.execution.directory, spec.mapping)
        assert directory.remote == "/remote" and files.outputs.stdout.remote_path == "/remote/out"
        reserved = manager.reserve(replace(owner.record, files=files,
            execution=replace(owner.record.execution, directory=directory)))

    run = Run.create(spec, target=target, backend=backend, tracked=manager,
        process_result=lambda outcome: pytest.fail("A cancelled Run cannot process results"))

    unexpected = forbidden("An aborted submission must not stage files or launch a producer")

    def resolve(self, path):
        run.cancel()
        return "/remote"

    if mode != "reject":
        if not local:
            monkeypatch.setattr(SshTarget, "resolve_path", unexpected if unstarted else resolve)
        monkeypatch.setattr(type(target), "call", unexpected)
    monkeypatch.setattr(run, "_request_cancel", unexpected)
    monkeypatch.setattr(file_session_module, "prepare_submission", unexpected)
    monkeypatch.setattr(run, "_send_submission", unexpected)
    if unstarted:
        assert run.record.files.mapping is None
        assert run.cancel() is None
        cancelled = run.record
        assert cancelled.finished_at == cancelled.updated_at and not cancelled.is_active
        assert run.cancel() is None
    for start in ((method, "submit") if unstarted and not local else (method,)):
        with pytest.raises(DuplicateSubmissionError if mode == "reject" else asyncio.CancelledError):
            getattr(run, start)()
    assert run.state is (RunState.NEW if mode == "reject" else RunState.CANCELLED)
    assert run.file_state is (RunFileState.FAILED if mode == "reject" else RunFileState.DONE)
    assert run.backend_id is None and run.record.store is None
    assert run.record.execution.directory.remote is None
    assert run.record.files.outputs.stdout.remote_path is None
    assert run.record.files.outputs.stdout.availability_state == "skipped"
    assert run.record.files.mapping is None
    if unstarted:
        assert run.record == cancelled and run.record.return_code is None
        assert run.record.files.outputs.captured_at is None
        assert all(entry.availability_state == "skipped" for entry in ordinary_outputs(run.record.files.outputs))
        run.close()
    assert source.read_text() == "data" and output.read_text() == "previous output"
    if tracked:
        assert manager.store.runs() == ((reserved,) if reserved else ())
        if reserved:
            assert len(calls) == int(root is None)
            assert manager.store.get(reserved.id) == reserved


@pytest.mark.parametrize("root_mode", ["relative", "home", "alias"])
def test_reserved_manifest_is_the_only_mapping_used_for_staging(tmp_path, monkeypatch, root_mode):
    from kkrunner.runs.records import resolve_reference
    from .transfer_helpers import LoopbackSshTransport
    import sys

    root, target = tmp_path / "local", tmp_path / "remote"
    local, remote = root / "work", target / "work"
    local.mkdir(parents=True)
    (local / "input").write_text("data")
    (local / "extra.dat").write_text("auxiliary")
    home = root_mode == "home"
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    monkeypatch.chdir(root)
    monkeypatch.setenv("HOME", str(root))
    monkeypatch.setattr(SshTarget, "_command", LoopbackSshTransport._command)
    client = execution_configuration(target=SshTarget("loopback", python_command=(sys.executable, "-I", "-S")))
    spec = ExecutionSpec.from_declarations(("unused",), directory="~/work" if home else "work",
        input_file="~/work/input" if home else "input", stdin="input", input_files=("extra.dat",),
        output_file="out", error_file="err", output_files=("result-*.dat",), cache_files=("cache.dat",),
        mapping=FileMapping({"relative": ".", "home": None, "alias": alias}[root_mode], target))
    assert spec.mapping.local_root == str(root)
    # Construct Run only after the environment changes; its spec owns the root.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    alias.unlink()
    alias.symlink_to(tmp_path, target_is_directory=True)

    class ReloadingStore(RunStore):
        def save(self, record, **kwargs):
            return resolve_reference(self.get(super().save(record, **kwargs).id), record)

    manager = RunManager(ReloadingStore(tmp_path / "runs"))
    run = configured_run(client, spec, tracked=manager)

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

    monkeypatch.setattr(run, "_send_submission", stop)
    with pytest.raises(SubmissionNotStarted, match="stop before native"):
        run.run()
    assert manager.store.get(run.id).state is RunState.FAILED
