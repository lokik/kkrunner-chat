from kkrunner.files import FileManifest
from kkrunner.files import FileMapping
from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from tests._helpers import execution_configuration, configured_run
from kkrunner.client.backend_execution import recover_submission, acknowledge_native


from ._helpers import save_snapshot

from kkrunner import RunFileState
"""Refreshing live runs must not contact backends for historical receipts."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from kkrunner import RunState, RunStore

from kkrunner.backends import SupervisedBackend
from kkrunner.execution import ExecutionStatus

from kkrunner.runs.manager import RunManager


def test_slow_receipt_ack_does_not_block_another_run_completion(tmp_path, monkeypatch):
    from kkrunner.backends.config import BackendConfig
    from kkrunner.targets import SshTarget

    manager = RunManager(RunStore(tmp_path / "runs"))

    def ended(host):
        record = manager.store.save(RunRecord.new(store=manager.store,
            directory=tmp_path, remote_directory="/work",
            target=SshTarget(host), backend=BackendConfig(SupervisedBackend.name),
            files=FileManifest(mapping=FileMapping(tmp_path, "/work")),
        ))
        return record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0),
                                    backend_id=host + "-job")

    slow, fast = ended("slow"), ended("fast")
    entered, release, fast_ack = Event(), Event(), Event()

    def acknowledge(target, operation, identity):
        assert operation.method == "acknowledge"
        record = slow if identity == "slow-job" else fast
        assert identity == record.execution.backend_id
        assert target == record.execution.target
        assert manager.store.get(record.id).file_state == RunFileState.DONE
        if record.id == slow.id:
            entered.set()
            assert release.wait(5), "Slow ACK was not released"
        else:
            fast_ack.set()
        return True

    monkeypatch.setattr(SshTarget, "call", acknowledge)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(manager.collect_files, slow)
        try:
            assert entered.wait(5)
            second = pool.submit(manager.collect_files, fast)
            assert second.result(timeout=2).file_state == RunFileState.DONE
            assert fast_ack.is_set()
        finally:
            release.set()
        assert first.result(timeout=5).file_state == RunFileState.DONE
