"""One client and FileSession own managed and remote execution."""

from kkrunner.client import ExecutionClient, SshTarget
from kkrunner.client.file_session import FileSession
from kkrunner.runs.run import Run
from kkrunner.remote import __all__ as agent_exports


def test_remote_execution_uses_shared_client_not_an_agent_facade():
    assert ExecutionClient.__module__ == "kkrunner.client.execution_client"
    assert SshTarget.__module__ == "kkrunner.targets.implementations.ssh.target"
    assert Run.__module__ == "kkrunner.runs.run"
    assert FileSession.__module__ == "kkrunner.client.file_session"
    assert agent_exports == []
    assert not hasattr(Run, "synchronize")
    assert not hasattr(Run, "_sync_output_files")
    from importlib.util import find_spec
    assert find_spec("kkrunner.client.job") is None
