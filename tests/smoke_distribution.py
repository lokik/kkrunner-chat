from kkrunner import FilePlan
import importlib.metadata as md
import importlib.util
import json
import os
import pkgutil
import subprocess
import sys
import tempfile
from pathlib import Path

import kkrunner
from kkrunner import ExecutionSpec, ProcessingPending, RunManager, RunState, RunFileState
from kkrunner.backends import DirectBackend, SupervisedBackend
from kkrunner.client import ExecutionClient, SshTarget
from kkrunner.files import FileMapping
from kkrunner.projects import ProjectRepository

assert not os.environ.get("PYTHONPATH")
assert importlib.util.find_spec("ase") is None
assert importlib.util.find_spec("ase2sprkkr") is None
for module in pkgutil.walk_packages(kkrunner.__path__, kkrunner.__name__ + "."):
    if not module.name.endswith("__main__"):
        __import__(module.name)
assert md.version("kkrunner") == kkrunner.__version__

root = Path(tempfile.mkdtemp(prefix="kkrunner-distribution-"))
raw = ExecutionClient(DirectBackend).create_run(
    ExecutionSpec(
        [sys.executable, "-c", "print(42)"],
        file_plan=FilePlan(directory=root, output_file="raw.out"),
    ), tracked=False)
assert raw.run().return_code == 0
assert (root / "raw.out").read_text() == "42\n"

projects = ProjectRepository(root / "projects")
project = projects.create("Wheel review", directory=root)
manager = RunManager(project_repository=projects)
run = ExecutionClient(SupervisedBackend).create_run(
    ExecutionSpec(
        [sys.executable, "-c", "print(43)"],
        file_plan=FilePlan(directory=root, output_file="managed.out"),
    ), tracked=manager, project_id=project.id,
    processing_required=True,
)
try:
    run.run()
except ProcessingPending:
    pass
else:
    raise AssertionError("Expected pending postprocessing")
assert manager.store.get(run.id).project_id == project.id
assert manager.store.get(run.id).state == RunState.FINISHED
assert manager.store.get(run.id).file_state == RunFileState.READY
restarted = RunManager(project_repository=ProjectRepository(projects.directory))
assert restarted.retry_postprocessing(run.id, lambda outcome: int(Path(outcome.output_file).read_text())) == 43
assert restarted.store.get(run.id).state == RunState.FINISHED
assert restarted.store.get(run.id).file_state == RunFileState.POSTPROCESSED

local, remote = root / "local", root / "remote"
local.mkdir()
remote.mkdir()
class LoopbackSshTransport(SshTarget):
    """Run SSH target commands locally using the real operation protocol."""

    def __init__(self):
        super().__init__("loopback", python_command=(sys.executable,))

    def _command(self, argv, cwd=None):
        assert cwd is None
        return tuple(argv)


client = ExecutionClient(DirectBackend, target=LoopbackSshTransport())
run = client.create_run(
    ExecutionSpec(
        [sys.executable, "-c", "print(44)"],
        file_plan=FilePlan(
        directory=local,
        output_file="remote.out",
        mapping=FileMapping(local_root=local, remote_root=remote),
    ),
    ), tracked=False)
assert run.run().return_code == 0
assert (local / "remote.out").read_text() == "44\n"
commands = {entry.name for entry in md.distribution("kkrunner").entry_points if entry.group == "console_scripts"}
assert commands == {"kkrunner"}, commands
assert importlib.util.find_spec("kkrunner_cli") is not None
for arguments in (("--help",), ("status", "--help")):
    subprocess.run([str(Path(sys.executable).parent / "kkrunner"), *arguments], check=True, stdout=subprocess.DEVNULL)
subprocess.run([sys.executable, "-m", "kkrunner_cli", "--help"], check=True, stdout=subprocess.DEVNULL)
print(
    json.dumps(
        {
            "distribution": md.version("kkrunner"),
            "module": kkrunner.__file__,
            "raw": "ok",
            "managed_reconnect": "ok",
            "ssh_loopback_execution": "ok",
            "without_ase": True,
        }
    )
)
