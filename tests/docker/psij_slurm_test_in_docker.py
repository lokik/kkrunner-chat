"""Scheduler workload intentionally using no scientific application package."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from kkrunner import ExecutionSpec, FilePlan, RunFileState, RunState, RunStore
from kkrunner.backends import PsijBackend, SlurmBackend
from kkrunner.client import slurm as slurm_wait
from kkrunner.client import ExecutionClient
from kkrunner.runs.manager import RunManager


def run_backend(backend):
    with TemporaryDirectory(prefix="kkrunner-slurm-") as work:
        directory = Path(work)
        manager = RunManager(RunStore(directory / "runs"))
        run = ExecutionClient(backend).create_run(
            ExecutionSpec(
                [sys.executable, "-c", "from pathlib import Path; Path('result.txt').write_text('42'); print('done')"],
                file_plan=FilePlan(
                    directory=work,
                    output_file=directory / "stdout.txt",
                    output_files=(directory / "result.txt",),
                ),
            ), tracked=manager,
        )
        outcome = run.run()
        record = manager.store.get(run.id)
        assert run.state == record.state == RunState.FINISHED, record
        assert record.file_state == RunFileState.DONE, record
        # PSI/J's attached native status may omit the exit code even on
        # COMPLETED. Do not invent a code, or accept a known nonzero code.
        expected_codes = (0, None) if backend is PsijBackend else (0,)
        assert outcome.return_code == record.return_code, record
        assert outcome.return_code in expected_codes, record
        assert (directory / "result.txt").read_text() == "42"
        assert (directory / "stdout.txt").read_text().strip() == "done"
    print(f"Standalone KKRunner -> {backend.name} passed")


def main():
    slurm_wait._POLL_INTERVAL = 0.2
    run_backend(SlurmBackend)
    run_backend(PsijBackend)


if __name__ == "__main__":
    main()
