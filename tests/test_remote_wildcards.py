from tests._helpers import ordinary_outputs
from ._helpers import input_version, input_versions
from tests._helpers import execution_configuration

from ._helpers import collect_fixture, discover_fixture, file_fixture
from ._helpers import mapped_file_session
import kkrunner.client.file_session as file_session_module

import pytest

from kkrunner.files.manifest import FileSyncPolicy
from kkrunner.files import OutputFiles
from kkrunner.files.queries import query_files as _query_files

from .transfer_helpers import LoopbackFileTransfer as _OperationLoopbackTransport
from .test_remote import _processed_run, _text_run, transfer_log


@pytest.mark.parametrize("missing", ["literal", "pattern"])
def test_missing_required_input_prevents_any_upload(tmp_path, transfer_log, missing):
    from kkrunner import FileSpec, ExecutionSpec, RunFileState, RunState
    from kkrunner.files import FileMapping
    from kkrunner.execution import FailurePhase
    from tests._helpers import configured_run, paired_directories

    local, remote = paired_directories(tmp_path)
    (local / "present-a.dat").write_text("input")
    if missing == "pattern":
        (local / "alias").symlink_to(local, target_is_directory=True)
        declarations = ("present-*.dat", FileSpec("missing-*.dat", kind="pattern", optional=True),
                        "alias/missing-*.dat")
        match, method = "input pattern did not match", "run"
    else:
        declarations = ("present-a.dat", "missing.inp")
        (remote / "missing.inp").write_text("remote copy cannot satisfy ALWAYS")
        match, method = "Local input file", "submit"
    spec = ExecutionSpec.from_declarations(("ignored",), directory=local,
        input_files=declarations, input_sync="always", mapping=FileMapping(local, remote))
    run = configured_run(execution_configuration("kkrunner", target=_OperationLoopbackTransport()), spec, tracked=False)
    with pytest.raises(FileNotFoundError, match=match) as caught:
        getattr(run, method)()
    assert not transfer_log.uploads
    assert (run.state, run.file_state) == (RunState.NEW, RunFileState.FAILED)
    assert run.record.file_failure_phase == FailurePhase.PREPROCESSING
    assert run.backend_id is None and run.exception is caught.value

