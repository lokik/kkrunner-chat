"""A target request is complete, serializable and never mutates ExecutionSpec."""

import io
import json
from pathlib import Path

import pytest

from kkrunner.client.execution_request import execution_request
from kkrunner.runs.base import ExecutionSpec


def test_named_file_is_mapped_without_flushing_or_modifying_spec(tmp_path):
    source = tmp_path / "stdout.log"
    with source.open("wb") as stream:
        stream.write(b"before submission")
        spec = ExecutionSpec(("true",), directory=str(tmp_path), output_file=stream)
        result = execution_request(
            spec,
            directory="/remote/job",
            map_path=lambda path: "/remote/job/" + Path(path).name,
        )
        assert result["output_file"] == "/remote/job/stdout.log"
        assert result["directory"] == "/remote/job"
        assert spec.output_file is stream
        assert source.read_bytes() == b""
        assert json.loads(json.dumps(result)) == result
        stream.flush()
        assert source.read_bytes() == b"before submission"


@pytest.mark.parametrize("stream", [io.StringIO(), io.BytesIO(), 3])
def test_anonymous_streams_fail_before_submission(tmp_path, stream):
    spec = ExecutionSpec(("true",), directory=str(tmp_path), output_file=stream)
    with pytest.raises((ValueError, TypeError)):
        execution_request(spec)


def test_remote_paths_are_never_guessed(tmp_path):
    spec = ExecutionSpec(
        ("true",), directory=str(tmp_path),
        input_file="input.dat", output_file="output.dat",
    )
    target = execution_request(spec, directory="/remote/job",
                               map_path=lambda path: "/remote/job/" + Path(path).name)
    assert target["input_file"] == "/remote/job/input.dat"
    assert target["output_file"] == "/remote/job/output.dat"
    assert spec.input_file == "input.dat"


def test_partial_spec_cannot_submit(tmp_path):
    spec = ExecutionSpec(None, directory=str(tmp_path))
    with pytest.raises(ValueError, match="partial"):
        execution_request(spec)


def test_remote_directory_requires_explicit_mapping(tmp_path):
    spec = ExecutionSpec(("true",), directory=str(tmp_path), output_file="stdout.log")
    with pytest.raises(ValueError, match="mapping"):
        execution_request(spec, directory="/remote/job")
    # A remote command without file declarations needs no file mapping.
    plain = ExecutionSpec(("true",), directory=str(tmp_path))
    assert execution_request(plain, directory="/remote/job")["directory"] == "/remote/job"


def test_file_declaration_metadata_agrees_with_manifest(tmp_path):
    from kkrunner.files import FileManifest, TaskFile

    spec = ExecutionSpec(
        ("true",), directory=tmp_path,
        input_files=(TaskFile("data", kind="directory", optional=True),),
        output_files=("log", TaskFile("tree", kind="directory", collect=False)),
        cache_files=(TaskFile("cache", optional=True),),
    )
    manifest = FileManifest.from_spec(spec)
    assert manifest.inputs[0].kind == "directory" and manifest.inputs[0].optional
    assert manifest.outputs[0].kind == "file" and manifest.outputs[0].collect
    assert manifest.outputs[1].kind == "directory" and not manifest.outputs[1].collect
    assert manifest.caches[0].file.optional
    assert execution_request(spec)["output_directories"] == [str(tmp_path / "tree")]


@pytest.mark.parametrize("command", ["program with spaces", Path("program with spaces")])
def test_single_argument_and_file_declarations(command):
    from kkrunner import TaskFile
    from kkrunner.execution import MpiSpec

    artifact = TaskFile("cache.bin", optional=True)
    spec = ExecutionSpec(
        command, mpi_argv=Path("mpi-program"), mpi=8,
        input_files="input.dat", output_files=Path("result.dat"), cache_files=artifact,
    )
    assert spec.argv == ("program with spaces",)
    assert spec.mpi_argv == ("mpi-program",)
    assert spec.mpi == MpiSpec.from_value(8)
    assert spec.input_files == ("input.dat",)
    assert spec.output_files == ("result.dat",)
    assert spec.cache_files == (artifact,)


@pytest.mark.parametrize("mpi", [None, False, True, 4, "auto", "mpiexec", ("mpiexec", "-n", "4")])
def test_mpi_shortcuts_normalize_to_mpi_spec(mpi):
    from kkrunner.execution import MpiSpec

    assert ExecutionSpec("program", mpi=mpi).mpi == MpiSpec.from_value(mpi)


def test_default_run_store_uses_existing_user_state_directory(tmp_path, monkeypatch):
    from kkrunner import RunStore

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    assert RunStore().directory == tmp_path / "kkrunner" / "runs"



def test_target_request_normalizes_directory_outputs_before_cleanup(tmp_path):
    from kkrunner.backends.support.messages import normalize_request
    from kkrunner.files.availability import prepare_target_outputs

    tree = tmp_path / "results"
    tree.mkdir()
    (tree / "old").write_text("stale")
    request = normalize_request({
        "argv": ["true"], "directory": str(tmp_path),
        "output_files": ["results"],
        "output_directories": ["./results", "results"],
    })
    assert request["output_files"] == request["output_directories"] == [str(tree)]
    prepare_target_outputs(request)
    assert not tree.exists()


def test_direct_run_resolves_default_directory_before_output_cleanup(tmp_path, monkeypatch):
    import sys

    from kkrunner import Run, TaskFile

    monkeypatch.chdir(tmp_path)
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "stale").touch()
    spec = ExecutionSpec(
        (sys.executable, "-c", "from pathlib import Path; Path('reports').mkdir()"),
        output_files=(TaskFile("reports", kind="directory"),),
    )
    run = Run.create(spec)
    assert run.run().return_code == 0
    assert list((tmp_path / "reports").iterdir()) == []


def test_local_cleanup_protects_literal_directory_inputs_and_cache(tmp_path):
    from kkrunner import TaskFile
    from kkrunner.files.availability import prepare_target_outputs

    for name in ("input[1]", "cache[1]"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "data.dat").write_text(name)
    stale = tmp_path / "stale.dat"
    stale.write_text("stale")
    spec = ExecutionSpec(
        ("true",), directory=tmp_path,
        input_files=(TaskFile("input[1]", kind="directory"),),
        cache_files=(TaskFile("cache[1]", kind="directory"),),
        output_files=("**/*.dat",),
    )
    prepare_target_outputs(execution_request(spec))
    assert not stale.exists()
    for name in ("input[1]", "cache[1]"):
        assert (tmp_path / name / "data.dat").read_text() == name


@pytest.mark.parametrize("name", ["results[1]", "results*"])
def test_directory_output_cleanup_uses_exact_declared_name(tmp_path, name):
    from kkrunner import TaskFile
    from kkrunner.backends.support.messages import normalize_request
    from kkrunner.files.availability import prepare_target_outputs, discover_local_files
    from kkrunner.files.manifest import FileManifest

    output = tmp_path / name
    other = tmp_path / "results1"
    for tree in (output, other):
        tree.mkdir()
        (tree / "data").write_text("old")
    spec = ExecutionSpec(
        ("true",), directory=tmp_path,
        output_files=(TaskFile(name, kind="directory"),),
    )
    prepare_target_outputs(normalize_request(execution_request(spec)))
    assert not output.exists()
    assert (other / "data").read_text() == "old"
    output.mkdir()
    (output / "data").write_text("new")
    found = discover_local_files(FileManifest.from_spec(spec))
    assert len(found.outputs) == 1
    assert found.outputs[0].local_path == str(output)
    assert found.outputs[0].availability_state == "available"


def test_literal_directory_output_still_protects_contained_input(tmp_path):
    from kkrunner import TaskFile
    from kkrunner.files.availability import prepare_target_outputs

    output = tmp_path / "results[1]"
    output.mkdir()
    protected = output / "input.dat"
    protected.write_text("keep")
    stale = tmp_path / "stale"
    stale.write_text("old")
    spec = ExecutionSpec(
        ("true",), directory=tmp_path,
        input_file=str(protected),
        output_files=(str(stale), TaskFile("results[1]", kind="directory")),
    )
    with pytest.raises(ValueError, match="Directory output contains input/cache"):
        prepare_target_outputs(execution_request(spec))
    assert protected.read_text() == "keep"
    assert stale.read_text() == "old"


def test_manifest_persists_primary_input_separately_from_auxiliary_inputs(tmp_path):
    from dataclasses import asdict, replace
    from kkrunner import TaskFile
    from kkrunner.files import FileManifest

    auxiliary = ExecutionSpec(
        ("true",), directory=tmp_path, input_files=("*.dat",),
    )
    files = FileManifest.from_spec(auxiliary)
    assert files.input is None
    assert files.input_file is None
    assert files.is_pattern(files.inputs[0])
    spec = replace(auxiliary, input_file=TaskFile("input[1]", write=True),
                   input_files=("*.dat", "input[1]"))
    files = FileManifest.from_spec(spec)
    primary = str(tmp_path / "input[1]")
    assert files.input_file == primary
    assert files.input.write
    assert len(files.inputs) == 1
    assert files.input_entries == (files.input, *files.inputs)
    assert not files.is_pattern(files.input)
    assert files.is_pattern(files.inputs[0])
    assert files.output_excluded(primary)
    assert not files.output_excluded(str(tmp_path / "input1"))
    restored = FileManifest(**asdict(files))
    assert restored == files
    assert restored.input_file == primary


def test_cleanup_protects_missing_literal_cache_inside_directory_output(tmp_path):
    from kkrunner import TaskFile
    from kkrunner.backends.support.messages import normalize_request
    from kkrunner.files.availability import prepare_target_outputs

    output = tmp_path / "results"
    output.mkdir()
    stale = output / "old.dat"
    stale.write_text("old")
    cache = output / "cache[1]"
    spec = ExecutionSpec(
        ("true",), directory=tmp_path,
        cache_files=(TaskFile("results/cache[1]", kind="directory"),),
        output_files=(TaskFile("results", kind="directory"),),
    )
    request = normalize_request(execution_request(spec))
    assert request["protected_files"] == [str(cache)]
    assert not request["protected_patterns"]
    assert not cache.exists()
    with pytest.raises(ValueError, match="Directory output contains input/cache"):
        prepare_target_outputs(request)
    assert stale.read_text() == "old"


def test_protection_request_accepts_named_auxiliary_file_handle(tmp_path):
    path = tmp_path / "input.dat"
    with path.open("w") as stream:
        request = execution_request(ExecutionSpec(
            ("true",), directory=tmp_path, input_files=(stream,),
        ))
    assert request["protected_files"] == [str(path)]
    assert not request["protected_patterns"]


@pytest.mark.parametrize("old_field", ["input_files", "cache_files"])
def test_cleanup_rejects_obsolete_protection_contract_before_deleting(tmp_path, old_field):
    from kkrunner.backends.support.messages import normalize_request
    from kkrunner.files.availability import prepare_target_outputs

    output = tmp_path / "result.dat"
    output.write_text("keep")
    request = normalize_request({
        "argv": ["true"], "directory": str(tmp_path),
        "output_files": [str(output)], old_field: [str(output)],
    })
    with pytest.raises(ValueError, match="requires protected_files"):
        prepare_target_outputs(request)
    assert output.read_text() == "keep"


def test_local_request_does_not_reinterpret_duplicate_primary_input_as_glob(tmp_path):
    from kkrunner import ExecutionClient
    from kkrunner.files.availability import prepare_target_outputs

    main = tmp_path / "input[1].dat"
    stale = tmp_path / "input1.dat"
    main.write_text("primary input")
    stale.write_text("stale output")
    spec = ExecutionSpec(
        ("true",), directory=tmp_path,
        input_file=main, input_files=(main,), output_files=(stale,),
    )
    session = ExecutionClient().file_session(spec)
    try:
        session.prepare_submission()
        request = session.prepare_job()
        assert request["input_file"] == str(main)
        assert not request["protected_patterns"]
        prepare_target_outputs(request)
        assert main.read_text() == "primary input"
        assert not stale.exists()
    finally:
        session.close()
