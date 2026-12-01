"""A target request is complete, serializable and never mutates ExecutionSpec."""

from ._helpers import attached_file_fixture, file_fixture
from ._helpers import mapped_file_session
import kkrunner.client.file_session as file_session_module
from kkrunner.files import InputFiles, OutputDeclarations
from kkrunner import FilePlan
import asyncio
import io
import json
from pathlib import Path

import pytest

from kkrunner.client.execution_request import target_request
from kkrunner.files import FileEntry
from tests._helpers import local_execution_request
from kkrunner.runs.base import ExecutionSpec
from kkrunner.runs.model import WorkingDirectory


def mapped_request(spec, *, selected_entries=()):
    """Exercise the actual remote manifest mapping without staging or SSH I/O."""
    from kkrunner.files.manifest import FileManifest, FileMapping

    directory = WorkingDirectory(spec.file_plan.directory)
    mapping = FileMapping(Path(directory.local).resolve(), "/remote/job")
    from kkrunner.client.file_session import map_submission
    from kkrunner.targets import SshTarget

    directory, files = map_submission(
        SshTarget("cluster"), FileManifest.from_plan(spec.file_plan, directory=directory.local),
        directory, mapping,
    )
    return target_request(spec, directory, files, selected_entries=selected_entries)


def test_named_file_is_mapped_without_flushing_or_modifying_spec(tmp_path):
    source = tmp_path / "stdout.log"
    with source.open("wb") as stream:
        stream.write(b"before submission")
        spec = ExecutionSpec(("true",), file_plan=FilePlan(directory=str(tmp_path), output_file=stream))
        result = mapped_request(spec)
        assert result["output_file"] == "/remote/job/stdout.log"
        assert result["directory"] == "/remote/job"
        assert spec.file_plan.output_file is stream
        assert source.read_bytes() == b""
        assert json.loads(json.dumps(result)) == result
        stream.flush()
        assert source.read_bytes() == b"before submission"


@pytest.mark.parametrize("stream", [io.StringIO(), io.BytesIO(), 3])
def test_anonymous_streams_fail_before_submission(tmp_path, stream):
    spec = ExecutionSpec(("true",), file_plan=FilePlan(directory=str(tmp_path), output_file=stream))
    with pytest.raises((ValueError, TypeError)):
        local_execution_request(spec)


def test_remote_paths_are_never_guessed(tmp_path):
    spec = ExecutionSpec(
        ("true", "input.dat", "unmapped.dat"),
        mpi_argv=("parallel", str(tmp_path / "input.dat")),
        file_plan=FilePlan(directory=str(tmp_path), input_file="input.dat", output_file="output.dat"),
    )
    target = mapped_request(spec, selected_entries=(
        FileEntry(tmp_path / "input.dat", "/remote/job/input.dat"),
    ))
    assert target["input_file"] == "/remote/job/input.dat"
    assert target["output_file"] == "/remote/job/output.dat"
    assert target["argv"] == ["true", "/remote/job/input.dat", "unmapped.dat"]
    assert target["mpi_argv"] == ["parallel", "/remote/job/input.dat"]
    assert spec.argv == ("true", "input.dat", "unmapped.dat")
    assert spec.file_plan.input_file == "input.dat"


@pytest.mark.parametrize("selection", [(), ("input1.dat",)])
def test_request_protects_selected_inputs_and_all_cache_patterns(tmp_path, selection):
    from kkrunner import FileSpec

    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
        directory=tmp_path,
        input_files=("input*.dat", "fixed.dat"),
        cache_files=("cache*.dat", FileSpec("cache[1]", kind="directory")),
    ),
    )
    selected = (FileEntry(tmp_path / name, "/remote/job/" + name) for name in selection)
    request = mapped_request(spec, selected_entries=selected)
    assert request["protected_files"] == [
        *("/remote/job/" + name for name in selection), "/remote/job/fixed.dat", "/remote/job/cache[1]",
    ]
    assert request["protected_patterns"] == ["/remote/job/cache*.dat"]


def test_execution_spec_requires_command(tmp_path):
    with pytest.raises(ValueError, match="requires a command"):
        ExecutionSpec(None, file_plan=FilePlan(directory=str(tmp_path)))


def test_remote_command_without_files_uses_mapped_directory(tmp_path):
    spec = ExecutionSpec(("true",), file_plan=FilePlan(directory=str(tmp_path)))
    request = mapped_request(spec)
    assert request["directory"] == "/remote/job"
    assert request["output_declarations"] == []


def test_file_declaration_metadata_agrees_with_manifest(tmp_path):
    from kkrunner.files import FileManifest, FileSpec

    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
        directory=tmp_path,
        input_files=(FileSpec("data", kind="directory", optional=True),),
        output_files=("log", FileSpec("tree", kind="directory", collect=False)),
        cache_files=(FileSpec("cache", optional=True),),
        input_file="input",
        stdin="stdin",
        output_file="stdout",
        error_file="stderr",
    ),
    )
    manifest = FileManifest.from_plan(spec.file_plan)
    assert manifest.inputs[-1].kind == "tree" and manifest.inputs[-1].optional
    assert manifest.outputs[0].kind == "file" and manifest.outputs[0].collect
    assert manifest.outputs[1].kind == "tree" and not manifest.outputs[1].collect
    assert manifest.caches[0].optional
    assert all(entry.availability_state is None for entry in manifest.inputs)
    assert manifest.outputs[1].availability_state is None
    assert all(entry.availability_state == "pending" for entry in manifest.result_files)
    local = local_execution_request(spec)
    assert local["output_declarations"] == [[str(tmp_path / "log"), "file"], [str(tmp_path / "tree"), "tree"]]
    remote = mapped_request(spec)
    assert remote["output_declarations"] == [["/remote/job/log", "file"], ["/remote/job/tree", "tree"]]


def test_file_spec_identity_includes_metadata_not_just_path():
    import os
    from kkrunner import FileSpec

    plain = FileSpec("data")
    optional = FileSpec("data", optional=True)
    directory = FileSpec("data", kind="directory")
    assert plain == FileSpec("data")
    assert len({plain, FileSpec("data"), optional, directory, "data"}) == 4
    assert plain != "data"
    assert os.fspath(plain) == os.fspath(optional) == os.fspath(directory) == "data"


def test_file_spec_requires_resolved_path():
    from kkrunner import FileSpec

    with pytest.raises(TypeError):
        FileSpec(lambda parameters: "input")
    with pytest.raises(TypeError):
        FileSpec("data", type="DOS")


@pytest.mark.parametrize("command", ["program with spaces", Path("program with spaces")])
def test_single_argument_and_file_declarations(command):
    from kkrunner import FileSpec
    from kkrunner.execution import MpiSpec

    artifact = FileSpec("cache.bin", optional=True)
    spec = ExecutionSpec(
        command,
        mpi_argv=Path("mpi-program"),
        mpi=8,
        file_plan=FilePlan(
        input_files="input.dat",
        output_files=Path("result.dat"),
        cache_files=artifact,
        input_file=FileSpec("primary.in", write=True),
        output_file=Path("stdout"),
    ),
    )
    assert spec.file_plan.input_file == FileSpec("primary.in", write=True)
    assert spec.file_plan.output_file == "stdout"
    assert spec.argv == ("program with spaces",)
    assert spec.mpi_argv == ("mpi-program",)
    assert spec.mpi == MpiSpec.from_value(8)
    assert spec.file_plan.input_files == ("input.dat",)
    assert spec.file_plan.output_files == ("result.dat",)
    assert spec.file_plan.cache_files == (artifact,)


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
        "output_declarations": [["./results", "tree"], ["results", "tree"]],
    })
    assert request["output_declarations"] == [[str(tree), "tree"]]
    prepare_target_outputs(request)
    assert not tree.exists()


def test_direct_run_resolves_default_directory_before_output_cleanup(tmp_path, monkeypatch):
    import sys

    from kkrunner import Run, FileSpec

    monkeypatch.chdir(tmp_path)
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "stale").touch()
    spec = ExecutionSpec(
        (sys.executable, "-c", "from pathlib import Path; Path('reports').mkdir()"),
        file_plan=FilePlan(output_files=(FileSpec("reports", kind="directory"),)),
    )
    run = Run.create(spec)
    assert run.run().return_code == 0
    assert list((tmp_path / "reports").iterdir()) == []


def test_local_cleanup_protects_literal_directory_inputs_and_cache(tmp_path):
    from kkrunner import FileSpec
    from kkrunner.files.availability import prepare_target_outputs

    for name in ("input[1]", "cache[1]"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "data.dat").write_text(name)
    stale = tmp_path / "stale.dat"
    stale.write_text("stale")
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
        directory=tmp_path,
        input_files=(FileSpec("input[1]", kind="directory"),),
        cache_files=(FileSpec("cache[1]", kind="directory"),),
        output_files=("**/*.dat",),
    ),
    )
    prepare_target_outputs(local_execution_request(spec))
    assert not stale.exists()
    for name in ("input[1]", "cache[1]"):
        assert (tmp_path / name / "data.dat").read_text() == name


@pytest.mark.parametrize("name", ["results[1]", "results*"])
def test_directory_output_cleanup_uses_exact_declared_name(tmp_path, name):
    from kkrunner import FileSpec
    from kkrunner.backends.support.messages import normalize_request
    from kkrunner.files.availability import prepare_target_outputs, discover_local_files
    from kkrunner.files.manifest import FileManifest

    output = tmp_path / name
    other = tmp_path / "results1"
    for tree in (output, other):
        tree.mkdir()
        (tree / "data").write_text("old")
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(directory=tmp_path, output_files=(FileSpec(name, kind="directory"),)),
    )
    prepare_target_outputs(normalize_request(local_execution_request(spec)))
    assert not output.exists()
    assert (other / "data").read_text() == "old"
    output.mkdir()
    (output / "data").write_text("new")
    found = discover_local_files(FileManifest.from_plan(spec.file_plan))
    assert {(entry.local_path, entry.kind) for entry in found.outputs} == {
        (str(output), "directory"), (str(output / "data"), "file"),
    }
    assert all(entry.availability_state == "available" for entry in found.outputs)


def test_literal_directory_output_still_protects_contained_input(tmp_path):
    from kkrunner import FileSpec
    from kkrunner.files.availability import prepare_target_outputs

    output = tmp_path / "results[1]"
    output.mkdir()
    protected = output / "input.dat"
    protected.write_text("keep")
    stale = tmp_path / "stale"
    stale.write_text("old")
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
        directory=tmp_path,
        input_file=str(protected),
        output_files=(str(stale), FileSpec("results[1]", kind="directory")),
    ),
    )
    with pytest.raises(ValueError, match="Directory output contains input/cache"):
        prepare_target_outputs(local_execution_request(spec))
    assert protected.read_text() == "keep"
    assert stale.read_text() == "old"


def test_manifest_primary_role_selects_one_literal_input(tmp_path):
    from dataclasses import asdict, replace
    from kkrunner import FileSpec
    from kkrunner.files import FileManifest

    auxiliary = ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path, input_files=("*.dat",)))
    files = FileManifest.from_plan(auxiliary.file_plan)
    assert files.input is None
    assert files.input_file is None
    assert files.inputs[0].is_pattern()
    spec = replace(auxiliary, file_plan=replace(
        auxiliary.file_plan, input_file=FileSpec("input[1]", write=True),
        input_files=("*.dat", FileSpec("input[1]")),
    ))
    files = FileManifest.from_plan(spec.file_plan)
    primary = str(tmp_path / "input[1]")
    assert files.input_file == primary
    assert files.input.write
    assert len(files.inputs) == 2
    assert files.input is files.inputs[0]
    assert not files.input.is_pattern()
    assert files.inputs[1].is_pattern()
    assert files.output_excluded(primary)
    assert not files.output_excluded(str(tmp_path / "input1"))
    restored = FileManifest.from_dict(asdict(files))
    assert restored == files
    assert restored.input_file == primary


def test_cleanup_protects_missing_literal_cache_inside_directory_output(tmp_path):
    from kkrunner import FileSpec
    from kkrunner.backends.support.messages import normalize_request
    from kkrunner.files.availability import prepare_target_outputs

    output = tmp_path / "results"
    output.mkdir()
    stale = output / "old.dat"
    stale.write_text("old")
    cache = output / "cache[1]"
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
        directory=tmp_path,
        cache_files=(FileSpec("results/cache[1]", kind="directory"),),
        output_files=(FileSpec("results", kind="directory"),),
    ),
    )
    request = normalize_request(local_execution_request(spec))
    assert request["protected_files"] == [str(cache)]
    assert not request["protected_patterns"]
    assert not cache.exists()
    with pytest.raises(ValueError, match="Directory output contains input/cache"):
        prepare_target_outputs(request)
    assert stale.read_text() == "old"


def test_protection_request_accepts_named_auxiliary_file_handle(tmp_path):
    path = tmp_path / "input.dat"
    with path.open("w") as stream:
        request = local_execution_request(ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path, input_files=(stream,))))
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
        "output_declarations": [[str(output), "file"]], old_field: [str(output)],
    })
    with pytest.raises(ValueError, match="requires protected_files"):
        prepare_target_outputs(request)
    assert output.read_text() == "keep"


def test_local_request_does_not_reinterpret_duplicate_primary_input_as_glob(tmp_path, monkeypatch):
    from kkrunner.support import client_loop

    def unexpected(*args, **kwargs):
        pytest.fail("Local staging must not enter the event loop")

    monkeypatch.setattr(client_loop, "_client_loop", unexpected)
    from kkrunner import ExecutionClient, FileSpec
    from kkrunner.files.availability import prepare_target_outputs

    main = tmp_path / "input[1].dat"
    stale = tmp_path / "input1.dat"
    main.write_text("primary input")
    stale.write_text("stale output")
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(directory=tmp_path, input_file=main, input_files=(FileSpec(main),), output_files=(stale,)),
    )
    staging_directory, session = mapped_file_session(ExecutionClient(), spec.file_plan)
    request, _ = file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec, allow_live_streams=True)
    assert request["input_file"] == str(main)
    assert not request["protected_patterns"]
    prepare_target_outputs(request)
    assert main.read_text() == "primary input"
    assert not stale.exists()


def test_file_session_uses_saved_mapping_directly(tmp_path):
    from kkrunner.files.manifest import FileManifest, FileMapping, FileSyncPolicy
    from kkrunner.targets import SshTarget

    target = SshTarget("cluster")
    mapping = FileMapping(str(tmp_path), "/remote/project", filesystem_id="project-fs")
    session = attached_file_fixture(
        target, FileManifest(mapping=mapping, input_sync="missing", output_sync="always"),
    )
    assert session.files.mapping is mapping
    assert session.files.mapping.local_root == str(tmp_path.resolve())
    assert session.files.output_sync == FileSyncPolicy.ALWAYS.value
    assert mapping.map_local(tmp_path / "run.out") == "/remote/project/run.out"

    shared = FileMapping(str(tmp_path), "/shared/project", shared_filesystem=True)
    session = attached_file_fixture(target, FileManifest(mapping=shared))
    assert session.files.shared_filesystem


@pytest.mark.parametrize("build", [local_execution_request, mapped_request])
def test_execution_request_is_json_native_with_explicit_mpi_launcher(tmp_path, build):
    spec = ExecutionSpec(
        ("program", "arg"),
        mpi_argv=("parallel-program", "arg"),
        mpi=("mpiexec", "-n", "4"),
        file_plan=FilePlan(directory=tmp_path),
    )
    request = build(spec)
    assert request["argv"] == ["program", "arg"]
    assert request["mpi_argv"] == ["parallel-program", "arg"]
    assert request["mpi"]["launcher"] == ["mpiexec", "-n", "4"]
    assert json.loads(json.dumps(request)) == request
    assert spec.mpi.launcher == ("mpiexec", "-n", "4")

    from kkrunner.backends.support.messages import normalize_request

    normalized = normalize_request(request)
    assert normalized["mpi"] == request["mpi"]
    assert json.loads(json.dumps(normalized)) == normalized
    normalized["mpi"]["launcher"].append("other")
    assert request["mpi"]["launcher"] == ["mpiexec", "-n", "4"]
    with pytest.raises(ValueError, match="must be required"):
        normalize_request(dict(request, mpi=dict(request["mpi"], required=False)))


def test_local_request_rejects_nonserializable_command_before_submission(tmp_path):
    spec = ExecutionSpec((b"program",), file_plan=FilePlan(directory=tmp_path))
    with pytest.raises(TypeError):
        local_execution_request(spec)


@pytest.mark.parametrize("field", ["protected_files", "protected_patterns"])
def test_target_path_lists_reject_missing_paths_without_requiring_named_streams(tmp_path, field):
    from kkrunner.backends.support.messages import normalize_request

    request = {"argv": ["true"], "directory": str(tmp_path),
               "stdin": None, "output_file": None}
    normalized = normalize_request(dict(request, **{field: ["file", "./file", "other"]}))
    assert normalized[field] == [str(tmp_path / "file"), str(tmp_path / "other")]
    assert normalized["stdin"] is None
    assert normalized["output_file"] is None
    for invalid in (None, "", 3):
        with pytest.raises(ValueError, match="nonempty strings"):
            normalize_request(dict(request, **{field: ["file", invalid]}))


def test_manifest_replacement_reuses_normalized_file_and_version_tuples(tmp_path):
    from dataclasses import replace
    from kkrunner.files import FileEntry, FileManifest, FileVersion

    manifest = FileManifest.from_dict({
        "inputs": {"entries": [{"local_path": str(tmp_path / "input"),
                               "version": {"path": str(tmp_path / "input"), "fingerprint": None}}]},
        "outputs": {"entries": [{"local_path": str(tmp_path / "output"),
                                  "version": {"path": str(tmp_path / "output"), "fingerprint": None}}],
                    "caches": [{"local_path": str(tmp_path / "cache")}]},
    })
    updated = replace(manifest, output_sync="never")
    assert isinstance(manifest.inputs, InputFiles)
    assert type(manifest.inputs.entries) is tuple
    assert isinstance(manifest.inputs.entries[0], FileEntry)
    for name in ("entries", "caches"):
        entries = getattr(manifest.outputs, name)
        assert type(entries) is tuple
        assert isinstance(entries[0], FileEntry)
        assert getattr(updated.outputs, name) is entries
    assert updated.outputs is manifest.outputs
    assert isinstance(manifest.inputs.entries[0].version, FileVersion)
    assert updated.inputs is manifest.inputs
    assert isinstance(manifest.outputs[0].version, FileVersion)
    assert updated.outputs[0].version is manifest.outputs[0].version
    changed = replace(updated, outputs=replace(
        updated.outputs, entries=(*updated.outputs, FileEntry(tmp_path / "other")),
    ))
    assert changed.outputs[-1] == FileEntry(tmp_path / "other")
    assert changed.inputs is updated.inputs
    with pytest.raises(TypeError, match="FileManifest.inputs"):
        FileManifest(inputs={"entries": []})
    with pytest.raises(TypeError, match="Output collections"):
        OutputDeclarations(entries=[])
    with pytest.raises(TypeError, match="FileEntry.version"):
        FileEntry(tmp_path / "input", version={"path": str(tmp_path / "input"), "fingerprint": None})


def test_manifest_output_views_preserve_stream_roles_and_unique_local_paths(tmp_path):
    from kkrunner.files import FileEntry, FileManifest

    stream = FileEntry(tmp_path / "log")
    output = FileEntry(tmp_path / "result")
    cache = FileEntry(tmp_path / "cache")
    replacement = FileEntry(stream.local_path, availability_state="available")
    manifest = FileManifest(
        outputs=OutputDeclarations((output, replacement, FileEntry(tmp_path / "scratch", collect=False),
                 FileEntry(remote_path="/remote/only")), caches=(cache,), stdout=stream, stderr=stream),
    )
    assert manifest.output_files == (stream.local_path, output.local_path)
    assert manifest.result_files == (replacement, output, cache)
    assert FileManifest().output_files == ()
    assert FileManifest().result_files == ()


def test_execution_spec_normalizes_single_pass_declarations(tmp_path):
    from kkrunner import FileSpec

    cache = FileSpec("cache.bin", optional=True)
    spec = ExecutionSpec(
        (value for value in (Path("program"), "argument")),
        mpi_argv=(value for value in ("parallel", Path("argument"))),
        file_plan=FilePlan(
        input_files=(value for value in (Path("input.dat"), FileSpec("tree", kind="directory"))),
        output_files=(value for value in (Path("result.dat"),)),
        cache_files=(value for value in (cache,)),
        directory=tmp_path,
    ),
    )
    assert spec.argv == ("program", "argument")
    assert spec.mpi_argv == ("parallel", "argument")
    assert spec.file_plan.input_files == ("input.dat", FileSpec("tree", kind="directory"))
    assert spec.file_plan.output_files == ("result.dat",)
    assert spec.file_plan.cache_files == (cache,)
    assert spec.file_plan.cache_files[0] is cache


def test_named_file_validation_distinguishes_live_local_and_remote_streams(tmp_path):
    from kkrunner.files.manifest import FileManifest
    from kkrunner.client import ExecutionClient
    from kkrunner.targets import LocalTarget, SshTarget

    target = LocalTarget()
    directory = WorkingDirectory(tmp_path)

    for field in ("stdin", "output_file", "error_file"):
        spec = ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path, **{field: io.BytesIO()}))
        files = FileManifest.from_plan(spec.file_plan)
        with pytest.raises(ValueError, match="A named file or path is required"):
            file_session_module.prepare_submission(target, files, directory, spec=spec, sync=False)
        file_session_module.prepare_submission(
            target, files, directory, spec=spec, sync=False, allow_live_streams=True,
        )
        with pytest.raises(ValueError, match="Remote execution requires named files"):
            mapped_file_session(ExecutionClient(target=SshTarget("cluster")), spec.file_plan)

    spec = ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path, input_file=io.BytesIO()))
    files = FileManifest.from_plan(spec.file_plan)
    with pytest.raises(ValueError, match="A named file or path is required"):
        file_session_module.prepare_submission(
            target, files, directory, spec=spec, sync=False, allow_live_streams=True,
        )


def test_remote_request_uses_prepared_local_directory_after_cwd_change(tmp_path, monkeypatch):
    from kkrunner.client.file_session import map_submission
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget

    work = tmp_path / "work"
    work.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(tmp_path)
    spec = ExecutionSpec(
        ("program", "input.dat", "unmapped.dat"),
        mpi_argv=("parallel", "input.dat"),
        file_plan=FilePlan(directory="work", input_file="input.dat"),
    )
    target = SshTarget("cluster")
    mapping = FileMapping(local_root=tmp_path, remote_root="/remote").canonicalized(target)
    from kkrunner.files.manifest import FileManifest
    directory = WorkingDirectory(spec.file_plan.directory)
    files = FileManifest.from_plan(spec.file_plan, directory=directory.local)
    directory, files = map_submission(target, files, directory, mapping)
    monkeypatch.chdir(other)
    request = target_request(spec, directory, files, selected_entries=(
        FileEntry(work / "input.dat", "/remote/work/input.dat"),
    ))
    assert request["directory"] == "/remote/work"
    assert request["argv"] == ["program", "/remote/work/input.dat", "unmapped.dat"]
    assert request["mpi_argv"] == ["parallel", "/remote/work/input.dat"]
    assert request["input_file"] == "/remote/work/input.dat"


def test_file_session_manifest_uses_selected_working_directory(tmp_path, monkeypatch):
    from kkrunner.client.file_session import map_submission
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget

    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    monkeypatch.chdir(first)
    spec = ExecutionSpec(
        ("program", "input.dat"),
        file_plan=FilePlan(
        directory="work",
        input_file="input.dat",
        stdin="input.dat",
        output_file="stdout.log",
        error_file="stderr.log",
        input_files=("extra.dat",),
        output_files=("result-*.dat",),
        cache_files=("cache.dat",),
    ),
    )
    directory = WorkingDirectory(spec.file_plan.directory)
    monkeypatch.chdir(second)
    target = SshTarget("cluster")
    mapping = FileMapping(local_root=tmp_path, remote_root="/remote").canonicalized(target)
    from kkrunner.files.manifest import FileManifest
    manifest = FileManifest.from_plan(spec.file_plan, directory=directory.local)
    session = file_fixture(target, manifest)
    assert session.files is manifest
    assert not hasattr(session, "_directory")
    assert {entry.local_path for entry in session.files.namespace_entries()} == {
        str(first / "work" / name) for name in (
            "input.dat", "extra.dat", "stdout.log", "stderr.log",
            "result-*.dat", "cache.dat",
        )
    }
    mapped_directory, files = map_submission(target, manifest, directory, mapping)
    request = target_request(spec, mapped_directory, files, selected_entries=(
        FileEntry(first / "work" / "input.dat", "/remote/first/work/input.dat"),
    ))
    assert request["directory"] == "/remote/first/work"
    assert request["argv"] == ["program", "/remote/first/work/input.dat"]
    assert request["input_file"] == request["stdin"] == "/remote/first/work/input.dat"
    assert request["output_file"] == "/remote/first/work/stdout.log"


def test_explicit_manifest_directory_must_be_absolute():
    from kkrunner.files.manifest import FileManifest

    with pytest.raises(ValueError, match="working directory must be absolute"):
        FileManifest.from_plan(ExecutionSpec(("program",)).file_plan, directory="relative")



def test_local_input_patterns_observe_overlapping_members_once(tmp_path, monkeypatch):
    import os
    from kkrunner import FileSpec
    from kkrunner.client import ExecutionClient
    from kkrunner.targets import LocalTarget

    first, second = tmp_path / "part-a.dat", tmp_path / "part-b.dat"
    for path in (first, second):
        path.write_text("input")
    spec = ExecutionSpec(
        ("program",),
        file_plan=FilePlan(
        directory=tmp_path,
        input_files=(FileSpec("part-*.dat", kind="pattern", optional=True), "part-a*.dat", "missing-*",
                     FileSpec("missing.dat", optional=True)),
    ),
    )
    staging_directory, session = mapped_file_session(ExecutionClient(target=LocalTarget()), spec.file_plan)
    calls = []
    original = os.stat

    def observe(path, *args, **kwargs):
        if os.fspath(path) in (str(first), str(second)):
            calls.append(os.fspath(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", observe)
    plan, input_targets = file_session_module._resolve_inputs(session.target, session.files)
    assert list(plan) == [str(first), str(second)]
    assert calls == list(plan)
    assert input_targets == set(plan)
    assert not plan[str(first)].optional
    assert plan[str(second)].optional



def test_file_session_uses_only_manifest_and_working_directory(tmp_path):
    from kkrunner.files.manifest import FileManifest
    from kkrunner.targets import LocalTarget

    target = LocalTarget()
    directory = WorkingDirectory(tmp_path)
    spec = ExecutionSpec(("program",), file_plan=FilePlan(directory=tmp_path, output_file="out"))
    files = FileManifest.from_plan(spec.file_plan, directory=directory.local)
    session = file_fixture(target, files)
    assert session.files is files
    assert not hasattr(session, "_directory")
    assert not hasattr(session, "spec")
    from kkrunner.client import ExecutionClient
    run = ExecutionClient(target=target).create_run(spec)
    starting = run._configure_observation(starting=True)
    replay = run._configure_observation()
    assert (starting["stdout_offset"], starting["stderr_offset"]) == (0, 0)
    assert (replay["stdout_offset"], replay["stderr_offset"]) == (0, None)
    replay["stdout_offset"] = 5
    assert run._configure_observation()["stdout_offset"] == 0


@pytest.mark.parametrize("remote", [False, True])
def test_discovered_directory_members_use_the_declared_roots(tmp_path, remote):
    from dataclasses import replace
    from kkrunner.files.manifest import FileEntry

    local = str(tmp_path / "renamed[1]")
    target = "/remote/original[1]"
    declaration = FileEntry(local, target, kind="tree", optional=True, write=True)
    root = target if remote else local

    def unexpected(path):
        pytest.fail("A directory member must use the declaration mapping, not the workspace mapping")

    member = declaration.discovered_member(root + "/nested/data[1].dat", "file",
                                           remote=remote, map_other=unexpected)
    assert (member.local_path, member.remote_path) == (
        local + "/nested/data[1].dat", target + "/nested/data[1].dat",
    )
    assert member.kind == "file"
    assert not member.is_pattern()
    assert member.optional and member.write
    assert declaration.discovered_member(root, "directory", remote=remote, map_other=unexpected) == replace(declaration, kind="directory")
    with pytest.raises(ValueError):
        declaration.discovered_member(root + "/../outside", "file",
                                      remote=remote, map_other=unexpected)
    with pytest.raises(ValueError):
        declaration.discovered_member(root + "-sibling/data", "file",
                                      remote=remote, map_other=unexpected)


def test_discovered_wildcard_member_uses_workspace_mapping(tmp_path):
    from kkrunner.files.manifest import FileEntry

    path = str(tmp_path / "data[1].dat")
    target = "/remote/data[1].dat"
    declaration = FileEntry(tmp_path / "*.dat", "/remote/*.dat", kind="pattern")
    local = declaration.discovered_member(path, "file", map_other=lambda _: target)
    remote = declaration.discovered_member(target, "file", remote=True, map_other=lambda _: path)
    assert local == remote
    assert local.kind == "file"
    assert not local.is_pattern()
    assert declaration.discovered_member(path, "file").remote_path is None


@pytest.mark.parametrize("explicit_first", [False, True])
def test_explicit_input_wins_over_discovered_member(tmp_path, explicit_first):
    from kkrunner import FileSpec
    from kkrunner.client import ExecutionClient
    from kkrunner.targets import LocalTarget

    path = tmp_path / "part-a.dat"
    path.touch()
    declarations = (FileSpec("part-*.dat", kind="pattern", optional=True), FileSpec(path, write=True))
    if explicit_first:
        declarations = declarations[::-1]
    spec = ExecutionSpec(("program",), file_plan=FilePlan(directory=tmp_path, input_files=declarations))
    staging_directory, session = mapped_file_session(ExecutionClient(target=LocalTarget()), spec.file_plan)
    plan, input_targets = file_session_module._resolve_inputs(session.target, session.files)
    assert not plan[str(path)].optional
    _, staged_files = file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec, sync=False)
    assert input_targets == {str(path)}
    entry, = staged_files.inputs.entries
    assert isinstance(staged_files.inputs, InputFiles)
    assert entry.kind == "file"
    assert not entry.optional
    assert entry.write
    assert entry.availability_state == "available"
    version, = staged_files.inputs.versions
    assert entry.version is version
    assert version.path == path
    assert version.fingerprint is not None
    assert version.digest is not None


def test_local_io_is_independent_of_staging_session(tmp_path):
    from kkrunner.client.execution_request import local_call_io

    directory = WorkingDirectory(tmp_path)
    stdin = io.BytesIO(b"input")
    with (tmp_path / "out").open("w+b") as output:
        spec = ExecutionSpec(
            ("true",),
            file_plan=FilePlan(directory=tmp_path, stdin=stdin, output_file=output, error_file="err"),
        )
        assert local_call_io(spec.file_plan, directory) == ({"out": output}, stdin)
        assert local_call_io(spec.file_plan, directory, detached=True) == ({"out": output}, stdin)
        assert not output.closed

    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(directory=tmp_path, stdin="input", output_file=3, error_file=io.BytesIO()),
    )
    streams, live_stdin = local_call_io(spec.file_plan, directory)
    assert streams == {"out": 3, "err": spec.file_plan.error_file}
    assert live_stdin is None
    with pytest.raises(ValueError):
        local_call_io(spec.file_plan, directory, detached=True)


def test_native_driver_borrows_local_streams_without_staging_session(tmp_path, monkeypatch):
    from kkrunner.backends import DirectBackend
    from kkrunner.client import ExecutionClient
    from tests._helpers import drive_native

    stream = io.BytesIO()
    spec = ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path, output_file=stream))
    run = ExecutionClient(DirectBackend).create_run(spec)
    request = target_request(spec, run.execution.directory, run.files, selected_entries=())

    def execute(*, request, submit_only, local_io, follow_options):
        assert local_io() == ({"out": stream}, None)

    monkeypatch.setattr(run, "_execute_native", execute)
    monkeypatch.setattr(run, "_configure_observation", lambda **kwargs: {})
    assert drive_native(run, request=request) is run.record
    assert not stream.closed


def test_local_staging_commits_input_members_before_target_cleanup(tmp_path):
    from kkrunner.client import ExecutionClient
    from kkrunner.files.availability import prepare_target_outputs

    first = tmp_path / "part-first.dat"
    first.write_text("input")
    spec = ExecutionSpec(
        ("program", first.name),
        file_plan=FilePlan(directory=tmp_path, input_files=("part-*.dat",), output_files=("*.dat",)),
    )
    staging_directory, session = mapped_file_session(ExecutionClient(), spec.file_plan)
    request, staged_files = file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec, sync=False)
    member, = staged_files.inputs.entries
    assert isinstance(staged_files.inputs, InputFiles)
    assert member.local_path == str(first)
    assert not member.is_pattern()
    assert request["protected_files"] == [str(first)]
    assert request["protected_patterns"] == []
    assert request["argv"] == list(spec.argv)

    late = tmp_path / "part-later.dat"
    late.write_text("stale output")
    prepare_target_outputs(request)
    assert first.read_text() == "input"
    assert not late.exists()
    assert not staged_files.output_excluded(late)


def test_target_output_types_are_not_inferred_from_literal_names(tmp_path):
    from kkrunner.backends.support.messages import normalize_request
    from kkrunner.files.availability import prepare_target_outputs

    literal = tmp_path / "result[1].dat"
    similar = tmp_path / "result1.dat"
    for path in (literal, similar):
        path.write_text("previous")
    request = normalize_request({
        "argv": ["true"], "directory": str(tmp_path),
        "output_declarations": [["result[1].dat", "file"]],
    })
    prepare_target_outputs(request)
    assert not literal.exists()
    assert similar.read_text() == "previous"


@pytest.mark.parametrize("invalid", [[["a", "unknown"]], [["a"]], [[None, "file"]], ["a"]])
def test_target_rejects_invalid_typed_outputs(tmp_path, invalid):
    from kkrunner.backends.support.messages import normalize_request

    with pytest.raises(ValueError):
        normalize_request({"argv": ["true"], "directory": str(tmp_path),
                           "output_declarations": invalid})



@pytest.mark.parametrize("role", ["input_files", "output_files", "cache_files"])
def test_explicit_file_spec_kind_is_not_inferred_from_its_spelling(tmp_path, role):
    from kkrunner import FileSpec
    from kkrunner.files import FileManifest

    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
        directory=tmp_path,
        **{role: (
        FileSpec("literal[1].dat"), FileSpec("result*.dat", kind="pattern"),
        FileSpec("tree[1]", kind="directory"), "short*.dat",
    )},
    ),
    )
    entries = getattr(FileManifest.from_plan(spec.file_plan), {
        "input_files": "inputs", "output_files": "outputs", "cache_files": "caches",
    }[role])
    assert [entry.kind for entry in entries] == ["file", "pattern", "tree", "pattern"]


def test_literal_working_directory_does_not_turn_plain_filename_into_glob(tmp_path):
    from kkrunner.files import FileManifest

    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(directory=tmp_path / "work[1]", output_files=("result.dat",)),
    )
    output, = FileManifest.from_plan(spec.file_plan).outputs
    assert output.kind == "file"


@pytest.mark.parametrize("role", ["input_file", "stdin", "output_file", "error_file"])
def test_named_file_role_rejects_explicit_pattern(tmp_path, role):
    from kkrunner import FileSpec
    from kkrunner.files import FileManifest

    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(directory=tmp_path, **{role: FileSpec("*.dat", kind="pattern")}),
    )
    with pytest.raises(ValueError, match="named file role"):
        FileManifest.from_plan(spec.file_plan)


def test_typed_literal_output_cleanup_does_not_expand_brackets(tmp_path):
    from kkrunner import FileSpec
    from kkrunner.files.availability import prepare_target_outputs

    literal, similar = tmp_path / "result[1].dat", tmp_path / "result1.dat"
    for path in (literal, similar):
        path.write_text("old")
    spec = ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path, output_files=(FileSpec(literal),)))
    request = local_execution_request(spec)
    assert request["output_declarations"] == [[str(literal), "file"]]
    prepare_target_outputs(request)
    assert not literal.exists()
    assert similar.read_text() == "old"


def test_output_pattern_with_stream_spelling_is_not_removed(tmp_path):
    from kkrunner import FileSpec
    from kkrunner.files import FileManifest
    from kkrunner.files.availability import local_manifest
    from kkrunner.execution import ExecutionStatus, RunState

    stream, member = tmp_path / "result[1].dat", tmp_path / "result1.dat"
    stream.write_text("stream")
    member.write_text("member")
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(directory=tmp_path, output_file=stream, output_files=(FileSpec(stream, kind="pattern"),)),
    )
    found = local_manifest(FileManifest.from_plan(spec.file_plan), ExecutionStatus(RunState.FINISHED, return_code=0))
    assert found.stdout.local_path == str(stream)
    output, = found.outputs
    assert output.local_path == str(member)
    assert output.kind == "file"



def test_literal_and_pattern_outputs_share_spelling_without_sharing_identity(tmp_path):
    from kkrunner import FileSpec
    from kkrunner.files import FileManifest
    from kkrunner.files.availability import discover_local_files, prepare_target_outputs

    literal, member = tmp_path / "result[1].dat", tmp_path / "result1.dat"
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
        directory=tmp_path,
        output_files=(
        FileSpec(literal), FileSpec(literal, kind="pattern"),
    ),
    ),
    )
    request = local_execution_request(spec)
    assert request["output_declarations"] == [[str(literal), "file"], [str(literal), "pattern"]]
    for path in (literal, member):
        path.write_text("stale")
    prepare_target_outputs(request)
    assert not literal.exists() and not member.exists()
    for path in (literal, member):
        path.write_text("result")
    found = discover_local_files(FileManifest.from_plan(spec.file_plan))
    assert {entry.local_path for entry in found.outputs} == {str(literal), str(member)}
    assert all(entry.kind == "file" for entry in found.outputs)
    assert found.availability_state == "available"


def test_primary_input_and_output_pattern_can_share_spelling(tmp_path):
    from kkrunner import FileSpec
    from kkrunner.files import FileManifest
    from kkrunner.files.availability import discover_local_files, prepare_target_outputs

    literal, member = tmp_path / "result[1].dat", tmp_path / "result1.dat"
    literal.write_text("input")
    member.write_text("stale")
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(directory=tmp_path, input_file=literal, output_files=(FileSpec(literal, kind="pattern"),)),
    )
    request = local_execution_request(spec)
    prepare_target_outputs(request)
    assert literal.read_text() == "input"
    assert not member.exists()
    member.write_text("result")
    found = discover_local_files(FileManifest.from_plan(spec.file_plan))
    assert found.input.local_path == str(literal)
    output, = found.outputs
    assert output.local_path == str(member)
    assert output.availability_state == "available"


def test_materialized_empty_inputs_discard_optional_declarations(tmp_path):
    from dataclasses import asdict
    from kkrunner import FileSpec
    from kkrunner.client import ExecutionClient
    from kkrunner.targets import LocalTarget

    spec = ExecutionSpec(
        ("unused",),
        file_plan=FilePlan(directory=tmp_path, input_files=(FileSpec("missing", optional=True),)),
    )
    staging_directory, session = mapped_file_session(ExecutionClient(target=LocalTarget()), spec.file_plan)
    declared = session.files
    assert declared.inputs
    assert not isinstance(declared.inputs, InputFiles)
    _, staged_files = file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec, sync=False)
    assert session.files is declared
    assert staged_files.inputs == InputFiles()
    assert tuple(staged_files.inputs) == ()
    from kkrunner.files import FileManifest
    restored = FileManifest.from_dict(json.loads(json.dumps(asdict(staged_files))))
    assert restored.inputs == InputFiles()
    assert tuple(restored.inputs) == ()
    assert declared.inputs
    with pytest.raises(ValueError, match="require literal"):
        InputFiles((FileEntry(tmp_path / "*.dat", kind="pattern"),))


def test_native_request_consumes_concrete_selection_once(tmp_path):
    spec = ExecutionSpec(
        ("program", "input.dat", "restart.dat", "absent.dat"),
        mpi_argv=("parallel", "restart.dat"),
        file_plan=FilePlan(directory=tmp_path, input_files=("*.dat", "absent.dat"), cache_files=("restart*",)),
    )
    selected = iter((
        FileEntry(tmp_path / "input.dat", "/remote/job/input.dat"),
        FileEntry(tmp_path / "restart.dat", "/remote/job/restart.dat"),
    ))
    request = mapped_request(spec, selected_entries=selected)
    assert request["argv"] == [
        "program", "/remote/job/input.dat", "/remote/job/restart.dat", "absent.dat",
    ]
    assert request["mpi_argv"] == ["parallel", "/remote/job/restart.dat"]
    assert request["protected_files"] == [
        "/remote/job/input.dat", "/remote/job/restart.dat", "/remote/job/absent.dat",
    ]
    assert request["protected_patterns"] == ["/remote/job/restart*"]


@pytest.mark.parametrize("present", [False, True])
def test_shared_named_input_roles_survive_materialization(tmp_path, present):
    from dataclasses import asdict
    from kkrunner.files import FileManifest
    from kkrunner.client import ExecutionClient
    from kkrunner.targets import LocalTarget

    source = tmp_path / "shared.dat"
    if present:
        source.write_text("input")
    spec = ExecutionSpec(("unused",), file_plan=FilePlan(
        directory=tmp_path, input_file=source, stdin=source, input_files=(source,),
    ))
    directory, session = mapped_file_session(ExecutionClient(target=LocalTarget()), spec.file_plan)
    declared = session.files
    assert declared.input is declared.stdin is declared.inputs[0]
    assert len(declared.inputs) == 1
    request, files = file_session_module.prepare_submission(session.target, session.files, directory, spec=spec, sync=False)
    assert request["input_file"] == request["stdin"] == str(source)
    assert session.files is declared
    assert isinstance(files.inputs, InputFiles)
    assert files.input_file == files.stdin_path == str(source)
    if present:
        member, = files.inputs
        assert files.input is files.stdin is member
        assert files.input.version is not None
    else:
        assert files.inputs == InputFiles()
        assert files.input is files.stdin is None
    encoded = asdict(files)
    assert "input" not in encoded and "stdin" not in encoded
    assert FileManifest.from_dict(json.loads(json.dumps(encoded, default=str))) == files
