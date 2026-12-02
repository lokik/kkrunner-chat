from tests._helpers import project_request
from kkrunner.files.availability import materialize_inputs
"""A target request is complete, serializable and never mutates ExecutionSpec."""

from tests._helpers import ordinary_outputs
from tests._helpers import execution_configuration, configured_run

from ._helpers import mapped_file_session
import kkrunner.client.file_session as file_session_module
from kkrunner.files.availability import output_exclusion
from kkrunner.files import OutputFiles
import asyncio
import io
import json
from pathlib import Path

import pytest

from kkrunner.files import FileEntry
from tests._helpers import local_execution_request
from kkrunner.runs.base import ExecutionSpec
from kkrunner.runs.model import WorkingDirectory


def mapped_request(spec, *, selected_entries=()):
    """Exercise the actual remote manifest mapping without staging or SSH I/O."""
    from kkrunner.files.manifest import FileManifest, FileMapping

    directory = WorkingDirectory(spec.directory)
    mapping = FileMapping(Path(directory.local).resolve(), "/remote/job")
    from kkrunner.client.file_session import map_submission
    from kkrunner.targets import SshTarget

    directory, files = map_submission(
        SshTarget("cluster"), spec.files,
        directory, mapping, Path(mapping.local_root),
    )
    return project_request(spec, directory, files, selected={entry.remote_path: entry for entry in selected_entries})


def test_named_file_is_mapped_without_flushing_or_modifying_spec(tmp_path):
    source = tmp_path / "stdout.log"
    with source.open("wb") as stream:
        stream.write(b"before submission")
        spec = ExecutionSpec.from_declarations(("true",),directory=str(tmp_path), output_file=stream)
        result = mapped_request(spec)
        assert result["output_file"] == "/remote/job/stdout.log"
        assert result["directory"] == "/remote/job"
        assert spec.stdout is stream
        assert source.read_bytes() == b""
        assert json.loads(json.dumps(result)) == result
        stream.flush()
        assert source.read_bytes() == b"before submission"


@pytest.mark.parametrize("selection", [(), ("input.dat", "restart.dat")])
def test_remote_request_maps_only_selected_inputs_and_protects_declarations(tmp_path, selection):
    from kkrunner import FileSpec

    spec = ExecutionSpec.from_declarations(
        ("program", "input.dat", "restart.dat", "unmapped.dat"),
        mpi_argv=("parallel", str(tmp_path / "input.dat")),
        directory=tmp_path, input_file="input.dat",
        input_files=("*.dat", "absent.dat"), output_file="output.dat",
        cache_files=("restart*", FileSpec("cache[1]", kind="directory")),
    )
    selected = (FileEntry(tmp_path / name, "/remote/job/" + name) for name in selection)
    request = mapped_request(spec, selected_entries=selected)
    assert request["directory"] == "/remote/job"
    assert request["output_file"] == "/remote/job/output.dat"
    assert request["argv"] == ["program", *(
        "/remote/job/" + name if name in selection else name
        for name in ("input.dat", "restart.dat", "unmapped.dat"))]
    assert request["mpi_argv"] == ["parallel",
        "/remote/job/input.dat" if selection else str(tmp_path / "input.dat")]
    assert request["protected_declarations"] == [
        *([ "/remote/job/" + name, "file"] for name in selection),
        *([] if selection else [["/remote/job/input.dat", "file"]]),
        ["/remote/job/absent.dat", "file"], ["/remote/job/restart*", "pattern"],
        ["/remote/job/cache[1]", "tree"],
    ]
    assert "input_file" not in request
    assert spec.argv == ("program", "input.dat", "restart.dat", "unmapped.dat")
    assert spec.files.input.local_path == str(tmp_path / "input.dat")


def test_remote_command_without_files_uses_mapped_directory(tmp_path):
    spec = ExecutionSpec.from_declarations(("true",),directory=str(tmp_path))
    request = mapped_request(spec)
    assert request["directory"] == "/remote/job"
    assert request["output_declarations"] == []


def test_file_declaration_metadata_agrees_with_manifest(tmp_path):
    from kkrunner.files import FileSpec

    spec = ExecutionSpec.from_declarations(
        ("true",),
        directory=tmp_path,
        input_files=("input", FileSpec("other", optional=True), FileSpec("other", optional=True),
                     FileSpec("data", kind="directory", optional=True), None),
        output_files=("stdout", "stderr", "log", FileSpec("tree", kind="directory", collect=False), None),
        cache_files=(FileSpec("cache", optional=True), "required-cache", None),
        input_file="input",
        stdin="stdin",
        output_file="stdout",
        error_file="stderr",
    )
    manifest = spec.files
    assert [Path(entry.local_path).name for entry in manifest.inputs] == ["input", "stdin", "other", "data"]
    assert [entry.optional for entry in manifest.inputs] == [False, False, True, True]
    assert manifest.inputs[-1].kind == "tree"
    assert manifest.input is manifest.inputs[0] and manifest.stdin is manifest.inputs[1]
    assert [Path(entry.local_path).name for entry in manifest.outputs.entries] == ["stdout", "stderr", "log"]
    assert ordinary_outputs(manifest.outputs)[0].kind == "file"
    assert manifest.outputs.uncollected[0].kind == "tree"
    assert [entry.optional for entry in manifest.outputs.caches] == [True, False]
    assert all(entry.availability_state == "pending" for entry in manifest.inputs)
    assert manifest.outputs.uncollected[0].availability_state == "pending"
    assert all(entry.availability_state == "pending" for _, entries in manifest.outputs.result_groups() for entry in entries)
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
    assert len({plain, FileSpec("data"), optional, directory, FileSpec("data", collect=False), "data"}) == 5
    with pytest.raises(TypeError, match="collect"):
        FileSpec("data", collect=0)
    assert plain != "data"
    assert os.fspath(plain) == os.fspath(optional) == os.fspath(directory) == "data"
    with pytest.raises(TypeError):
        FileSpec(lambda parameters: "input")


@pytest.mark.parametrize("form", ["string", "path", "iterator"])
def test_command_and_file_declarations_are_normalized_once(tmp_path, form):
    from kkrunner import FileSpec
    from kkrunner.execution import MpiSpec

    cache = FileSpec("cache.bin", optional=True)
    if form == "iterator":
        argv = iter((Path("program with spaces"), "argument"))
        mpi = iter(("mpi-program", Path("argument")))
        inputs = iter((Path("input.dat"), FileSpec("tree", kind="directory")))
        outputs, caches = iter((Path("result.dat"),)), iter((cache,))
    else:
        convert = Path if form == "path" else str
        argv, mpi = convert("program with spaces"), Path("mpi-program")
        inputs, outputs, caches = convert("input.dat"), Path("result.dat"), cache
    spec = ExecutionSpec.from_declarations(
        argv, mpi_argv=mpi, mpi=8, directory=tmp_path,
        input_files=inputs, output_files=outputs, cache_files=caches,
        input_file=FileSpec("primary.in", write=True), output_file=Path("stdout"),
    )
    extra = ("argument",) if form == "iterator" else ()
    assert spec.argv == ("program with spaces", *extra)
    assert spec.mpi_argv == ("mpi-program", *extra)
    assert spec.mpi == MpiSpec.from_value(8)
    assert spec.files.input.write
    assert [(Path(e.local_path).name, e.kind) for e in spec.files.inputs] == [
        ("primary.in", "file"), ("input.dat", "file"),
        *([("tree", "tree")] if form == "iterator" else []),
    ]
    assert Path(spec.files.outputs.stdout.local_path).name == "stdout"
    assert [Path(e.local_path).name for e in ordinary_outputs(spec.files.outputs)] == ["result.dat"]
    assert Path(spec.files.outputs.caches[0].local_path).name == str(cache)
    assert spec.files.outputs.caches[0].optional


def test_default_run_store_uses_existing_user_state_directory(tmp_path, monkeypatch):
    from kkrunner import RunStore

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    assert RunStore().directory == tmp_path / "kkrunner" / "runs"



@pytest.mark.parametrize("backend", ["direct", "supervised", "psij", "slurm"])
@pytest.mark.parametrize("invalid", ["path", "detachment", "mpi_stdin"])
def test_backend_rejects_invalid_request_before_cleanup(tmp_path, backend, invalid):
    import sys
    from tests._helpers import capture_stream

    from kkrunner.backends import DirectBackend, SupervisedBackend, PsijBackend, SlurmBackend
    from kkrunner.backends.contracts import SubmissionNotStarted

    stale = tmp_path / "stale"
    stale.touch()
    request = {
        "argv": [sys.executable, "-c", "pass"], "directory": str(tmp_path),
        "detached": backend != "direct", "output_declarations": [[str(stale), "file"]],
    }
    if invalid == "path":
        request["output_declarations"].append(["relative", "tree"])
        diagnostic = "canonical absolute paths"
    elif invalid == "detachment":
        del request["detached"]
        diagnostic = "detached must be bool"
    else:
        request["mpi_argv"] = request["argv"]
        diagnostic = "mpi_uses_stdin must be bool"
    if backend == "direct":
        reply = asyncio.run(capture_stream(DirectBackend.stream, request,
                                           control=asyncio.StreamReader()))
        assert reply["remote_id"] is None
        assert diagnostic in reply["error"]
    else:
        implementation = {"supervised": SupervisedBackend, "psij": PsijBackend, "slurm": SlurmBackend}[backend]
        with pytest.raises(SubmissionNotStarted, match=diagnostic):
            implementation.submit(request)
    assert stale.exists()


def test_direct_run_resolves_default_directory_before_output_cleanup(tmp_path, monkeypatch):
    import sys

    from kkrunner import Run, FileSpec

    monkeypatch.chdir(tmp_path)
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "stale").touch()
    spec = ExecutionSpec.from_declarations(
        (sys.executable, "-c", "from pathlib import Path; Path('reports').mkdir()"),output_files=(FileSpec("reports", kind="directory"),))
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
    spec = ExecutionSpec.from_declarations(
        ("true",),
        directory=tmp_path,
        input_files=(FileSpec("input[1]", kind="directory"),),
        cache_files=(FileSpec("cache[1]", kind="directory"),),
        output_files=("**/*.dat",),
    )
    prepare_target_outputs(local_execution_request(spec))
    assert not stale.exists()
    for name in ("input[1]", "cache[1]"):
        assert (tmp_path / name / "data.dat").read_text() == name


@pytest.mark.parametrize("name", ["results[1]", "results*"])
def test_directory_output_cleanup_uses_exact_declared_name(tmp_path, name):
    from kkrunner import FileSpec
    from kkrunner.files.availability import prepare_target_outputs, discover_result_files
    from kkrunner.files.manifest import FileManifest

    output = tmp_path / name
    other = tmp_path / "results1"
    for tree in (output, other):
        tree.mkdir()
        (tree / "data").write_text("old")
    spec = ExecutionSpec.from_declarations(
        ("true",),directory=tmp_path, output_files=(FileSpec(name, kind="directory"),))
    prepare_target_outputs(local_execution_request(spec))
    assert not output.exists()
    assert (other / "data").read_text() == "old"
    output.mkdir()
    (output / "data").write_text("new")
    found = discover_result_files(spec.files)
    assert {(entry.local_path, entry.kind) for entry in ordinary_outputs(found.outputs)} == {
        (str(output), "directory"), (str(output / "data"), "file"),
    }
    assert all(entry.availability_state == "available" for entry in ordinary_outputs(found.outputs))


@pytest.mark.parametrize("protected_role, present", [("input", False), ("input", True), ("cache", False)])
def test_directory_cleanup_rejects_protected_descendants_before_deleting(tmp_path, protected_role, present):
    from kkrunner import FileSpec
    from kkrunner.files.availability import prepare_target_outputs

    output = tmp_path / "results[1]"
    output.mkdir()
    protected = output / ("input.dat" if protected_role == "input" else "cache[1]")
    if present:
        protected.write_text("keep")
    stale = tmp_path / "stale"
    stale.write_text("old")
    kwargs = (dict(input_file=protected) if protected_role == "input" else
              dict(cache_files=(FileSpec(protected, kind="directory"),)))
    spec = ExecutionSpec.from_declarations(
        ("true",), directory=tmp_path,
        output_files=(stale, FileSpec(output, kind="directory")), **kwargs)
    request = local_execution_request(spec)
    with pytest.raises(ValueError, match="Directory output contains input/cache"):
        prepare_target_outputs(request)
    assert protected.exists() == present
    if present:
        assert protected.read_text() == "keep"
    assert stale.read_text() == "old"
    if protected_role == "cache":
        assert request["protected_declarations"] == [[str(protected), "tree"]]
        child = str(protected / "child.dat")
        for stream in (False, True):
            conflict = dict(request, output_declarations=[[str(stale), "file"]])
            if stream:
                conflict["output_file"] = child
            else:
                conflict["output_declarations"].append([child, "file"])
            with pytest.raises(ValueError, match="conflicts with input/cache"):
                prepare_target_outputs(conflict)
            assert stale.read_text() == "old"


def test_manifest_primary_role_selects_one_literal_input(tmp_path):
    from kkrunner import FileSpec

    auxiliary = ExecutionSpec.from_declarations(("true",),directory=tmp_path, input_files=("*.dat",))
    files = auxiliary.files
    assert files.input is None
    assert files.input_path is None
    assert files.inputs[0].is_pattern()
    spec = ExecutionSpec.from_declarations(auxiliary.argv, directory=tmp_path,
        input_file=FileSpec("input[1]", write=True),
        input_files=("*.dat", FileSpec("input[1]")),
    )
    files = spec.files
    primary = str(tmp_path / "input[1]")
    assert files.input_path == primary
    assert files.input.write
    assert len(files.inputs) == 2
    assert files.input is files.inputs[0]
    assert not files.input.is_pattern()
    assert files.inputs[1].is_pattern()
    assert output_exclusion(files)(primary)
    assert not output_exclusion(files)(str(tmp_path / "input1"))


def test_protection_request_accepts_named_auxiliary_file_handle(tmp_path):
    path = tmp_path / "input.dat"
    with path.open("w") as stream:
        request = local_execution_request(ExecutionSpec.from_declarations(("true",),directory=tmp_path, input_files=(stream,)))
    assert request["protected_declarations"] == [[str(path), "file"]]


def test_local_request_does_not_reinterpret_duplicate_primary_input_as_glob(tmp_path, monkeypatch):
    from kkrunner.support import client_loop

    def unexpected(*args, **kwargs):
        pytest.fail("Local staging must not enter the event loop")

    monkeypatch.setattr(client_loop, "_client_loop", unexpected)
    from kkrunner import FileSpec
    from kkrunner.files.availability import prepare_target_outputs

    main = tmp_path / "input[1].dat"
    stale = tmp_path / "input1.dat"
    main.write_text("primary input")
    stale.write_text("stale output")
    spec = ExecutionSpec.from_declarations(
        ("true",),directory=tmp_path, input_file=main, input_files=(FileSpec(main),), output_files=(stale,))
    staging_directory, session = mapped_file_session(execution_configuration(), spec)
    request, _ = file_session_module.prepare_submission(session.record, spec=spec)
    assert request["protected_declarations"] == [[str(main), "file"]]
    prepare_target_outputs(request)
    assert main.read_text() == "primary input"
    assert not stale.exists()


@pytest.mark.parametrize("build", [local_execution_request, mapped_request])
def test_execution_request_is_json_native_with_explicit_mpi_launcher(tmp_path, build):
    spec = ExecutionSpec.from_declarations(
        ("program", "arg"),
        mpi_argv=("parallel-program", "arg"),
        mpi=("mpiexec", "-n", "4"),directory=tmp_path)
    request = build(spec)
    assert request["argv"] == ["program", "arg"]
    assert request["mpi_argv"] == ["parallel-program", "arg"]
    assert request["mpi"]["launcher"] == ["mpiexec", "-n", "4"]
    assert json.loads(json.dumps(request)) == request
    assert spec.mpi.launcher == ("mpiexec", "-n", "4")

    from kkrunner.backends.support.messages import validate_request

    before = json.loads(json.dumps(request))
    assert validate_request(request) is None
    assert request == before
    with pytest.raises(ValueError, match="must be required"):
        validate_request(dict(request, mpi=dict(request["mpi"], required=False)))


@pytest.mark.parametrize("field", ["protected_declarations", "output_declarations"])
def test_target_path_lists_reject_missing_paths_without_requiring_named_streams(tmp_path, field):
    from kkrunner.backends.support.messages import validate_request

    request = {"argv": ["true"], "directory": str(tmp_path), "detached": False,
               "stdin": None, "output_file": None}
    path = str(tmp_path / "file")
    validate_request(dict(request, **{field: [[path, "file"]]}))
    for invalid in (None, "", 3, "relative", path + "/../other"):
        with pytest.raises(ValueError, match="Target file paths"):
            validate_request(dict(request, **{field: [[path, "file"], [invalid, "file"]]}))
    with pytest.raises(ValueError, match="kind or pair"):
        validate_request(dict(request, **{field: [[path, "invalid"]]}))
    for invalid in ([[path]], [path]):
        with pytest.raises(ValueError):
            validate_request(dict(request, **{field: invalid}))


def test_named_file_validation_distinguishes_live_local_and_remote_streams(tmp_path):
    from kkrunner.targets import LocalTarget, SshTarget
    from kkrunner.backends.config import BackendConfig
    from kkrunner.runs.records import RunRecord

    for field in ("stdin", "output_file", "error_file"):
        for value in (io.StringIO(), io.BytesIO(), 3):
            spec = ExecutionSpec.from_declarations(("true",), directory=tmp_path, **{field: value})
            with pytest.raises(ValueError, match="named file"):
                local_execution_request(spec)
            record = RunRecord.new(target=LocalTarget(), files=spec.files, directory=tmp_path,
                                   backend=BackendConfig("kkrunner"))
            with pytest.raises(ValueError, match="named file"):
                file_session_module.prepare_submission(record, spec=spec, sync=False)
            record = RunRecord.new(target=LocalTarget(), files=spec.files, directory=tmp_path,
                                   backend=BackendConfig("direct"))
            file_session_module.prepare_submission(record, spec=spec, sync=False)
            for backend in ("direct", "kkrunner", "psij"):
                with pytest.raises(ValueError, match="Remote execution requires named files"):
                    configured_run(execution_configuration(backend, target=SshTarget("cluster")), spec)
    for value in (object(), 1):
        spec = ExecutionSpec.from_declarations(("true",), directory=tmp_path, stdin=value)
        with pytest.raises(ValueError, match="named file"):
            local_execution_request(spec)
        with pytest.raises(ValueError, match="Remote execution requires named files"):
            configured_run(execution_configuration(target=SshTarget("cluster")), spec)
    for value in (io.BytesIO(), object(), 1):
        with pytest.raises(ValueError, match="named file"):
            ExecutionSpec.from_declarations(("true",), directory=tmp_path, input_file=value)


@pytest.mark.parametrize("home", [False, True])
def test_manifest_uses_selected_working_directory(tmp_path, monkeypatch, home):
    from kkrunner.client.file_session import map_submission
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget

    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    monkeypatch.chdir(first)
    monkeypatch.setenv("HOME", str(first))
    name = "~/work/input.dat" if home else "input.dat"
    spec = ExecutionSpec.from_declarations(
        ("program", name, "unmapped.dat"), mpi_argv=("parallel", "input.dat"),
        directory="~/work" if home else "work",
        input_file=name,
        stdin="input.dat",
        output_file="stdout.log",
        error_file="stderr.log",
        input_files=("extra.dat",),
        output_files=("result-*.dat",),
        cache_files=("cache.dat",),
    )
    directory = WorkingDirectory(spec.directory)
    monkeypatch.chdir(second)
    target = SshTarget("cluster")
    mapping = FileMapping(local_root=tmp_path, remote_root="/remote")
    from kkrunner.files.manifest import FileManifest
    manifest = spec.files
    assert {entry.local_path for entry in manifest.namespace_entries()} == {
        str(first / "work" / name) for name in (
            "input.dat", "extra.dat", "stdout.log", "stderr.log",
            "result-*.dat", "cache.dat",
        )
    }
    mapped_directory, files = map_submission(target, manifest, directory, mapping, tmp_path.resolve())
    request = project_request(spec, mapped_directory, files, selected={
        "/remote/first/work/input.dat": FileEntry(first / "work" / "input.dat", "/remote/first/work/input.dat"),
    })
    assert request["directory"] == "/remote/first/work"
    assert request["argv"] == ["program", "/remote/first/work/input.dat", "unmapped.dat"]
    assert request["mpi_argv"] == ["parallel", "/remote/first/work/input.dat"]
    assert ["/remote/first/work/input.dat", "file"] in request["protected_declarations"]
    assert request["stdin"] == "/remote/first/work/input.dat"
    assert request["output_file"] == "/remote/first/work/stdout.log"


def test_execution_spec_normalizes_default_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert ExecutionSpec(("program",)).directory == str(tmp_path)


@pytest.mark.parametrize("explicit_first", [False, True])
def test_overlapping_input_declarations_materialize_and_observe_members_once(tmp_path, monkeypatch, explicit_first):
    import os
    from kkrunner import FileSpec
    from kkrunner.targets import LocalTarget

    first, second = tmp_path / "part-a.dat", tmp_path / "part-b.dat"
    for path in (first, second):
        path.write_text("input")
    declarations = (FileSpec("part-*.dat", kind="pattern", optional=True),
                    "part-a*.dat", FileSpec(first, write=True),
                    "missing-*", FileSpec("missing.dat", optional=True))
    spec = ExecutionSpec.from_declarations(
        ("program",), directory=tmp_path,
        input_files=declarations[::-1] if explicit_first else declarations)
    _, session = mapped_file_session(execution_configuration(target=LocalTarget()), spec)
    calls = []
    original = os.stat

    def observe(path, *args, **kwargs):
        if os.fspath(path) in (str(first), str(second)):
            calls.append(os.fspath(path))
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "stat", observe)
        plan, input_targets = materialize_inputs(session.files)
    assert set(plan) == input_targets == {str(first), str(second)}
    assert sorted(calls) == sorted(plan)
    assert not plan[str(first)].optional and plan[str(first)].write
    assert plan[str(second)].optional
    _, captured = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    assert captured.input_declarations is None
    entries = {entry.local_path: entry for entry in captured.inputs}
    assert set(entries) == set(plan)
    for path, entry in entries.items():
        assert entry.kind == "file" and entry.availability_state == "available"
        assert entry.version.digest is not None and entry.version.is_current(path)
    assert entries[str(first)].write and not entries[str(first)].optional


def test_start_and_replay_use_distinct_stream_offsets(tmp_path):

    spec = ExecutionSpec.from_declarations(("program",),directory=tmp_path, output_file="out")
    run = configured_run(execution_configuration(), spec)
    starting = run._configure_observation(starting=True)
    replay = run._configure_observation()
    assert (starting["stdout_offset"], starting["stderr_offset"]) == (0, 0)
    assert (replay["stdout_offset"], replay["stderr_offset"]) == (0, None)
    replay["stdout_offset"] = 5
    assert run._configure_observation()["stdout_offset"] == 0


@pytest.mark.parametrize("remote", [False, True])
def test_discovered_directory_members_use_the_declared_roots(tmp_path, remote):
    from kkrunner.files.manifest import FileEntry
    from kkrunner.files.paths import discovered_paths

    local = str(tmp_path / "renamed[1]")
    target = "/remote/original[1]"
    declaration = FileEntry(local, target, kind="tree", optional=True, write=True)
    root = target if remote else local

    def unexpected(path):
        pytest.fail("A directory member must use the declaration mapping, not the workspace mapping")

    assert discovered_paths(declaration, root + "/nested/data[1].dat",
                            remote=remote, map_other=unexpected) == (
        local + "/nested/data[1].dat", target + "/nested/data[1].dat",
    )
    assert discovered_paths(declaration, root, remote=remote, map_other=unexpected) == (local, target)
    with pytest.raises(ValueError):
        discovered_paths(declaration, root + "/../outside", remote=remote, map_other=unexpected)
    with pytest.raises(ValueError):
        discovered_paths(declaration, root + "-sibling/data", remote=remote, map_other=unexpected)


def test_discovered_wildcard_member_uses_workspace_mapping(tmp_path):
    from kkrunner.files.manifest import FileEntry
    from kkrunner.files.paths import discovered_paths

    path = str(tmp_path / "data[1].dat")
    target = "/remote/data[1].dat"
    declaration = FileEntry(tmp_path / "*.dat", "/remote/*.dat", kind="pattern")
    assert discovered_paths(declaration, path, map_other=lambda _: target) == (path, target)
    assert discovered_paths(declaration, target, remote=True,
                            map_other=lambda _: tmp_path / "nested" / ".." / "data[1].dat") == (path, target)
    assert discovered_paths(declaration, path) == (path, None)


@pytest.mark.parametrize("role", ["input_file", "stdin", "output_file", "error_file"])
def test_named_file_role_rejects_explicit_pattern(tmp_path, role):
    from kkrunner import FileSpec

    with pytest.raises(ValueError, match="named file role"):
        ExecutionSpec.from_declarations(("true",), directory=tmp_path,
                                        **{role: FileSpec("*.dat", kind="pattern")})


@pytest.mark.parametrize("role", ["literal", "both", "stdout", "input"])
def test_literal_and_pattern_cleanup_and_discovery_keep_distinct_roles(tmp_path, role):
    from kkrunner import FileSpec
    from kkrunner.files.availability import discover_result_files, prepare_target_outputs

    literal, member = tmp_path / "result[1].dat", tmp_path / "result1.dat"
    pattern = FileSpec(literal, kind="pattern")
    options = {
        "literal": dict(output_files=(FileSpec(literal),)),
        "both": dict(output_files=(FileSpec(literal), pattern)),
        "stdout": dict(output_file=literal, output_files=(pattern,)),
        "input": dict(input_file=literal, output_files=(pattern,)),
    }[role]
    spec = ExecutionSpec.from_declarations(("true",), directory=tmp_path, **options)
    for path in (literal, member):
        path.write_text("stale")
    request = local_execution_request(spec)
    assert request["output_declarations"] == [
        *([[str(literal), "file"]] if role in ("literal", "both") else []),
        *([[str(literal), "pattern"]] if role != "literal" else []),
    ]
    prepare_target_outputs(request)
    # Named streams are opened by the producer, not removed by generic cleanup.
    assert literal.exists() is (role in ("input", "stdout"))
    assert member.exists() is (role == "literal")
    if role in ("input", "stdout"):
        assert literal.read_text() == "stale"
    if role == "literal":
        assert member.read_text() == "stale"
    else:
        member.write_text("result")
    if role != "input":
        literal.write_text("result")
    found = discover_result_files(spec.files)
    expected = ({str(literal)} if role == "literal" else
                {str(literal), str(member)} if role == "both" else {str(member)})
    assert {entry.local_path for entry in ordinary_outputs(found.outputs)} == expected
    assert all(entry.kind == "file" and entry.availability_state == "available"
               for entry in ordinary_outputs(found.outputs))
    assert found.outputs.availability_state == "available"
    if role == "stdout":
        assert found.outputs.stdout.local_path == str(literal)
    if role == "input":
        assert found.input.local_path == str(literal)


@pytest.mark.parametrize("present, named", [(False, False), (False, True), (True, True)])
def test_shared_named_input_roles_survive_materialization(tmp_path, present, named):
    from dataclasses import asdict
    from kkrunner import FileSpec
    from kkrunner.files import FileManifest

    from kkrunner.targets import LocalTarget

    source = tmp_path / "shared.dat"
    if present:
        source.write_text("input")
    spec = ExecutionSpec.from_declarations(("unused",),
        directory=tmp_path, input_file=source if named else None, stdin=source if named else None,
        input_files=(source if named else FileSpec(source, optional=True),),
    )
    directory, session = mapped_file_session(execution_configuration(target=LocalTarget()), spec)
    declared = session.files
    assert declared.input is declared.stdin is (declared.inputs[0] if named else None)
    assert len(declared.inputs) == 1
    request, files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    assert request["stdin"] == (str(source) if named else None)
    assert session.files is declared
    assert (files.input_declarations is None)
    assert files.input_path == files.stdin_path == (str(source) if named else None)
    if present:
        member, = files.inputs
        assert files.input is files.stdin is member
        assert files.input.version is not None
    else:
        assert not files.inputs
        assert files.input is files.stdin is None
    encoded = asdict(files)
    assert "input" not in encoded and "stdin" not in encoded
    assert FileManifest.from_dict(json.loads(json.dumps(encoded, default=str))) == files
    assert declared.inputs


def test_cleanup_freezes_inputs_but_protects_current_cache(tmp_path):
    from kkrunner.files.availability import prepare_target_outputs
    from kkrunner.targets import LocalTarget

    initial = tmp_path / "input-first.dat"
    initial.write_text("input")
    spec = ExecutionSpec.from_declarations(
        ("unused", initial.name), directory=tmp_path, input_files=("input-*.dat",),
        cache_files=("cache-*.dat",), output_files=("*.dat",),
    )
    directory, session = mapped_file_session(execution_configuration(target=LocalTarget()), spec)
    request, captured = file_session_module.prepare_submission(
        session.record, spec=spec, sync=False,
    )
    member, = captured.inputs
    assert captured.input_declarations is None
    assert member.local_path == str(initial) and not member.is_pattern()
    assert request["argv"] == list(spec.argv)
    assert request["protected_declarations"] == [[str(initial), "file"], [str(tmp_path / "cache-*.dat"), "pattern"]]
    late_input = tmp_path / "input-late.dat"
    late_cache = tmp_path / "cache-late.dat"
    late_input.touch()
    late_cache.touch()

    prepare_target_outputs(request)
    assert initial.read_text() == "input"
    assert late_cache.exists()
    assert not late_input.exists()
    excluded = output_exclusion(captured)
    assert excluded(str(initial))
    assert excluded(str(late_cache))
    assert not excluded(str(late_input))


@pytest.mark.parametrize("argv, mpi_argv, error", [
    (None, None, ValueError), ((), None, ValueError), (("",), None, ValueError),
    (("true",), (), ValueError), (("true",), ("",), ValueError),
    ((b"program",), None, TypeError), (("program",), (b"mpi",), TypeError),
])
def test_execution_spec_requires_nonempty_string_commands(tmp_path, argv, mpi_argv, error):
    with pytest.raises(error):
        ExecutionSpec.from_declarations(argv, mpi_argv=mpi_argv, directory=tmp_path)


def test_execution_specs_can_share_a_file_plan():
    from kkrunner import FileManifest

    plan = FileManifest.from_declarations(input_files="input.dat")
    first = ExecutionSpec(("serial",), files=plan)
    second = ExecutionSpec(("parallel",), files=plan, mpi=4)
    assert first.files is second.files is plan
    with pytest.raises(TypeError, match="files"):
        ExecutionSpec(("program",), files={})
    with pytest.raises(TypeError, match="mapping"):
        ExecutionSpec.from_declarations(("true",),mapping={"local_root": "/local"})


def test_file_path_uses_names_without_flushing(tmp_path, monkeypatch):
    from kkrunner.files.paths import file_path

    class Named:
        name = "output.dat"
        def flush(self):
            pytest.fail("Resolving a name must not flush a borrowed file")

    assert file_path(Named(), tmp_path, required=True) == str(tmp_path / "output.dat")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    named = Named()
    named.name = "~/output.dat"
    assert file_path(named, tmp_path) == str(tmp_path / "~/output.dat")
    assert file_path(named.name, tmp_path) == str(tmp_path / "home/output.dat")
    assert file_path(Path("subdir/result.dat"), tmp_path) == str(tmp_path / "subdir/result.dat")
    assert file_path(None, tmp_path, required=True) is None
    assert file_path(object(), tmp_path) is None
    with pytest.raises(ValueError, match="named file"):
        file_path(object(), tmp_path, required=True)


@pytest.mark.parametrize("role", ["input_files", "cache_files", "output_file", "error_file"])
def test_collect_false_requires_an_auxiliary_output(tmp_path, role):
    from kkrunner import FileSpec
    entry = FileSpec("uncollected", collect=False)
    with pytest.raises(ValueError, match="collect=False"):
        ExecutionSpec.from_declarations(("true",), directory=tmp_path,
            **{role: (entry,) if role.endswith("files") else entry})


def test_prepared_remote_request_carries_backend_and_execution_options(tmp_path):
    from dataclasses import asdict, replace
    from kkrunner.backends.config import BackendConfig
    from kkrunner.execution import MpiSpec
    from kkrunner.files import FileMapping
    from .transfer_helpers import LoopbackSshTransport
    local_root, remote_root = tmp_path / "local", tmp_path / "remote"
    directory = local_root / "calculation"
    directory.mkdir(parents=True)
    remote_root.mkdir()
    for name in ("run.inp", "start.pot", "restart.dat"):
        (directory / name).write_text(name)
    input_file = directory / "run.inp"
    config = BackendConfig("psij", {"executor_name": "pbs", "url": "local://pbs"})
    client = execution_configuration(config, target=LoopbackSshTransport())
    spec = ExecutionSpec.from_declarations(
        argv=("program", "run.inp"), mpi_argv=("programMPI", str(input_file)),
        mpi=MpiSpec.from_value(16), mpi_uses_stdin=False,
        mapping=FileMapping(local_root=local_root, remote_root=remote_root),
        input_file=input_file, stdin=input_file, input_files=(input_file, "start.pot"),
        output_file="run.out", output_files=("plot-*.dat",), cache_files=("restart.dat",),
        directory=directory,
    )
    _, session = mapped_file_session(client, spec)
    record = replace(session.record, detached=True,
                     execution=replace(session.record.execution, submission_key="test-run"))
    request, manifest = file_session_module.prepare_submission(record, spec=spec)
    remote = remote_root / "calculation"
    assert request["backend_options"] == dict(config.options)
    assert request["submission_key"] == "test-run"
    assert request["detached"] is True
    assert request["argv"] == ["program", str(remote / "run.inp")]
    assert request["mpi_argv"] == ["programMPI", str(remote / "run.inp")]
    assert request["mpi_uses_stdin"] is False
    assert request["mpi"] == json.loads(json.dumps(asdict(spec.mpi)))
    assert request["directory"] == str(remote)
    assert request["stdin"] == str(remote / "run.inp")
    assert request["output_file"] == str(remote / "run.out")
    assert request["output_declarations"] == [[str(remote / "plot-*.dat"), "pattern"]]
    assert {tuple(item) for item in request["protected_declarations"]} == {
        (str(remote / name), "file") for name in ("run.inp", "start.pot", "restart.dat")
    }
    assert not {"staging", "local_root", "client_sync"} & request.keys()
    assert json.loads(json.dumps(request)) == request
    assert spec.argv == ("program", "run.inp")
