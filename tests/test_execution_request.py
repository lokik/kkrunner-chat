from kkrunner.targets import SshTarget
from kkrunner import FileSpec
import os
from kkrunner.execution import MpiSpec
import sys
from kkrunner.backends.config import BackendConfig
from kkrunner.files import FileMapping
from kkrunner.targets import LocalTarget
from kkrunner.files.manifest import FileEntry
from tests._helpers import project_request
from kkrunner.files.availability import materialize_inputs
"""A target request is complete, serializable and never mutates ExecutionSpec."""

from tests._helpers import ordinary_outputs
from tests._helpers import execution_configuration, configured_run

from ._helpers import mapped_file_session
import kkrunner.client.file_session as file_session_module
from kkrunner.files.availability import output_exclusion
import asyncio
import io
import json
from pathlib import Path

import pytest

from kkrunner.files import FileEntry
from tests._helpers import local_execution_request
from kkrunner.runs.base import ExecutionSpec
from kkrunner.runs.model import WorkingDirectory


def mapped_request(spec, *, selected_entries=(), **options):
    """Exercise the actual remote manifest mapping without staging or SSH I/O."""
    from kkrunner.files.manifest import FileManifest, FileMapping

    directory = WorkingDirectory(spec.directory)
    mapping = FileMapping(Path(directory.local).resolve(), "/remote/job")
    from kkrunner.client.file_session import map_submission

    directory, files = map_submission(
        SshTarget("cluster"), spec.files,
        directory, mapping, Path(mapping.local_root),
    )
    return project_request(spec, directory, files, selected={entry.remote_path: entry for entry in selected_entries}, **options)


@pytest.mark.parametrize("selection", [(), ("input.dat", "restart.dat")])
def test_remote_request_maps_only_selected_inputs_and_protects_declarations(tmp_path, selection):
    source = tmp_path / "output.dat"
    with source.open("wb") as stream:
        stream.write(b"before submission")
        _check_remote_request(tmp_path, selection, stream)
        assert source.read_bytes() == b""
        stream.flush()
        assert source.read_bytes() == b"before submission"


def _check_remote_request(tmp_path, selection, stream):
    spec = ExecutionSpec.from_declarations(
        ("program", "input.dat", "restart.dat", "unmapped.dat"),
        mpi_argv=("parallel", str(tmp_path / "input.dat")),
        mpi=16, mpi_uses_stdin=False,
        directory=tmp_path, input_file="input.dat",
        input_files=("*.dat", FileSpec("absent.dat", optional=True),
                     FileSpec("absent[1]", kind="directory", optional=True)), output_file=stream,
        cache_files=("restart*", FileSpec("cache[1]", kind="directory")),
    )
    selected = (FileEntry(tmp_path / name, "/remote/job/" + name) for name in selection)
    config = BackendConfig("psij", {"executor_name": "pbs", "url": "local://pbs"})
    request = mapped_request(spec, selected_entries=selected, backend=config,
                             detached=True, submission_key="test-run")
    assert request["backend_options"] == dict(config.options)
    assert request["submission_key"] == "test-run" and request["detached"] is True
    assert request["mpi_uses_stdin"] is False
    assert json.loads(json.dumps(request)) == request
    assert not {"staging", "local_root", "client_sync"} & request.keys()
    assert request["directory"] == "/remote/job"
    assert request["output_file"] == "/remote/job/output.dat"
    assert spec.stdout is stream
    assert request["argv"] == ["program", *(
        "/remote/job/" + name if name in selection else name
        for name in ("input.dat", "restart.dat", "unmapped.dat"))]
    assert request["mpi_argv"] == ["parallel",
        "/remote/job/input.dat" if selection else str(tmp_path / "input.dat")]
    assert request["protected_declarations"] == [
        *([ "/remote/job/" + name, "file"] for name in selection),
        *([] if selection else [["/remote/job/input.dat", "file"]]),
        ["/remote/job/absent.dat", "file"], ["/remote/job/absent[1]", "tree"],
        ["/remote/job/restart*", "pattern"],
        ["/remote/job/cache[1]", "tree"],
    ]
    assert "input_file" not in request
    assert spec.argv == ("program", "input.dat", "restart.dat", "unmapped.dat")
    assert spec.files.input.local_path == str(tmp_path / "input.dat")


def test_file_declaration_metadata_agrees_with_manifest(tmp_path):
    from kkrunner.files import FileManifest, FileSpec

    spec = ExecutionSpec.from_declarations(
        ("true",),
        directory=tmp_path,
        input_files=("input", FileSpec("other", optional=True), FileSpec("other", optional=True),
                     FileSpec("stdin", optional=True, write=True),
                     FileSpec("data", kind="directory", optional=True), None),
        output_files=("stdout", "stderr", "log", FileSpec("tree", kind="directory", collect=False), None),
        cache_files=(FileSpec("cache", optional=True), "required-cache", None),
        input_file="input",
        stdin=FileSpec("stdin", optional=True),
        output_file="stdout",
        error_file="stderr",
    )
    manifest = spec.files
    assert [Path(entry.local_path).name for entry in manifest.inputs] == ["input", "stdin", "other", "data"]
    assert [entry.optional for entry in manifest.inputs] == [False, False, True, True]
    assert manifest.inputs[-1].kind == "tree"
    assert manifest.input is manifest.inputs[0] and manifest.stdin is manifest.inputs[1]
    assert manifest.stdin.write
    assert [Path(entry.local_path).name for entry in manifest.outputs.entries] == ["stdout", "stderr", "log"]
    result, = ordinary_outputs(manifest.outputs)
    assert result.kind == "file" and result.local_path == str(tmp_path / "log")
    assert manifest.outputs.uncollected[0].kind == "tree"
    assert [entry.optional for entry in manifest.outputs.caches] == [True, False]
    with (tmp_path / "input").open("w+") as handle:
        files = FileManifest.from_declarations(directory=tmp_path, input_file=handle, stdin=handle)
        assert files.input is files.stdin and files.input.write


def test_file_spec_identity_includes_metadata_not_just_path():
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


@pytest.mark.parametrize("backend, invalid", [
    ("direct", "path"), ("supervised", "detachment"), ("psij", "mpi_stdin"), ("slurm", "path"),
])
def test_backend_rejects_invalid_request_before_cleanup(tmp_path, backend, invalid):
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
    from kkrunner import Run, FileSpec

    monkeypatch.chdir(tmp_path)
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "stale").touch()
    spec = ExecutionSpec.from_declarations(
        (sys.executable, "-c", "from pathlib import Path; Path('reports').mkdir()"),output_files=(FileSpec("reports", kind="directory"),))
    run = Run.create(spec)
    assert run.run().return_code == 0
    assert list((tmp_path / "reports").iterdir()) == []


@pytest.mark.parametrize("name", ["results[1]", "results*"])
def test_directory_output_cleanup_uses_exact_declared_name(tmp_path, name):
    from kkrunner.files.availability import prepare_target_outputs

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


def test_protection_request_accepts_named_auxiliary_file_handle(tmp_path):
    path = tmp_path / "input.dat"
    with path.open("w") as stream:
        request = local_execution_request(ExecutionSpec.from_declarations(("true",),directory=tmp_path, input_files=(stream,)))
    assert request["protected_declarations"] == [[str(path), "file"]]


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



    request["mpi"]["launcher"].append("extra")
    assert spec.mpi.launcher == ("mpiexec", "-n", "4")
    assert spec.argv == ("program", "arg")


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


@pytest.mark.parametrize("explicit_first", [False, True])
def test_overlapping_input_declarations_materialize_and_observe_members_once(tmp_path, monkeypatch, explicit_first):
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
    original = os.lstat

    def observe(path, *args, **kwargs):
        if os.fspath(path) in (str(first), str(second)):
            calls.append(os.fspath(path))
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "lstat", observe)
        plan, input_targets, observed = materialize_inputs(session.files)
    assert tuple(plan) == input_targets and set(plan) == {str(first), str(second)}
    assert sorted(calls) == sorted(plan) == sorted(observed)
    assert not plan[str(first)].optional and plan[str(first)].write
    assert plan[str(second)].optional


@pytest.mark.parametrize("remote", [False, True])
def test_discovered_directory_members_use_the_declared_roots(tmp_path, remote):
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


@pytest.mark.parametrize("role", ["input_file", "stdin", "output_file", "error_file"])
def test_named_file_role_rejects_explicit_pattern(tmp_path, role):
    with pytest.raises(ValueError, match="named file role"):
        ExecutionSpec.from_declarations(("true",), directory=tmp_path,
                                        **{role: FileSpec("*.dat", kind="pattern")})


@pytest.mark.parametrize("role, matched", [
    ("literal", True), ("both", True), ("stdout", True),
    ("stdout", False), ("input", True),
])
def test_literal_and_pattern_cleanup_and_discovery_keep_distinct_roles(tmp_path, role, matched):
    from kkrunner.files.availability import prepare_target_outputs, discover_result_files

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
    if role == "stdout":
        if matched:
            member.write_text("output")
        found, _ = discover_result_files(spec.files)
        assert found.outputs.stdout.availability_state == "available"
        if matched:
            output, = ordinary_outputs(found.outputs)
            assert not found.outputs.failed_declarations
            assert output.local_path == str(member)
            assert output.kind == "file"
            assert found.outputs.availability_state == "available"
        else:
            assert not ordinary_outputs(found.outputs)
            output, = found.outputs.failed_declarations
            assert output.kind == "pattern"
            assert output.availability_state == "failed"
            assert found.outputs.first_failed_file is output
            assert found.outputs.availability_state == "failed"
            assert found.outputs.availability_message == output.availability_message


@pytest.mark.parametrize("present, named", [(False, False), (False, True), (True, True)])
def test_shared_named_input_roles_survive_materialization(tmp_path, present, named):
    from dataclasses import asdict
    from kkrunner.files import FileManifest


    source = tmp_path / "shared[1].dat"
    if present:
        source.write_text("input")
    spec = ExecutionSpec.from_declarations(("unused",),
        directory=tmp_path, input_file=FileSpec(source, write=True) if named else None, stdin=FileSpec(source, optional=True) if named else None,
        input_files=(source if named else FileSpec(source, optional=True),),
    )
    _, session = mapped_file_session(execution_configuration(target=LocalTarget()), spec)
    request, files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    assert request["stdin"] == (str(source) if named else None)
    assert files.input_declarations is None
    assert files.input_path == files.stdin_path == (str(source) if named else None)
    if present:
        member, = files.inputs
        assert files.input is files.stdin is member
        assert member.write and not member.optional and not member.is_pattern()
        assert files.input.version is not None
    else:
        assert not files.inputs
        assert files.input is files.stdin is None
    encoded = asdict(files)
    assert "input" not in encoded and "stdin" not in encoded
    assert FileManifest.from_dict(json.loads(json.dumps(encoded, default=str))) == files


def test_cleanup_freezes_inputs_but_protects_current_cache(tmp_path):
    from kkrunner.files.availability import prepare_target_outputs

    initial = tmp_path / "input-first.dat"
    initial.write_text("input")
    spec = ExecutionSpec.from_declarations(
        ("unused", initial.name), directory=tmp_path, input_files=("input-*.dat",),
        cache_files=("cache-*.dat",), output_files=("*.dat",),
    )
    directory, session = mapped_file_session(execution_configuration(target=LocalTarget()), spec)
    request, captured = file_session_module.prepare_submission(
        session.record, spec=spec, sync=False, digest_inputs=False,
    )
    member, = captured.inputs
    assert captured.input_declarations is None
    assert member.local_path == str(initial) and not member.is_pattern()
    assert member.availability_state == "available"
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
    excluded = output_exclusion(captured, captured.inputs)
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


def test_execution_spec_rejects_untyped_mapping():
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
    entry = FileSpec("uncollected", collect=False)
    with pytest.raises(ValueError, match="collect=False"):
        ExecutionSpec.from_declarations(("true",), directory=tmp_path,
            **{role: (entry,) if role.endswith("files") else entry})

