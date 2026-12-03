from kkrunner.targets import SshTarget
from kkrunner import FileSpec
import os
from kkrunner.execution import MpiSpec
import sys
from kkrunner.backends.config import BackendConfig
from kkrunner.files import FileMapping
from kkrunner.targets import LocalTarget
from kkrunner.files.manifest import FileEntry, FileManifest
from tests._helpers import project_request
from kkrunner.files.availability import materialize_inputs
"""A target request is complete, serializable and never mutates ExecutionSpec."""

from tests._helpers import ordinary_outputs
from tests._helpers import execution_configuration, configured_run

from ._helpers import mapped_file_session
import kkrunner.client.file_session as file_session_module
import asyncio
import io
import json
from pathlib import Path

import pytest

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
        directory, mapping,
    )
    return project_request(spec, directory, files, selected={entry.remote_path: entry for entry in selected_entries}, **options)


def test_remote_request_maps_only_selected_inputs_and_protects_declarations(tmp_path, monkeypatch):
    source = tmp_path / "output.dat"
    with source.open("wb") as stream:
        stream.write(b"before submission")
        spec = ExecutionSpec.from_declarations(
            ("program", "input.dat", "restart.dat", "unmapped.dat"),
            mpi_argv=("parallel", str(tmp_path / "input.dat")),
            mpi=16, mpi_uses_stdin=False,
            directory=tmp_path, input_file="input.dat",
            input_files=("*.dat", FileSpec("absent.dat", optional=True),
                         FileSpec("absent[1]", kind="directory", optional=True)), output_file=stream,
            cache_files=("restart*", FileSpec("cache[1]", kind="directory")),
        )
        for selection in ((), ("input.dat", "restart.dat")):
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
        assert source.read_bytes() == b""
        stream.flush()
        assert source.read_bytes() == b"before submission"
    from kkrunner.files.paths import file_path
    from types import SimpleNamespace

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    named = SimpleNamespace(name="output.dat")
    assert file_path(named, tmp_path, required=True) == str(source)
    named.name = "~/output.dat"
    assert file_path(named, tmp_path) == str(tmp_path / "~/output.dat")
    assert file_path(named.name, tmp_path) == str(tmp_path / "home/output.dat")
    assert file_path(Path("subdir/result.dat"), tmp_path) == str(tmp_path / "subdir/result.dat")
    assert file_path(None, tmp_path, required=True) is None
    assert file_path(object(), tmp_path) is None
    with pytest.raises(ValueError, match="named file"):
        file_path(object(), tmp_path, required=True)


def test_file_declaration_metadata_agrees_with_manifest(tmp_path):
    from kkrunner.files import FileManifest, FileSpec

    spec = ExecutionSpec.from_declarations(
        ("true",),
        directory=tmp_path,
        input_files=("input", FileSpec("other", optional=True), FileSpec("other", optional=True),
                     FileSpec("stdin", optional=True, write=True),
                     FileSpec("data", kind="directory", optional=True), None),
        output_files=("stdout", "stderr", "log", FileSpec("tree", kind="directory", collect=False),
                      FileSpec("cache[1]", collect=False), None),
        cache_files=(FileSpec("cache", optional=True), "required-cache", FileSpec("cache[1]", kind="pattern"), None),
        input_file="input",
        stdin=FileSpec("stdin", optional=True),
        output_file="stdout",
        error_file="stderr",
    )
    manifest = spec.files
    assert len({FileSpec("data"), FileSpec("data"), FileSpec("data", optional=True),
                FileSpec("data", kind="directory"), FileSpec("data", collect=False), "data"}) == 5
    with pytest.raises(TypeError, match="collect"):
        FileSpec("data", collect=0)
    with pytest.raises(TypeError):
        FileSpec(lambda parameters: "input")
    assert [Path(entry.local_path).name for entry in manifest.inputs] == ["input", "stdin", "other", "data"]
    assert [entry.optional for entry in manifest.inputs] == [False, False, True, True]
    assert manifest.inputs[-1].kind == "tree"
    assert manifest.input is manifest.inputs[0] and manifest.stdin is manifest.inputs[1]
    assert manifest.stdin.write
    assert [Path(entry.local_path).name for entry in manifest.outputs.entries] == ["stdout", "stderr", "log"]
    result, = ordinary_outputs(manifest.outputs)
    assert result.kind == "file" and result.local_path == str(tmp_path / "log")
    tree, literal = manifest.outputs.uncollected
    assert tree.kind == "tree" and literal.kind == "file"
    assert literal.local_path == manifest.outputs.caches[-1].local_path and manifest.outputs.caches[-1].kind == "pattern"
    assert [entry.optional for entry in manifest.outputs.caches] == [True, False, False]
    with (tmp_path / "input").open("w+") as handle:
        files = FileManifest.from_declarations(directory=tmp_path, input_file=handle, stdin=handle)
        assert files.input is files.stdin and files.input.write
        request = local_execution_request(ExecutionSpec.from_declarations(
            ("unused",), directory=tmp_path, input_files=(handle,)))
        assert request["protected_declarations"] == [[str(tmp_path / "input"), "file"]]


@pytest.mark.parametrize("form", ["string", "path", "iterator"])
def test_command_and_file_declarations_are_normalized_once(tmp_path, form):
    from kkrunner.backends.support.messages import validate_request

    cache = FileSpec("cache.bin", optional=True)
    mpi_config = ("mpiexec", "-n", "4") if form == "iterator" else 8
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
        argv, mpi_argv=mpi, mpi=mpi_config, directory=tmp_path,
        input_files=inputs, output_files=outputs, cache_files=caches,
        input_file=FileSpec("primary.in", write=True), output_file=Path("stdout"),
    )
    extra = ("argument",) if form == "iterator" else ()
    assert spec.argv == ("program with spaces", *extra)
    assert spec.mpi_argv == ("mpi-program", *extra)
    assert spec.mpi == MpiSpec.from_value(mpi_config)
    assert spec.files.input.write
    assert [(Path(e.local_path).name, e.kind) for e in spec.files.inputs] == [
        ("primary.in", "file"), ("input.dat", "file"),
        *([("tree", "tree")] if form == "iterator" else []),
    ]
    assert Path(spec.files.outputs.stdout.local_path).name == "stdout"
    assert [Path(e.local_path).name for e in ordinary_outputs(spec.files.outputs)] == ["result.dat"]
    assert Path(spec.files.outputs.caches[0].local_path).name == str(cache)
    assert spec.files.outputs.caches[0].optional
    builders = (local_execution_request, mapped_request) if form == "iterator" else (
        (local_execution_request,) if form == "string" else (mapped_request,))
    for build in builders:
        request = build(spec)
        assert request["argv"] == list(spec.argv) and request["mpi_argv"] == list(spec.mpi_argv)
        before = json.loads(json.dumps(request))
        assert validate_request(request) is None and request == before
        if form == "iterator":
            assert request["mpi"]["launcher"] == list(mpi_config)
            with pytest.raises(ValueError, match="must be required"):
                validate_request(dict(request, mpi=dict(request["mpi"], required=False)))
            request["mpi"]["launcher"].append("extra")
            assert spec.mpi.launcher == mpi_config


@pytest.mark.parametrize("backend, invalid", [
    ("direct", "path"), ("supervised", "detachment"), ("psij", "mpi_stdin"), ("slurm", "path"),
    *(("direct", ("protected_declarations", pair, diagnostic)) for pair, diagnostic in (
        *(([path, "file"], "canonical absolute paths") for path in (None, "", 3, "relative", "/work/../file")),
        (["/work/file", "invalid"], "kind or pair"), (["/work/file"], "kind or pair"), ("/work/file", "kind or pair"),
      )),
    ("direct", ("output_declarations", ["/work/file", "invalid"], "kind or pair")),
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
    if isinstance(invalid, tuple):
        field, pair, diagnostic = invalid
        request.setdefault(field, []).append(pair)
    elif invalid == "path":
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


@pytest.mark.parametrize("field", ["stdin", "output_file", "error_file"])
@pytest.mark.parametrize("factory", [io.StringIO, io.BytesIO, lambda: 3])
def test_named_file_validation_distinguishes_live_local_and_remote_streams(tmp_path, field, factory):
    from kkrunner.runs.records import RunRecord
    from kkrunner.backends.contracts import SubmissionNotStarted

    stale = tmp_path / "stale"
    stale.write_text("previous result")

    def make_spec():
        options = dict(output_file="out", error_file="err")
        options[field] = factory()
        return ExecutionSpec.from_declarations(
            (sys.executable, "-c", "from pathlib import Path; Path('launched').touch()"),
            directory=tmp_path, output_files=(stale,), **options)

    spec = make_spec()
    record = RunRecord.new(target=LocalTarget(), files=spec.files, directory=tmp_path)
    file_session_module.prepare_submission(record, spec=spec, sync=False)
    with pytest.raises(ValueError, match="named file"):
        local_execution_request(spec)
    with pytest.raises(ValueError, match="Remote execution requires named files"):
        configured_run(execution_configuration("direct", target=SshTarget("cluster")), spec)
    if factory is io.BytesIO:
        for operation in (("run", "submit") if field == "stdin" else ("run",) if field == "output_file" else ("submit",)):
            run = configured_run(execution_configuration("direct"), make_spec(), detached=True)
            message = ("Detached stdin requires a file descriptor" if field == "stdin"
                       else "Detached output requires a named file with a file descriptor")
            with pytest.raises(SubmissionNotStarted, match=message):
                getattr(run, operation)()
            assert run.backend_id is None and not (tmp_path / "launched").exists()
            assert stale.read_text() == "previous result"


@pytest.mark.parametrize("mode", ["overlap", "reverse", "named", "missing_named", "missing_optional"])
def test_input_materialization_keeps_members_and_shared_roles(tmp_path, monkeypatch, mode):
    from dataclasses import asdict

    first, second = tmp_path / "part-a[1].dat", tmp_path / "part-b.dat"
    overlap = mode in ("overlap", "reverse")
    present = overlap or mode == "named"
    named = mode in ("named", "missing_named")
    if present:
        first.write_text("input")
    if overlap:
        second.write_text("input")
    declarations = (FileSpec("part-*.dat", kind="pattern", optional=True), "part-a*.dat",
                    FileSpec(first, kind="file", write=True), "missing-*", FileSpec("missing.dat", optional=True))
    options = dict(input_files=declarations[::-1] if mode == "reverse" else declarations) if overlap else dict(
        input_file=FileSpec(first, write=True) if named else None,
        stdin=FileSpec(first, optional=True) if named else None,
        input_files=(FileSpec(first, kind="file", optional=not named),))
    spec = ExecutionSpec.from_declarations(("program",), directory=tmp_path, **options)
    _, session = mapped_file_session(execution_configuration(target=LocalTarget()), spec)
    calls, original = [], os.lstat

    def observe(path, *args, **kwargs):
        if os.fspath(path) in (str(first), str(second)):
            calls.append(os.fspath(path))
        return original(path, *args, **kwargs)

    if overlap:
        def materialize(*args, **kwargs):
            with monkeypatch.context() as patch:
                patch.setattr(os, "lstat", observe)
                plan, input_targets, observed = materialize_inputs(*args, **kwargs)
            assert tuple(plan) == input_targets and sorted(calls) == sorted(plan) == sorted(observed) == sorted(map(str, (first, second)))
            return plan, input_targets, observed
        monkeypatch.setattr(file_session_module, "materialize_inputs", materialize)
    request, files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    assert files.input_declarations is None
    assert request["stdin"] == files.input_path == files.stdin_path == (str(first) if named else None)
    if present:
        member = next(entry for entry in files.inputs if entry.local_path == str(first))
        assert member.write and not member.optional and not member.is_pattern() and member.version is not None
        if named:
            assert files.input is files.stdin is member
        if overlap:
            assert len(files.inputs) == 2 and next(entry for entry in files.inputs if entry.local_path == str(second)).optional
    else:
        assert not files.inputs and files.input is files.stdin is None
    encoded = asdict(files)
    assert "input" not in encoded and "stdin" not in encoded
    assert FileManifest.from_dict(json.loads(json.dumps(encoded, default=str))) == files


def test_literal_and_pattern_cleanup_and_discovery_keep_distinct_roles(tmp_path, monkeypatch):
    from kkrunner.files.availability import prepare_target_outputs, discover_result_files

    roles = ("literal", "both", "stdout", "input")
    paths = {role: tmp_path / f"{role}[1].log" for role in roles}
    members = {role: tmp_path / f"{role}1.log" for role in roles}
    for path in (*paths.values(), *members.values()):
        path.write_text("stale")
    spec = ExecutionSpec.from_declarations(("true",), directory=tmp_path,
        input_file=paths["input"], output_file=paths["stdout"],
        output_files=(*(FileSpec(paths[role]) for role in ("literal", "both", "stdout")),
                      *(FileSpec(paths[role], kind="pattern") for role in ("both", "stdout", "input"))))
    request = local_execution_request(spec)
    assert set(map(tuple, request["output_declarations"])) == {
        *((str(paths[role]), "file") for role in ("literal", "both")),
        *((str(paths[role]), "pattern") for role in ("both", "stdout", "input")),
    }

    protected = ("input.dat", "cache.dat", "restart-1.pot", "inputs[1]/data.dat")
    stale = ("output.dat", "result-2.dat", "result-1.pot", "missing1.dat", "stdin1.dat")
    for name in (*protected, *stale, "outside/original.bin"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    missing, stdin = tmp_path / "missing[1].dat", tmp_path / "stdin[1].dat"
    link = tmp_path / "result-link.dat"
    link.symlink_to(tmp_path / "outside/original.bin")
    request["stdin"] = str(stdin)
    request["protected_declarations"].extend([
        *([str(tmp_path / name), "file"] for name in (*protected[:2], missing.name)),
        [str(tmp_path / "restart-*.pot"), "pattern"], [str(tmp_path / "inputs[1]"), "tree"],
    ])
    request["output_declarations"].extend([str(tmp_path / name), "pattern"] for name in ("**/*.dat", "result-*", "*.pot"))
    source, old, tree = (tmp_path / name for name in ("input.dat", "output.dat", "results[1]"))
    tree.mkdir()
    def reject(protected, selected, message, error=ValueError, **fields):
        with pytest.raises(error, match=message):
            prepare_target_outputs(dict(request, protected_declarations=protected,
                output_declarations=[[str(old), "file"], *selected], **fields))
        assert old.read_text() == old.name and source.read_text() == source.name and tree.is_dir()

    exact = [[str(source), "file"]]
    alias = tmp_path / "alias.out"
    alias.hardlink_to(source)
    reject(exact, [[str(alias), "file"]], "conflicts with input/cache")
    reject([[str(tmp_path / "input*.dat"), "pattern"]] * 2, [[str(alias), "file"]], "conflicts with input/cache")
    alias.unlink()
    alias.symlink_to(source)
    reject(exact, [[str(alias), "file"]], "conflicts with input/cache")
    assert alias.read_text() == source.name
    alias.unlink()
    descendant = tree / "missing"
    for kind in ("file", "tree"):
        reject([[str(descendant), kind]], [[str(tree), "tree"]], "Directory output contains input/cache")
    reject([[str(descendant), "tree"]], [], "Output stream conflicts", output_file=str(descendant / "child"))
    descendant.symlink_to(source)
    alias.symlink_to(tree, target_is_directory=True)
    reject([[str(alias / descendant.name), "file"]], [[str(tree), "tree"]], "Directory output contains input/cache")
    assert descendant.is_symlink() and descendant.read_text() == source.name
    reject([], [[str(alias), "tree"]], "symbolic link")
    alias.unlink()
    descendant.unlink()
    tree.rmdir()
    for directory in (str(tmp_path), "//" + str(tmp_path).lstrip("/")):
        # Keep the independent protected tree present for the unchanged-state assertion.
        tree.mkdir(exist_ok=True)
        reject([], [[directory, "tree"]], "working directory")
    stat = os.stat
    def inaccessible(path, *args, **kwargs):
        if os.fspath(path) == str(source):
            raise PermissionError("cannot inspect input")
        return stat(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(os, "stat", inaccessible)
        with pytest.raises(PermissionError, match="cannot inspect input"):
            prepare_target_outputs(dict(request, protected_declarations=exact, output_declarations=[[str(old), "file"]]))
    assert old.read_text() == old.name and source.read_text() == source.name
    tree.rmdir()
    for path in (tmp_path / "input.dat", tmp_path / "restart-1.pot", missing, stdin):
        with pytest.raises(ValueError, match="conflicts with input/cache"):
            prepare_target_outputs(dict(request, output_file=str(path)))
    for path in (missing, tmp_path / "input.dat", tmp_path / protected[-1]):
        with pytest.raises(ValueError, match="conflicts with input/cache"):
            prepare_target_outputs(dict(request, output_declarations=[*request["output_declarations"],
                [str(tmp_path / "output.dat"), "file"], [str(path), "file"]]))
    assert all((tmp_path / name).read_text() == name for name in (*protected, *stale))
    assert not missing.exists() and not stdin.exists()
    missing.write_text("primary")
    stdin.write_text("stdin")
    prepare_target_outputs(request)
    assert not link.is_symlink() and (tmp_path / "outside/original.bin").read_text() == "outside/original.bin"
    assert all((tmp_path / name).read_text() == name for name in protected)
    assert not any((tmp_path / name).exists() for name in stale)
    assert missing.read_text() == "primary" and stdin.read_text() == "stdin"
    assert {role for role, path in paths.items() if path.exists()} == {"input", "stdout"}
    assert {role for role, path in members.items() if path.exists()} == {"literal"}
    assert all(path.read_text() == "stale" for path in (paths["input"], paths["stdout"], members["literal"]))

    # Restore the selected results, except the pattern sharing the named stream's spelling.
    ordinary = {paths["literal"], paths["both"], members["both"], members["input"]}
    for path in ordinary:
        path.write_text("output")
    for present in (False, True):
        if present:
            members["stdout"].write_text("output")
            ordinary.add(members["stdout"])
        found, _ = discover_result_files(spec.files)
        outputs = found.outputs
        assert outputs.stdout.availability_state == "available"
        assert {Path(entry.local_path) for entry in ordinary_outputs(outputs)} == ordinary
        assert outputs.availability_state == ("available" if present else "failed")
        if present:
            assert not outputs.failed_declarations
        else:
            failed, = outputs.failed_declarations
            assert failed.local_path == str(paths["stdout"]) and failed.kind == "pattern"
            assert failed.availability_state == "failed"
            assert outputs.first_failed_file is failed
            assert outputs.availability_message == failed.availability_message


@pytest.mark.parametrize("argv, options, error, message", [
    *((("unused",), {"output_file": "standard.out", "error_file": "standard.err"} | declarations, ValueError, diagnostic)
      for declarations, diagnostic in (
            *((declarations, "Duplicate file declaration") for declarations in (
                {"cache_files": ("same.cache", "./same.cache")},
                {"input_files": ("same.pot",), "cache_files": ("same.pot",)},
                {"output_files": ("same.dat",), "cache_files": ("same.dat",)},
                {"input_files": ("same.dat",), "output_files": ("same.dat",)},
                {"cache_files": ("standard.out",)},
                {"output_files": (FileSpec("cache[1]", collect=False),), "cache_files": (FileSpec("cache[1]"),)},
                *({"stdin": FileSpec("shared.dat", write=role == "output_file"), role: value}
                  for role, value in (
                    ("output_file", "shared.dat"), ("error_file", "shared.dat"),
                    ("output_files", ("shared.dat",)), ("cache_files", ("shared.dat",)))),
            )),
            *((declarations, "cannot be declared optional|Conflicting optionality") for declarations in (
                {"input_file": FileSpec("main.inp", optional=True)},
                {"input_file": "main.inp", "input_files": (FileSpec("main.inp", optional=True),)},
                {"input_files": ("main.inp", FileSpec("main.inp", optional=True))},
                {"input_files": (FileSpec("main.inp", optional=True), "main.inp")},
            )),
            *(({role: (FileSpec("same"), FileSpec("same", kind="directory"))},
               "Duplicate file declaration|Conflicting file kinds") for role in ("input_files", "output_files", "cache_files")),
            ({"output_file": "same", "output_files": (FileSpec("same", kind="directory"),)}, "output stream collision"),
            ({"output_files": (FileSpec("cache[1]", collect=False),), "stdin": "cache[1]"}, "input/output collision"),
      )),
    *((argv, {"mpi_argv": mpi}, error, None) for argv, mpi, error in (
        (None, None, ValueError), ((), None, ValueError), (("",), None, ValueError),
        (("true",), (), ValueError), (("true",), ("",), ValueError),
        ((b"program",), None, TypeError), (("program",), (b"mpi",), TypeError),
    )),
    (("true",), {"mapping": {"local_root": "/local"}}, TypeError, "mapping"),
    *((("true",), {name: "unsupported"}, ValueError, f"Invalid {name} file synchronization policy")
      for name in ("input_sync", "output_sync")),
    *((("true",), {role: (value,) if role.endswith("files") else value}, ValueError, message)
      for role, value, message in (
        ("input_file", io.BytesIO(), "named file"), ("input_file", object(), "named file"),
        ("input_file", 1, "named file"),
        *((role, value, "named file") for role in ("input_files", "output_files", "cache_files")
          for value in (object(), 1)),
        *((role, FileSpec("*.dat", kind="pattern"), "named file role")
          for role in ("input_file", "stdin", "output_file", "error_file")),
        *((role, FileSpec("directory", kind="directory"), "stream must declare a file")
          for role in ("stdin", "output_file", "error_file")),
        *((role, FileSpec("uncollected", collect=False), "collect=False")
          for role in ("input_files", "cache_files", "output_file", "error_file")),
    )),
])
def test_invalid_execution_declarations(tmp_path, argv, options, error, message):
    with pytest.raises(error, match=message):
        ExecutionSpec.from_declarations(argv, directory=tmp_path, **options)
