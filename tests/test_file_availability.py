"""Contracts shared by local project and PSI/J file discovery."""

import os
from tests._helpers import capture_output_fixture
from kkrunner.files import availability
from dataclasses import replace
from pathlib import Path

from tests._helpers import named_outputs, ordinary_outputs
from tests._helpers import execution_configuration

from ._helpers import mapped_file_session
import pytest
from kkrunner.files import OutputFiles
from kkrunner.files.fingerprints import FileFingerprint
from kkrunner.files.availability import discover_result_files, prepare_target_outputs


def _prepare_outputs(outputs=(), *, patterns=(), protected_paths=(), protected_patterns=(), protected_directories=(), stdout=None, stdin=None):
    """Invoke the single target-side operation used by every backend."""
    return prepare_target_outputs({
        "output_file": None if stdout is None else str(stdout),
        "error_file": None,
        "output_declarations": [[str(p), "file"] for p in outputs] + [[str(p), "pattern"] for p in patterns],
        "protected_declarations": [[str(p), "file"] for p in protected_paths]
        + [[str(p), "pattern"] for p in protected_patterns]
        + [[str(p), "tree"] for p in protected_directories],
        "stdin": None if stdin is None else str(stdin),
    })
from kkrunner.files.manifest import FileEntry, FileManifest


def test_clear_outputs_preserves_exact_and_pattern_protected_files(tmp_path):
    protected = ("input.dat", "cache.dat", "restart-1.pot")
    stale = ("output.dat", "result-2.dat", "result-1.pot", "missing1.dat", "stdin1.dat")
    for name in (*protected, *stale):
        (tmp_path / name).write_text(name)
    stream = tmp_path / "stdout"
    stream.write_text("old stream")
    directory = tmp_path / "inputs[1]"
    directory.mkdir()
    member = directory / "data.dat"
    member.write_text("input")
    missing, stdin = tmp_path / "missing[1].dat", tmp_path / "stdin[1].dat"
    outside = tmp_path / "outside"
    outside.mkdir()
    original, link = outside / "original.bin", tmp_path / "result-link.dat"
    original.write_text("important")
    link.symlink_to(original)
    policy = dict(patterns=(tmp_path / "**" / "*.dat", tmp_path / "result-*", tmp_path / "*.pot"),
                  protected_directories=(directory,),
                  protected_paths=(*(tmp_path / name for name in protected[:2]), missing),
                  protected_patterns=(tmp_path / "restart-*.pot",), stdin=stdin)
    for path in (tmp_path / "input.dat", tmp_path / "restart-1.pot", missing, stdin):
        with pytest.raises(ValueError, match="conflicts with input/cache"):
            _prepare_outputs(stdout=path, **policy)
    for conflicting in (missing, tmp_path / "input.dat", member):
        with pytest.raises(ValueError, match="conflicts with input/cache"):
            _prepare_outputs((tmp_path / "output.dat", conflicting), **policy)
    assert all((tmp_path / name).read_text() == name for name in (*protected, *stale))
    assert not missing.exists() and not stdin.exists()
    missing.write_text("primary")
    stdin.write_text("stdin")
    _prepare_outputs(stdout=stream, **policy)
    assert not link.is_symlink() and original.read_text() == "important"
    assert member.read_text() == "input"
    assert {path.name: path.read_text() for path in tmp_path.iterdir() if path.is_file()} == (
        {name: name for name in protected} | {"stdout": "old stream", missing.name: "primary",
                                              stdin.name: "stdin"})


@pytest.mark.parametrize("kind", ["hardlink", "symlink", "wildcard", "file", "tree", "descendant_alias", "stat_error",
                                  "root", "double_slash", "directory_alias"])
def test_cleanup_rejects_conflicts_before_deleting_any_output(tmp_path, monkeypatch, kind):
    source, stale, output = (tmp_path / name for name in ("source.dat", "old.out", "results[1]"))
    source.write_bytes(b"input")
    stale.write_bytes(b"old result")
    output.mkdir()
    protected, selected = [[str(source), "file"]], [[str(stale), "file"]]
    request = {"directory": str(tmp_path), "protected_declarations": protected, "output_declarations": selected}
    error, message = ValueError, "conflicts with input/cache"
    if kind in ("hardlink", "symlink", "wildcard"):
        alias = tmp_path / "alias.out"
        if kind == "symlink":
            alias.symlink_to(source)
        else:
            os.link(source, alias)
        if kind == "wildcard":
            protected[:] = [[str(tmp_path / "source*.dat"), "pattern"]] * 2
        selected.append([str(alias), "file"])
    elif kind in ("file", "tree", "descendant_alias"):
        descendant = output / "missing"
        if kind == "descendant_alias":
            descendant.symlink_to(source)
            alias = tmp_path / "mount"
            alias.symlink_to(output, target_is_directory=True)
            descendant = alias / descendant.name
        protected[:] = [[str(descendant), "tree" if kind == "tree" else "file"]]
        selected.append([str(output), "tree"])
        message = "Directory output contains input/cache"
    elif kind == "stat_error":
        stat = os.stat
        def inaccessible(path, *args, **kwargs):
            if os.fspath(path) == str(source):
                raise PermissionError("cannot inspect input")
            return stat(path, *args, **kwargs)
        monkeypatch.setattr(os, "stat", inaccessible)
        error, message = PermissionError, "cannot inspect input"
    else:
        protected.clear()
        if kind == "directory_alias":
            alias = tmp_path / "alias"
            alias.symlink_to(output, target_is_directory=True)
            directory, message = str(alias), "symbolic link"
        else:
            directory = str(tmp_path) if kind == "root" else "//" + str(tmp_path).lstrip("/")
            message = "working directory"
        selected.append([directory, "tree"])
    with pytest.raises(error, match=message):
        prepare_target_outputs(request)
    if kind == "tree":
        with pytest.raises(ValueError, match="Output stream conflicts"):
            prepare_target_outputs(dict(request, output_declarations=selected[:1], output_file=str(descendant / "child")))
    assert stale.read_bytes() == b"old result" and source.read_bytes() == b"input" and output.is_dir()
    if kind in ("hardlink", "symlink", "wildcard"):
        assert alias.read_bytes() == b"input"
    if kind == "descendant_alias":
        assert descendant.is_symlink() and descendant.read_bytes() == b"input"


@pytest.mark.parametrize("route", ["discovery", "fresh", "frozen", "changed"])
def test_local_discovery_and_capture_keep_uncollected_output_outside_results(tmp_path, monkeypatch, route):
    from kkrunner.files.availability import snapshot_result_files, capture_local_manifest, materialize_local_manifest
    from kkrunner.files import versions
    from kkrunner.files.versions import FileVersion, FileVersionCaptureError

    stream, output, literal, ignored, cache, skipped = (tmp_path / name for name in
        ("stdout[1].log", "out[1].dat", "result[1].dat", "ignored", "cache", "skipped.dat"))
    for path in (stream, output, literal, ignored, cache, skipped, tmp_path / "result1.dat", tmp_path / "stdout1.log"):
        path.write_text(path.name)
    directory = tmp_path / "tree"
    directory.mkdir()
    (directory / "later.dat").write_text("unselected")
    source = tmp_path / "source"
    source.write_text("input")
    input_tree = tmp_path / "data"
    input_tree.mkdir()
    (input_tree / "member").write_text("input")
    input_alias, cache_alias = tmp_path / "out-protected-input.dat", tmp_path / "out-protected-cache.dat"
    input_alias.symlink_to(source)
    cache_alias.symlink_to(cache)
    cache_source = tmp_path / "cache-source"
    cache_source.write_text("cache")
    cache_link = tmp_path / "out-protected-cache-link.dat"
    cache_link.symlink_to(cache_source)
    primary, scratch = tmp_path / "out-protected-primary.dat", tmp_path / "out-protected-scratch.dat"
    primary.write_text("primary")
    scratch.write_text("scratch")
    named = FileEntry(stream)
    files = FileManifest(input_path=str(source), input_declarations=(
        FileEntry(source), FileEntry(primary), FileEntry(input_tree, kind="tree")), outputs=named_outputs(
        (FileEntry(tmp_path / "out*.dat", kind="pattern"),
         FileEntry(tmp_path / "out-protected*.dat", kind="pattern"),
         FileEntry(skipped, availability_state="skipped"), FileEntry(literal), FileEntry(directory, kind="directory")),
        uncollected=(FileEntry(ignored), FileEntry(scratch)),
        caches=(FileEntry(cache), FileEntry(tmp_path / "out-protected-cache-link*.dat", kind="pattern")),
        stdout=named, stderr=named))
    if route == "discovery":
        discovered, observed = discover_result_files(files)
    else:
        observed = FileVersion.capture(stream, digest=False)
        discovered = files if route == "fresh" else materialize_local_manifest(files)
        if route != "fresh":
            assert discovered.input.version is discovered.outputs.stdout.version is None
        if route == "changed":
            stream.write_text("changed after parsing")
            with pytest.raises(FileVersionCaptureError, match="File identity changed before capture"):
                capture_local_manifest(discovered, versions={str(stream): observed})
            return
        if route == "frozen":
            (tmp_path / "out1.dat").write_text("appeared after discovery")
        with monkeypatch.context() as patch:
            if route == "fresh":
                patch.setattr(versions, "file_fingerprint", lambda path: pytest.fail(f"Repeated stat: {path}"))
            captured = capture_local_manifest(discovered, versions={str(stream): observed})
        assert captured.input_declarations is captured.outputs.declarations is None
        assert {entry.local_path for entry in captured.inputs} == set(map(str, (source, primary, input_tree, input_tree / "member")))
        assert captured.input.version.is_current(source)
        assert captured.outputs.stdout.version.fingerprint == observed.fingerprint
        assert capture_local_manifest(captured) is captured
        for changes in ({"input_members": (captured.input,)},
                        {"outputs": OutputFiles(declarations=None, members=(captured.outputs.stdout,))}):
            with pytest.raises(FileVersionCaptureError, match="new manifest without recorded identities"):
                capture_local_manifest(replace(FileManifest(input_declarations=None), **changes))
        discovered = captured
    assert {entry.local_path for entry in ordinary_outputs(discovered.outputs)
            if entry.availability_state == "available"} == set(map(str, (output, literal, directory)))
    assert discovered.outputs.uncollected[0].availability_state == "pending"
    assert discovered.outputs.caches[0].availability_state == "available"
    assert not discovered.outputs.failed_declarations
    assert {entry.local_path for entry in discovered.outputs.caches if entry.kind == "file"} == {str(cache), str(cache_link)}
    from kkrunner.files.snapshots import matching_file
    assert matching_file(discovered, input_alias) is None
    assert matching_file(discovered, cache_alias) is None
    assert input_alias.read_text() == "input" and primary.read_text() == "primary" and scratch.read_text() == "scratch"
    if route == "discovery":
        (tmp_path / "out1.dat").write_text("appeared after discovery")
        with monkeypatch.context() as patch:
            patch.setattr(versions, "file_fingerprint", lambda path: pytest.fail(f"Repeated stat: {path}"))
            captured = snapshot_result_files(discovered, sync=False, observed=observed)
    assert captured.outputs.captured_at is not None
    assert all(version.is_current(path) for path, version in captured.outputs.versions_by_path().items())
    assert set(map(Path, captured.outputs.versions_by_path())) == {stream, output, literal}
    assert captured.outputs.uncollected == files.outputs.uncollected


@pytest.mark.parametrize("outcome, phase, code, expected, producer_error, cleanup, collect", [
    ("finished", None, 0, "failed", None, False, True),
    ("finished", None, 1, "skipped", None, False, True),
    ("cancelled", None, None, "skipped", None, False, True),
    ("failed", "execution", None, "skipped", None, False, True),
    ("failed", "output", None, "failed", None, False, True),
    ("finished", None, 0, "failed", "publisher lost", True, False),
    ("finished", None, 0, "failed", "", True, True),
    ("finished", None, 0, "failed", None, True, True),
])
def test_local_stream_discovery_preserves_producer_outcome(tmp_path, monkeypatch,
        outcome, phase, code, expected, producer_error, cleanup, collect):
    from kkrunner.execution import ExecutionStatus, FailurePhase, RunState
    from kkrunner.runs.records import RunRecord
    from kkrunner.runs.processing import finish_files
    from kkrunner.client import file_session

    path = tmp_path / "stdout"
    files = FileManifest(outputs=named_outputs((FileEntry(tmp_path / "optional.out", optional=True),),
        stdout=FileEntry(path, availability_state="pending")))
    status = ExecutionStatus(RunState(outcome), return_code=code,
        failure_phase=None if phase is None else FailurePhase(phase),
        message="not published" if phase == "output" else None, file_error=producer_error)

    def unexpected(*args, **kwargs):
        pytest.fail("A known publication or cleanup failure must not start discovery")

    if phase == "output":
        path.write_text("unpublished")
        monkeypatch.setattr(availability, "discover_members", unexpected)
    record = RunRecord.new(directory=tmp_path, files=files).update_native(status)
    if cleanup and producer_error is None:
        record = replace(record, file_failure_phase=FailurePhase.OUTPUT)
    if cleanup:
        monkeypatch.setattr(file_session, "validate_collection", unexpected)
    close_error = OSError("close failed") if cleanup else None
    finished, error = finish_files(record, close_error=close_error, collect=collect)
    assert finished.files.outputs.stdout.availability_state == expected
    assert (error is not None) == (expected == "failed")
    if phase == "output":
        assert finished.files.outputs.stdout.availability_message == "not published"
        assert ordinary_outputs(finished.files.outputs)[0].availability_state == "skipped"
    if cleanup:
        assert str(error) == finished.file_message == ("close failed" if producer_error is None else producer_error)
        assert finished.file_failure_phase == (FailurePhase.DISCOVERY if producer_error is None else FailurePhase.OUTPUT)
        assert finished.file_state.value == "failed"
        if producer_error is None:
            assert error is close_error


@pytest.mark.parametrize("kind", ["pattern", "tree"])
@pytest.mark.parametrize("message", ["discovery error", ""])
def test_failed_discovery_preserves_members_and_diagnostics(tmp_path, kind, message):
    previous = FileEntry(tmp_path / "old*", kind="pattern", availability_state="failed",
                         availability_message="previous error")
    literal = FileEntry(tmp_path / "result", availability_state="pending")
    published = FileEntry(tmp_path / "published", availability_state="available")
    declaration = FileEntry(tmp_path / "result", kind=kind)
    ignored = FileEntry(tmp_path / "scratch", kind=kind)
    remote_failed = FileEntry(remote_path="/remote/failed*", kind="pattern",
                              availability_state="failed", availability_message="older error")
    root = FileEntry(tmp_path / "cache", "/remote/cache", kind="tree")
    remote_root = FileEntry(remote_path="/remote/retained")
    files = FileManifest(outputs=OutputFiles(
        declarations=(literal, published, declaration, remote_failed), uncollected=(ignored,), caches=(root, remote_root),
        failed_declarations=(previous,), cache_baselines=((root.remote_path, FileFingerprint(1, 2, 0o40755, 0, 0, 0)),
                                                          (remote_root.remote_path, FileFingerprint(1, 2, 0o100644, 0, 0, 0)))))
    skipped = files.with_outputs(files.outputs.publish_results(
        {literal.local_path: {"availability": ("available", None)}}, pending=("skipped", None)))
    assert skipped.outputs.entries[0].availability_state == "available"
    assert skipped.outputs.entries[1] is published
    failed = files.with_outputs(files.outputs.publish_results(pending=("failed", message)))
    assert failed.outputs.entries[0].availability_message == message
    assert failed.outputs.entries[1] is published
    assert failed.outputs.uncollected == (ignored,)
    assert len(failed.outputs.entries) == 2
    assert failed.outputs.caches == (remote_root,)
    assert failed.outputs.declarations is None
    assert discover_result_files(failed)[0] is failed
    assert not failed.outputs.cache_baselines
    assert FileEntry(remote_path=root.remote_path, kind="directory") not in tuple(failed.namespace_entries())
    old, diagnostic, remote, cache = failed.outputs.failed_declarations
    assert old is previous and remote is remote_failed
    assert diagnostic == replace(declaration, availability_state="failed",
                                          availability_message=message)
    assert cache == replace(root, availability_state="failed",
                                     availability_message=message)
    assert failed.with_outputs(failed.outputs.publish_results(pending=("failed", "different error"))) is failed
    assert files.outputs.entries[0] is literal
    assert files.outputs.failed_declarations == (previous,)
