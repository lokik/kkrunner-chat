"""Contracts shared by local project and PSI/J artifact discovery."""

from ._helpers import mapped_file_session
import kkrunner.client.file_session as file_session_module
from kkrunner import FilePlan
import pytest
from kkrunner.files import OutputFiles, OutputDeclarations
from kkrunner.files.availability import discover_local_files, prepare_target_outputs


def _prepare_outputs(outputs=(), *, patterns=(), protected_paths=(), protected_patterns=(), stdout=None):
    """Invoke the single target-side operation used by every backend."""
    return prepare_target_outputs({
        "output_file": None if stdout is None else str(stdout),
        "error_file": None,
        "output_declarations": [[str(p), "file"] for p in outputs] + [[str(p), "pattern"] for p in patterns],
        "protected_files": [str(p) for p in protected_paths],
        "protected_patterns": [str(p) for p in protected_patterns],
        "stdin": None, "input_file": None,
    })
from kkrunner.files.manifest import FileEntry, FileManifest


def test_cleanup_without_output_paths_does_not_inspect_protected_files(tmp_path, monkeypatch):
    import glob
    import os

    protected = tmp_path / "input.dat"
    protected.write_text("input")
    realpath = os.path.realpath
    stat = os.stat
    expand = glob.glob

    def unexpected(path, *args, **kwargs):
        if os.fspath(path) == str(protected):
            pytest.fail("No output path to compare against this input")
        return realpath(path, *args, **kwargs)

    def unexpected_stat(path, *args, **kwargs):
        if not isinstance(path, int) and os.fspath(path) == str(protected):
            pytest.fail("No output path to compare against this input")
        return stat(path, *args, **kwargs)

    def unexpected_glob(path, *args, **kwargs):
        if path == str(tmp_path / "*.cache"):
            pytest.fail("No output path to compare against this cache pattern")
        return expand(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os.path, "realpath", unexpected)
        patch.setattr(os, "stat", unexpected_stat)
        patch.setattr(glob, "glob", unexpected_glob)
        _prepare_outputs(protected_paths=(protected,), protected_patterns=(tmp_path / "*.cache",))
    assert protected.read_text() == "input"


def test_discovers_outputs_and_caches_with_independent_pattern_children(tmp_path):
    (tmp_path / "out-a.dat").write_bytes(b"a")
    (tmp_path / "cache-a.pot").write_bytes(b"old")
    manifest = FileManifest(
        outputs=OutputDeclarations((FileEntry(local_path=str(tmp_path / "out-*.dat"), kind="pattern", availability_state="pending"),), caches=(FileEntry(local_path=str(tmp_path / "cache-*.pot"), kind="pattern", availability_state="pending"),)),
    )
    found = discover_local_files(manifest)
    assert len(found.outputs) == len(found.outputs.caches) == 1
    assert found.outputs[0].local_path == str(tmp_path / "out-a.dat")
    assert found.outputs.caches[0].local_path == str(tmp_path / "cache-a.pot")
    assert found.outputs[0].availability_state == found.outputs.caches[0].availability_state == "available"
    assert found.outputs[0].kind == found.outputs.caches[0].kind == "file"
    assert discover_local_files(found) == found


def test_local_discovery_expands_shared_pattern_once(tmp_path, monkeypatch):
    from kkrunner.files import availability

    path = tmp_path / "restart.dat"
    path.write_text("cache data")
    pattern = str(tmp_path / "*.dat")
    entry = FileEntry(pattern, kind="pattern", availability_state="pending")
    files = FileManifest(outputs=OutputDeclarations((entry,), caches=(entry,)),)
    original = availability.discover_members
    calls = []

    def expand(requests, **kwargs):
        calls.append(tuple(requests))
        return original(requests, **kwargs)

    monkeypatch.setattr(availability, "discover_members", expand)
    found = discover_local_files(files)
    assert calls == [((pattern, "pattern"),)]
    assert isinstance(found.outputs, OutputFiles) and not found.outputs.entries
    assert found.outputs.caches[0].availability_state == "available"
    assert len(found.outputs.caches) == 1
    assert found.outputs.caches[0].local_path == str(path)


def test_missing_optional_files_are_skipped_without_creating_them(tmp_path):
    missing = tmp_path / "missing.out"
    files = FileManifest(outputs=OutputDeclarations((FileEntry(local_path=str(missing), optional=True, availability_state="pending"),)))
    found = discover_local_files(files)
    assert found.outputs[0].availability_state == "skipped"
    assert not missing.exists()


def test_local_supervisor_discovery_does_not_override_stream_publication(tmp_path):
    output = tmp_path / "previous.out"
    output.write_bytes(b"stale")
    files = FileManifest(
        outputs=OutputDeclarations((FileEntry(local_path=str(tmp_path / "other.out"), optional=True, availability_state="pending"),), stdout=FileEntry(local_path=str(output), availability_state="pending")),
    )
    from kkrunner.execution import ExecutionStatus, FailurePhase, RunState
    from kkrunner.files.availability import local_manifest

    found = local_manifest(files, ExecutionStatus(
        RunState.FAILED, failure_phase=FailurePhase.OUTPUT, message="not published",
    ))
    assert found.outputs.stdout.availability_state == "failed"
    assert found.outputs.stdout.availability_message == "not published"
    assert found.outputs[0].availability_state == "skipped"


def test_clear_outputs_preserves_inputs_and_cache(tmp_path):

    input_file = tmp_path / "input.dat"
    cache_file = tmp_path / "cache.dat"
    output_file = tmp_path / "output.dat"
    other = tmp_path / "result-2.dat"
    for path in (input_file, cache_file, output_file, other):
        path.write_text("old")
    _prepare_outputs(patterns=(tmp_path / "*.dat",), protected_paths=(input_file, cache_file))
    assert input_file.read_text() == "old"
    assert cache_file.read_text() == "old"
    assert not output_file.exists()
    assert not other.exists()


def test_clear_outputs_preserves_wildcard_cache_matches(tmp_path):

    cache = tmp_path / "restart-1.pot"
    output = tmp_path / "result-1.pot"
    cache.write_bytes(b"restart state")
    output.write_bytes(b"stale result")
    _prepare_outputs(patterns=(tmp_path / "*.pot",), protected_patterns=(tmp_path / "restart-*.pot",))
    assert cache.read_bytes() == b"restart state"
    assert not output.exists()


def test_local_wildcard_discovery_uses_same_glob_semantics_as_transport(tmp_path):
    from kkrunner.files.paths import expand_local_candidates

    hidden = tmp_path / ".hidden"
    hidden.mkdir()
    (hidden / "invisible.dat").write_text("hidden")
    shown = tmp_path / "shown"
    shown.mkdir()
    (shown / "file.dat").write_text("visible")
    declaration = str(tmp_path / "**" / "*.dat")
    assert expand_local_candidates(declaration) == (str(shown / "file.dat"),)
    manifest = FileManifest(outputs=OutputDeclarations((FileEntry(declaration, kind="pattern", availability_state="pending"),)))
    discovered = discover_local_files(manifest)
    assert [entry.local_path for entry in discovered.outputs] == [str(shown / "file.dat")]


def test_cleanup_unlinks_symlink_without_deleting_its_target(tmp_path):

    outside = tmp_path / "outside"
    outside.mkdir()
    original = outside / "original.dat"
    original.write_text("important")
    working = tmp_path / "working"
    working.mkdir()
    link = working / "result.dat"
    link.symlink_to(original)
    _prepare_outputs(patterns=(working / "*.dat",))
    assert not link.is_symlink()
    assert original.read_text() == "important"


def test_protected_output_stream_matches_cache_glob(tmp_path):
    import pytest


    protected = tmp_path / "restart-1.pot"
    protected.write_text("density")
    with pytest.raises(ValueError, match="conflicts with input/cache"):
        _prepare_outputs(protected_patterns=(tmp_path / "restart-*.pot",), stdout=protected)


def test_explicit_output_collision_preserves_protected_file(tmp_path):
    import pytest


    input_path = tmp_path / "input.dat"
    input_path.write_bytes(b"input")
    with pytest.raises(ValueError, match="conflicts with input/cache"):
        _prepare_outputs(protected_paths=(input_path,), stdout=input_path)
    assert input_path.read_bytes() == b"input"


def test_output_pattern_can_skip_protected_files(tmp_path):

    keep = tmp_path / "restart.pot"
    drop = tmp_path / "old.pot"
    keep.write_text("restart")
    drop.write_text("old")
    _prepare_outputs(patterns=(tmp_path / "*.pot",), protected_paths=(keep,))
    _prepare_outputs(patterns=(tmp_path / "*.pot",), protected_paths=(keep,))
    assert keep.read_text() == "restart"
    assert not drop.exists()


def test_protected_output_rejects_symlink_alias(tmp_path):
    import pytest


    source = tmp_path / "source.dat"
    source.write_bytes(b"density")
    alias = tmp_path / "alias.out"
    alias.symlink_to(source)
    with pytest.raises(ValueError, match="conflicts with input/cache"):
        _prepare_outputs((alias,), protected_paths=(source,))
    assert source.read_bytes() == b"density"


def test_protected_output_rejects_hardlink_alias(tmp_path):
    import os

    import pytest


    source = tmp_path / "source.dat"
    source.write_bytes(b"density")
    alias = tmp_path / "alias.out"
    os.link(source, alias)
    with pytest.raises(ValueError, match="conflicts with input/cache"):
        _prepare_outputs((alias,), protected_paths=(source,))
    assert source.read_bytes() == b"density"


def test_collision_expands_protected_wildcard_once_for_multiple_outputs(tmp_path, monkeypatch):
    import os

    import pytest


    protected_file = tmp_path / "restart-1.pot"
    protected_file.write_bytes(b"restart")
    harmless_output = tmp_path / "output-1.dat"
    harmless_output.write_bytes(b"old result")
    alias_output = tmp_path / "output-2.dat"
    os.link(protected_file, alias_output)
    pattern = tmp_path / "restart-*.pot"
    import glob
    real_expand = glob.glob
    expanded = []

    def observe_expand(path, *args, **kwargs):
        expanded.append(os.fspath(path))
        return real_expand(path, *args, **kwargs)

    monkeypatch.setattr(glob, "glob", observe_expand)
    with pytest.raises(ValueError, match="conflicts with input/cache"):
        _prepare_outputs((harmless_output, alias_output), protected_patterns=(pattern, pattern))
    assert expanded == [os.path.abspath(pattern)]
    assert protected_file.read_bytes() == b"restart"



def test_cleanup_preserves_contents_of_protected_directory(tmp_path):
    import pytest

    directory = tmp_path / "inputs"
    directory.mkdir()
    protected = directory / "data.txt"
    protected.write_text("input")
    unrelated = tmp_path / "old.txt"
    unrelated.write_text("old")
    with pytest.raises(ValueError, match="conflicts with input/cache"):
        _prepare_outputs((unrelated, protected), protected_paths=(directory,))
    assert protected.read_text() == "input"
    assert unrelated.read_text() == "old"
    _prepare_outputs(patterns=(tmp_path / "**" / "*.txt",), protected_paths=(directory,))
    assert protected.read_text() == "input"
    assert not unrelated.exists()



def test_directory_output_cannot_remove_declared_input_symlink(tmp_path):
    import pytest

    data = tmp_path / "source.txt"
    data.write_text("source")
    output = tmp_path / "results"
    output.mkdir()
    alias = output / "input.txt"
    alias.symlink_to(data)
    with pytest.raises(ValueError, match="Directory output contains input/cache"):
        prepare_target_outputs({
            "directory": str(tmp_path),
            "protected_files": [str(alias)],
            "output_declarations": [[str(output), "tree"]],
        })
    assert alias.is_symlink()
    assert alias.read_text() == "source"


def test_output_glob_does_not_republish_failed_stdout(tmp_path):
    output = tmp_path / "failed.dat"
    output.write_text("stale")
    result = tmp_path / "result.dat"
    result.write_text("result")
    files = FileManifest(
        outputs=OutputDeclarations((FileEntry(str(tmp_path / "*.dat"), kind="pattern", availability_state="pending"),), stdout=FileEntry(str(output), availability_state="failed",
                         availability_message="not published")),
    )
    found = discover_local_files(files)
    assert found.outputs.stdout == files.outputs.stdout
    assert found.outputs[0].availability_state == "available"
    assert any(entry.local_path == str(result) and entry.availability_state == "available"
               for entry in found.outputs)


def test_captured_pattern_members_are_literal_names(tmp_path):
    from dataclasses import replace
    from kkrunner.files.availability import capture_result_files

    literal = tmp_path / "result[1].dat"
    literal.write_text("literal")
    pattern = str(tmp_path / "result*.dat")
    declared = FileManifest(outputs=OutputDeclarations((FileEntry(pattern, kind="pattern", availability_state="pending"),)))
    discovered = discover_local_files(declared)

    # This later file would match an erroneous second expansion of the
    # already discovered name, but is not part of the discovered result.
    unrelated = tmp_path / "result1.dat"
    unrelated.write_text("unrelated")
    captured = capture_result_files(discovered)
    assert tuple(version.path for version in captured.outputs.versions_by_path().values()) == (literal,)
    assert tuple(captured.outputs.versions_by_path().values())[0].is_current()



def test_published_artifact_cannot_disappear_during_version_capture(tmp_path):
    import pytest
    from kkrunner.files.availability import capture_result_files

    for kind in ("file", "directory"):
        path = tmp_path / "result.dat"
        if kind == "directory":
            path.mkdir()
        else:
            path.write_text("result")
        entry = FileEntry(path, availability_state="available",
                          kind=kind)
        files = FileManifest(outputs=OutputDeclarations((entry,)))
        assert len(capture_result_files(files).outputs.versions_by_path()) == (0 if kind == "directory" else 1)
        if kind == "directory":
            path.rmdir()
        else:
            path.unlink()
        with pytest.raises(OSError):
            capture_result_files(files)


def test_local_input_capture_selects_literal_primary_and_omits_missing_optional(tmp_path, monkeypatch):
    from kkrunner import ExecutionSpec, FileSpec
    from kkrunner.client import ExecutionClient
    from kkrunner.files import availability

    literal = tmp_path / "input[1].dat"
    literal.write_text("selected")
    (tmp_path / "input1.dat").write_text("unselected")

    def unexpected_expansion(path):
        pytest.fail(f"Version capture must not expand {path}")

    monkeypatch.setattr(availability, "discover_members", unexpected_expansion)
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
        directory=tmp_path,
        input_file=literal,
        input_files=(FileSpec(tmp_path / "missing.dat", optional=True),),
    ),
    )
    staging_directory, session = mapped_file_session(ExecutionClient(), spec.file_plan)
    _, staged_files = file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec, sync=False)
    assert tuple(version.path for version in staged_files.inputs.versions) == (literal,)


def test_local_input_capture_uses_same_members_as_durability_barrier(tmp_path, monkeypatch):
    from kkrunner import ExecutionSpec
    from kkrunner.client import ExecutionClient
    from kkrunner.files import availability

    original = tmp_path / "input-first.dat"
    original.write_text("first")
    later = tmp_path / "input-later.dat"
    sync = availability.sync_file_data
    synced = []

    def synchronize(path):
        sync(path)
        synced.append(path)
        later.write_text("not selected during preparation")

    monkeypatch.setattr(availability, "sync_file_data", synchronize)
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(directory=tmp_path, input_file=original, stdin=original, input_files=("input-*.dat",)),
    )
    staging_directory, session = mapped_file_session(ExecutionClient(), spec.file_plan)
    _, staged_files = file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec)
    assert tuple(version.path for version in staged_files.inputs.versions) == (original,)
    assert synced == [str(original)]
    assert later.exists()



def test_primary_input_and_stdin_are_literal_during_output_cleanup(tmp_path):
    for field in ("input_file", "stdin"):
        source = tmp_path / "input[1].dat"
        stale = tmp_path / "input1.dat"
        source.write_text("input")
        stale.write_text("stale")
        prepare_target_outputs({
            "directory": str(tmp_path),
            field: str(source),
            "output_declarations": [[str(tmp_path / "*.dat"), "pattern"]],
        })
        assert source.read_text() == "input"
        assert not stale.exists()



def test_missing_literal_primary_or_stdin_still_protects_its_name(tmp_path):
    import pytest

    for field in ("input_file", "stdin"):
        source = tmp_path / "input[1].dat"
        with pytest.raises(ValueError, match="Output stream conflicts"):
            prepare_target_outputs({
                "directory": str(tmp_path),
                field: str(source),
                "output_file": str(source),
            })
        assert not source.exists()


def test_input_stat_error_does_not_authorize_output_cleanup(tmp_path, monkeypatch):
    import os
    import pytest

    source = tmp_path / "input.dat"
    source.write_text("input")
    output = tmp_path / "old.dat"
    output.write_text("old")
    original_stat = os.stat

    def stat(path, *args, **kwargs):
        if os.fspath(path) == str(source):
            raise PermissionError("cannot inspect input")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat)
    with pytest.raises(PermissionError, match="cannot inspect input"):
        prepare_target_outputs({
            "directory": str(tmp_path),
            "protected_files": [str(source)],
            "output_declarations": [[str(output), "file"]],
        })
    assert output.read_text() == "old"



def test_capture_named_stream_does_not_expand_its_name(tmp_path):
    from kkrunner.files.availability import capture_result_files

    source = tmp_path / "out[1].dat"
    source.write_text("stream")
    (tmp_path / "out1.dat").write_text("unrelated")
    files = FileManifest(outputs=OutputDeclarations(stdout=FileEntry(source, availability_state="pending")))
    captured = capture_result_files(files)
    assert captured.outputs.stdout.availability_state == "available"
    assert isinstance(captured.outputs, OutputFiles) and not captured.outputs.entries
    assert tuple(version.path for version in captured.outputs.versions_by_path().values()) == (source,)
    assert tuple(captured.outputs.versions_by_path().values())[0].is_current()


def test_local_input_capture_treats_primary_and_stdin_as_literal(tmp_path):
    from kkrunner import ExecutionSpec
    from kkrunner.client import ExecutionClient

    source = tmp_path / "input[1].dat"
    source.write_text("input")
    (tmp_path / "input1.dat").write_text("unrelated")
    spec = ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path, input_file=source, stdin=source))
    staging_directory, session = mapped_file_session(ExecutionClient(), spec.file_plan)
    _, staged_files = file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec)
    assert tuple(version.path for version in staged_files.inputs.versions) == (source,)



@pytest.mark.parametrize("remote", [False, True])
def test_output_exclusions_use_literal_directory_identity(tmp_path, remote):
    from pathlib import PurePosixPath

    root = PurePosixPath("/remote") if remote else tmp_path
    def entry(name, **kwargs):
        return FileEntry(local_path=tmp_path / name, remote_path=str(root / name), **kwargs)

    files = FileManifest(
        input_path=tmp_path / "input.dat",
        stdin_path=tmp_path / "stdin.dat",
        inputs=(entry("input.dat"), entry("additional.dat"), entry("stdin.dat")),
        outputs=OutputDeclarations((entry("scratch*.dat", kind="pattern", collect=False), entry("*.dat", kind="pattern")), caches=(entry("cache[1]", kind="tree"),)),
    )
    for name in ("input.dat", "stdin.dat", "additional.dat", "cache[1]",
                 "cache[1]/.hidden/data", "scratch-1.dat"):
        assert files.output_excluded(str(root / name), remote=remote)
    for name in ("cache1/data", "cache[1]-other/data", "result.dat"):
        assert not files.output_excluded(str(root / name), remote=remote)


def test_output_glob_excludes_cache_symlink_by_its_declared_name(tmp_path):
    target = tmp_path / "source.txt"
    target.write_text("cache data")
    link = tmp_path / "cache-link.dat"
    link.symlink_to(target)
    result = tmp_path / "result.dat"
    result.write_text("output data")
    files = FileManifest(
        outputs=OutputDeclarations((FileEntry(tmp_path / "*.dat", kind="pattern"),), caches=(FileEntry(tmp_path / "cache-*.dat", kind="pattern"),)),
    )
    assert files.output_excluded(link)
    assert not files.output_excluded(result)
    found = discover_local_files(files)
    assert {entry.local_path for entry in found.outputs if entry.kind == "file"} == {str(result)}
    assert {entry.local_path for entry in found.outputs.caches if entry.kind == "file"} == {str(link)}

    # A required output glob matching only protected cache files is skipped,
    # not failed and not expanded into output members.
    result.unlink()
    found = discover_local_files(files)
    assert isinstance(found.outputs, OutputFiles) and not found.outputs.entries
    assert {entry.local_path for entry in found.outputs.caches if entry.kind == "file"} == {str(link)}


def test_manifest_entries_include_every_role_without_artifact_filtering(tmp_path):
    stdin = FileEntry(tmp_path / "stdin")
    source = FileEntry(tmp_path / "input")
    stdout = FileEntry(tmp_path / "stdout")
    stderr = FileEntry(tmp_path / "stderr")
    output = FileEntry(tmp_path / "output")
    uncollected = FileEntry(tmp_path / "uncollected", collect=False)
    cache = FileEntry(remote_path="/remote/cache")
    files = FileManifest(
        inputs=(source, stdin), stdin_path=stdin.local_path,
        outputs=OutputDeclarations((output, uncollected), caches=(cache,), stdout=stdout, stderr=stderr),
    )
    assert files.outputs.stream_entries == (stdout, stderr)
    assert tuple(files.namespace_entries()) == (source, stdin, output, uncollected, cache, stdout, stderr)
    assert tuple((role, tuple(entries)) for role, entries in files.outputs.result_groups()) == (
        ("output", (stdout, stderr, output)), ("cache", ()),
    )
    assert not tuple(FileManifest().namespace_entries())


def test_capture_named_stream_with_literal_glob_characters(tmp_path):
    from kkrunner.files.availability import capture_result_files

    stream = tmp_path / "stdout[1].log"
    stream.write_text("literal stream")
    unrelated = tmp_path / "stdout1.log"
    unrelated.write_text("unrelated")
    for availability in ("pending", "available"):
        manifest = FileManifest(outputs=OutputDeclarations(stdout=FileEntry(str(stream), availability_state=availability)))
        captured = capture_result_files(manifest)
        assert captured.outputs.stdout.availability_state == "available"
        assert tuple(version.path for version in captured.outputs.versions_by_path().values()) == (stream,)


def test_merged_stream_availability_with_known_and_unknown_exit(tmp_path):
    from kkrunner.execution import RunState
    from kkrunner.files.availability import local_manifest
    from kkrunner.execution import ExecutionStatus

    path = tmp_path / "combined.log"
    entry = FileEntry(local_path=str(path), availability_state="pending")
    manifest = FileManifest(outputs=OutputDeclarations(stdout=entry, stderr=entry))
    for code, expected in ((None, "skipped"), (0, "failed")):
        result = local_manifest(manifest, ExecutionStatus(RunState.FINISHED, return_code=code))
        assert result.outputs.stdout == result.outputs.stderr
        assert result.outputs.stdout.availability_state == expected
    path.write_text("partial output")
    for code in (None, 0):
        result = local_manifest(manifest, ExecutionStatus(RunState.FINISHED, return_code=code))
        assert result.outputs.stdout == result.outputs.stderr
        assert result.outputs.stdout.availability_state == "available"


def test_repeated_artifact_updates_preserve_published_manifest_and_cache_baseline(tmp_path):
    stream = FileEntry(tmp_path / "out", availability_state="available")
    cache = FileEntry(tmp_path / "cache", "/remote/cache", availability_state="available",
                      remote_baseline=(10, 20))
    output = FileEntry(tmp_path / "output", availability_state="available")
    files = FileManifest(
                         outputs=OutputDeclarations((output,), caches=(cache,), stdout=stream, stderr=stream)).freeze_outputs()
    assert files.settle_pending_files() is files
    assert files.settle_pending_files("irrelevant") is files
    assert files.retry_failed_files() is files
    assert files.publish_results(availability={stream.local_path: ("available", None)}) is files

    updated = files.publish_results(availability={stream.local_path: ("failed", "error")})
    assert updated.outputs.stdout.availability_state == updated.outputs.stderr.availability_state == "failed"
    assert updated.outputs.stdout.availability_message == updated.outputs.stderr.availability_message == "error"
    assert updated.outputs.caches is files.outputs.caches
    assert updated.outputs.entries is files.outputs.entries
    assert updated.outputs.caches[0] is cache
    assert updated.outputs.caches[0].remote_baseline == (10, 20)
    assert files.outputs.stdout.availability_state == "available"


def test_overlapping_local_patterns_preserve_member_owner_and_stream_status(tmp_path, monkeypatch):
    failed = str(tmp_path / "out-failed.dat")
    exact = str(tmp_path / "out-exact.dat")
    outputs = [str(tmp_path / f"out-{i}.dat") for i in range(3)]
    caches = [str(tmp_path / f"cache-{i}.pot") for i in range(3)]
    from pathlib import Path

    protected = str(tmp_path / "out-4.dat")
    for path in (failed, exact, protected, *outputs, *caches):
        Path(path).write_text("data")
    first, second = str(tmp_path / "out-*.dat"), str(tmp_path / "out-[0-9].dat")
    cache_first, cache_second = str(tmp_path / "cache-*.pot"), str(tmp_path / "cache-[0-9].pot")
    manifest = FileManifest(
        inputs=(FileEntry(protected),),
        outputs=OutputDeclarations((FileEntry(first, kind="pattern"), FileEntry(second, kind="pattern"), FileEntry(exact)), caches=(FileEntry(cache_first, kind="pattern"), FileEntry(cache_second, kind="pattern")), stdout=FileEntry(failed, availability_state="failed")),
    )
    from kkrunner.files import paths

    checked = []
    original = paths.local_path_identities

    def observe(path):
        checked.append(str(path))
        return original(path)

    monkeypatch.setattr(paths, "local_path_identities", observe)
    found = discover_local_files(manifest)
    # Each declaration is resolved once, even with overlapping output globs.
    # The protected exact file is also observed once as an output candidate.
    assert sorted(checked) == sorted([
        protected, cache_first, cache_second, failed, exact, protected, *outputs,
    ])
    assert found.outputs.stdout == manifest.outputs.stdout
    assert [entry.local_path for entry in found.outputs] == [exact, *outputs]
    assert all(entry.availability_state == "available" for entry in found.outputs)
    assert all(entry.kind == "file" for entry in found.outputs[1:])
    assert [entry.local_path for entry in found.outputs.caches] == caches
    assert all(entry.availability_state == "available" for entry in found.outputs.caches)
    assert all(entry.kind == "file" for entry in found.outputs.caches)
    assert {entry.local_path for entry in found.outputs[1:]} == set(outputs)
    assert {entry.local_path for entry in found.outputs.caches if entry.kind == "file"} == set(caches)
    assert discover_local_files(found) == found


@pytest.mark.parametrize("exists", [False, True])
def test_local_discovery_keeps_merged_stream_literal(tmp_path, exists):
    stream = tmp_path / "stdout[1].log"
    unrelated = tmp_path / "stdout1.log"
    unrelated.write_text("unrelated")
    if exists:
        stream.write_text("combined output")
    entry = FileEntry(stream, availability_state="pending")
    manifest = FileManifest(outputs=OutputDeclarations(stdout=entry, stderr=entry))
    found = discover_local_files(manifest)
    assert found.outputs.stdout == found.outputs.stderr
    assert found.outputs.stdout.availability_state == ("available" if exists else "failed")
    assert isinstance(found.outputs, OutputFiles) and not found.outputs.entries
    assert unrelated.read_text() == "unrelated"


def test_output_cleanup_without_protected_names_needs_no_alias_resolution(tmp_path, monkeypatch):
    import os

    output = tmp_path / "old.dat"
    output.write_bytes(b"old")
    stream = tmp_path / "stdout"
    realpath = os.path.realpath

    def unexpected(path, *args, **kwargs):
        if os.fspath(path) in (str(output), str(stream)):
            raise AssertionError("No protected identities to compare")
        return realpath(path, *args, **kwargs)

    monkeypatch.setattr(os.path, "realpath", unexpected)
    _prepare_outputs((output,), stdout=stream)
    assert not output.exists()


def test_cleanup_still_protects_missing_declared_input_name(tmp_path):
    import pytest

    missing = tmp_path / "input.dat"
    output = tmp_path / "old.dat"
    output.write_bytes(b"old")
    with pytest.raises(ValueError, match="conflicts with input/cache"):
        _prepare_outputs((output, missing), protected_paths=(missing,))
    assert output.read_bytes() == b"old"


def test_output_exclusion_without_relevant_declarations_needs_no_alias_lookup(tmp_path, monkeypatch):
    from kkrunner.files import paths

    candidate = tmp_path / "result.dat"
    candidate.write_text("result")
    manifest = FileManifest(
        inputs=(FileEntry(remote_path="/remote/input"),),
        outputs=OutputDeclarations((FileEntry(tmp_path / "*.dat", kind="pattern"),), caches=(FileEntry(remote_path="/remote/cache"),)),
    )

    def unexpected(path):
        pytest.fail(f"No local exclusion to compare with {path}")

    monkeypatch.setattr(paths, "local_path_identities", unexpected)
    found = discover_local_files(manifest)
    assert not manifest.output_excluded(candidate)
    assert found.outputs[0].availability_state == "available"
    assert found.outputs[0].local_path == str(candidate)

@pytest.mark.parametrize("required, excluded, expected", [
    (True, False, "failed"),
    (False, False, "skipped"),
    (True, True, "skipped"),
])
def test_local_pattern_without_collectable_members(tmp_path, required, excluded, expected):
    pattern = str(tmp_path / "result-*.dat")
    path = tmp_path / "result-input.dat"
    if excluded:
        path.write_bytes(b"input")
    manifest = FileManifest(
        inputs=(FileEntry(str(path)),) if excluded else (),
        outputs=OutputDeclarations((FileEntry(pattern, kind="pattern", optional=not required, availability_state="pending"),)),
    )
    found = discover_local_files(manifest)
    assert isinstance(found.outputs, OutputFiles) and not found.outputs.entries
    if expected == "failed":
        failed, = found.failed_declarations
        assert failed.availability_state == expected
        assert failed.availability_message is not None
        assert found.first_failed_file is failed
    else:
        assert not found.failed_declarations
    if excluded:
        assert path.read_bytes() == b"input"



@pytest.mark.parametrize("message", [None, "first failure"])
@pytest.mark.parametrize("transfers", [False, True])
def test_collection_reports_first_failed_file(tmp_path, monkeypatch, message, transfers):
    from kkrunner.execution import ExecutionStatus, FailurePhase, RunFileState, RunState
    from kkrunner.runs.processing import collection_fields

    files = FileManifest(outputs=OutputDeclarations((
        FileEntry(tmp_path / "first", availability_state="failed", availability_message=message),
        FileEntry(tmp_path / "second", availability_state="failed", availability_message="later failure"),
    )))
    from kkrunner.runs import RunRecord
    from kkrunner.targets import SshTarget

    record = RunRecord.new(
        directory=tmp_path, files=files,
        target=SshTarget("loopback") if transfers else None,
        remote_directory="/remote" if transfers else None,
    ).update_native(ExecutionStatus(RunState.FINISHED))

    assert files.first_failed_file is files.outputs[0]
    assert files.availability_message == message
    fields = collection_fields(record, file_state=RunFileState.COLLECTING)
    assert fields["files"] is files
    assert fields["file_state"] == RunFileState.FAILED
    assert fields["file_failure_phase"] == (FailurePhase.DOWNLOAD if transfers else FailurePhase.FILES)
    assert fields["file_message"] == (message or "File collection failed")


def test_snapshot_resolved_outputs_captures_only_published_concrete_paths(tmp_path):
    from kkrunner.files.availability import snapshot_result_files

    stream = tmp_path / "stdout[1].log"
    result = tmp_path / "result[1].dat"
    skipped = tmp_path / "result2.dat"
    uncollected = tmp_path / "scratch.dat"
    for path in (stream, result, skipped, uncollected):
        path.write_text(path.name)
    pattern = FileEntry(tmp_path / "result*.dat", kind="pattern", collect=False)
    named = FileEntry(stream, availability_state="available")
    manifest = FileManifest(
        outputs=OutputFiles((
            pattern,
            FileEntry(result, availability_state="available"),
            FileEntry(skipped, availability_state="skipped"),
            FileEntry(uncollected, collect=False),
        ), stdout=named, stderr=named),

    )
    captured = snapshot_result_files(manifest, sync=False)
    assert {version.path for version in captured.outputs.versions_by_path().values()} == {result, stream}
    assert all(version.is_current() for version in captured.outputs.versions_by_path().values())


def test_local_pattern_discovery_keeps_literal_names_matching_other_declarations(tmp_path):
    # A glob declaration can also be the literal name matched by another glob.
    # The expression itself is not a concrete file identity.
    for name in ("first-one.dat", "out-x.dat", "out-[x].dat"):
        (tmp_path / name).write_text(name)
    patterns = ("first*.dat", "out-[x].dat", "out-[[]x].dat")
    manifest = FileManifest(outputs=OutputDeclarations(tuple(FileEntry(tmp_path / name, kind="pattern") for name in patterns)))
    found = discover_local_files(manifest)
    assert all(entry.availability_state == "available" for entry in found.outputs)
    assert not any(entry.is_pattern() for entry in found.outputs)
    assert {entry.local_path for entry in found.outputs} == {
        str(tmp_path / name) for name in ("first-one.dat", "out-x.dat", "out-[x].dat")
    }


def test_overlapping_cleanup_patterns_preserve_explicit_collision_preflight(tmp_path):
    import pytest

    protected = tmp_path / "input.dat"
    stale = tmp_path / "result.dat"
    protected.write_text("input")
    stale.write_text("old output")
    request = {
        "directory": str(tmp_path),
        "protected_files": [str(protected)],
        "output_declarations": [[str(tmp_path / "*.dat"), "pattern"],
                                [str(tmp_path / "result.*"), "pattern"], [str(protected), "file"]],
    }
    with pytest.raises(ValueError, match="Explicit output conflicts"):
        prepare_target_outputs(request)
    assert protected.read_text() == "input"
    assert stale.read_text() == "old output"

    request["output_declarations"].pop()
    prepare_target_outputs(request)
    assert protected.read_text() == "input"
    assert not stale.exists()


@pytest.mark.parametrize("role,field", [("stdout", "output_file"), ("stderr", "error_file")])
def test_manifest_stream_declaration_preserves_literal_required_file_role(tmp_path, role, field):
    from kkrunner import ExecutionSpec, FileSpec

    path = tmp_path / "stream[1].log"
    # Named streams are required regular files, regardless of optionality or
    # kind on a general FileSpec declaration.
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
        directory=tmp_path,
        output_files=(FileSpec(path),),
        **{field: FileSpec(path, optional=True, kind="directory", write=True)},
    ),
    )
    files = FileManifest.from_plan(spec.file_plan)
    entry = getattr(files.outputs, role)
    assert entry == FileEntry(path, availability_state="pending", write=True)
    assert not entry.is_pattern()
    assert not files.outputs


def test_collected_output_entries_preserve_roles_without_deduplicating(tmp_path):
    from kkrunner.files.snapshots import matching_file

    stream = FileEntry(tmp_path / "out")
    duplicate = FileEntry(tmp_path / "out", remote_path="/remote/out")
    remote = FileEntry(remote_path="/remote/only")
    skipped = FileEntry(tmp_path / "ignored", collect=False)
    cache = FileEntry(tmp_path / "cache")
    remote_cache = FileEntry(remote_path="/remote/cache")
    files = FileManifest( outputs=OutputDeclarations((duplicate, remote, skipped), caches=(cache, remote_cache), stdout=stream, stderr=stream),)
    assert files.outputs.stream_entries == (stream, stream)
    assert tuple(files.outputs.collected()) == (stream, stream, duplicate, remote)
    assert tuple((role, tuple(entries)) for role, entries in files.outputs.result_groups()) == (
        ("output", (stream, stream, duplicate)), ("cache", (cache,)),
    )
    assert tuple((role, tuple(entries)) for role, entries in files.outputs.result_groups(remote=True)) == (
        ("output", (duplicate,)), ("cache", ()),
    )
    skipped_files = files.settle_pending_files()
    assert skipped_files.outputs[1:] == (remote, skipped)
    assert skipped_files.outputs.caches[1] is remote_cache
    assert {remote, remote_cache} <= set(files.namespace_entries())
    assert files.output_files == (stream.local_path,)
    assert matching_file(files, stream.local_path) is stream
    assert matching_file(files, skipped.local_path) is None
    assert skipped in files.namespace_entries()


def test_local_discovery_and_capture_keep_uncollected_output_outside_results(tmp_path):
    from kkrunner.files.availability import snapshot_result_files

    stream, output, ignored, cache = (tmp_path / name for name in ("stdout", "out", "ignored", "cache"))
    for path in (stream, output, ignored, cache):
        path.write_text(path.name)
    files = FileManifest(
                         outputs=OutputDeclarations((FileEntry(output), FileEntry(ignored, collect=False)), caches=(FileEntry(cache),), stdout=FileEntry(stream, availability_state="pending")),)
    discovered = discover_local_files(files)
    assert discovered.outputs.stdout.availability_state == "available"
    assert discovered.outputs[0].availability_state == "available"
    assert discovered.outputs[1].availability_state is None
    assert discovered.outputs.caches[0].availability_state == "available"
    assert discover_local_files(discovered) is discovered
    captured = snapshot_result_files(discovered, sync=False)
    assert {version.path for version in captured.outputs.versions_by_path().values()} == {stream, output}
    assert captured.outputs[1] == files.outputs[1]


def test_local_discovery_observes_overlapping_members_once(tmp_path, monkeypatch):
    from kkrunner.files import availability

    stream = tmp_path / "stdout.dat"
    member = tmp_path / "result-one.dat"
    for path in (stream, member):
        path.write_text("result")
    patterns = (tmp_path / "result-*.dat", tmp_path / "*.dat")
    named = FileEntry(stream)
    files = FileManifest(
                         outputs=OutputDeclarations((FileEntry(member), *(FileEntry(path, kind="pattern") for path in patterns)), stdout=named, stderr=named))
    original = availability.os.stat
    calls = []

    def observe(path, *args, **kwargs):
        if str(path) in (str(stream), str(member)):
            calls.append(str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(availability.os, "stat", observe)
    found = discover_local_files(files)
    assert calls == [str(stream), str(member)]
    assert found.availability_state == "available"
    assert {entry.local_path for entry in found.outputs.collected()
            if not entry.is_pattern()} == {str(stream), str(member)}
    # A new discovery is independent; it must observe changes again.
    member.unlink()
    calls.clear()
    found = discover_local_files(files)
    assert calls == [str(stream), str(member)]
    assert found.outputs[0].availability_state == "failed"


def test_manifest_mapping_preserves_roles_and_result_updates_only_change_artifacts(tmp_path):
    from kkrunner.files import FileMapping

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    entry = lambda name, **kwargs: FileEntry(local / name, **kwargs)
    files = FileManifest(input_path=local / "main", inputs=(entry("main"), entry("input"), entry("stdin")), stdin_path=local / "stdin",
                         outputs=OutputDeclarations((entry("output"), entry("scratch", collect=False)), caches=(entry("cache", remote_path=remote / "cache", remote_baseline=(10, 20)),
                                 FileEntry(remote_path=remote / "remote-only", remote_baseline=(30, 40))), stdout=entry("stdout"), stderr=entry("stderr")),)
    mapping = FileMapping(local, remote)
    from kkrunner.runs.model import WorkingDirectory
    from kkrunner.client.file_session import map_submission
    from kkrunner.targets import SshTarget

    _, mapped = map_submission(SshTarget("cluster"), files, WorkingDirectory(str(local)), mapping)
    assert tuple(item.remote_path for item in mapped.namespace_entries()) == tuple(
        item.remote_path if item.local_path is None else str(remote / item.local_path.rsplit("/", 1)[-1])
        for item in files.namespace_entries()
    )
    assert tuple(item.remote_baseline for item in mapped.outputs.caches) == ((10, 20), (30, 40))
    skipped = mapped.settle_pending_files()
    assert skipped.inputs is mapped.inputs
    assert skipped.outputs[1] == mapped.outputs[1]
    assert all(item.availability_state == "skipped" for _, entries in skipped.outputs.result_groups() for item in entries)
    assert skipped.mapping == mapped.mapping
    assert skipped.settle_pending_files() is skipped


def test_pending_concrete_local_results_are_observed_without_expansion(tmp_path):
    literal = tmp_path / "result[1].dat"
    literal.write_text("result")
    (tmp_path / "result1.dat").write_text("unselected")
    directory = tmp_path / "tree"
    directory.mkdir()
    (directory / "later.dat").write_text("unselected")
    files = FileManifest(outputs=OutputDeclarations((
        FileEntry(literal, availability_state="pending"),
        FileEntry(directory, kind="directory", availability_state="pending"),
    )))
    found = discover_local_files(files)
    assert [entry.local_path for entry in found.outputs] == [str(literal), str(directory)]
    assert [entry.availability_state for entry in found.outputs] == ["available", "available"]
    assert discover_local_files(found) == found


def test_local_discovery_checkpoint_precedes_capture_and_survives_restart(tmp_path, monkeypatch):
    from kkrunner.execution import ExecutionStatus, FailurePhase, RunFileState, RunState
    from kkrunner.files import availability
    from kkrunner.runs import RunRecord
    from kkrunner.runs.processing import collect_result_files

    first = tmp_path / "part-first.dat"
    first.write_text("first")
    record = RunRecord.new(
        directory=tmp_path, files=FileManifest(outputs=OutputDeclarations((FileEntry(tmp_path / "part-*.dat", kind="pattern"),))),
    ).update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    assert record.file_state == RunFileState.DISCOVERING
    saved = []
    original = availability.snapshot_result_files

    def publish(**fields):
        saved.append(record.update_files(**fields))

    def interrupt(files, **kwargs):
        assert len(saved) == 1
        assert saved[0].files == files
        assert saved[0].file_state == RunFileState.COLLECTING
        assert files.captured_at is None
        raise OSError("capture interrupted")

    monkeypatch.setattr(availability, "snapshot_result_files", interrupt)
    from kkrunner.support import client_loop
    monkeypatch.setattr(client_loop, "_client_loop",
                        lambda *args, **kwargs: pytest.fail("Local collection must not enter client loop"))
    fields, error = collect_result_files(record, publish_progress=publish)
    assert isinstance(error, OSError)
    assert fields["file_failure_phase"] == FailurePhase.FILES

    (tmp_path / "part-later.dat").write_text("later")
    monkeypatch.setattr(availability, "snapshot_result_files", original)
    monkeypatch.setattr(availability, "local_manifest",
                        lambda *a: pytest.fail("A committed plan must not be rediscovered"))
    fields, error = collect_result_files(saved[0], publish_progress=publish)
    assert error is None
    assert len(saved) == 1
    assert fields["file_state"] == RunFileState.DONE
    assert {version.path for version in fields["files"].outputs.versions_by_path().values()} == {first}


def test_failed_pattern_is_not_hidden_by_literal_member_with_same_name(tmp_path):
    literal = tmp_path / "out-[x].dat"
    literal.write_text("literal")
    files = FileManifest(outputs=OutputDeclarations((
        FileEntry(literal, kind="pattern"),
        FileEntry(tmp_path / "out-[[]x].dat", kind="pattern"),
    )))
    found = discover_local_files(files)
    failed, = found.failed_declarations
    assert failed.is_pattern()
    assert failed.local_path == str(literal)
    assert found.failed_declarations == (failed,)
    member, = found.outputs
    assert member.local_path == str(literal)
    assert member.availability_state == "available"
    assert found.first_failed_file is failed
    assert found.availability_state == "failed"
    assert found.availability_message == failed.availability_message


def test_resolved_directory_root_is_a_concrete_member(tmp_path):
    from dataclasses import replace
    root = tmp_path / "tree"
    root.mkdir()
    (root / "first").write_text("first")
    files = FileManifest(outputs=OutputDeclarations((FileEntry(root, kind="tree"),)))
    resolved = discover_local_files(files)
    directory, = (entry for entry in resolved.outputs if entry.kind == "directory")
    assert directory.local_path == str(root)
    # Even if the root needs to be checked again, it cannot select new files.
    (root / "later").write_text("later")
    pending = resolved.publish_results(availability={directory.local_path: ("pending", None)})
    assert isinstance(pending.outputs, OutputFiles)
    checked = discover_local_files(pending)
    assert checked == resolved



@pytest.mark.parametrize("kind", ["file", "directory"])
def test_remote_cache_discovery_reuses_baselines_and_keeps_disappeared_members(tmp_path, kind):
    from kkrunner.files.availability import record_result_patterns

    local = tmp_path / "local"
    declaration = FileEntry(local, "/remote/cache", kind="tree")
    root = FileEntry(remote_path="/remote/cache", kind="directory", remote_baseline=("directory",))
    existing = FileEntry(remote_path="/remote/cache/kept", remote_baseline=(1, 2))
    disappeared = FileEntry(remote_path="/remote/cache/gone", remote_baseline=(3, 4))
    from kkrunner.files.availability import bind_cache_baselines

    files = FileManifest(outputs=OutputDeclarations(caches=bind_cache_baselines((declaration, root, existing, disappeared))))
    declaration = files.outputs.caches[0]
    assert declaration.remote_baseline == root.remote_baseline
    assert files.outputs.caches == (declaration, existing, disappeared)
    result = record_result_patterns(
        files, [("cache", declaration, [("/remote/cache", "directory"),
                                       ("/remote/cache/kept", kind),
                                       ("/remote/cache/new", "file")])],
        remote_to_local=lambda path: local / path.rsplit("/", 1)[-1],
    )
    by_path = {entry.remote_path: entry for entry in result.outputs.caches}
    assert len(result.outputs.caches) == len(by_path) == 4
    assert by_path[existing.remote_path].local_path == str(local / "kept")
    assert by_path[existing.remote_path].remote_baseline == existing.remote_baseline
    assert by_path[existing.remote_path].kind == kind
    assert by_path[disappeared.remote_path] is disappeared
    assert by_path["/remote/cache/new"].remote_baseline is None
    assert by_path["/remote/cache"].remote_baseline == ("directory",)



@pytest.mark.parametrize("matched", [False, True])
def test_stream_publication_does_not_resolve_same_spelling_pattern(tmp_path, matched):
    from kkrunner.execution import ExecutionStatus, RunState
    from kkrunner.files.availability import local_manifest

    literal = tmp_path / "result[1].dat"
    literal.write_text("stream")
    member = tmp_path / "result1.dat"
    if matched:
        member.write_text("output")
    files = FileManifest(
        outputs=OutputDeclarations((FileEntry(literal, kind="pattern", availability_state="pending"),), stdout=FileEntry(literal, availability_state="pending")),
    )
    found = local_manifest(files, ExecutionStatus(RunState.FINISHED, return_code=0))
    assert found.outputs.stdout.availability_state == "available"
    if matched:
        output, = found.outputs
        assert not found.failed_declarations
        assert output.local_path == str(member)
        assert output.kind == "file"
        assert found.availability_state == "available"
    else:
        assert not found.outputs
        output, = found.failed_declarations
        assert output.kind == "pattern"
        assert output.availability_state == "failed"
        assert found.availability_state == "failed"



def test_exact_cache_baseline_is_consumed_without_expansion(tmp_path):
    from dataclasses import replace
    from kkrunner.files.availability import record_result_patterns

    declaration = FileEntry(tmp_path / "cache.dat", "/remote/cache.dat")
    initial = FileEntry(remote_path=declaration.remote_path, remote_baseline=(1, 2))
    from kkrunner.files.availability import bind_cache_baselines

    bound = replace(declaration, remote_baseline=initial.remote_baseline)
    files = FileManifest(outputs=OutputDeclarations(caches=bind_cache_baselines((declaration, initial))))
    assert files.outputs.caches == (bound,)
    result = record_result_patterns(files, (), remote_to_local=lambda path: tmp_path / "cache.dat")
    assert result.outputs.caches == (bound,)


@pytest.mark.parametrize("kind", ["pattern", "tree"])
def test_failed_expansion_is_not_a_concrete_member_or_retry_candidate(tmp_path, monkeypatch, kind):
    from dataclasses import asdict
    from kkrunner.files import availability

    path = tmp_path / ("result-*.dat" if kind == "pattern" else "tree")
    files = FileManifest(outputs=OutputDeclarations((FileEntry(path, kind=kind),)))
    failed = discover_local_files(files)
    diagnostic, = failed.failed_declarations
    assert diagnostic.kind == kind
    assert diagnostic.local_path == str(path)
    assert diagnostic.availability_state == "failed"
    assert failed.first_failed_file is diagnostic
    assert not failed.outputs
    assert not tuple(failed.namespace_entries())
    assert failed.retry_failed_files() is failed
    assert FileManifest.from_dict(asdict(failed)) == failed
    def unexpected(*args, **kwargs):
        pytest.fail("A failed expansion is not a new discovery request")
    monkeypatch.setattr(availability, "discover_members", unexpected)
    assert discover_local_files(failed) is failed


def test_output_files_reject_unresolved_collectable_declarations(tmp_path):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.availability import discover_local_files

    pattern = FileEntry(tmp_path / "*.dat", kind="pattern", optional=True)
    with pytest.raises(ValueError, match="concrete result manifest"):
        OutputFiles((pattern,))
    uncollected = FileEntry(tmp_path / "*.scratch", kind="pattern", collect=False)
    files = FileManifest(outputs=OutputDeclarations((pattern, uncollected)))
    first = tmp_path / "first.dat"
    first.write_text("first")
    frozen = discover_local_files(files)
    assert isinstance(frozen.outputs, OutputFiles)
    assert uncollected in frozen.outputs
    assert frozen.captured_at is None
    assert {entry.local_path for entry in frozen.outputs if entry.collect} == {str(first)}
    (tmp_path / "later.dat").write_text("later")
    assert discover_local_files(frozen) is frozen
    assert isinstance(frozen.settle_pending_files().outputs, OutputFiles)



def test_cache_observation_is_not_a_literal_pattern_identity(tmp_path):
    from kkrunner.files.availability import bind_cache_baselines

    # A glob spelling can itself be the name of a concrete remote file.
    pattern = FileEntry(tmp_path / "data[1]", "/remote/data[1]", kind="pattern")
    observed = FileEntry(remote_path="/remote/data[1]", remote_baseline=(1, 2))
    assert bind_cache_baselines((pattern, observed)) == (pattern, observed)
    literal = FileEntry(tmp_path / "data[1]", "/remote/data[1]")
    bound, = bind_cache_baselines((literal, observed))
    assert bound.remote_baseline == observed.remote_baseline


def test_raw_cache_signatures_bind_without_temporary_references(tmp_path):
    from kkrunner.files.availability import bind_cache_baselines

    root = FileEntry(tmp_path / "tree", "/remote/tree", kind="tree")
    literal = FileEntry(tmp_path / "cache", "/remote/cache")
    pattern = FileEntry(tmp_path / "data[1]", "/remote/data[1]", kind="pattern")
    retained = FileEntry(remote_path="/remote/gone", remote_baseline=(3, 4))
    old = FileEntry(remote_path="/remote/data[1]", remote_baseline=(1, 2))
    signatures = {root.remote_path: ("directory",), literal.remote_path: (5, 6),
                  pattern.remote_path: (7, 8), "/remote/tree/empty": ("directory",)}
    bound_root, bound_literal, unchanged_pattern, gone, observed, empty = bind_cache_baselines(
        (root, literal, pattern, retained, old), signatures,
    )
    assert bound_root.remote_baseline == ("directory",)
    assert bound_literal.remote_baseline == (5, 6)
    assert unchanged_pattern is pattern
    assert gone is retained
    assert observed == FileEntry(remote_path=pattern.remote_path, remote_baseline=(7, 8))
    assert empty == FileEntry(remote_path="/remote/tree/empty", kind="directory",
                              remote_baseline=("directory",))
    assert signatures[literal.remote_path] == (5, 6)


def test_output_boundary_rejects_unexpanded_caches(tmp_path):
    files = FileManifest(outputs=OutputDeclarations(caches=(FileEntry(tmp_path / "*.cache", kind="pattern"),)))
    with pytest.raises(ValueError, match="concrete result manifest"):
        files.freeze_outputs()
    with pytest.raises(ValueError, match="concrete result manifest"):
        FileManifest(outputs=OutputFiles(caches=files.outputs.caches),)



def test_failed_cache_tree_retains_observed_root_for_cleanup(tmp_path):
    root = FileEntry(tmp_path / "cache", "/remote/cache", kind="tree",
                     remote_baseline=("directory",))
    failed = FileManifest(outputs=OutputDeclarations(caches=(root,))).settle_pending_files("discovery failed")
    assert len(failed.failed_declarations) == 1
    assert failed.outputs.caches == (FileEntry(remote_path="/remote/cache", kind="directory",
                                      remote_baseline=("directory",)),)
    assert tuple(failed.namespace_entries()) == failed.outputs.caches
    assert failed.retry_failed_files() is failed


@pytest.mark.parametrize("role", ("stdout", "stderr"))
def test_output_collection_rejects_uncollected_named_stream(tmp_path, role):
    with pytest.raises(ValueError, match="collect=False"):
        OutputDeclarations(**{role: FileEntry(tmp_path / role, collect=False)})


def test_published_local_streams_share_result_discovery(tmp_path, monkeypatch):
    from kkrunner.execution import ExecutionStatus, RunState
    from kkrunner.files import availability

    stream = tmp_path / "combined.log"
    other = tmp_path / "result.dat"
    stream.write_text("stream")
    other.write_text("result")
    entry = FileEntry(stream, availability_state="pending")
    files = FileManifest(outputs=OutputDeclarations(
        (FileEntry(other, availability_state="pending"),), stdout=entry, stderr=entry,
    ))
    requests = []
    discover = availability.discover_members

    def observe(declarations, **kwargs):
        declarations = list(declarations)
        requests.append(declarations)
        return discover(declarations, **kwargs)

    monkeypatch.setattr(availability, "discover_members", observe)
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    result = availability.local_manifest(files, status)
    assert requests == [[(str(stream), "file"), (str(other), "file")]]
    assert result.outputs.stdout == result.outputs.stderr
    assert result.outputs.stdout.availability_state == "available"
    assert result.outputs[0].availability_state == "available"
    assert availability.local_manifest(result, status) is result
    assert len(requests) == 1


@pytest.mark.parametrize("outcome,phase,code,expected", [
    ("finished", None, 0, "failed"),
    ("finished", None, 1, "skipped"),
    ("cancelled", None, None, "skipped"),
    ("failed", "execution", None, "skipped"),
    ("failed", "output", None, "failed"),
])
def test_local_stream_discovery_preserves_producer_outcome(tmp_path, monkeypatch,
                                                          outcome, phase, code, expected):
    from kkrunner.execution import ExecutionStatus, FailurePhase, RunState
    from kkrunner.files import availability

    path = tmp_path / "stdout"
    files = FileManifest(outputs=OutputDeclarations(stdout=FileEntry(path)))
    status = ExecutionStatus(RunState(outcome), return_code=code,
                             failure_phase=None if phase is None else FailurePhase(phase))
    if phase == "output":
        path.write_text("unpublished")
        monkeypatch.setattr(availability, "discover_members",
                            lambda *a, **k: pytest.fail("Unpublished stream must not be discovered"))
    result = availability.local_manifest(files, status)
    assert result.outputs.stdout.availability_state == expected


def test_result_expansions_keep_root_positions_and_append_new_members(tmp_path):
    root = tmp_path / "tree"
    root.mkdir()
    child = root / "child"
    child.write_text("directory member")
    exact = tmp_path / "exact"
    exact.write_text("literal")
    match = tmp_path / "part-a"
    match.write_text("wildcard member")
    files = FileManifest(outputs=OutputDeclarations((
        FileEntry(tmp_path / "part-*", kind="pattern", optional=True),
        FileEntry(root, kind="tree"),
        FileEntry(exact),
        FileEntry(tmp_path / "part-?", kind="pattern"),
    )))
    result = discover_local_files(files)
    assert [(entry.local_path, entry.kind, entry.optional) for entry in result.outputs] == [
        (str(root), "directory", False),
        (str(exact), "file", False),
        (str(match), "file", False),
        (str(child), "file", False),
    ]
    assert discover_local_files(result) is result


@pytest.mark.parametrize("same_source", [True, False])
def test_required_remote_pattern_promotes_only_its_selected_source(tmp_path, same_source):
    from kkrunner.files.availability import record_result_patterns

    path = tmp_path / "part-a"
    source = "/remote/part-a"
    explicit = FileEntry(path, source if same_source else "/remote/other-a", optional=True)
    pattern = FileEntry(tmp_path / "part-*", "/remote/part-*", kind="pattern")
    files = FileManifest(outputs=OutputDeclarations((explicit, pattern)))
    result = record_result_patterns(
        files, [("output", pattern, [(source, "file")])],
        remote_to_local=lambda _: path,
    )
    selected, = result.outputs
    assert selected.remote_path == explicit.remote_path
    assert selected.optional is not same_source


@pytest.mark.parametrize("kind", ["pattern", "tree"])
def test_failed_discovery_updates_members_and_diagnostics_once(tmp_path, monkeypatch, kind):
    from kkrunner.files import manifest as model

    previous = FileEntry(tmp_path / "old*", kind="pattern", availability_state="failed",
                         availability_message="previous error")
    literal = FileEntry(tmp_path / "result", availability_state="pending")
    published = FileEntry(tmp_path / "published", availability_state="available")
    declaration = FileEntry(tmp_path / "result", kind=kind)
    ignored = FileEntry(tmp_path / "scratch", kind=kind, collect=False)
    remote_failed = FileEntry(remote_path="/remote/failed*", kind="pattern",
                              availability_state="failed", availability_message="older error")
    root = FileEntry(tmp_path / "cache", "/remote/cache", kind="tree",
                     remote_baseline=("directory",))
    remote_root = FileEntry(remote_path="/remote/retained", remote_baseline=(1, 2))
    files = FileManifest(outputs=OutputDeclarations(
        (literal, published, declaration, ignored, remote_failed), (root, remote_root)),
        failed_declarations=(previous,))
    original_replace = model.replace
    updates = []

    def observe_replace(instance, **changes):
        if isinstance(instance, (FileManifest, OutputDeclarations)):
            updates.append(type(instance))
        return original_replace(instance, **changes)

    monkeypatch.setattr(model, "replace", observe_replace)
    failed = files.settle_pending_files("discovery error")
    assert updates == [OutputDeclarations, FileManifest]
    assert failed.outputs[0].availability_message == "discovery error"
    assert failed.outputs[1] is published
    assert failed.outputs[2] is ignored
    assert len(failed.outputs.entries) == 3
    assert failed.outputs.caches[0] == FileEntry(remote_path=root.remote_path, kind="directory",
                                        remote_baseline=root.remote_baseline)
    assert failed.outputs.caches[1] is remote_root
    old, diagnostic, remote, cache = failed.failed_declarations
    assert old is previous and remote is remote_failed
    assert diagnostic == original_replace(declaration, availability_state="failed",
                                          availability_message="discovery error")
    assert cache == original_replace(root, availability_state="failed",
                                     availability_message="discovery error")
    assert failed.settle_pending_files("different error") is failed
    assert updates == [OutputDeclarations, FileManifest]
    assert files.outputs[0] is literal
    assert files.failed_declarations == (previous,)


@pytest.mark.parametrize("message", [None, "", "error"])
def test_settle_pending_files_distinguishes_skip_from_empty_error(tmp_path, message):
    pending = FileEntry(tmp_path / "out")
    published = FileEntry(tmp_path / "published", availability_state="available")
    pattern = FileEntry(tmp_path / "*.dat", kind="pattern")
    files = FileManifest(outputs=OutputDeclarations((pending, published, pattern)))
    settled = files.settle_pending_files(message)
    expected = "skipped" if message is None else "failed"
    assert settled.outputs[0].availability_state == expected
    assert settled.outputs[0].availability_message == message
    assert settled.outputs[1] is published
    if message is None:
        assert settled.outputs[2].availability_state == "skipped"
        assert not settled.failed_declarations
    else:
        assert len(settled.outputs) == 2
        diagnostic, = settled.failed_declarations
        assert diagnostic.availability_state == "failed"
        assert diagnostic.availability_message == message
