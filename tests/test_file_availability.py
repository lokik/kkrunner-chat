"""Contracts shared by local project and PSI/J file discovery."""

from kkrunner.files import availability
from dataclasses import replace
from pathlib import Path

from tests._helpers import named_outputs, ordinary_outputs

import pytest
from kkrunner.files import OutputFiles
from kkrunner.files.availability import discover_result_files


from kkrunner.files.manifest import FileEntry, FileManifest


def test_local_discovery_and_capture_keep_uncollected_output_outside_results(tmp_path, monkeypatch):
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
    from kkrunner.files.snapshots import matching_file

    def assert_selection(discovered):
        assert {entry.local_path for entry in ordinary_outputs(discovered.outputs)
                if entry.availability_state == "available"} == set(map(str, (output, literal, directory)))
        assert discovered.outputs.uncollected[0].availability_state == "pending"
        assert discovered.outputs.caches[0].availability_state == "available"
        assert not discovered.outputs.failed_declarations
        assert {entry.local_path for entry in discovered.outputs.caches if entry.kind == "file"} == {str(cache), str(cache_link)}
        assert matching_file(discovered, input_alias) is None
        assert matching_file(discovered, cache_alias) is None
        assert input_alias.read_text() == "input" and primary.read_text() == "primary" and scratch.read_text() == "scratch"

    def assert_capture(captured):
        assert_selection(captured)
        assert captured.outputs.captured_at is not None
        assert all(version.is_current(path) for path, version in captured.outputs.versions_by_path().items())
        assert set(map(Path, captured.outputs.versions_by_path())) == {stream, output, literal}
        assert captured.outputs.uncollected == files.outputs.uncollected

    def no_stat(path):
        pytest.fail(f"Repeated stat: {path}")

    discovered, evidence = discover_result_files(files)
    assert_selection(discovered)
    materialized = materialize_local_manifest(files)
    assert materialized.input.version is materialized.outputs.stdout.version is None
    observed = FileVersion.capture(stream, digest=False)
    with monkeypatch.context() as patch:
        patch.setattr(versions, "file_fingerprint", no_stat)
        fresh = capture_local_manifest(files, versions={str(stream): observed})
    (tmp_path / "out1.dat").write_text("appeared after discovery")
    with monkeypatch.context() as patch:
        patch.setattr(versions, "file_fingerprint", no_stat)
        observed_capture = snapshot_result_files(discovered, sync=False, observed=evidence)
    assert_capture(observed_capture)
    frozen = capture_local_manifest(materialized, versions={str(stream): observed})
    for captured in (fresh, frozen):
        assert_capture(captured)
        assert captured.input_declarations is captured.outputs.declarations is None
        assert {entry.local_path for entry in captured.inputs} == set(map(str, (source, primary, input_tree, input_tree / "member")))
        assert captured.input.version.is_current(source)
        assert captured.outputs.stdout.version.fingerprint == observed.fingerprint
        assert capture_local_manifest(captured) is captured
    for changes in ({"input_members": (fresh.input,)},
                    {"outputs": OutputFiles(declarations=None, members=(fresh.outputs.stdout,))}):
        with pytest.raises(FileVersionCaptureError, match="new manifest without recorded identities"):
            capture_local_manifest(replace(FileManifest(input_declarations=None), **changes))
    stream.write_text("changed after parsing")
    with pytest.raises(FileVersionCaptureError, match="File identity changed before capture"):
        capture_local_manifest(materialized, versions={str(stream): observed})
