"""Contracts shared by local project and PSI/J file discovery."""

from kkrunner.files import availability
from dataclasses import replace
from pathlib import Path

from tests._helpers import named_outputs, ordinary_outputs

import pytest
from kkrunner.files import OutputFiles


from kkrunner.files.manifest import FileEntry, FileManifest


@pytest.mark.parametrize("route", ["discovery", "fresh", "frozen"])
def test_local_discovery_and_capture_keep_uncollected_output_outside_results(tmp_path, monkeypatch, route):
    from ._helpers import collect_fixture, file_fixture
    from kkrunner.targets import LocalTarget

    stream, output, literal, ignored, cache, skipped = (tmp_path / name for name in
        ("stdout[1].log", "out[1].dat", "result[1].dat", "ignored", "cache", "skipped.dat"))
    for path in (stream, output, literal, ignored, cache, skipped, tmp_path / "result1.dat", tmp_path / "stdout1.log"):
        path.write_text(path.name)
    directory = tmp_path / "tree"
    directory.mkdir()
    (directory / "later.dat").write_text("unselected")
    source = tmp_path / "source"
    source.write_text("input")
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
    input_tree = tmp_path / "input-tree"
    input_tree.mkdir()
    (input_tree / "member").write_text("input member")
    named = FileEntry(stream)
    files = FileManifest(input_declarations=(FileEntry(source), FileEntry(primary), FileEntry(input_tree, kind="tree")), outputs=named_outputs(
        (FileEntry(tmp_path / "out*.dat", kind="pattern"),
         FileEntry(tmp_path / "out-protected*.dat", kind="pattern"),
         FileEntry(skipped, availability_state="skipped"), FileEntry(literal), FileEntry(directory, kind="directory")),
        uncollected=(FileEntry(ignored), FileEntry(scratch)),
        caches=(FileEntry(cache), FileEntry(tmp_path / "out-protected-cache-link*.dat", kind="pattern")),
        stdout=named, stderr=named))
    from kkrunner.files import versions
    from kkrunner.client import file_session
    original = file_session.discover_members

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        (tmp_path / "out1.dat").write_text("appeared after discovery")
        return result

    if route == "discovery":
        with monkeypatch.context() as patch:
            patch.setattr(file_session, "discover_members", observe)
            patch.setattr(versions, "file_fingerprint", lambda path: pytest.fail(f"Repeated stat: {path}"))
            captured = collect_fixture(file_fixture(LocalTarget(), files), sync=False,
                                       checkpoint=lambda _: pytest.fail("Local collection has no download checkpoint"))
    else:
        from kkrunner.files.availability import capture_local_manifest, materialize_local_manifest
        from kkrunner.files.versions import FileVersion, FileVersionCaptureError

        observed = FileVersion.capture(stream, digest=False)
        materialized = files if route == "fresh" else materialize_local_manifest(files)
        if route == "frozen":
            assert materialized.outputs.stdout.version is None
            (tmp_path / "out1.dat").write_text("appeared after discovery")
        captured = capture_local_manifest(materialized, versions={str(stream): observed})
        assert captured.input_declarations is captured.outputs.declarations is None
        assert {entry.local_path for entry in captured.inputs} == set(map(str, (source, primary, input_tree, input_tree / "member")))
        assert captured.outputs.stdout.version.fingerprint == observed.fingerprint
        assert capture_local_manifest(captured) is captured
        for changes in ({"input_members": (captured.inputs[0],)},
                        {"outputs": OutputFiles(declarations=None, members=(captured.outputs.stdout,))}):
            with pytest.raises(FileVersionCaptureError, match="new manifest without recorded identities"):
                capture_local_manifest(replace(FileManifest(input_declarations=None), **changes))
    assert all(version.is_current(path) for path, version in captured.outputs.versions_by_path().items())
    assert set(map(Path, captured.outputs.versions_by_path())) == {stream, output, literal}
    assert captured.outputs.uncollected == files.outputs.uncollected
    assert {entry.local_path for entry in ordinary_outputs(captured.outputs)
            if entry.availability_state == "available"} == set(map(str, (output, literal, directory)))
    assert not captured.outputs.failed_declarations
    assert {entry.local_path for entry in captured.outputs.caches if entry.kind == "file"} == {str(cache), str(cache_link)}
    assert all(entry.availability_state == "available" for entry in captured.outputs.caches)
    from kkrunner.files.snapshots import matching_file
    assert matching_file(captured, input_alias) is None and matching_file(captured, cache_alias) is None
    assert input_alias.read_text() == "input" and primary.read_text() == "primary" and scratch.read_text() == "scratch"
    if route == "frozen":
        stream.write_text("changed after parsing")
        with pytest.raises(FileVersionCaptureError, match="File identity changed before capture"):
            capture_local_manifest(materialized, versions={str(stream): observed})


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
        failed_declarations=(("output", previous),)))
    skipped = files.with_outputs(files.outputs.publish_results(
        lambda entry: entry.with_availability("available") if entry is literal else entry, pending=("skipped", None)))
    assert skipped.outputs.entries[0].availability_state == "available"
    assert skipped.outputs.entries[1] is published
    failed = files.with_outputs(files.outputs.publish_results(pending=("failed", message)))
    assert failed.outputs.entries[0].availability_message == message
    assert failed.outputs.entries[1] is published
    assert failed.outputs.uncollected == (ignored,)
    assert len(failed.outputs.entries) == 2
    assert failed.outputs.caches == (remote_root,)
    assert failed.outputs.declarations is None
    assert FileEntry(remote_path=root.remote_path, kind="directory") not in tuple(failed.namespace_entries())
    (old_role, old), (role, diagnostic), (remote_role, remote), (cache_role, cache) = failed.outputs.failed_declarations
    assert (old_role, role, remote_role, cache_role) == ("output", "output", "output", "cache")
    assert old is previous and remote is remote_failed
    assert diagnostic == replace(declaration, availability_state="failed",
                                          availability_message=message)
    assert cache == replace(root, availability_state="failed",
                                     availability_message=message)
    assert failed.with_outputs(failed.outputs.publish_results(pending=("failed", "different error"))) is failed
    assert files.outputs.entries[0] is literal
    assert files.outputs.failed_declarations == (("output", previous),)
