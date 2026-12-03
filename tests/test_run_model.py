from kkrunner import FileSpec
import pytest

from kkrunner.files.manifest import (
    FileEntry,
    FileManifest,
)


def test_pathless_file_is_invalid():
    with pytest.raises(ValueError, match="location"):
        FileEntry()


@pytest.mark.parametrize("kind", ["pattern", "tree"])
def test_unresolved_declarations_cannot_be_available(kind):
    with pytest.raises(ValueError, match="Only concrete file entries"):
        FileEntry("/local/result", kind=kind, availability_state="available")


@pytest.mark.parametrize("name", ("input_sync", "output_sync"))
def test_file_models_reject_unknown_sync_policies(name):
    with pytest.raises(ValueError, match=f"Invalid {name} file synchronization policy"):
        FileManifest.from_declarations(**{name: "unsupported"})


def test_uncollected_and_cache_roles_share_namespace_without_conflating_globs(tmp_path):
    cache = tmp_path / "cache[1]"
    files = FileManifest.from_declarations(
        directory=tmp_path,
        output_files=(FileSpec(cache, collect=False),),
        cache_files=(FileSpec(cache, kind="pattern"),),
    )
    assert [(entry.local_path, entry.kind) for entry in files.outputs.uncollected] == [(str(cache), "file")]
    assert [(entry.local_path, entry.kind) for entry in files.outputs.caches] == [(str(cache), "pattern")]

    with pytest.raises(ValueError, match="Duplicate file declaration: cache"):
        FileManifest.from_declarations(output_files=(FileSpec(cache, collect=False),), cache_files=(FileSpec(cache),))
    with pytest.raises(ValueError, match="input/output collision"):
        FileManifest.from_declarations(output_files=(FileSpec(cache, collect=False),), stdin=cache)


