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
