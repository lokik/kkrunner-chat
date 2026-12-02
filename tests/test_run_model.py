from kkrunner import ExecutionSpec, FileSpec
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


@pytest.mark.parametrize("declarations, diagnostic", [
    *((declarations, "Duplicate file declaration") for declarations in (
        {"cache_files": ("same.cache", "./same.cache")},
        {"input_files": ("same.pot",), "cache_files": ("same.pot",)},
        {"output_files": ("same.dat",), "cache_files": ("same.dat",)},
        {"input_files": ("same.dat",), "output_files": ("same.dat",)},
        {"cache_files": ("standard.out",)},
        *({"stdin": FileSpec("shared.dat", write=write), role: value}
          for write in (False, True) for role, value in (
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
])
def test_manifest_rejects_conflicting_declarations(tmp_path, declarations, diagnostic):
    defaults = {"output_file": "standard.out", "error_file": "standard.err"}
    with pytest.raises(ValueError, match=diagnostic):
        ExecutionSpec.from_declarations(("unused",), directory=tmp_path, **(defaults | declarations))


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


