from kkrunner import ExecutionSpec, FileSpec
from tests._helpers import named_outputs, ordinary_outputs

from dataclasses import replace

import pytest

from kkrunner.files.manifest import (
    FileEntry,
    FileManifest,
    FileMapping,
    FileSyncPolicy,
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


@pytest.mark.parametrize("declarations", [
    {"cache_files": ("same.cache", "./same.cache")},
    {"input_files": ("same.pot",), "cache_files": ("same.pot",)},
    {"output_files": ("same.dat",), "cache_files": ("same.dat",)},
    {"input_files": ("same.dat",), "output_files": ("same.dat",)},
    {"cache_files": ("standard.out",)},
    *(
        {"stdin": stdin, role: value}
        for stdin in ("shared.dat", FileSpec("shared.dat", write=True))
        for role, value in (
            ("output_file", "shared.dat"), ("error_file", "shared.dat"),
            ("output_files", ("shared.dat",)), ("cache_files", ("shared.dat",)),
        )
    ),
])
def test_manifest_rejects_duplicate_file_roles(tmp_path, declarations):
    defaults = {"output_file": "standard.out", "error_file": "standard.err"}
    with pytest.raises(ValueError, match="Duplicate file declaration"):
        ExecutionSpec.from_declarations(("unused",), directory=tmp_path, **(defaults | declarations))


@pytest.mark.parametrize("case", ["primary-optional", "primary-alias", "optional-first", "required-first"])
def test_input_declarations_cannot_disagree_on_requiredness(tmp_path, case):
    required = tmp_path / "main.inp"
    optional = FileSpec(required, optional=True)
    primary, inputs = {
        "primary-optional": (optional, ()),
        "primary-alias": (required, (optional,)),
        "optional-first": (None, (optional, required)),
        "required-first": (None, (required, optional)),
    }[case]
    with pytest.raises(ValueError, match="cannot be declared optional|Conflicting optionality"):
        ExecutionSpec.from_declarations(
            ("unused",), directory=tmp_path, input_file=primary, input_files=inputs,
        )


@pytest.mark.parametrize("role", ["input_files", "output_files", "cache_files", "output_file"])
def test_file_and_tree_declarations_still_conflict(tmp_path, role):
    tree = FileSpec("same", kind="directory")
    declarations = {"output_file": "same", "output_files": (tree,)} if role == "output_file" else {
        role: (FileSpec("same"), tree)}
    match = "output stream collision" if role == "output_file" else "Duplicate file declaration|Conflicting file kinds"
    with pytest.raises(ValueError, match=match):
        ExecutionSpec.from_declarations(("true",), directory=tmp_path, **declarations)


def test_result_declarations_share_collision_namespace_without_conflating_globs(tmp_path):
    from kkrunner import FileSpec

    stream = tmp_path / "out[1]"
    cache = tmp_path / "cache[1]"
    plan = FileManifest.from_declarations(directory=tmp_path, output_file=stream,
                    output_files=(FileSpec(stream), FileSpec(stream, kind="pattern"),
                                  FileSpec(cache, collect=False)),
                    cache_files=(FileSpec(cache, kind="pattern"),))
    files = plan
    assert files.outputs.stdout.local_path == str(stream)
    assert [(entry.local_path, entry.kind) for entry in ordinary_outputs(files.outputs)] == [(str(stream), "pattern")]
    assert [(entry.local_path, entry.kind) for entry in files.outputs.uncollected] == [(str(cache), "file")]
    assert [(entry.local_path, entry.kind) for entry in files.outputs.caches] == [(str(cache), "pattern")]

    from dataclasses import replace
    with pytest.raises(ValueError, match="Duplicate file declaration: cache"):
        FileManifest.from_declarations(output_files=(FileSpec(cache, collect=False),), cache_files=(FileSpec(cache),))
    with pytest.raises(ValueError, match="input/output collision"):
        FileManifest.from_declarations(output_files=(FileSpec(cache, collect=False),), stdin=cache)


