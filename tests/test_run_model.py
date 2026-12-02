from kkrunner.runs.base import RunState
from tests._helpers import named_outputs, ordinary_outputs
from tests._helpers import execution_configuration, configured_run

from dataclasses import asdict, replace

import pytest

import kkrunner.client.file_session as file_session_module
from kkrunner.targets import LocalTarget, SshTarget
from kkrunner.files import OutputFiles
from kkrunner.backends.config import BackendConfig
from kkrunner.files.manifest import (
    FileEntry,
    FileManifest,
    FileMapping,
    FileSyncPolicy,
)
from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory


def test_execution_metadata_requires_typed_values():
    execution = ExecutionMetadata(
        SshTarget("cluster"), WorkingDirectory("/local/case", "/scratch/case"),
        backend_id="slurm-42", backend=BackendConfig("psij", {"executor_name": "slurm"}),
    )
    for name in ("target", "directory", "backend"):
        with pytest.raises(TypeError, match=f"ExecutionMetadata.{name}"):
            replace(execution, **{name: {}})


def test_local_working_directory_does_not_need_remote_copy():
    run = ExecutionMetadata(LocalTarget(), WorkingDirectory("/tmp/work"))
    assert run.backend_id is None
    assert run.directory.target == "/tmp/work"


def test_empty_backend_identity_and_pathless_file_are_invalid():
    with pytest.raises(ValueError, match="backend_id"):
        ExecutionMetadata(LocalTarget(), WorkingDirectory("/tmp"), backend_id="")
    with pytest.raises(ValueError, match="location"):
        FileEntry()


def test_result_publication_preserves_independent_transfer_outcomes():
    outputs = OutputFiles(declarations=(
        FileEntry("/local/one", "/remote/one"),
        FileEntry("/local/two", "/remote/two"),
    ), caches=(FileEntry("/local/cache", "/remote/cache"),))
    outputs = outputs.publish_results({
        "/local/one": {"availability": ("available", None)},
        "/local/two": {"availability": ("failed", "connection lost")},
        "/local/cache": {"availability": ("skipped", None)},
    })
    assert [entry.availability_state for _, entries in outputs.result_groups()
            for entry in entries] == ["available", "failed", "skipped"]
    assert outputs.availability_message == "connection lost"


@pytest.mark.parametrize("kind", ["pattern", "tree"])
def test_unresolved_declarations_cannot_be_available(kind):
    with pytest.raises(ValueError, match="Only concrete file entries"):
        FileEntry("/local/result", kind=kind, availability_state="available")


@pytest.mark.parametrize(
    "state, message, error",
    [("invalid", None, "availability state"), (None, None, "availability state"), ("available", "unexpected error", "availability error"),
     ("pending", "error", "error belongs")],
)
def test_manifest_availability_validation_is_shared_with_file_entry(state, message, error):
    manifest = FileManifest(outputs=OutputFiles(declarations=(FileEntry("/local/result"),)))
    with pytest.raises(ValueError, match=error):
        manifest.with_outputs(manifest.outputs.publish_results({"/local/result": {"availability": (state, message)}}))


def test_submitted_uses_execution_backend_id_validation():
    execution = ExecutionMetadata(LocalTarget(), WorkingDirectory("/tmp"))
    assert execution.backend_id is None
    with pytest.raises(ValueError, match="backend_id cannot be empty"):
        execution.submitted("")
    bound = execution.submitted(42)
    assert execution.backend_id is None
    assert bound.backend_id == "42"
    assert bound.submitted(42) == bound
    for replacement in ("", None, "other"):
        with pytest.raises(ValueError, match="Cannot replace an assigned backend identity"):
            bound.submitted(replacement)


@pytest.mark.parametrize("state", ["pending", "available", "failed", "skipped"])
def test_file_entry_round_trips_status(state):
    entry = FileEntry("/local/file", availability_state=state)
    assert asdict(entry)["availability_state"] == state
    assert FileEntry(**asdict(entry)) == entry


@pytest.mark.parametrize("name", ("input_sync", "output_sync"))
@pytest.mark.parametrize("policy", list(FileSyncPolicy))
def test_sync_policies_survive_manifest_roundtrip(tmp_path, name, policy):
    plan = FileManifest.from_declarations(directory=tmp_path, **{name: policy})
    assert getattr(plan, name) == policy.value
    assert FileManifest.from_dict(asdict(plan)) == plan


@pytest.mark.parametrize("name", ("input_sync", "output_sync"))
def test_file_models_reject_unknown_sync_policies(name):
    with pytest.raises(ValueError, match=f"Invalid {name} file synchronization policy"):
        FileManifest.from_declarations(**{name: "unsupported"})


@pytest.mark.parametrize(
    ("input_files", "output_files", "cache_files"),
    (
        ((), (), ("same.cache", "./same.cache")),
        (("same.pot",), (), ("same.pot",)),
        ((), ("same.dat",), ("same.dat",)),
        (("same.dat",), ("same.dat",), ()),
        ((), (), ("standard.out",)),
    ),
)
def test_manifest_rejects_duplicate_file_roles(tmp_path, input_files, output_files, cache_files):
    from kkrunner import ExecutionSpec

    with pytest.raises(ValueError, match="Duplicate file declaration"):
        ExecutionSpec.from_declarations(
            argv=("unused",),
            directory=str(tmp_path),
            input_file=None,
            input_files=input_files,
            output_file="standard.out",
            error_file="standard.err",
            output_files=output_files,
            cache_files=cache_files,
        )


@pytest.mark.parametrize("colliding_role", ["stdout", "stderr", "output", "cache"])
@pytest.mark.parametrize("taskfile", [False, True])
def test_manifest_rejects_named_stdin_write_collisions(tmp_path, colliding_role, taskfile):
    from kkrunner import ExecutionSpec, FileSpec

    with pytest.raises(ValueError, match="Duplicate file declaration"):
        ExecutionSpec.from_declarations(
            argv=("unused",),
            directory=str(tmp_path),
            input_file=None,
            input_files=(),
            stdin=FileSpec("shared.dat", write=True) if taskfile else "shared.dat",
            output_file="shared.dat" if colliding_role == "stdout" else "other.out",
            error_file="shared.dat" if colliding_role == "stderr" else None,
            output_files=("shared.dat",) if colliding_role == "output" else (),
            cache_files=("shared.dat",) if colliding_role == "cache" else (),
        )


def test_manifest_preserves_stdin_declaration_and_excludes_streams_from_outputs(tmp_path):
    from kkrunner import ExecutionSpec, FileSpec

    spec = ExecutionSpec.from_declarations(
        ("unused",),
        directory=tmp_path,
        stdin=FileSpec("input.dat", optional=True),
        input_files=(FileSpec("aux.dat", optional=True), FileSpec("input.dat", optional=True, write=True)),
        output_file="out",
        error_file="err",
        output_files=("out", "err", "result"),
    )
    manifest = spec.files
    assert manifest.stdin.local_path == str(tmp_path / "input.dat")
    assert manifest.stdin.write
    assert not manifest.stdin.optional
    assert tuple(entry.local_path for entry in manifest.inputs) == (
        str(tmp_path / "input.dat"), str(tmp_path / "aux.dat"),
    )
    assert tuple(entry.local_path for entry in ordinary_outputs(manifest.outputs)) == (str(tmp_path / "result"),)


@pytest.mark.parametrize("case", ["primary-optional", "primary-alias", "optional-first", "required-first"])
def test_input_declarations_cannot_disagree_on_requiredness(tmp_path, case):
    from kkrunner import ExecutionSpec, FileSpec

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


@pytest.mark.parametrize("role", ["input_files", "output_files", "cache_files"])
@pytest.mark.parametrize("invalid", [object(), 1])
def test_auxiliary_declarations_require_named_paths(tmp_path, role, invalid):
    from kkrunner import ExecutionSpec

    with pytest.raises(ValueError, match="named file or path"):
        ExecutionSpec.from_declarations(("true",),directory=tmp_path, **{role: (invalid,)})


def test_working_directory_owns_local_normalization(tmp_path, monkeypatch):
    from kkrunner.runs.records import RunRecord

    monkeypatch.chdir(tmp_path)
    directory = WorkingDirectory("work/../case", "/scratch/case")
    assert directory.local == str(tmp_path / "case")
    assert directory.remote == "/scratch/case"
    record = RunRecord.new(directory=directory, target=SshTarget("cluster"))
    assert record.execution.directory is directory
    assert RunRecord.new(directory="case", remote_directory="/scratch/case",
                         target=SshTarget("cluster")).execution.directory == directory
    with pytest.raises(ValueError, match="already supplied"):
        RunRecord.new(directory=directory, remote_directory="/other")


def test_staging_uses_committed_paths_after_working_directory_changes(tmp_path, monkeypatch):
    from kkrunner import ExecutionSpec

    from kkrunner.files import FileMapping

    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    monkeypatch.chdir(first)
    spec = ExecutionSpec.from_declarations(
        ("unused",),
        directory="work",
        output_file="out",
        mapping=FileMapping(local_root=".", remote_root="/remote"),
    )
    run = configured_run(execution_configuration(target=SshTarget("cluster")), spec)
    directory = run.record.execution.directory
    monkeypatch.chdir(second)
    opened = []

    def prepare(record, **kwargs):
        manifest, mapped = record.files, record.execution.directory
        assert mapped.local == directory.local
        assert manifest.mapping.local_root == str(first.resolve())
        assert mapped.remote == "/remote/work"
        assert manifest.outputs.stdout.remote_path == "/remote/work/out"
        opened.append(manifest)
        raise ValueError("stop before submission")

    monkeypatch.setattr(file_session_module, "prepare_submission", prepare)
    with pytest.raises(ValueError, match="stop before submission"):
        run.run()
    assert len(opened) == 1
    assert run.record.execution.directory == replace(directory, remote="/remote/work")
    assert run.spec is None


@pytest.mark.parametrize("role, group", [
    ("input_files", "inputs"), ("output_files", "outputs"), ("cache_files", "caches"),
])
def test_literal_and_pattern_can_share_declaration_spelling(tmp_path, role, group):
    from kkrunner import ExecutionSpec, FileSpec

    literal = FileSpec("result[1].dat")
    pattern = FileSpec("result[1].dat", kind="pattern", optional=True)
    spec = ExecutionSpec.from_declarations(("true",), directory=tmp_path / "work[1]", **{role: (
        literal, pattern, FileSpec("tree[1]", kind="directory"), "short*.dat", "plain.dat",
    )})
    files = spec.files
    entries = {"inputs": files.inputs, "outputs": ordinary_outputs(files.outputs),
               "caches": files.outputs.caches}[group]
    assert [entry.kind for entry in entries] == ["file", "pattern", "tree", "pattern", "file"]
    assert entries[0].local_path == entries[1].local_path


@pytest.mark.parametrize("role", ["input_files", "output_files", "cache_files"])
def test_file_and_tree_declarations_still_conflict(tmp_path, role):
    from kkrunner import ExecutionSpec, FileSpec

    with pytest.raises(ValueError, match="Duplicate file declaration|Conflicting file kinds"):
        ExecutionSpec.from_declarations(
            ("true",),
            directory=tmp_path,
            **{role: (
            FileSpec("same"), FileSpec("same", kind="directory"),
        )},
        )


def test_directory_output_conflicts_with_named_stream(tmp_path):
    from kkrunner import ExecutionSpec, FileSpec

    with pytest.raises(ValueError, match="output stream collision"):
        ExecutionSpec.from_declarations(
            ("true",),
            directory=tmp_path,
            output_file="same",
            output_files=(FileSpec("same", kind="directory"),),
        )


@pytest.mark.parametrize("first,second,expected", [
    ("pending", "available", "pending"),
    ("available", "pending", "pending"),
    ("available", "skipped", "available"),
    ("skipped", "available", "available"),
    ("failed", "available", "failed"),
    ("available", "failed", "failed"),
])
def test_availability_uses_all_role_entries(first, second, expected):
    files = FileManifest(outputs=OutputFiles(declarations=(FileEntry("/local/out", availability_state=first),
                                                FileEntry("/local/err", availability_state=second)),
                                               stdout_index=0, stderr_index=1))
    assert files.outputs.availability_state == expected


def test_availability_ignores_remote_only_and_uncollected_entries():
    files = FileManifest(
        outputs=named_outputs(uncollected=(FileEntry("/local/scratch"),), caches=(FileEntry(remote_path="/remote/cache", availability_state="failed"),), stdout=FileEntry("/local/out", availability_state="available")))
    assert files.outputs.availability_state == "available"
    assert files.outputs.availability_message is None


def test_first_failed_role_controls_message_even_when_message_is_absent():
    files = FileManifest(
        outputs=named_outputs(stdout=FileEntry("/local/out", availability_state="failed"), stderr=FileEntry("/local/err", availability_state="failed", availability_message="later failure")))
    assert files.outputs.availability_state == "failed"
    assert files.outputs.availability_message is None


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


@pytest.mark.parametrize("state", tuple(RunState))
def test_terminal_state_has_single_definition(state):
    assert state.is_terminal is (state in {RunState.FINISHED, RunState.FAILED, RunState.CANCELLED})
