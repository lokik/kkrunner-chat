from dataclasses import asdict, replace

import pytest

from kkrunner.targets import LocalTarget, SshTarget
from kkrunner.files import FilePlan, OutputDeclarations
from kkrunner.backends.config import BackendConfig
from kkrunner.files.manifest import (
    FileAvailabilityState,
    FileEntry,
    FileManifest,
    FileMapping,
    FileSyncPolicy,
)
from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory


def test_execution_roundtrip_includes_backend_and_both_directories():
    original = ExecutionMetadata(
        SshTarget("cluster"),
        WorkingDirectory("/local/case", "/scratch/case"),
        backend_id="slurm-42",
        backend=BackendConfig("psij", {"executor_name": "slurm"}),
    )
    assert ExecutionMetadata(**asdict(original)) == original
    assert original.directory.target == "/scratch/case"
    assert original.target == SshTarget("cluster")
    assert original.backend.name == "psij"


def test_local_working_directory_does_not_need_remote_copy():
    run = ExecutionMetadata(LocalTarget(), WorkingDirectory("/tmp/work"))
    assert run.backend_id is None
    assert run.directory.target == "/tmp/work"


def test_manifest_roundtrip_includes_streams_and_cache_baseline():
    original = FileManifest(
        inputs=(FileEntry("/local/input", "/remote/input"),),
        outputs=OutputDeclarations((FileEntry("/local/result", "/remote/result"),), caches=(FileEntry("/local/cache", "/remote/cache", remote_baseline=(100, 123)),)),
        stdout=FileEntry("/local/out", "/remote/out"),
        stderr=FileEntry("/local/err", "/remote/err"),
    )
    import json
    restored = FileManifest(**json.loads(json.dumps(asdict(original))))
    assert restored == original
    assert restored.caches[0].remote_baseline == (100, 123)


def test_empty_backend_identity_and_pathless_file_are_invalid():
    with pytest.raises(ValueError, match="backend_id"):
        ExecutionMetadata(LocalTarget(), WorkingDirectory("/tmp"), backend_id="")
    with pytest.raises(ValueError, match="location"):
        FileEntry()


def test_manifest_versions_and_availability_roundtrip():
    manifest = FileManifest(
        input=FileEntry("/local/in", "/remote/in"),
        outputs=OutputDeclarations((FileEntry("/local/data", "/remote/data", availability_state="pending"),)),
        stdout=FileEntry("/local/stdout", "/remote/stdout", availability_state="pending"),
        stderr=FileEntry("/local/stderr", "/remote/stderr", availability_state="pending"),
    )
    restored = FileManifest(**asdict(manifest))
    assert restored == manifest
    assert restored.input_file == "/local/in"
    assert restored.output_file == "/local/stdout"
    assert restored.input_files == ("/local/in",)
    assert restored.output_files == ("/local/stdout", "/local/stderr", "/local/data")
    assert restored.versions_by_path == {}
    with pytest.raises(ValueError, match="availability"):
        FileEntry("/local/test", availability_state="inconsistent")


def test_each_artifact_tracks_its_own_transfer_outcome():
    manifest = FileManifest(
        outputs=OutputDeclarations((FileEntry("/local/one", "/remote/one", "pending"), FileEntry("/local/two", "/remote/two", "pending")), caches=(FileEntry("/local/cache", "/remote/cache", "pending"),)),
    )
    manifest = manifest.publish_results(availability={
        "/local/one": ("available", None),
        "/local/two": ("failed", "connection lost"),
    })
    assert manifest.outputs[0].availability_state == "available"
    assert manifest.outputs[1].availability_state == "failed"
    assert manifest.failed_files == (manifest.outputs[1],)
    assert manifest.availability_state == "failed"
    manifest = manifest.publish_results(availability={"/local/cache": ("skipped", None)})
    assert [entry.availability_state for entry in manifest.result_files] == ["available", "failed", "skipped"]
    assert manifest.availability_message == "connection lost"
    assert FileManifest(**asdict(manifest)) == manifest


def test_individual_wildcard_matches_are_recorded_separately():
    manifest = FileManifest(outputs=OutputDeclarations((
        FileEntry("/local/*.dat", "/remote/*.dat", "pending", kind="pattern"),
        FileEntry("/local/one.dat", "/remote/one.dat", "available"),
        FileEntry("/local/two.dat", "/remote/two.dat", "failed", "I/O error"),
    )))
    assert len(manifest.outputs) == 3
    assert manifest.outputs[1].availability_state == "available"
    assert manifest.outputs[2].availability_state == "failed"
    assert FileManifest(**asdict(manifest)) == manifest


def test_merged_stdout_stderr_has_only_one_file_status():
    manifest = FileManifest(
        stdout=FileEntry("/local/combined", "/remote/combined", "pending"),
        stderr=FileEntry("/local/combined", "/remote/combined", "pending"),
    )
    manifest = manifest.publish_results(availability={"/local/combined": ("available", None)})
    assert len(manifest.result_files) == 1
    assert manifest.stdout.availability_state == "available"
    assert manifest.stderr.availability_state == "available"
    assert FileManifest(**asdict(manifest)) == manifest


def test_unresolved_pattern_reports_failure_separately_from_concrete_files():
    manifest = FileManifest(outputs=OutputDeclarations((FileEntry("/local/*.dat", "/remote/*.dat", "pending", kind="pattern"),)))
    manifest = replace(manifest, outputs=replace(manifest.outputs, entries=(
        *manifest.outputs, FileEntry("/local/one.dat", "/remote/one.dat", "pending"),
    )))
    assert manifest.outputs[0].availability_state == "pending"
    assert manifest.outputs[1].kind == "file"
    manifest = manifest.publish_results(availability={"/local/one.dat": ("available", None)})
    assert manifest.outputs[0].availability_state == "pending"
    manifest = replace(manifest, outputs=replace(manifest.outputs, entries=(
        *manifest.outputs, FileEntry("/local/two.dat", "/remote/two.dat", "failed", "transfer failed"),
    )))
    manifest = manifest.fail_pending_files("transfer failed")
    assert [entry.availability_state for entry in manifest.outputs] == ["available", "failed"]
    diagnostic, = manifest.failed_declarations
    assert diagnostic.kind == "pattern" and diagnostic.availability_state == "failed"
    assert manifest.retry_failed_files().failed_declarations == (diagnostic,)
    assert FileManifest(**asdict(manifest)) == manifest


def test_successful_pattern_is_replaced_before_collection():
    from kkrunner.files.availability import record_result_patterns

    declaration = FileEntry("/local/*.dat", "/remote/*.dat", "pending", kind="pattern")
    manifest = FileManifest(outputs=OutputDeclarations((declaration,)))
    manifest = record_result_patterns(
        manifest, (("output", declaration, (("/remote/one.dat", "file"), ("/remote/two.dat", "file"))),),
        remote_to_local=lambda path: path.replace("/remote/", "/local/", 1),
    )
    assert [entry.local_path for entry in manifest.outputs] == ["/local/one.dat", "/local/two.dat"]
    assert manifest.availability_state == "pending"
    manifest = manifest.publish_results(availability={
        "/local/one.dat": ("available", None), "/local/two.dat": ("available", None),
    })
    assert manifest.availability_state == "available"


@pytest.mark.parametrize("kind", ["pattern", "tree"])
def test_unresolved_declarations_cannot_be_available(kind):
    with pytest.raises(ValueError, match="Only concrete file entries"):
        FileEntry("/local/result", kind=kind, availability_state="available")


def test_recovered_stream_paths_update_only_declared_stream_locations():
    manifest = FileManifest(
        inputs=(FileEntry("/local/input", "/remote/input"),),
        outputs=OutputDeclarations((FileEntry("/local/artifact", "/remote/artifact"),), caches=(FileEntry("/local/cache", "/remote/cache", remote_baseline=(12, 34)),)),
        stdout=FileEntry("/local/stdout", "/previous/stdout", availability_state="pending"),
        stderr=FileEntry("/local/stderr"),
    )
    updated = manifest.with_remote_stream_paths(stdout="/recovered/out", stderr="/recovered/err")
    assert updated.stdout.remote_path == "/recovered/out"
    assert updated.stderr.remote_path == "/recovered/err"
    assert updated.stdout.local_path == manifest.stdout.local_path
    assert updated.stdout.availability_state == "pending"
    assert updated.inputs == manifest.inputs
    assert updated.outputs == manifest.outputs
    assert updated.caches == manifest.caches
    assert manifest.stdout.remote_path == "/previous/stdout"
    assert updated.with_remote_stream_paths(stdout="", stderr=None) is updated
    assert updated.with_remote_stream_paths(stdout="/recovered/out", stderr="/recovered/err") is updated
    changed = updated.with_remote_stream_paths(stdout="/recovered/out", stderr="/new/err")
    assert changed.stdout is updated.stdout
    assert changed.stderr.remote_path == "/new/err"


def test_recovered_stream_paths_do_not_create_unrecorded_stream():
    manifest = FileManifest(stdout=FileEntry("/local/stdout"))
    updated = manifest.with_remote_stream_paths(stdout="/remote/out", stderr="/remote/unrecorded.err")
    assert updated.stdout.remote_path == "/remote/out"
    assert updated.stderr is None


@pytest.mark.parametrize(
    "state, message, error",
    [("invalid", None, "availability state"), ("available", "unexpected error", "availability error")],
)
def test_manifest_availability_validation_is_shared_with_file_entry(state, message, error):
    manifest = FileManifest(outputs=OutputDeclarations((FileEntry("/local/result"),)))
    with pytest.raises(ValueError, match=error):
        manifest.publish_results(availability={"/local/result": (state, message)})
    with pytest.raises(ValueError, match=error):
        FileEntry("/local/result", availability_state=state, availability_message=message)


def test_submitted_uses_execution_backend_id_validation():
    execution = ExecutionMetadata(LocalTarget(), WorkingDirectory("/tmp"))
    assert execution.backend_id is None
    with pytest.raises(ValueError, match="backend_id cannot be empty"):
        execution.submitted("")
    bound = execution.submitted(42)
    assert execution.backend_id is None
    assert bound.backend_id == "42"
    assert bound.submitted(42) == bound
    with pytest.raises(ValueError, match="backend_id cannot be empty"):
        bound.submitted("")
    with pytest.raises(ValueError, match="Cannot replace"):
        bound.submitted("other")


def test_manifest_from_spec_normalizes_stream_overlaps(tmp_path):
    from kkrunner import ExecutionSpec

    spec = ExecutionSpec(
        argv=("unused",),
        file_plan=FilePlan(
        directory=str(tmp_path),
        input_file="input.inp",
        input_files=("input.inp", "other.inp", "other.inp", None),
        output_file="stdout.out",
        error_file="stderr.err",
        output_files=("stdout.out", "stderr.err", "result.dat", None),
        cache_files=("restart.pot", None),
    ),
    )
    files = FileManifest.from_plan(spec.file_plan)
    assert files.input_files == (str(tmp_path / "input.inp"), str(tmp_path / "other.inp"))
    assert files.stdout.local_path == str(tmp_path / "stdout.out")
    assert files.stderr.local_path == str(tmp_path / "stderr.err")
    assert tuple((x.local_path for x in files.outputs)) == (str(tmp_path / "result.dat"),)
    assert files.output_files == (
        str(tmp_path / "stdout.out"),
        str(tmp_path / "stderr.err"),
        str(tmp_path / "result.dat"),
    )
    assert len(files.caches) == 1
    assert FileManifest(**asdict(files)) == files


def test_legacy_duplicate_stderr_declaration_is_updated_together():
    path = "/local/stderr"
    files = FileManifest(
        stderr=FileEntry(path, availability_state="pending"), outputs=OutputDeclarations((FileEntry(path, availability_state="pending"),)))
    updated = files.publish_results(availability={path: ("available", None)})
    assert updated.stderr.availability_state == "available"
    assert updated.outputs[0].availability_state == "available"
    assert updated.output_files == (path,)


def test_public_availability_enum_is_the_manifest_enum():
    from kkrunner.files import FileAvailabilityState
    from kkrunner.files.manifest import FileAvailabilityState as ModelState

    assert ModelState is FileAvailabilityState
    assert {state.value for state in ModelState} == {"pending", "available", "failed", "skipped"}


@pytest.mark.parametrize("state", list(FileAvailabilityState))
def test_file_entry_accepts_enum_but_serializes_status_as_string(state):
    entry = FileEntry("/local/file", availability_state=state)
    assert type(entry.availability_state) is str
    assert entry.availability_state == state.value
    assert asdict(entry)["availability_state"] == state.value
    assert FileEntry(**asdict(entry)) == entry


def test_invalid_artifact_availability_is_rejected():
    with pytest.raises(ValueError, match="availability"):
        FileEntry("/local/file", availability_state="new-state")
    with pytest.raises(ValueError, match="error belongs"):
        FileEntry("/local/file", availability_state=FileAvailabilityState.PENDING, availability_message="error")


def test_file_sync_policy_validation_uses_the_runtime_enum():
    from kkrunner.files.manifest import FileSyncPolicy as RemoteFileSyncPolicy

    assert RemoteFileSyncPolicy is FileSyncPolicy
    for input_policy in FileSyncPolicy:
        for output_policy in FileSyncPolicy:
            manifest = FileManifest(mapping=FileMapping("/local", "/remote"),
                                    input_sync=input_policy, output_sync=output_policy)
            assert type(manifest.input_sync) is str
            assert type(manifest.output_sync) is str
            assert manifest.input_sync == input_policy.value
            assert manifest.output_sync == output_policy.value
            assert FileManifest(**asdict(manifest)) == manifest
    with pytest.raises(ValueError, match="synchronization policy"):
        FileManifest(input_sync="unsupported")
    with pytest.raises(ValueError, match="synchronization policy"):
        FileManifest(output_sync="unsupported")


@pytest.mark.parametrize("name", ("input_sync", "output_sync"))
@pytest.mark.parametrize("policy", list(FileSyncPolicy))
def test_plan_sync_policies_are_validated_and_serialized(name, policy):
    plan = FilePlan(**{name: policy})
    assert type(getattr(plan, name)) is str
    assert getattr(plan, name) == policy.value
    assert FilePlan(mapping=plan.mapping, **{name: policy}) == plan


@pytest.mark.parametrize("name", ("input_sync", "output_sync"))
def test_plan_rejects_unknown_sync_policies(name):
    with pytest.raises(ValueError, match="synchronization policy"):
        FilePlan(**{name: "unsupported"})


@pytest.mark.parametrize(
    ("input_files", "output_files", "cache_files"),
    (
        ((), (), ("same.cache", "./same.cache")),
        (("same.pot",), (), ("same.pot",)),
        ((), ("same.dat",), ("same.dat",)),
        (("same.dat",), ("same.dat",), ()),
    ),
)
def test_manifest_rejects_duplicate_non_stream_file_roles(tmp_path, input_files, output_files, cache_files):
    from kkrunner import ExecutionSpec

    spec = ExecutionSpec(
        argv=("unused",),
        file_plan=FilePlan(
        directory=str(tmp_path),
        input_file=None,
        input_files=input_files,
        output_file="standard.out",
        error_file="standard.err",
        output_files=output_files,
        cache_files=cache_files,
    ),
    )
    with pytest.raises(ValueError, match="Duplicate file declaration"):
        FileManifest.from_plan(spec.file_plan)


def test_manifest_rejects_cache_aliasing_stdout(tmp_path):
    from kkrunner import ExecutionSpec

    spec = ExecutionSpec(
        argv=("unused",),
        file_plan=FilePlan(
        directory=str(tmp_path),
        input_file=None,
        input_files=(),
        output_file="standard.out",
        error_file=None,
        output_files=(),
        cache_files=("standard.out",),
    ),
    )
    with pytest.raises(ValueError, match="Duplicate file declaration"):
        FileManifest.from_plan(spec.file_plan)


def test_manifest_preserves_cache_optionality_and_roundtrips(tmp_path):
    from kkrunner import ExecutionSpec

    from kkrunner import FileSpec

    spec = ExecutionSpec(
        argv=("unused",),
        file_plan=FilePlan(
        directory=str(tmp_path),
        input_file=None,
        input_files=(),
        output_file=None,
        error_file=None,
        stdin=None,
        output_files=(),
        cache_files=(
            FileSpec(tmp_path / "optional-cache.pot", optional=True),
            FileSpec(tmp_path / "required-cache.pot"),
        ),
    ),
    )
    manifest = FileManifest.from_plan(spec.file_plan)
    assert tuple((cache.optional for cache in manifest.caches)) == (True, False)
    assert FileManifest(**asdict(manifest)) == manifest


@pytest.mark.parametrize("colliding_role", ["stdout", "stderr", "output", "cache"])
@pytest.mark.parametrize("taskfile", [False, True])
def test_manifest_rejects_named_stdin_write_collisions(tmp_path, colliding_role, taskfile):
    from kkrunner import ExecutionSpec, FileSpec

    spec = ExecutionSpec(
        argv=("unused",),
        file_plan=FilePlan(
        directory=str(tmp_path),
        input_file=None,
        input_files=(),
        stdin=FileSpec("shared.dat", write=True) if taskfile else "shared.dat",
        output_file="shared.dat" if colliding_role == "stdout" else "other.out",
        error_file="shared.dat" if colliding_role == "stderr" else None,
        output_files=("shared.dat",) if colliding_role == "output" else (),
        cache_files=("shared.dat",) if colliding_role == "cache" else (),
    ),
    )
    with pytest.raises(ValueError, match="Duplicate file declaration"):
        FileManifest.from_plan(spec.file_plan)


def test_manifest_preserves_stdin_declaration_and_excludes_streams_from_outputs(tmp_path):
    from kkrunner import ExecutionSpec, FileSpec

    spec = ExecutionSpec(
        ("unused",),
        file_plan=FilePlan(
        directory=tmp_path,
        stdin=FileSpec("input.dat", write=True),
        output_file="out",
        error_file="err",
        output_files=("out", "err", "result"),
    ),
    )
    manifest = FileManifest.from_plan(spec.file_plan)
    assert manifest.stdin.local_path == str(tmp_path / "input.dat")
    assert manifest.stdin.write
    assert tuple(entry.local_path for entry in manifest.outputs) == (str(tmp_path / "result"),)


@pytest.mark.parametrize("primary_is_taskfile", [True, False])
def test_primary_input_rejects_optional_taskfile_declaration(tmp_path, primary_is_taskfile):
    from kkrunner import ExecutionSpec

    from kkrunner import FileSpec

    primary = tmp_path / "main.inp"
    spec = ExecutionSpec(
        argv=("unused",),
        file_plan=FilePlan(
        directory=str(tmp_path),
        input_file=FileSpec(primary, optional=True) if primary_is_taskfile else primary,
        input_files=() if primary_is_taskfile else (FileSpec(primary, optional=True),),
        stdin=None,
        output_file=None,
        error_file=None,
        output_files=(),
        cache_files=(),
    ),
    )
    with pytest.raises(ValueError, match="cannot be declared optional|Conflicting optionality"):
        FileManifest.from_plan(spec.file_plan)


@pytest.mark.parametrize("optional_first", [True, False])
def test_duplicate_input_declarations_with_conflicting_optionality_fail(tmp_path, optional_first):
    from kkrunner import ExecutionSpec

    from kkrunner import FileSpec

    optional = FileSpec(tmp_path / "auxiliary.dat", optional=True)
    required = tmp_path / "./auxiliary.dat"
    spec = ExecutionSpec(
        argv=("unused",),
        file_plan=FilePlan(
        directory=str(tmp_path),
        input_file=None,
        input_files=(optional, required) if optional_first else (required, optional),
        stdin=None,
        output_file=None,
        error_file=None,
        output_files=(),
        cache_files=(),
    ),
    )
    with pytest.raises(ValueError, match="Conflicting optionality"):
        FileManifest.from_plan(spec.file_plan)


def test_consistent_input_optionality_survives_duplicate_references(tmp_path):
    from kkrunner import ExecutionSpec

    from kkrunner import FileSpec

    primary = tmp_path / "main.inp"
    auxiliary = tmp_path / "auxiliary.dat"
    spec = ExecutionSpec(
        argv=("unused",),
        file_plan=FilePlan(
        directory=str(tmp_path),
        input_file=primary,
        input_files=(primary, FileSpec(auxiliary, optional=True), FileSpec(auxiliary, optional=True)),
        stdin=None,
        output_file=None,
        error_file=None,
        output_files=(),
        cache_files=(),
    ),
    )
    manifest = FileManifest.from_plan(spec.file_plan)
    assert manifest.input.local_path == str(primary)
    assert not manifest.input.optional
    assert [(item.local_path, item.optional) for item in manifest.inputs] == [
        (str(auxiliary), True),
    ]
    assert FileManifest(**asdict(manifest)) == manifest


@pytest.mark.parametrize("role", ["input_files", "output_files", "cache_files"])
@pytest.mark.parametrize("invalid", [object(), 1])
def test_auxiliary_declarations_require_named_paths(tmp_path, role, invalid):
    from kkrunner import ExecutionSpec

    spec = ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path, **{role: (invalid,)}))
    with pytest.raises(ValueError, match="named file or path"):
        FileManifest.from_plan(spec.file_plan)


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


def test_new_run_shares_committed_files_with_lazy_session(tmp_path, monkeypatch):
    from kkrunner import ExecutionSpec
    from kkrunner.client import ExecutionClient
    from kkrunner.files import FileMapping
    from kkrunner.client.file_session import FileSession

    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    monkeypatch.chdir(first)
    spec = ExecutionSpec(
        ("unused",),
        file_plan=FilePlan(
        directory="work",
        output_file="out",
        mapping=FileMapping(local_root=".", remote_root="/remote"),
    ),
    )
    run = ExecutionClient(target=SshTarget("cluster")).create_run(spec)
    directory, files = run.execution.directory, run.files
    assert not hasattr(run, "_file_session")
    monkeypatch.chdir(second)
    opened = []

    def prepare(session, **kwargs):
        assert session.working_directory is directory
        assert session.files is files
        assert session._mapping.local_root == str(first.resolve())
        mapped, manifest = session.submission_footprint()
        assert mapped.remote == "/remote/work"
        assert manifest.stdout.remote_path == "/remote/work/out"
        opened.append(session)
        raise ValueError("stop before submission")

    monkeypatch.setattr(FileSession, "prepare_submission", prepare)
    with pytest.raises(ValueError, match="stop before submission"):
        run.run()
    assert len(opened) == 1
    assert not hasattr(run, "_file_session")
    assert run._submission_mapping is None
    assert run.spec is spec



@pytest.mark.parametrize("role, group", [
    ("input_files", "inputs"), ("output_files", "outputs"), ("cache_files", "caches"),
])
def test_literal_and_pattern_can_share_declaration_spelling(tmp_path, role, group):
    from kkrunner import ExecutionSpec, FileSpec

    literal = FileSpec("result[1].dat")
    pattern = FileSpec("result[1].dat", kind="pattern", optional=True)
    spec = ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path, **{role: (literal, pattern)}))
    files = FileManifest.from_plan(spec.file_plan)
    entries = getattr(files, group)
    assert [entry.kind for entry in entries] == ["file", "pattern"]
    assert entries[0].local_path == entries[1].local_path
    assert FileManifest(**asdict(files)) == files


@pytest.mark.parametrize("role", ["input_files", "output_files", "cache_files"])
def test_file_and_tree_declarations_still_conflict(tmp_path, role):
    from kkrunner import ExecutionSpec, FileSpec

    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
        directory=tmp_path,
        **{role: (
        FileSpec("same"), FileSpec("same", kind="directory"),
    )},
    ),
    )
    with pytest.raises(ValueError, match="Duplicate file declaration|Conflicting file kinds"):
        FileManifest.from_plan(spec.file_plan)


def test_directory_output_conflicts_with_named_stream(tmp_path):
    from kkrunner import ExecutionSpec, FileSpec

    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
        directory=tmp_path,
        output_file="same",
        output_files=(FileSpec("same", kind="directory"),),
    ),
    )
    with pytest.raises(ValueError, match="output stream collision"):
        FileManifest.from_plan(spec.file_plan)


@pytest.mark.parametrize("first,second,expected", [
    ("pending", "available", "pending"),
    ("available", "pending", "pending"),
    ("available", "skipped", "available"),
    ("skipped", "available", "available"),
    ("failed", "available", "failed"),
    ("available", "failed", "failed"),
])
def test_availability_uses_all_role_entries_not_the_deduplicated_result_view(first, second, expected):
    path = "/local/combined"
    files = FileManifest(stdout=FileEntry(path, availability_state=first),
                         stderr=FileEntry(path, availability_state=second))
    assert len(files.result_files) == 1
    assert files.availability_state == expected


def test_availability_ignores_remote_only_and_uncollected_entries():
    files = FileManifest(
        stdout=FileEntry("/local/out", availability_state="available"),
        outputs=OutputDeclarations((FileEntry("/local/scratch", collect=False),), caches=(FileEntry(remote_path="/remote/cache", availability_state="failed"),)),
    )
    assert files.availability_state == "available"
    assert files.availability_message is None


def test_first_failed_role_controls_message_even_when_message_is_absent():
    files = FileManifest(
        stdout=FileEntry("/local/out", availability_state="failed"),
        stderr=FileEntry("/local/out", availability_state="failed", availability_message="later failure"),
    )
    assert files.availability_state == "failed"
    assert files.availability_message is None



def test_retired_expansion_diagnostic_contributes_to_availability():
    declaration = FileEntry("/local/*.dat", kind="pattern", availability_state="failed",
                            availability_message="missing output")
    files = FileManifest(failed_declarations=(declaration,))
    assert files.availability_state == "failed"
    assert files.availability_message == "missing output"
