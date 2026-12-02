"""Execution and collection protect exactly the required local and target names."""
from dataclasses import replace

import pytest

from kkrunner import RunFileState, RunState
from kkrunner.files import FileEntry, FileManifest, FileMapping, OutputFiles
from kkrunner.files.manifest import FileSyncPolicy
from kkrunner.runs.conflicts import FileConflict, conflicting_files, submission_conflicts
from kkrunner.runs.records import RunRecord
from kkrunner.targets import SshTarget


@pytest.mark.parametrize("filesystem, policy, phase, explicit", [
    ("local", "never", RunFileState.NEW, True),
    ("shared", "never", RunFileState.NEW, False),
    ("shared", "changed", RunFileState.NEW, True),
    ("separate", "never", RunFileState.NEW, False),
    ("separate", "changed", RunFileState.NEW, False),
    ("separate", "never", RunFileState.NEW, True),
    ("local", "never", RunFileState.DISCOVERING, False),
    ("shared", "changed", RunFileState.COLLECTING, True),
    ("separate", "never", RunFileState.DISCOVERING, True),
    ("separate", "changed", RunFileState.COLLECTING, False),
])
def test_reservations_follow_phase_role_and_filesystem(tmp_path, filesystem, policy, phase, explicit):
    remote = filesystem != "local"
    collected = {"stdout", "stderr", "output", "cache"}
    producer_names = collected | {"scratch"}
    target_only = {"remote-output", "remote-cache"} if remote else set()
    names = producer_names | {"input"} | target_only

    def entry(name, **kwargs):
        return FileEntry(None if name in target_only else tmp_path / name,
                         "/work/" + name if remote else None, **kwargs)

    files = FileManifest(input_declarations=(entry("input", write=explicit),),
        outputs=OutputFiles(declarations=(entry("stdout"), entry("stderr"), entry("output", write=explicit),
                             *((entry("remote-output"),) if remote else ())),
                            uncollected=(entry("scratch", write=explicit),),
                            stdout_index=0, stderr_index=1,
                            caches=(entry("cache", write=explicit), *((entry("remote-cache"),) if remote else ()))),
        mapping=FileMapping(tmp_path, "/work", shared_filesystem=filesystem == "shared") if remote else None,
        input_sync=FileSyncPolicy(policy), output_sync=FileSyncPolicy(policy))
    record = RunRecord.new(directory=tmp_path, remote_directory="/work" if remote else None,
                           target=SshTarget("cluster") if remote else None, files=files)
    if phase != RunFileState.NEW:
        record = replace(record, state=RunState.FINISHED, file_state=phase)

    if phase == RunFileState.NEW:
        local_read = {"input", "cache"} | (collected if filesystem == "separate" and policy == "never" else set())
        local_write = (set(producer_names) if filesystem != "separate" else
                       set(collected) if policy == "changed" else set())
        if explicit:
            local_write |= {"input", "output", "scratch", "cache"}
        target_read = {"input", "cache", "remote-cache"}
        target_write = producer_names | target_only | ({"input"} if filesystem == "separate" and policy == "changed" else set())
    else:
        local_read, local_write = ({"input"}, collected) if filesystem == "separate" and policy == "changed" else (
            collected | {"input"}, set())
        target_read = collected | ({"input"} if filesystem == "shared" else set())
        target_write = set()

    def peer(namespace, write):
        if namespace == "local":
            entries = tuple(FileEntry(tmp_path / name) for name in sorted(names))
            options = {}
        else:
            entries = tuple(FileEntry(remote_path="/work/" + name) for name in sorted(names))
            options = dict(remote_directory="/work", target=SshTarget("cluster"))
        return RunRecord.new(directory=tmp_path, **options, files=FileManifest(
            input_declarations=() if write else entries, outputs=OutputFiles(declarations=entries if write else ()),
            mapping=FileMapping(tmp_path, "/work") if namespace == "target" else None,
            input_sync=FileSyncPolicy.NEVER, output_sync=FileSyncPolicy.NEVER))

    for namespace, reads, writes in (("local", local_read, local_write),
                                      *((("target", target_read, target_write),) if remote else ())):
        prefix = str(tmp_path) + "/" if namespace == "local" else "/work/"
        for write in (False, True):
            other = peer(namespace, write)
            expected = {FileConflict(namespace, prefix + name, "write", prefix + name,
                                     "write" if write else "read") for name in writes}
            if write:
                expected |= {FileConflict(namespace, prefix + name, "read", prefix + name, "write") for name in reads}
            assert set(conflicting_files(record, other)) == expected
            assert submission_conflicts(record, other) == submission_conflicts(other, record) == bool(expected)


def test_open_named_stream_is_reserved_as_local_write_even_without_transfer(tmp_path):
    path = tmp_path / "out"
    with path.open("wb") as stream:
        manifest = FileManifest.from_declarations(directory=tmp_path, output_file=stream)
        manifest = replace(manifest,
            outputs=replace(manifest.outputs, declarations=(replace(manifest.outputs.stdout, remote_path="/work/out"),)),
            mapping=FileMapping(tmp_path, "/work"), output_sync=FileSyncPolicy.NEVER)
        remote = RunRecord.new(directory=tmp_path, remote_directory="/work", target=SshTarget("cluster"), files=manifest)
        local = RunRecord.new(directory=tmp_path, files=FileManifest(input_declarations=(FileEntry(path),)))
        assert submission_conflicts(remote, local)
        assert any(item.first_access == "write" and item.namespace == "local"
                   for item in conflicting_files(remote, local))
