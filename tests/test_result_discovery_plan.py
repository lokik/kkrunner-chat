"""The same result declaration policy applies before local or remote capture."""
from pathlib import Path

import pytest

from kkrunner.files.availability import record_result_patterns
from kkrunner.files.manifest import FileEntry, FileManifest


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("kind", ["file", "directory"])
@pytest.mark.parametrize("role, optional, require_outputs", [
    ("output", False, True),
    ("output", True, True),
    ("output", False, False),
    ("cache", False, True),
])
def test_result_plan_classifies_missing_declarations(tmp_path, remote, kind, role, optional, require_outputs):
    local, target = tmp_path / "local", tmp_path / "remote"
    first = FileEntry(local / "first*.dat", target / "first*.dat", availability_state="pending")
    name = "missing*" if kind == "file" else "missing-dir"
    missing = FileEntry(local / name, target / name, kind=kind,
                        optional=optional, availability_state="pending")
    files = FileManifest(outputs=(first, missing) if role == "output" else (first,),
                         caches=(missing,) if role == "cache" else ())
    observations = [
        ("output", first, [(str((target if remote else local) / "first-one.dat"), "file")]),
        (role, missing, []),
    ]
    mapping = (lambda path: local / Path(path).name) if remote else None
    required = role == "output" and not optional and require_outputs

    if remote and required:
        reason = "directory did not exist" if kind == "directory" else "pattern did not match any files"
        with pytest.raises(FileNotFoundError, match=reason):
            record_result_patterns(files, observations, remote_to_local=mapping,
                                   require_outputs=require_outputs)
        # No successful prefix of a failed remote discovery becomes a plan.
        assert files.outputs[0] == first
        assert not any(entry.discovered for entry in files.result_files)
        return

    result = record_result_patterns(files, observations, remote_to_local=mapping,
                                    require_outputs=require_outputs)
    member, = [entry for entry in result.outputs if entry.local_path == str(local / "first-one.dat")]
    assert member.discovered
    assert member.availability_state == ("pending" if remote else "available")
    assert bool(result.failed_files) == required
    remaining = [entry for entry in result.result_files if entry.local_path == missing.local_path]
    if required:
        assert remaining[0].availability_state == "failed"
    elif kind == "directory":
        assert remaining[0].availability_state == "skipped"
        assert remaining[0].discovered
    else:
        assert not remaining
