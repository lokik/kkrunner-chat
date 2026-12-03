"""The same result declaration policy applies before local or remote capture."""

import pytest

from tests._helpers import ordinary_outputs
from kkrunner.files import OutputFiles

from kkrunner.files.manifest import FileEntry, FileManifest
from kkrunner.client import file_session
from kkrunner.client.file_session import collect_files
from kkrunner.targets import LocalTarget


@pytest.mark.parametrize("remote", [False, True])
def test_result_plan_classifies_missing_declarations(tmp_path, monkeypatch, remote):
    from kkrunner.files import FileMapping, availability
    from .transfer_helpers import LoopbackFileTransfer

    local, target = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    target.mkdir()
    root = target if remote else local
    (root / "first-one.dat").write_text("result")
    first = FileEntry(local / "first*.dat", target / "first*.dat" if remote else None, kind="pattern")
    missing = tuple(FileEntry(local / name, target / name if remote else None, kind=kind, optional=optional)
                    for name, kind, optional in (("missing*.dat", "pattern", False),
                        ("missing-tree", "tree", False), ("optional*.dat", "pattern", True)))
    mapping = FileMapping(local, target) if remote else None
    transport = LoopbackFileTransfer() if remote else LocalTarget()
    files = FileManifest(outputs=OutputFiles(declarations=(first, *missing)), mapping=mapping)
    for require_outputs in (True, False):
        found, _ = collect_files(transport, files, require_outputs=require_outputs, sync=False)
        result = found.outputs
        assert result.declarations is None
        member = next(entry for entry in ordinary_outputs(result) if entry.local_path == str(local / "first-one.dat"))
        assert member.availability_state == ("pending" if remote else "available")
        assert [entry.kind for entry in ordinary_outputs(result) if entry is not member] == (
            ["directory"] if not require_outputs else [])
        if not remote:
            literal = FileEntry(local / "missing.dat", optional=True)
            duplicate = FileEntry(literal.local_path, availability_state="skipped")
            combined, _ = collect_files(transport, files.with_outputs(OutputFiles(declarations=(literal, duplicate))),
                                     require_outputs=require_outputs, sync=False)
            entry, = combined.outputs.entries
            assert entry.optional == (not require_outputs)
            assert entry.availability_state == ("failed" if require_outputs else "skipped")
        if require_outputs:
            assert result.first_failed_file is result.failed_declarations[0][1]
            assert [(entry.local_path, entry.kind) for _, entry in result.failed_declarations] == [
                (entry.local_path, entry.kind) for entry in missing[:2]]
            assert all(entry.availability_state == "failed" and entry.availability_message
                       for _, entry in result.failed_declarations)
            assert not any(entry.kind in ("pattern", "tree") for entry in found.namespace_entries())
            with monkeypatch.context() as patch:
                patch.setattr(file_session, "discover_members",
                              lambda *a, **k: pytest.fail("A failed expansion is not a new discovery request"))
                with pytest.raises(ValueError, match="already been collected"):
                    collect_files(transport, found, sync=False)
        else:
            assert result.first_failed_file is None

    # Use the same observed filesystem and mapping for invalid selections.
    from dataclasses import replace

    (root / "tree").mkdir()
    (root / "tree/member.dat").write_text("result")
    def entry(name, **kwargs):
        return FileEntry(local / name, target / name if remote else None, **kwargs)

    literal = entry("tree/member.dat")
    pattern = entry("tree/*.dat", kind="pattern")
    tree = entry("tree", kind="tree")
    conflicts = [(replace(literal, kind="directory"), tree, False),
                 (literal, tree if remote else pattern, True)]
    if remote:
        conflicts.append((replace(literal, remote_path=str(target / "other"), optional=True), pattern, False))
    for member, declaration, cache in conflicts:
        outputs = OutputFiles(declarations=(member,) if cache else (member, declaration),
                              caches=(declaration,) if cache else ())
        invalid = FileManifest(outputs=outputs, mapping=mapping)
        with pytest.raises(ValueError, match="Conflicting result roles" if cache else "Conflicting concrete member identity"):
            collect_files(transport, invalid, sync=False)
        assert invalid.outputs is outputs and not outputs.members
