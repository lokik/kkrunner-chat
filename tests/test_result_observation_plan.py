"""The concrete result observation is selected once, independently of discovery."""
import asyncio
from types import SimpleNamespace

import pytest

from kkrunner.client.file_session import FileSession
from kkrunner.files import transport
from kkrunner.files.manifest import FileEntry, FileManifest, FileSyncPolicy
from kkrunner.files.queries import query_files


@pytest.mark.parametrize("role", ["output", "cache"])
@pytest.mark.parametrize("policy", list(FileSyncPolicy))
def test_regular_result_observation_respects_role_and_policy(tmp_path, monkeypatch, role, policy):
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    (local / "present").write_text("same")
    (remote / "present").write_text("same")
    (remote / "absent").write_text("data")
    entries = [FileEntry(local / name, remote / name) for name in ("present", "absent")]
    present, absent = (entry.remote_path for entry in entries)
    calls = []

    async def observe(target, paths, *, digest=False):
        calls.append((list(paths), digest))
        return query_files(paths, digest=digest)

    monkeypatch.setattr(transport, "query_target_files", observe)
    session = FileSession(SimpleNamespace(target=object(), output_files=policy),
                          FileManifest(), None)
    changes = {entry.local_path: ("pending", None) for entry in entries}
    observed, local_info = asyncio.run(session._observe_regular_results(
        entries, kind=role, changes=changes,
    ))

    paths = ([present] if policy == FileSyncPolicy.NEVER else
             [absent] if role == "cache" and policy == FileSyncPolicy.MISSING else
             [present, absent])
    compare = (role == "output" or policy == FileSyncPolicy.NEVER) and policy != FileSyncPolicy.ALWAYS
    digest = {present: 4} if compare else False
    assert calls == [(paths, digest)]
    assert list(observed) == paths
    assert ("digest" in observed.get(present, {})) == compare
    assert bool(local_info) == compare
    assert changes == {
        entry.local_path: ("pending" if entry.remote_path in paths else "skipped", None)
        for entry in entries
    }


@pytest.mark.parametrize("policy", list(FileSyncPolicy))
@pytest.mark.parametrize("case", ["missing-source", "missing-destination", "unequal-size",
                                  "unequal-content", "equal-content", "disappeared"])
def test_output_action_uses_shared_transfer_policy(tmp_path, monkeypatch, policy, case):
    from kkrunner.files.versions import FileVersion

    local, remote = tmp_path / "local", tmp_path / "remote"
    if case != "missing-source":
        remote.write_text("data")
    if case != "missing-destination":
        local.write_text("longer" if case == "unequal-size" else
                         "diff" if case == "unequal-content" else "data")
    info = local.stat() if local.exists() and policy != FileSyncPolicy.ALWAYS else None
    observation, = query_files([str(remote)], digest=(
        info is not None and info.st_size == 4
    ))
    if case == "disappeared":
        local.unlink()

    captures = []
    original = FileVersion.capture

    def capture(path, **kwargs):
        captures.append(path)
        return original(path, **kwargs)

    monkeypatch.setattr(FileVersion, "capture", capture)
    session = FileSession(SimpleNamespace(output_files=policy), FileManifest(), None)
    transfer, version = session._output_file_action(str(local), observation, info=info)

    compare = policy != FileSyncPolicy.ALWAYS and case in (
        "unequal-content", "equal-content", "disappeared",
    )
    assert captures == ([str(local)] if compare else [])
    source = None if case == "missing-source" else "source"
    destination = (None if case in ("missing-destination", "disappeared") else
                   "source" if case == "equal-content" else "different")
    assert transfer == policy.should_transfer(source, destination)
    assert (version is not None) == (case == "equal-content" and policy != FileSyncPolicy.ALWAYS)
