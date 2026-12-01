from tests._helpers import execution_configuration

from ._helpers import mapped_file_session
from kkrunner import FilePlan

import pytest

from kkrunner import ExecutionSpec
from kkrunner.targets import SshTarget
from kkrunner.files import FileMapping


class _Transport:
    host = "cluster"


@pytest.mark.parametrize(
    ("relative", "remote_root", "expected"),
    (
        ("project/case", "/scratch/a", "/scratch/a/project/case"),
        ("project/case", "/scratch/b", "/scratch/b/project/case"),
        ("case", None, "/home/user/case"),
        ("case", "~", "/home/user/case"),
    ),
    ids=("target-a", "target-b", "implicit-home", "explicit-home"),
)
def test_remote_submission_directory_uses_target_namespace(tmp_path, monkeypatch, relative, remote_root, expected):
    executor = execution_configuration(target=SshTarget("cluster"))
    directory = tmp_path / relative
    directory.mkdir(parents=True)
    options = {} if remote_root is None else {"remote_root": remote_root}
    spec = ExecutionSpec(
        argv=("true",),
        file_plan=FilePlan(
        input_file=None,
        output_file=None,
        directory=directory,
        mapping=FileMapping(local_root=tmp_path, **options),
    ),
    )
    calls = []

    def resolve(self, root):
        calls.append(root)
        assert root == "~"
        return "/home/user"

    monkeypatch.setattr(SshTarget, "resolve_path", resolve)
    staging_directory, session = mapped_file_session(executor, spec.file_plan)
    working, files = staging_directory, session.files
    assert working.target == expected
    assert files.mapping.remote_root == (remote_root if remote_root not in (None, "~") else "/home/user")
    assert calls == (["~"] if remote_root in (None, "~") else [])


@pytest.mark.parametrize(
    ("name", "suffix"),
    (("case", "/case"), ("case-alias", "/case"), (".", "")),
    ids=("regular", "symlink-alias", "root"),
)
def test_mapping_and_submission_directory_share_local_path_resolution(tmp_path, name, suffix):
    local_root = tmp_path / "workspace"
    directory = local_root / "case"
    directory.mkdir(parents=True)
    (local_root / "case-alias").symlink_to(directory, target_is_directory=True)
    executor = execution_configuration(target=SshTarget('cluster'))
    launch = FileMapping(local_root=local_root, remote_root="/scratch/project")
    spec = ExecutionSpec(
        argv=("true",),
        file_plan=FilePlan(directory=local_root / name, input_file=None, output_file=None, mapping=launch),
    )

    expected = "/scratch/project" + suffix
    staging_directory, session = mapped_file_session(executor, spec.file_plan)
    working, files = staging_directory, session.files
    assert working.target == expected
    assert files.mapping.map_local(local_root / name) == expected


def test_mapping_and_submission_directory_reject_symlink_escaping_root(tmp_path):
    local_root = tmp_path / "workspace"
    local_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (local_root / "escape").symlink_to(outside, target_is_directory=True)
    executor = execution_configuration(target=SshTarget('cluster'))
    launch = FileMapping(local_root=local_root, remote_root="/scratch/project")
    spec = ExecutionSpec(
        argv=("true",),
        file_plan=FilePlan(directory=local_root / "escape", input_file=None, output_file=None, mapping=launch),
    )
    with pytest.raises(ValueError, match="outside mapped root"):
        mapped_file_session(executor, spec.file_plan)
