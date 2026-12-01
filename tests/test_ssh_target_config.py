"""Only the current SSH compression configuration is supported."""

import pytest

from kkrunner.targets import SshTarget, target_from_dict


@pytest.mark.parametrize("compression", [None, "auto", "gz", "bz2", "xz", "zstd"])
def test_ssh_compression_configuration_roundtrip(compression):
    target = SshTarget("cluster", compression=compression, python_command=("python3.12",))
    restored = target_from_dict(target.to_dict())
    assert restored == target
    assert restored.compression == compression
    assert restored.python_command == ("python3.12",)


@pytest.mark.parametrize("zstd", [True, False])
@pytest.mark.parametrize("current", [{}, {"compression": "auto"}])
def test_obsolete_ssh_compression_flag_is_rejected(zstd, current):
    settings = {"kind": "ssh", "host": "cluster", "zstd": zstd, **current}
    with pytest.raises(TypeError, match="zstd"):
        target_from_dict(settings)
