"""Only the current SSH compression configuration is supported."""

import pytest

from kkrunner import DirectBackend, ExecutionClient
from kkrunner.targets import SshTarget, target_from_dict


@pytest.mark.parametrize("compression", [None, "auto", "gz", "bz2", "xz", "zstd"])
def test_ssh_compression_configuration_roundtrip(compression):
    target = SshTarget("cluster", compression=compression, python_command=("python3.12",))
    client = ExecutionClient(DirectBackend, target=target)
    restored = ExecutionClient.from_config(client.target.to_dict(), client.backend)
    assert restored.target == target
    assert restored.target.compression == compression
    assert restored.target.python_command == ("python3.12",)


@pytest.mark.parametrize("zstd", [True, False])
@pytest.mark.parametrize("current", [{}, {"compression": "auto"}])
def test_obsolete_ssh_compression_flag_is_rejected(zstd, current):
    settings = {"kind": "ssh", "host": "cluster", "zstd": zstd, **current}
    with pytest.raises(TypeError, match="zstd"):
        target_from_dict(settings)
