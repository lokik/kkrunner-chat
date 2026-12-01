"""Only the current SSH compression configuration is supported."""

from tests._helpers import restored_configuration, execution_configuration

import pytest

from kkrunner import DirectBackend
from kkrunner.targets import SshTarget, target_from_dict


@pytest.mark.parametrize("compression", [None, "auto", "gz", "bz2", "xz", "zstd"])
def test_ssh_compression_configuration_roundtrip(compression):
    target = SshTarget("cluster", compression=compression, python_command=("python3.12",))
    client = execution_configuration(DirectBackend, target=target)
    restored = restored_configuration(client.target.to_dict(), client.backend)
    assert restored.target == target
    assert restored.target.compression == compression
    assert restored.target.python_command == ("python3.12",)


@pytest.mark.parametrize("zstd", [True, False])
@pytest.mark.parametrize("current", [{}, {"compression": "auto"}])
def test_obsolete_ssh_compression_flag_is_rejected(zstd, current):
    settings = {"kind": "ssh", "host": "cluster", "zstd": zstd, **current}
    with pytest.raises(TypeError, match="zstd"):
        target_from_dict(settings)
