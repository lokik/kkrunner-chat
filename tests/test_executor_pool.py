"""Client transport/backend configuration identity."""

def test_client_profile_identity_normalizes_backend_options_without_host_resolution():
    from kkrunner.backends.config import BackendConfig
    from kkrunner.targets import LocalTarget, SshTarget

    assert BackendConfig("psij") == BackendConfig("psij", {"executor_name": "slurm"})
    assert SshTarget("cluster") == SshTarget("cluster", python_command=("python3",))
    assert SshTarget("cluster") != SshTarget("cluster.example.org")
    assert LocalTarget() != SshTarget("cluster")

