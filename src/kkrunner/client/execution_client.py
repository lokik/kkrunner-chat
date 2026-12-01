"""Configured client access to a selected backend through a transport."""

from __future__ import annotations

from kkrunner.backends import configured_backend
from kkrunner.backends.config import BackendConfig
from kkrunner.client.backend_execution import (
    acknowledge_native, cancel_native, recover_submission, status_executions,
)
from kkrunner.targets import configured_target


class ExecutionClient:
    """Compose backend access, transport and per-run client resources.

    Instances can serve many runs. Run owns client-side execution lifetime,
    file services own staging, and RunManager owns historical operations.
    """

    def __init__(self, backend=None, *, target=None, backend_options=None):
        self.backend = configured_backend(backend, options=backend_options)
        self.target = configured_target(target)

    def create_run(self, spec, **options):
        """Create an unstarted Run with this configuration."""
        from kkrunner.runs.run import Run

        return Run.create(spec, backend=self.backend, target=self.target, **options)

    def run(self, argv, **options):
        """Run a command with this configuration and wait for completion."""
        from kkrunner._convenience import run

        return run(argv, backend=self.backend, target=self.target, **options)

    @classmethod
    def from_config(cls, target, backend):
        """Reconstruct a client from supported stored connection/backend data."""
        from kkrunner.targets import require_persistable_target, target_from_dict
        if isinstance(target, dict):
            target = target_from_dict(target)
        if isinstance(backend, dict):
            backend = BackendConfig(**backend)
        require_persistable_target(target)
        if not target.available or not backend.available:
            raise ValueError("Unsupported backend or transport; only local history is available")
        return cls(backend, target=target)

    @property
    def default_detached(self):
        return self.backend.implementation.default_detached

    def _validate_execution(self, execution):
        if (execution.target != self.target
                or execution.backend != self.backend):
            raise ValueError("Run belongs to a different transport or backend")

    def _acknowledge(self, execution, operation):
        self._validate_execution(execution)
        return acknowledge_native(execution, operation)

    def acknowledge_submission(self, execution):
        """Release the receipt identified by the original execution metadata."""
        return self._acknowledge(execution, "acknowledge_submission")

    def acknowledge(self, execution):
        """Release a delivered receipt for an accepted native execution."""
        return self._acknowledge(execution, "acknowledge")

    def status(self, *executions):
        """Query each distinct native job once, returning facts in caller order."""
        for execution in executions:
            self._validate_execution(execution)
        return status_executions(*executions)

    def cancel(self, execution):
        """Cancel an accepted execution and return the native facts."""
        self._validate_execution(execution)
        return cancel_native(execution.backend, execution.target, execution.backend_id)

    def recover_submission(self, execution, *, submitted_at=None):
        """Return the recovered receipt, None if not found, or raise UnsupportedCapability."""
        self._validate_execution(execution)
        return recover_submission(execution, submitted_at=submitted_at)
