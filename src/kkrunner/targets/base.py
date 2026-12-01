"""Low-level command and RPC targets."""

from __future__ import annotations

import asyncio
import os
import posixpath
from functools import cached_property
from pathlib import Path

from kkrunner.targets.contracts import Operation


class Target:
    """Run commands and invoke operations on one target machine.

    Commands and standalone RPCs execute synchronously by default.
    Async observation supports concurrent I/O; binary transfers are synchronous.
    Raw command execution via run() retains its subprocess contract.
    """

    is_local = False
    supports_file_transfer = False
    available = True
    host: str | None

    @cached_property
    def runtime_cache(self):
        """Per-instance observations, excluded from persistent configuration."""
        return {}

    def close(self):
        """Release transport resources and forget cached observations."""
        self.__dict__.pop("runtime_cache", None)

    def to_dict(self):
        """Return the immutable connection settings used for persistence."""
        from . import target_to_dict
        return target_to_dict(self)

    async def open_call(self, operation, argument, on_output, *, local_io=None,
                        submitting=True, observe_only=False, output=True, **options):
        """Open an invocation with explicitly requested local I/O and output.

        A submitting invocation publishes acceptance; a follow invocation does not.
        Local I/O, when supplied, is an already validated (files, stdin) pair.
        An observation-only invocation has no in-band cancellation commands;
        closing its connection releases the observation.
        """
        raise NotImplementedError

    async def follow(self, operation, identity, on_output, *, subscription=None,
                     completion=None, **options):
        """Own an observation through the same invocation boundary as submission."""
        enabled = options.pop("output", True)
        if subscription is not None:
            enabled = subscription.enabled
        call = await self.open_call(
            operation, identity, on_output, submitting=False, observe_only=True,
            output=enabled, **options,
        )
        try:
            facts = await call.wait(subscription, completion=completion)
        except BaseException as exc:
            try:
                retired = await call.close()
            except (Exception, asyncio.CancelledError):
                import logging
                logging.getLogger(__name__).warning("Observation cleanup failed", exc_info=True)
            else:
                if isinstance(exc, (Exception, asyncio.CancelledError)) and retired is not None:
                    from kkrunner.backends.contracts import decode_job_status
                    if decode_job_status(retired).state.is_terminal:
                        if not isinstance(exc, asyncio.CancelledError):
                            import logging
                            logging.getLogger(__name__).warning("Observation failed before native receipt: %s", exc)
                        return retired
            raise
        try:
            await call.close()
        except (Exception, asyncio.CancelledError):
            # A confirmed terminal receipt is independent of transport cleanup.
            from kkrunner.backends.contracts import decode_job_status

            if not decode_job_status(facts).state.is_terminal:
                raise
            import logging
            logging.getLogger(__name__).warning("Observation cleanup interrupted after native receipt", exc_info=True)
        return facts

    def run(self, argv, *, cwd=None, input=None, check=True):
        raise NotImplementedError

    def home_directory(self):
        """Return the absolute home directory on this target."""
        if self.is_local:
            return str(Path.home())
        result = self.run(("sh", "-c", 'printf "%s" "$HOME"'))
        home = result.stdout.decode("utf8").strip()
        if not home or not posixpath.isabs(home):
            raise RuntimeError("Could not determine absolute remote home directory")
        return posixpath.normpath(home)

    def resolve_path(self, path):
        """Resolve an already-target-side path, without mapping it again."""
        if self.is_local:
            return os.path.abspath(path)
        path = os.fspath(path)
        if path == "~" or path.startswith("~/"):
            home = self.home_directory()
            return home if path == "~" else posixpath.normpath(posixpath.join(home, path[2:]))
        return posixpath.normpath(path)

    def call(self, operation: Operation, *args, rpc_timeout=None, **kwargs):
        """Invoke a synchronous native operation; optionally bound the transport wait."""
        raise NotImplementedError

    async def call_async(self, operation: Operation, *args, **kwargs):
        """Await transport of one synchronous native operation without blocking the loop."""
        raise NotImplementedError

    def call_stream(self, operation, *args, stream_from=None, stream_to=None, **kwargs):
        """Invoke a synchronous remote operation with one binary stream."""
        raise NotImplementedError
