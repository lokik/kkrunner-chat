"""Client-side composition contracts: neither backends nor implementations."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Protocol

if TYPE_CHECKING:
    from kkrunner.backends.contracts import JobRef, JobStatus
    from kkrunner.files.manifest import FileManifest
    from kkrunner.runs.model import ExecutionMetadata


# Re-export the transport contract for established client imports.
from kkrunner.targets.contracts import Operation as Operation
from kkrunner.targets.contracts import RunningCommand as RunningCommand

@dataclass(frozen=True)
class JobAttachment:
    """Client-only snapshot for rebuilding a Job and its FileSession."""

    execution: ExecutionMetadata
    files: FileManifest


@dataclass(frozen=True)
class SubmissionContext:
    """Original submitted execution context, before its JobRef was known."""

    execution: ExecutionMetadata


class OutputSubscription:
    """The desired output subscription on one Job's asyncio loop."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.enabled_late = False
        self._changed = asyncio.Event()

    def set(self, enabled):
        if enabled != self.enabled:
            self.enabled = enabled
            self.enabled_late |= enabled
            self._changed.set()

    async def wait_for_change(self, previous):
        while self.enabled == previous:
            self._changed.clear()
            await self._changed.wait()
        return self.enabled


class BackendExecution(Protocol):
    """One backend execution bound to a location, without client persistence.

    Acceptance and completion return backend facts. An opaque reference is
    not a promise of reattachment. snapshot is the last invocation reply,
    not a merged client state. status() may return that reply when the
    backend cannot query execution independently. Job merges observations.
    """

    ref: Optional[JobRef]
    snapshot: JobStatus
    output_error: Optional[BaseException]

    def configure_detached(self, detached: bool) -> None: ...
    def configure_observation(self, *, stream_offsets, stream_paths) -> None: ...

    async def submit(self, request, on_output, *, output_requested=None) -> JobStatus: ...
    async def observe(self, on_output, *, output_requested=None) -> JobStatus: ...
    async def status(self) -> JobStatus: ...
    async def cancel(self) -> Optional[JobStatus]: ...
    @property
    def can_stop_observation(self) -> bool: ...
    async def close(self) -> None: ...
