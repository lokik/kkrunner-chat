"""Client-side output subscription shared by execution and transport."""

from __future__ import annotations

import asyncio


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
