"""Client-side output subscription shared by execution and transport."""

from __future__ import annotations

import asyncio


class OutputSubscription:
    """Read the current subscription; wake only an actual waiting follower."""

    def __init__(self, enabled):
        self._enabled = enabled
        self._waiter = None

    @property
    def enabled(self):
        return self._enabled()

    def changed(self):
        # The follower installs and retires this pair on its own loop.
        # A late notification of a retired waiter is harmless.
        waiter = self._waiter
        if waiter is not None:
            loop, event = waiter
            loop.call_soon_threadsafe(event.set)

    async def wait_for_change(self, previous):
        event = asyncio.Event()
        self._waiter = asyncio.get_running_loop(), event
        try:
            while True:
                enabled = self.enabled
                if enabled != previous:
                    return enabled
                await event.wait()
                event.clear()
        finally:
            self._waiter = None
