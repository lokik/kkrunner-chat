"""Client-side output subscription shared by execution and transport."""

from __future__ import annotations

import asyncio


class OutputSubscription:
    """Read the current subscription; wake only a live output waiter."""

    def __init__(self, enabled):
        self._enabled = enabled
        self._waiting = None

    @property
    def enabled(self):
        return self._enabled()

    def notify(self):
        """A registration changed, possibly on a different caller thread."""
        waiting = self._waiting
        if waiting is not None:
            loop, changed = waiting
            loop.call_soon_threadsafe(changed.set)

    async def wait_for_change(self, previous):
        # Register before reading the predicate. Changes made before a waiter
        # exists are already reflected in enabled; changes after registration
        # wake this event, including while its first predicate is being read.
        changed = asyncio.Event()
        self._waiting = (asyncio.get_running_loop(), changed)
        try:
            while (enabled := self.enabled) == previous:
                await changed.wait()
                changed.clear()
            return enabled
        finally:
            self._waiting = None
