"""Thread-safe delivery and incremental decoding of subscribed output."""

from __future__ import annotations

import asyncio
import codecs
import logging
import warnings
from threading import Lock


class OutputObserverWarning(RuntimeWarning):
    """An output observer failed while the calculation itself keeps running."""


class OutputObservers:
    """Deliver raw output without allowing observers to affect execution."""

    def __init__(self, listener=None, *, stopped=lambda: False):
        # Immutable registration snapshot; only subscription changes copy it.
        self._listeners = () if listener is None else (listener,)
        self._lock = Lock()
        self._decoders = {}
        self._stopped = stopped
        self._waiting = None

    @property
    def enabled(self):
        with self._lock:
            return bool(self._listeners) and not self._stopped()

    def notify(self):
        """Wake a live transport waiter after registration or observation stops."""
        with self._lock:
            if self._waiting is not None:
                loop, changed = self._waiting
                loop.call_soon_threadsafe(changed.set)

    async def wait_for_change(self, previous):
        # Register before reading the authoritative predicate, including changes
        # made before observation starts or while a control write is pending.
        changed = asyncio.Event()
        with self._lock:
            self._waiting = (asyncio.get_running_loop(), changed)
        try:
            while (enabled := self.enabled) == previous:
                await changed.wait()
                changed.clear()
            return enabled
        finally:
            with self._lock:
                self._waiting = None

    def add(self, callback):
        with self._lock:
            first = not self._listeners
            self._listeners += (callback,)
        if first:
            self.notify()

    def remove(self, callback):
        """Remove a registration, if it is still present."""
        with self._lock:
            try:
                index = self._listeners.index(callback)
            except ValueError:
                return
            self._listeners = self._listeners[:index] + self._listeners[index + 1:]
            if self._listeners:
                return
            self._decoders.clear()
        self.notify()

    def emit_bytes(self, data, kind):
        """Preserve UTF-8 characters spanning successive byte chunks."""
        if not data:
            return
        with self._lock:
            if not self._listeners or self._stopped():
                return
            decoder = self._decoders.get(kind)
            if decoder is None:
                decoder = self._decoders[kind] = codecs.getincrementaldecoder("utf8")(errors="replace")
            text = decoder.decode(data)
            listeners = self._listeners
        if text:
            self._emit(text, kind, listeners)

    def finish_bytes(self):
        """Flush incomplete UTF-8 sequences once at the end of observation."""
        with self._lock:
            pending = [(kind, decoder.decode(b"", final=True)) for kind, decoder in self._decoders.items()]
            self._decoders.clear()
        for kind, text in pending:
            if text:
                # A callback may change the registrations between streams.
                with self._lock:
                    listeners = self._listeners
                self._emit(text, kind, listeners)

    def _emit(self, text, kind, listeners):
        for callback in listeners:
            try:
                callback(text, kind)
            except Exception as exc:
                self.remove(callback)
                message = f"Output observer {callback!r} failed: {exc}"
                try:
                    warnings.warn(message, OutputObserverWarning, stacklevel=4)
                except OutputObserverWarning:
                    # Warnings configured as errors must not turn a listener
                    # failure into a producer or transport failure.
                    logging.getLogger(__name__).warning("%s", message)


def output_receiver(on_output, follow_options):
    """Advance the shared byte cursor only after accepting the chunk."""
    def receive(data, kind, offset=None):
        key = f"std{kind}_offset"
        previous = follow_options[key]
        if offset is not None and previous is not None and offset != previous:
            if follow_options.get(f"std{kind}_path") is not None or offset < previous:
                raise ValueError("Output offset mismatch")
        on_output(data, kind)
        position = previous if offset is None else offset
        if position is not None:
            follow_options[key] = position + len(data)
    return receive


async def follow_output(target, complete, receive, **options):
    """Observe named output independently of the native outcome."""
    from kkrunner.backends.contracts import ObservationUnavailable, decode_delivery
    from kkrunner.support.growing_file_tail import observe_named_files
    from kkrunner.targets.contracts import Operation

    try:
        return (await target.follow(Operation.standalone(observe_named_files), complete,
                                    receive, decode=decode_delivery, **options))[1]
    except Exception as exc:
        error = exc.output_error if isinstance(exc, ObservationUnavailable) else None
        return {"output_error": error or str(exc) or type(exc).__name__}
