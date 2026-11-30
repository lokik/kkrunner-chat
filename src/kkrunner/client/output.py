"""Thread-safe delivery and incremental decoding of subscribed output."""

from __future__ import annotations

import codecs
import warnings
from threading import Lock


class OutputObserverWarning(RuntimeWarning):
    """An output observer failed while the calculation itself keeps running."""


class OutputObservers:
    """Deliver raw output without allowing observers to affect execution."""

    def __init__(self, listener=None, *, on_subscription_change=None):
        # Immutable registration snapshot; only subscription changes copy it.
        self._listeners = () if listener is None else (listener,)
        self._lock = Lock()
        self._decoders = {}
        self._on_subscription_change = on_subscription_change

    @property
    def has_listeners(self):
        with self._lock:
            return bool(self._listeners)

    def add(self, callback):
        with self._lock:
            first = not self._listeners
            self._listeners += (callback,)
        if first and self._on_subscription_change is not None:
            self._on_subscription_change()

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
        if self._on_subscription_change is not None:
            self._on_subscription_change()

    def emit_bytes(self, data, kind):
        """Preserve UTF-8 characters spanning successive byte chunks."""
        if not data:
            return
        with self._lock:
            if not self._listeners:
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
                warnings.warn(
                    f"Output observer {callback!r} failed: {exc}",
                    OutputObserverWarning,
                    stacklevel=4,
                )
