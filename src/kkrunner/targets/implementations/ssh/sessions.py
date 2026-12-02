"""Reusable SSH + Python interpreters shared across client event loops.

One session is one SSH subprocess with one remote Python interpreter. The
client alone tracks delivered portable definitions for each live session.
The remote process only executes source into its normal Python globals.
"""

from __future__ import annotations

import asyncio
import atexit
import subprocess
import threading
import time
from collections import deque
from concurrent.futures import CancelledError, ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from contextlib import suppress

from kkrunner.targets.implementations.ssh.worker import WORKER_SOURCE

from ...rpc import RemoteOperationError, decode_operation_reply, operation_payload, operation_reply_value
from .source import operation_bundle


class _Session:
    def __init__(self, transport):
        self.loaded = set()
        self.diagnostics = bytearray()
        self.process = subprocess.Popen(
            transport._command((*transport.python_command, "-u", "-c", WORKER_SOURCE)),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            bufsize=-1,
        )

    def handshake(self):
        """Read the greeting after the process has become a cancellable lease."""
        expired = threading.Event()

        def expire():
            expired.set()
            self.abort()

        threading.Thread(target=self._drain_stderr, daemon=True).start()
        timer = threading.Timer(60, expire)
        timer.daemon = True
        timer.start()
        try:
            greeting = self.process.stdout.readline()
        finally:
            # The watchdog must not survive the handshake and kill a reused lease.
            timer.cancel()
            timer.join()
        if expired.is_set():
            raise TimeoutError("Timed out starting remote Python session")
        if greeting != b"KKRUNNER_SESSION_1\n":
            raise ConnectionError("Remote Python session did not start: " + self.error_text())

    def _drain_stderr(self):
        try:
            while chunk := self.process.stderr.read1(16384):
                self.diagnostics.extend(chunk)
                if len(self.diagnostics) > 65536:
                    del self.diagnostics[:-65536]
        except (OSError, ValueError):
            pass

    def error_text(self):
        return self.diagnostics.decode("utf8", errors="replace").strip()

    def invoke(self, message, missing):
        try:
            self.process.stdin.write(message)
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        except OSError as exc:
            raise ConnectionError("Remote Python session lost: " + self.error_text()) from exc
        if not line:
            raise ConnectionError("Remote Python session closed: " + self.error_text())
        try:
            reply = decode_operation_reply(line)
        except RemoteOperationError as exc:
            raise ConnectionError("Invalid remote Python session response") from exc
        self.loaded.update(missing)
        return reply

    def abort(self):
        """Interrupt a blocked request; never reuse this interpreter."""
        with suppress(ProcessLookupError):
            self.process.kill()

    def close(self):
        process = self.process
        with suppress(OSError, ValueError):
            process.stdin.close()
        try:
            process.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            self.abort()
            process.wait()
        finally:
            for stream in (process.stdout, process.stderr):
                with suppress(OSError, ValueError):
                    stream.close()


class SshSessionPool:
    """Bounded SSH/Python sessions for one target configuration.

    All pool bookkeeping uses the registry condition. Blocking pipe I/O,
    process startup and process cleanup never hold that lock.
    """

    def __init__(self, transport):
        self.target = transport
        # Returns are appended under _CHANGED with one fixed idle timeout,
        # so deadlines are ordered from oldest to newest.
        self._idle = deque()
        # Pending contains cancellable requests. Active reserves capacity until
        # cleanup finishes, including requests already removed by cancellation.
        self._pending = {}
        self._active = set()

    def _invoke(self, operation, args, kwargs, token):
        session = None
        reusable = False
        try:
            (symbol,), definitions = operation_bundle(operation)
            with _CHANGED:
                _CHANGED.wait_for(lambda: token not in self._pending
                                  or len(self._active) < self.target.pool_size)
                if token not in self._pending:
                    raise CancelledError()
                self._active.add(token)
                if self._idle:
                    _, session = self._idle.pop()
                    self._pending[token] = session

            if session is None:
                session = _Session(self.target)
                with _CHANGED:
                    if token not in self._pending:
                        session.abort()
                        raise CancelledError()
                    self._pending[token] = session
                try:
                    session.handshake()
                except Exception as exc:
                    with _CHANGED:
                        if token not in self._pending:
                            raise CancelledError() from exc
                    raise

            with _CHANGED:
                if token not in self._pending:
                    raise CancelledError()
            # Local encoding failure leaves the interpreter usable.
            reusable = True
            missing = {name: source for name, source in definitions if name not in session.loaded}
            message = operation_payload(
                args, kwargs, definitions=list(missing.values()), function=symbol,
            ).encode("utf8") + b"\n"
            reusable = False
            reply = session.invoke(message, missing)
            reusable = True
        except KeyboardInterrupt:
            # A caller-thread interrupt can leave buffered pipe I/O unfinished.
            reusable = False
            if session is not None:
                session.abort()
            raise
        finally:
            try:
                with _CHANGED:
                    # Removing cancellation ownership and returning the lease
                    # must be atomic, before it can be used by another request.
                    if token in self._pending:
                        del self._pending[token]
                        if reusable:
                            self._idle.append((time.monotonic() + self.target.pool_idle_seconds, session))
                            session = None
                if session is not None:
                    session.close()
            finally:
                with _CHANGED:
                    self._active.discard(token)
                    _CHANGED.notify_all()
        # Application errors do not poison a healthy interpreter.
        return operation_reply_value(reply)

    def _cancel(self, token):
        with _CHANGED:
            if token not in self._pending:
                return
            session = self._pending.pop(token)
            if session is not None:
                session.abort()
            _CHANGED.notify_all()

    def _detach(self):
        """Remove idle workers and signal outstanding requests under the lock."""
        for token in tuple(self._pending):
            self._cancel(token)
        idle = [session for _, session in self._idle]
        self._idle.clear()
        return idle


_POOLS = {}
_CHANGED = threading.Condition()
_EXPIRY_THREAD = None


def _pool_key(transport):
    return transport.connection_key, transport.pool_size, transport.pool_idle_seconds


def _register_pooled(transport):
    """Acquire a pool and register its cancellable request atomically."""
    global _EXPIRY_THREAD
    with _CHANGED:
        if _EXPIRY_THREAD is None:
            thread = threading.Thread(
                target=_expire_idle, name="kkrunner-ssh-expiry", daemon=True,
            )
            thread.start()
            _EXPIRY_THREAD = thread
        key = _pool_key(transport)
        pool = _POOLS.get(key)
        if pool is None:
            pool = _POOLS[key] = SshSessionPool(transport)
        token = object()
        pool._pending[token] = None
    return pool, token


def call_pooled(transport, operation, *args, rpc_timeout=None, **kwargs):
    pool, token = _register_pooled(transport)
    executor = None
    try:
        if rpc_timeout is None:
            return pool._invoke(operation, args, kwargs, token)
        # A deadline bounds the caller even if process startup has not returned.
        # Only this explicitly timed wait needs a temporary background worker.
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kkrunner-ssh-timeout")
        future = executor.submit(pool._invoke, operation, args, kwargs, token)
        return future.result(timeout=rpc_timeout)
    except FutureTimeoutError as exc:
        raise TimeoutError(str(exc) or "SSH operation timed out") from exc
    finally:
        pool._cancel(token)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)


async def call_pooled_async(transport, operation, *args, **kwargs):
    pool, token = _register_pooled(transport)
    try:
        return await asyncio.to_thread(pool._invoke, operation, args, kwargs, token)
    finally:
        # Also handles cancellation before the executor starts the request.
        pool._cancel(token)


def _expire_idle():
    """Sleep while pools exist; retire when the registry becomes empty."""
    global _EXPIRY_THREAD
    while True:
        expired = []
        with _CHANGED:
            if not _POOLS:
                _EXPIRY_THREAD = None
                return
            now = time.monotonic()
            deadline = None
            for key, pool in tuple(_POOLS.items()):
                while pool._idle and pool._idle[0][0] <= now:
                    _, session = pool._idle.popleft()
                    expired.append(session)
                if pool._idle:
                    expires = pool._idle[0][0]
                    deadline = expires if deadline is None else min(deadline, expires)
                if not (pool._idle or pool._pending or pool._active):
                    del _POOLS[key]
            if not expired:
                if _POOLS:
                    _CHANGED.wait(None if deadline is None else max(0, deadline - time.monotonic()))
                continue
        _dispose(expired)


def _dispose(sessions):
    """Close detached sessions outside the registry lock."""
    for session in sessions:
        session.close()


def close_pool(transport):
    with _CHANGED:
        pool = _POOLS.pop(_pool_key(transport), None)
        if pool is None:
            return
        idle = pool._detach()
        _CHANGED.notify_all()
    _dispose(idle)


def _close_all():
    with _CHANGED:
        pools = tuple(_POOLS.values())
        _POOLS.clear()
        idle = [session for pool in pools for session in pool._detach()]
        _CHANGED.notify_all()
    _dispose(idle)


atexit.register(_close_all)
