"""Reusable SSH + Python interpreters shared across client event loops.

One session is one SSH subprocess with one remote Python interpreter. The
client alone tracks delivered portable definitions for each live session.
The remote process only executes source into its normal Python globals.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import subprocess
import threading
import time
from collections import deque
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor

from kkrunner.targets.implementations.ssh.worker import WORKER_SOURCE

from ...rpc import operation_reply_value
from .source import portable_bundle
from .helpers import ssh_function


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
        handshake = Future()

        def read_handshake():
            try:
                handshake.set_result(self.process.stdout.readline())
            except BaseException as exc:
                handshake.set_exception(exc)

        threading.Thread(target=self._drain_stderr, daemon=True).start()
        threading.Thread(target=read_handshake, daemon=True).start()
        try:
            greeting = handshake.result(timeout=60)
        except TimeoutError as exc:
            raise TimeoutError("Timed out starting remote Python session") from exc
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
            reply = json.loads(line)
        except (ValueError, UnicodeError) as exc:
            raise ConnectionError("Invalid remote Python session response") from exc
        if not isinstance(reply, dict) or reply.get("version") != 1 or reply.get("loaded") is not True:
            raise ConnectionError("Remote Python session could not install function definitions: "
                                  + str(reply.get("error") if isinstance(reply, dict) else reply))
        self.loaded.update(name for name, _ in missing)
        return reply

    def abort(self):
        """Interrupt a blocked request; never reuse this interpreter."""
        try:
            self.process.kill()
        except ProcessLookupError:
            pass

    def close(self):
        process = self.process
        if process.poll() is None:
            try:
                process.stdin.close()
            except (OSError, ValueError):
                pass
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                self.abort()
                process.wait()
        else:
            process.wait()
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass

_CANCELLED = object()


class SshSessionPool:
    """Bounded SSH/Python workers for one target configuration.

    All pool bookkeeping uses the registry condition. Blocking pipe I/O,
    process startup and process cleanup never hold that lock.
    """

    def __init__(self, transport):
        self.target = transport
        # Returns are appended under _CHANGED with one fixed idle timeout,
        # so deadlines are ordered from oldest to newest.
        self._idle = deque()
        # A token exists from submission through Future completion (including
        # queued calls and interpreter startup). Its value is None before or
        # after a lease, the leased session, or _CANCELLED after interruption.
        self._pending = {}
        self._executor = ThreadPoolExecutor(
            max_workers=transport.pool_size, thread_name_prefix="kkrunner-ssh",
        )

    def _invoke(self, operation, args, kwargs, token):
        function = ssh_function(operation)
        symbol, definitions = portable_bundle(function)
        session = None
        reusable = False
        try:
            with _CHANGED:
                if self._pending[token] is _CANCELLED:
                    raise CancelledError()
                if self._idle:
                    _, session = self._idle.pop()
                    self._pending[token] = session
                    _CHANGED.notify()

            if session is None:
                session = _Session(self.target)
                with _CHANGED:
                    if self._pending[token] is _CANCELLED:
                        session.abort()
                        raise CancelledError()
                    self._pending[token] = session
                try:
                    session.handshake()
                except Exception as exc:
                    with _CHANGED:
                        if self._pending[token] is _CANCELLED:
                            raise CancelledError() from exc
                    raise

            with _CHANGED:
                if self._pending[token] is _CANCELLED:
                    raise CancelledError()
            # Invalid local arguments cannot damage an idle interpreter.
            # Only retire the lease if the actual exchange fails.
            reusable = True
            missing = [(name, source) for name, source in definitions if name not in session.loaded]
            request = {"definitions": missing, "function": symbol,
                       "args": args, "kwargs": kwargs}
            message = json.dumps(request, allow_nan=False, separators=(",", ":")).encode("utf8") + b"\n"
            reusable = False
            reply = session.invoke(message, missing)
            reusable = True
        finally:
            with _CHANGED:
                # Release the lease atomically with returning the interpreter
                # to the pool. Cancellation must never abort its next user.
                if self._pending[token] is not _CANCELLED:
                    self._pending[token] = None
                    if reusable:
                        self._idle.append((time.monotonic() + self.target.pool_idle_seconds, session))
                        session = None
            if session is not None:
                session.close()
        # Application errors do not poison a healthy interpreter.
        return operation_reply_value(reply)

    def _submit(self, operation, args, kwargs):
        """Called under the registry lock, before an idle pool can expire."""
        token = object()
        self._pending[token] = None

        def done(_=None):
            with _CHANGED:
                del self._pending[token]
                _CHANGED.notify()

        try:
            future = self._executor.submit(self._invoke, operation, args, kwargs, token)
        except BaseException:
            done()
            raise
        future.add_done_callback(done)
        return future, token

    def _cancel(self, token):
        """Cancel one request under the registry lock, without releasing its lease."""
        if token not in self._pending:
            return
        session = self._pending[token]
        if session is _CANCELLED:
            return
        self._pending[token] = _CANCELLED
        if session is not None:
            session.abort()

    def _detach(self):
        """Remove idle workers and signal outstanding requests under the lock."""
        for token in self._pending:
            self._cancel(token)
        idle = [session for _, session in self._idle]
        self._idle.clear()
        return idle

    def _shutdown(self):
        self._executor.shutdown(wait=False, cancel_futures=True)


_POOLS = {}
_CHANGED = threading.Condition()
_EXPIRY_THREAD = None


def _submit_pooled(transport, operation, args, kwargs):
    """Acquire a pool and enqueue a request as one registry operation."""
    global _EXPIRY_THREAD
    with _CHANGED:
        if _EXPIRY_THREAD is None:
            thread = threading.Thread(
                target=_expire_idle, name="kkrunner-ssh-expiry", daemon=True,
            )
            thread.start()
            _EXPIRY_THREAD = thread
        pool = _POOLS.get(transport)
        if pool is None:
            pool = _POOLS[transport] = SshSessionPool(transport)
        future, token = pool._submit(operation, args, kwargs)
    return pool, future, token


def call_pooled(transport, operation, *args, rpc_timeout=None, **kwargs):
    pool, future, token = _submit_pooled(transport, operation, args, kwargs)
    try:
        return future.result(timeout=rpc_timeout)
    except (KeyboardInterrupt, TimeoutError):
        if not future.done():
            with _CHANGED:
                pool._cancel(token)
            future.cancel()
        raise


async def call_pooled_async(transport, operation, *args, **kwargs):
    pool, future, token = _submit_pooled(transport, operation, args, kwargs)
    try:
        return await asyncio.wrap_future(future)
    except asyncio.CancelledError:
        with _CHANGED:
            pool._cancel(token)
        raise


def _expire_idle():
    """Sleep while pools exist; retire when the registry becomes empty."""
    global _EXPIRY_THREAD
    while True:
        expired = []
        empty = []
        with _CHANGED:
            if not _POOLS:
                _EXPIRY_THREAD = None
                return
            now = time.monotonic()
            deadline = None
            for target, pool in tuple(_POOLS.items()):
                while pool._idle and pool._idle[0][0] <= now:
                    _, session = pool._idle.popleft()
                    expired.append(session)
                if pool._idle:
                    expires = pool._idle[0][0]
                    deadline = expires if deadline is None else min(deadline, expires)
                if not pool._idle and not pool._pending:
                    del _POOLS[target]
                    empty.append(pool)
            if not expired and not empty:
                _CHANGED.wait(None if deadline is None else max(0, deadline - time.monotonic()))
                continue
        # An expired session or pool is detached before releasing the lock.
        # Neither slow shutdown nor remote I/O blocks requests on other targets.
        _dispose(empty, expired)


def _dispose(pools, sessions):
    """Dispose of detached resources outside the registry lock."""
    for pool in pools:
        pool._shutdown()
    for session in sessions:
        session.close()


def close_pool(transport):
    with _CHANGED:
        pool = _POOLS.pop(transport, None)
        if pool is None:
            return
        idle = pool._detach()
        _CHANGED.notify()
    _dispose((pool,), idle)


def _close_all():
    with _CHANGED:
        pools = tuple(_POOLS.values())
        _POOLS.clear()
        idle = [session for pool in pools for session in pool._detach()]
        _CHANGED.notify()
    _dispose(pools, idle)


atexit.register(_close_all)
