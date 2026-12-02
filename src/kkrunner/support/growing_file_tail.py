"""Incremental observation of growing files, shared by local and remote runners.

Like GNU tail -f, use inotify where available and recheck periodically where
filesystem notifications are unsupported or not forwarded (notably some network
filesystems). Ordinary file EOF is not a waitable event, even under asyncio.
"""

from __future__ import annotations

from kkrunner.files.streams import _close_distinct, select_stream_paths, validate_offsets
from kkrunner.support.decorators import depends_on, portable


@portable
def output_notifications(paths):
    """Provide a reusable waitable inotify notification, or None for polling."""
    import asyncio
    import ctypes
    import os
    import sys
    from contextlib import contextmanager
    from pathlib import Path

    @contextmanager
    def watch():
        # Directory watches detect files created or renamed into place.
        mask = 0x00000002 | 0x00000004 | 0x00000008 | 0x00000080 | 0x00000100 | 0x00000200 | 0x00000400 | 0x00000800
        loop = asyncio.get_running_loop()
        if sys.platform != "linux" or not hasattr(loop, "add_reader"):
            yield None
            return
        libc = ctypes.CDLL(None, use_errno=True)
        init = getattr(libc, "inotify_init1", None)
        add_watch = getattr(libc, "inotify_add_watch", None)
        if init is None or add_watch is None:
            yield None
            return
        init.argtypes = [ctypes.c_int]
        init.restype = ctypes.c_int
        add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
        add_watch.restype = ctypes.c_int
        fd = init(os.O_NONBLOCK | os.O_CLOEXEC)
        if fd < 0:
            yield None
            return
        changed = loop.create_future()
        registered = False

        def notification(*, consumed=False):
            nonlocal changed
            if consumed and changed.done():
                changed = loop.create_future()
            return changed

        def notify():
            try:
                while os.read(fd, 65536):
                    pass
            except BlockingIOError:
                pass
            if not changed.done():
                changed.set_result(None)

        try:
            try:
                directories = {os.path.abspath(os.fspath(Path(path).parent))
                               for path in paths.values() if path is not None}
                watched = False
                for directory in directories:
                    if add_watch(fd, os.fsencode(directory), mask) >= 0:
                        watched = True
                if watched:
                    loop.add_reader(fd, notify)
                    registered = True
            except (OSError, NotImplementedError):
                pass
            if not registered:
                os.close(fd)
                fd = None
            yield notification if registered else None
        finally:
            if fd is not None:
                try:
                    if registered:
                        loop.remove_reader(fd)
                finally:
                    os.close(fd)

    return watch()


@portable
async def wait_for_output_change(poll_interval, *, wakeup=None, stop=None, changed=None):
    """Wait for a new notification without cancelling borrowed futures."""
    import asyncio

    file_change = changed() if changed is not None else None
    pending = [future for future in (wakeup, stop, file_change) if future is not None]
    if pending:
        await asyncio.wait(pending, timeout=poll_interval,
                           return_when=asyncio.FIRST_COMPLETED)
    else:
        await asyncio.sleep(poll_interval)
    if changed is not None:
        changed(consumed=True)


@portable
def open_output_sources(paths, sources, *, required=False):
    """Populate the observer's sources for the selected, distinct stream paths."""
    for kind, path in paths.items():
        if kind not in sources:
            try:
                sources[kind] = open(path, "rb", buffering=0)
            except FileNotFoundError:
                if required:
                    raise


@portable
@depends_on(_close_distinct)
def close_output_sources(sources):
    """Retire all owned sources, even if closing one of them fails."""
    try:
        _close_distinct(sources.values())
    finally:
        sources.clear()


@portable
@depends_on(open_output_sources)
def output_sizes(paths, sources, *, required=False):
    import os

    open_output_sources(paths, sources, required=required)
    return {kind: os.fstat(sources[kind].fileno()).st_size if kind in sources else 0
            for kind in paths}


@portable
def output_remaining(offsets, sizes):
    """Whether any selected cursor has not reached its observed end."""
    return any(size > 0 and (offsets[kind] is None or offsets[kind] < size)
               for kind, size in sizes.items() if kind in offsets)


@portable
@depends_on(open_output_sources)
def read_output_chunks(paths, offsets, sources, *, max_sizes=None, chunk_size=65536):
    """Read bounded chunks from the original files, never a replacement path.

    A None cursor starts at EOF; numeric cursors cannot silently rewind.
    A frozen range already has its sources opened by output_sizes().
    """
    import os

    if max_sizes is None:
        open_output_sources(paths, sources)
    for kind in paths:
        source = sources.get(kind)
        if source is None and max_sizes is None:
            continue  # A growing file may still be created.
        size = os.fstat(source.fileno()).st_size if source is not None else 0
        offset = offsets[kind]
        if offset is not None and size < offset:
            raise ValueError(f"Offset is beyond the spool: {paths[kind]}")
        end = size if max_sizes is None else min(size, max_sizes[kind])
        if offset is None:
            offsets[kind] = end
            continue
        remaining = min(chunk_size, end - offset)
        if remaining <= 0:
            continue
        if hasattr(os, "pread"):
            data = os.pread(source.fileno(), remaining, offset)
        else:
            source.seek(offset)
            data = source.read(remaining)
        if data:
            # Commit only after the caller has successfully delivered this
            # chunk. A failed second channel must not consume its bytes.
            yield kind, offset, data
        offsets[kind] = offset + len(data)


@portable
@depends_on(output_notifications, wait_for_output_change, read_output_chunks, output_sizes, output_remaining)
async def follow_growing_files(paths, emit, completion, *, offsets, sources, poll_interval,
                               stop=None, required=False):
    """Drain selected named paths and borrowed sources; None means completion is known."""
    import asyncio
    import inspect
    from contextlib import nullcontext

    if poll_interval <= 0:
        raise ValueError("poll_interval must be positive")

    def active():
        return stop is None or not stop.done()

    if not active():
        return False
    completed = completion is None or completion.done()
    with (nullcontext() if completed else output_notifications(paths)) as changed:
        limits = None
        while active():
            if limits is None and (completion is None or completion.done()):
                if completion is not None:
                    completion.result()
                limits = output_sizes(paths, sources, required=required)
                if not active():
                    return False
            copied = False
            for kind, offset, data in read_output_chunks(paths, offsets, sources, max_sizes=limits):
                if not active():
                    break
                pending = emit(kind, data, offset=offset)
                if inspect.isawaitable(pending):
                    await pending
                copied = True
            if not active():
                return False
            if limits is not None:
                if not output_remaining(offsets, limits):
                    return True
                if not copied:
                    return False
            elif completion.done():
                # Freeze the terminal range before another read or await.
                continue
            if copied:
                await asyncio.sleep(0)
            else:
                await wait_for_output_change(poll_interval, wakeup=completion, stop=stop, changed=changed)
        return False


@portable
@depends_on(follow_growing_files, close_output_sources, validate_offsets, select_stream_paths)
async def controlled_named_files(completion, emit, *, stdout_path=None, stderr_path=None,
                                 stdout_offset=0, stderr_offset=0, poll_interval=0.2,
                                 output=True, control=None, cancel=None, required=False):
    """Wait for native completion independently of an optional file reader.

    The reader is created only for an active subscription. It is stopped
    cooperatively, never in the middle of an output frame. A failed reader
    stays stopped until another explicit follow request. Already-open file
    descriptors are retained across pauses; no reading or watching takes
    place while unsubscribed. The completion
    awaitable owns the backend's native wait; a dict supplies already known
    completion (empty for delivery-only replay). None selects client-supplied
    completion through the control channel, also returning only delivery facts.
    Only pending completion needs an owned future.
    Required named spools must exist when the terminal range is frozen;
    growing scheduler files may instead be absent. A Direct execution can provide its native cancellation callback.
    Control EOF ends an incomplete observation, not the detached execution.
    """
    import asyncio

    if completion is None:
        if control is None:
            raise ValueError("Client-managed completion requires a control channel")
        waiting = asyncio.get_running_loop().create_future()
    elif isinstance(completion, dict):
        waiting = None
    else:
        waiting = asyncio.ensure_future(completion)
    paths = {"out": stdout_path, "err": stderr_path}
    offsets = {"out": stdout_offset, "err": stderr_offset}
    controls = tail = stop = None
    drained = False
    output_error = None
    sources = {}

    async def read(stop=None):
        nonlocal output_error
        try:
            return await follow_growing_files(
                paths, emit, waiting, offsets=offsets, poll_interval=poll_interval,
                stop=stop, sources=sources, required=required,
            )
        except Exception as exc:
            output_error = output_error or str(exc) or type(exc).__name__
            return False

    def start():
        nonlocal tail, stop, drained
        if not paths:
            drained = True
            return
        stop = asyncio.get_running_loop().create_future() if control is not None else None
        tail = asyncio.create_task(read(stop))

    def retire_tail():
        nonlocal tail, stop, drained
        drained = tail.result()
        tail = stop = None

    def native_pending():
        return waiting is not None and not waiting.done()

    try:
        try:
            # Validate before reading or waiting for the native operation. The
            # finally block also retires a supplied completion coroutine on error.
            validate_offsets(paths, offsets)
            paths = select_stream_paths(paths)
            if control is None and (not native_pending() or not output or not paths):
                if waiting is not None:
                    completion = await waiting
                    waiting = None
                drained = output and (not paths or await read())
            else:
                if output:
                    start()
                while native_pending() or tail is not None:
                    if control is not None and controls is None:
                        controls = asyncio.create_task(control.readline())
                    tasks = [task for task in (waiting if native_pending() else None, controls, tail)
                             if task is not None]
                    done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    if waiting in done:
                        waiting.result()  # A failed native wait is not a reader error.
                    if tail in done:
                        retire_tail()
                    if controls in done:
                        line = controls.result()
                        controls = None
                        if not line:
                            if native_pending() or tail is not None:
                                raise ConnectionError("File observation disconnected")
                            continue
                        command = line.strip()
                        if command == b"cancel" and cancel is not None:
                            if native_pending():
                                cancel()
                        elif command == b"complete" and completion is None:
                            if waiting.done():
                                raise ValueError("Duplicate observation completion")
                            waiting.set_result({})
                        elif command == b"follow":
                            if tail is None and not drained:
                                start()
                        elif command == b"unfollow":
                            if tail is not None:
                                stop.set_result(None)
                                # Complete the current write and retire the reader
                                # before servicing the next command.
                                await asyncio.wait((tail,))
                                retire_tail()
                            drained = False
                        else:
                            raise ValueError("Unknown observation control command")
            facts = completion if waiting is None else await waiting
        finally:
            tasks = [task for task in (waiting, controls, tail) if task is not None]
            for task in tasks:
                if not task.done():
                    task.cancel()
            try:
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                close_output_sources(sources)
    except (OSError, asyncio.CancelledError) as exc:
        # A disconnected reader or interrupted cleanup is not a new native
        # outcome. Keep known terminal facts, including publication status.
        facts = completion if waiting is None else (
            waiting.result() if waiting.done() and not waiting.cancelled()
            and waiting.exception() is None else None
        )
        if not isinstance(facts, dict) or (
            facts and facts.get("state") not in ("finished", "failed", "cancelled")
        ):
            raise
        output_error = output_error or str(exc) or "Output observation interrupted"

    if control is not None or cancel is not None or output_error is not None:
        facts = dict(facts)
        if control is not None or cancel is not None:
            facts["output_drained"] = drained
        if output_error is not None:
            facts["output_error"] = output_error
    return facts


@portable
@depends_on(controlled_named_files)
async def observe_named_files(complete, *, emit, **options):
    """Observe files until completion, without borrowing native status facts."""
    await emit("terminal", await controlled_named_files({} if complete else None, emit, **options))
