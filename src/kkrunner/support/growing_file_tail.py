"""Incremental observation of growing files, shared by local and remote runners.

Like GNU tail -f, use inotify where available and recheck periodically where
filesystem notifications are unsupported or not forwarded (notably some network
filesystems). Ordinary file EOF is not a waitable event, even under asyncio.
"""

from __future__ import annotations

from kkrunner.files.streams import _close_distinct, deliver_output, select_stream_paths, validate_offsets
from kkrunner.support.decorators import depends_on, portable


@portable
def output_notifications(paths):
    """Provide an optional inotify event; own only the directory watches."""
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
        changed = asyncio.Event()
        registered = False

        def notify():
            try:
                while os.read(fd, 65536):
                    pass
            except BlockingIOError:
                pass
            changed.set()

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
            yield changed if registered else None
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

    pending = [future for future in (wakeup, stop) if future is not None]
    file_change = None
    if changed is not None:
        file_change = asyncio.create_task(changed.wait())
        pending.append(file_change)
    if not pending:
        await asyncio.sleep(poll_interval)
        return
    try:
        await asyncio.wait(pending, timeout=poll_interval,
                           return_when=asyncio.FIRST_COMPLETED)
    finally:
        if file_change is not None:
            file_change.cancel()
            await asyncio.gather(file_change, return_exceptions=True)
    if changed is not None:
        changed.clear()


@portable
def open_output_sources(paths, sources):
    """Populate the observer's sources for the selected, distinct stream paths."""
    for kind, path in paths.items():
        if kind not in sources:
            try:
                sources[kind] = open(path, "rb", buffering=0)
            except FileNotFoundError:
                continue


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
def output_sizes(paths, sources):
    import os

    open_output_sources(paths, sources)
    return {kind: os.fstat(sources[kind].fileno()).st_size if kind in sources else 0
            for kind in paths}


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
        if kind not in sources:
            continue
        source = sources[kind]
        size = os.fstat(source.fileno()).st_size
        offset = offsets[kind]
        if offset is None:
            offsets[kind] = size if max_sizes is None else min(size, max_sizes[kind])
            continue
        if size < offset:
            raise ValueError(f"Offset is beyond the spool: {paths[kind]}")
        remaining = chunk_size if max_sizes is None else min(chunk_size, max(0, max_sizes[kind] - offset))
        if size == offset or remaining == 0:
            continue
        if hasattr(os, "pread"):
            data = os.pread(source.fileno(), remaining, offset)
        else:
            source.seek(offset)
            data = source.read(remaining)
        if data:
            # Commit only after the caller has successfully delivered this
            # chunk. A failed second channel must not consume its bytes.
            yield kind, data
        offsets[kind] = offset + len(data)


@portable
@depends_on(output_notifications, wait_for_output_change, read_output_chunks, output_sizes, select_stream_paths)
async def follow_growing_files(paths, emit, completion, *, offsets, sources, poll_interval,
                               stop=None):
    """Drain borrowed sources; None means native completion is already known."""
    import asyncio
    import inspect
    from contextlib import nullcontext

    if poll_interval <= 0:
        raise ValueError("poll_interval must be positive")

    def active():
        return stop is None or not stop.done()

    if not active():
        return False
    paths = select_stream_paths(paths)
    completed = completion is None or completion.done()
    with (nullcontext() if completed else output_notifications(paths)) as changed:
        limits = None
        if active() and completed:
            if completion is not None:
                completion.result()  # Propagate native failure without copying its result.
            limits = output_sizes(paths, sources)
        while active():
            copied = False
            for kind, data in read_output_chunks(paths, offsets, sources, max_sizes=limits):
                if not active():
                    break
                pending = emit(kind, data)
                if inspect.isawaitable(pending):
                    await pending
                copied = True
            just_completed = limits is None and completion is not None and completion.done()
            if just_completed:
                completion.result()
                if active():
                    limits = output_sizes(paths, sources)
            if limits is not None or just_completed:
                if not active() or limits is None:
                    return False
                if all(size == 0 or offsets[kind] is not None and offsets[kind] >= size
                       for kind, size in limits.items()):
                    return True
                if not copied:
                    # Bytes may have appeared since the preceding read. Try the
                    # newly frozen range once before declaring it undeliverable.
                    if just_completed:
                        continue
                    return False
            if copied:
                await asyncio.sleep(0)
            else:
                await wait_for_output_change(poll_interval, wakeup=completion, stop=stop, changed=changed)
        return False


@portable
@depends_on(follow_growing_files, close_output_sources, deliver_output, validate_offsets)
async def observe_file_subscription(completion, paths, sinks, offsets, control, *,
                                    output, poll_interval, cancel=None):
    """Wait for native completion independently of an optional file reader.

    The reader is created only for an active subscription. It is stopped
    cooperatively, never in the middle of an output frame. A failed reader
    stays stopped until another explicit follow request. Already-open file
    descriptors are retained across pauses; no reading or watching takes
    place while unsubscribed. The completion
    awaitable owns the backend's native wait; a dict supplies already known
    native facts for replay. None selects client-supplied completion through
    the control channel. Only pending completion needs an owned future.
    Return native facts with invocation-local output delivery information.
    A Direct execution can also provide its native cancellation callback.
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
    controls = tail = stop = None
    drained = False
    output_error = None
    sources = {}

    def reply(facts):
        if control is not None or cancel is not None or output_error is not None:
            facts = dict(facts)
            if control is not None or cancel is not None:
                facts["output_drained"] = drained
            if output_error is not None:
                facts["output_error"] = output_error
        return facts

    async def emit(kind, data):
        await deliver_output(sinks[kind], data)

    async def read(stop=None):
        try:
            return await follow_growing_files(
                paths, emit, waiting, offsets=offsets, poll_interval=poll_interval,
                stop=stop, sources=sources,
            ), None
        except Exception as exc:
            return False, str(exc)

    def start():
        nonlocal tail, stop, drained
        if not any(paths.values()):
            drained = True
            return
        stop = asyncio.get_running_loop().create_future() if control is not None else None
        tail = asyncio.create_task(read(stop))

    def retire_tail():
        nonlocal tail, stop, drained, output_error
        delivered, error = tail.result()
        drained = delivered and (stop is None or not stop.done())
        if error is not None:
            output_error = error
        tail = stop = None

    def native_pending():
        return waiting is not None and not waiting.done()

    try:
        # Validate before reading or waiting for the native operation. The
        # finally block also retires a supplied completion coroutine on error.
        validate_offsets(paths, offsets)
        if waiting is None and control is None:
            drained = output
            if output and any(paths.values()):
                drained, output_error = await read()
            return reply(completion)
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
                elif command.startswith(b"complete ") and completion is None:
                    import json
                    if waiting.done():
                        raise ValueError("Duplicate observation completion")
                    waiting.set_result(json.loads(command[9:]))
                elif command == b"follow":
                    if tail is None and not drained:
                        start()
                elif command == b"unfollow":
                    drained = False
                    if tail is not None:
                        stop.set_result(None)
                        # Complete the current write and retire the reader
                        # before servicing the next command.
                        await asyncio.wait((tail,))
                        retire_tail()
                else:
                    raise ValueError("Unknown observation control command")
        return reply(completion if waiting is None else await waiting)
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


@portable
@depends_on(observe_file_subscription)
async def controlled_named_files(completion, stdout, stderr, *, stdout_path=None, stderr_path=None,
                                 stdout_offset=0, stderr_offset=0, poll_interval=0.2,
                                 output=True, control=None):
    """Observe named output with pending or already known native completion."""
    return await observe_file_subscription(
        completion, {"out": stdout_path, "err": stderr_path},
        {"out": stdout, "err": stderr}, {"out": stdout_offset, "err": stderr_offset},
        control, output=output, poll_interval=poll_interval,
    )

