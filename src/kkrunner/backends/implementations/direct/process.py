"""Portable observations of a direct process and its original process group."""


from kkrunner.backends.support.messages import status_reply
from kkrunner.support.decorators import depends_on, portable
from kkrunner.support.procfs import read_boot_id, read_proc_stat


@portable
def parse_cancel_identity(remote_id):
    """Parse a verifiable Linux identity without contacting or signalling a process."""
    from uuid import UUID

    parts = remote_id.split(":") if isinstance(remote_id, str) else ()
    if len(parts) != 4 or parts[0] != "direct":
        raise NotImplementedError(
            "This direct run has no persistent PID/start-time identity; "
            "cancellation after restart is not safe for older runs."
        )
    try:
        pid = int(parts[1])
        started = int(parts[2])
        boot = str(UUID(parts[3]))
        if pid <= 0 or started < 0 or boot != parts[3]:
            raise ValueError("Invalid direct process reference")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid direct process reference") from exc
    return pid, started, boot


@portable
@depends_on(read_proc_stat, read_boot_id)
def observe_linux_process(pid, start, boot):
    """Observe the original group using a parsed Linux process identity."""
    import os
    import sys

    if not sys.platform.startswith("linux"):
        return "unknown", "Linux process identity cannot be verified on this host"
    try:
        current_boot = read_boot_id()
        if current_boot != boot:
            return "finished", "Process belongs to an earlier boot; exit code unavailable"
        try:
            fields = read_proc_stat(f"/proc/{pid}/stat")
            if int(fields[19]) != start:
                return "finished", "Original process identity ended; exit code unavailable"
            if int(fields[2]) != pid or int(fields[3]) != pid:
                return "unknown", "Original process group cannot be verified"
            if fields[0] not in ("Z", "X", "x"):
                return "running", None
        except FileNotFoundError:
            pass  # Its children can retain the original group and session.

        with os.scandir("/proc") as entries:
            for entry in entries:
                if not entry.name.isdecimal():
                    continue
                try:
                    fields = read_proc_stat(entry.path + "/stat")
                except FileNotFoundError:
                    continue
                if int(fields[2]) != pid or fields[0] in ("Z", "X", "x"):
                    continue
                if int(fields[3]) != pid or int(fields[19]) < start:
                    return "unknown", "Original process group cannot be verified"
                return "running", None
    except (OSError, ValueError, IndexError) as exc:
        return "unknown", f"Cannot verify process identity or group: {exc}"
    return "finished", "Process ended; exit code unavailable"


@portable
@depends_on(parse_cancel_identity, observe_linux_process)
def observe_process(remote_id):
    """Return (state, explanation), including descendants of an ended leader.

    A Linux group is identified by its leader's PID/start ticks and boot UUID.
    Unknown observations never authorize signalling. No KKRunner installation
    or third-party module is required on the target.
    """
    if isinstance(remote_id, str) and remote_id.startswith("direct:"):
        try:
            pid, start, boot = parse_cancel_identity(remote_id)
        except NotImplementedError:
            return "unknown", "A verifiable direct process identity is unavailable"
        except ValueError:
            return "unknown", "Invalid direct process identity"
        return observe_linux_process(pid, start, boot)

    parts = remote_id.split(":") if isinstance(remote_id, str) else ()
    if len(parts) != 4 or parts[0] != "ps":
        return "unknown", "A verifiable direct process identity is unavailable"
    import sys
    try:
        pid = int(parts[1])
        if pid <= 0:
            raise ValueError("Invalid PID")
    except ValueError:
        return "unknown", "Invalid direct process identity"
    if sys.platform.startswith("linux"):
        return "unknown", "Non-Linux process identity cannot be verified on this host"
    if parts[3] != str(pid):
        return "unknown", "Invalid process group identity"
    import os
    import subprocess

    env = {**os.environ, "LC_ALL": "C"}
    try:
        probe = subprocess.run(
            ("ps", "-p", str(pid), "-o", "lstart=", "-o", "stat="),
            capture_output=True, text=True, check=False,
            env=env,
        )
        if probe.returncode not in (0, 1):
            return "unknown", probe.stderr.strip() or "Process query failed"
        fields = probe.stdout.split()
        if fields and "_".join(fields[:-1]).replace(":", "-") != parts[2]:
            return "finished", "Original process identity ended; exit code unavailable"
        if fields and fields[-1][0] not in ("Z", "X"):
            return "running", None
        probe = subprocess.run(
            ("ps", "-e", "-o", "pgid=,stat="),
            capture_output=True, text=True, check=True,
            env=env,
        )
        for line in probe.stdout.splitlines():
            fields = line.split()
            if (len(fields) >= 2 and fields[0].isdigit()
                    and int(fields[0]) == pid and fields[1][0] not in ("Z", "X")):
                return "running", None
    except (OSError, subprocess.CalledProcessError):
        return "unknown", "Cannot verify process-group members"
    return "finished", "Process ended; exit code unavailable"


@portable
@depends_on(observe_process, status_reply)
def direct_status(remote_id: str):
    """Observe termination of the whole job, without asserting success."""
    state, error = observe_process(remote_id)
    return status_reply(state, error=error, output_pending=None if state == "finished" else False)


@portable
async def wait_direct_group(observe, poll_interval):
    """Wait for a final observation of the original process group."""
    import asyncio

    while True:
        facts = observe()
        if facts["state"] != "running":
            return facts
        await asyncio.sleep(poll_interval)


@portable
async def wait_detached_process(process):
    """Wait for an owned Popen child without an asyncio subprocess transport.

    Closing or cancelling this wait releases only the observation resources.
    On Linux a pidfd becomes readable on exit; older kernels and other
    platforms use nonblocking Popen.poll().
    """
    import asyncio
    import errno
    import os
    import sys

    code = process.poll()
    if code is not None:
        return code

    if sys.platform.startswith("linux") and hasattr(os, "pidfd_open"):
        try:
            fd = os.pidfd_open(process.pid)
        except OSError as exc:
            if exc.errno not in (errno.ENOSYS, errno.EINVAL, errno.EPERM,
                                 errno.EACCES, errno.ESRCH, errno.ENODEV):
                raise
        else:
            try:
                loop = asyncio.get_running_loop()
                ready = asyncio.Event()
                loop.add_reader(fd, ready.set)
                try:
                    await ready.wait()
                finally:
                    loop.remove_reader(fd)
                # Readability means this child has exited; reap it and obtain
                # its native exit code without blocking on a running process.
                return process.wait()
            finally:
                os.close(fd)

    while (code := process.poll()) is None:
        await asyncio.sleep(0.1)
    return code
