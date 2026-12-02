"""Portable observations of a direct process and its original process group."""


from kkrunner.backends.support.messages import status_reply
from kkrunner.support.decorators import depends_on, portable
from kkrunner.support.procfs import read_boot_id, read_proc_stat, read_process_stat


@portable
def read_ps_process(pid):
    """Read the process start string, group and liveness in one ps invocation."""
    import os
    import subprocess

    probe = subprocess.run(
        ("ps", "-p", str(pid), "-o", "lstart=", "-o", "pgid=", "-o", "stat="),
        capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"},
    )
    if probe.returncode not in (0, 1):
        raise OSError(probe.stderr.strip() or "Process query failed")
    fields = probe.stdout.split()
    if fields:
        _, _, _, _, _, group, state = fields
        return state[0] not in ("Z", "X"), int(group), None, "_".join(fields[:-2]).replace(":", "-")


@portable
@depends_on(read_proc_stat, read_boot_id, read_ps_process)
def direct_identity(pid):
    """Identify a newly launched group, or retain an opaque live-session identity."""
    import sys
    from uuid import uuid4

    try:
        if sys.platform.startswith("linux"):
            _, group, session, ticks = read_proc_stat(f"/proc/{pid}/stat")
            if group == session == pid:
                return f"direct:linux:{pid}:{ticks}:{read_boot_id()}"
        elif sys.platform == "darwin":
            observed = read_ps_process(pid)
            if observed is not None and observed[1] == pid:
                return f"direct:ps:{pid}:{observed[3]}:{pid}"
    except (OSError, ValueError, IndexError):
        pass
    return "direct:session:" + uuid4().hex


@portable
def parse_direct_identity(remote_id, kinds=("linux", "ps")):
    """Decode and validate a supported identity format, without target I/O."""
    parts = remote_id.split(":") if isinstance(remote_id, str) else ()
    if len(parts) != 5 or parts[0] != "direct" or parts[1] not in kinds:
        raise NotImplementedError("This direct run has no persistent PID/start-time identity; "
                                  "independent cancellation requires a verified Linux process identity.")
    try:
        pid = int(parts[2])
        if pid > 1:  # killpg(1, ...) is not a single-group operation on POSIX.
            if parts[1] == "ps":
                if parts[4] == str(pid) and parts[3]:
                    return pid, parts[3], None
            else:
                from uuid import UUID

                start = int(parts[3])
                if start >= 0 and str(UUID(parts[4])) == parts[4]:
                    return pid, start, parts[4]
    except ValueError:
        pass
    raise ValueError("Invalid direct process reference")


def cancel_unavailable_reason(backend_id):
    try:
        parse_direct_identity(backend_id, ("linux",))
    except (NotImplementedError, ValueError) as exc:
        return str(exc)
    return None


@portable
def leader_state(observed, pid, start):
    """Interpret a leader observation; absent/dead leaders require a group scan."""
    if observed is None:
        return None
    alive, group, session, ticks = observed
    if ticks != start:
        return "finished", "Original process identity ended; exit code unavailable"
    if group != pid or session not in (None, pid):
        return "unknown", "Original process group cannot be verified"
    if alive:
        return "running", None


@portable
@depends_on(read_proc_stat, leader_state)
def linux_group_state(pid, start):
    """Observe visible group members; requires a procfs view of the entire group."""
    import os

    # No signal is sent. An absent group needs no procfs enumeration.
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return None

    with os.scandir("/proc") as entries:
        for entry in entries:
            if not entry.name.isdecimal():
                continue
            try:
                observed = read_proc_stat(entry.path + "/stat")
            except FileNotFoundError:
                continue
            if entry.name == str(pid):
                result = leader_state(observed, pid, start)
                if result is not None:
                    return result
                continue
            alive, group, session, ticks = observed
            if group == pid and alive:
                if session != pid or ticks < start:
                    return "unknown", "Original process group cannot be verified"
                return "running", None


@portable
def ps_group_state(pid):
    import os
    import subprocess

    probe = subprocess.run(
        ("ps", "-e", "-o", "pgid=,stat="),
        capture_output=True, text=True, check=True,
        env={**os.environ, "LC_ALL": "C"},
    )
    if any(len(fields) >= 2 and fields[0] == str(pid) and fields[1][0] not in ("Z", "X")
           for fields in map(str.split, probe.stdout.splitlines())):
        return "running", None


@portable
@depends_on(read_process_stat, read_ps_process, leader_state, linux_group_state, ps_group_state)
def observe_group(pid, start, boot, read_boot):
    """Observe the group best effort, assuming its members are visible to us.

    This does not make identity verification and signalling atomic.
    """
    import sys
    from subprocess import SubprocessError

    linux = boot is not None
    if linux != sys.platform.startswith("linux"):
        yield "unknown", ("Linux process identity cannot be verified on this host" if linux
                          else "Non-Linux process identity cannot be verified on this host")
        return
    read = read_process_stat if linux else read_ps_process
    try:
        if linux and read_boot() != boot:
            yield "finished", "Process belongs to an earlier boot; exit code unavailable"
            return
        while True:
            result = leader_state(read(pid), pid, start)
            if result is None:
                result = (linux_group_state(pid, start) if linux else ps_group_state(pid))
                if result and result[0] == "running":
                    # Recheck the leader after member discovery.
                    result = leader_state(read(pid), pid, start) or result
                result = result or ("finished", "Process ended; exit code unavailable")
            yield result
            if result[0] != "running":
                return
    except (OSError, ValueError, IndexError, SubprocessError) as exc:
        yield "unknown", f"Cannot verify process identity or group: {exc}"


@portable
@depends_on(parse_direct_identity, observe_group)
def observe_process(remote_id, read_boot):
    """Decode once, then observe only dynamic group facts."""
    try:
        identity = parse_direct_identity(remote_id)
    except NotImplementedError:
        yield "unknown", "A verifiable direct process identity is unavailable"
    except ValueError:
        yield "unknown", "Invalid direct process identity"
    else:
        yield from observe_group(*identity, read_boot)


@portable
@depends_on(status_reply)
def direct_status(state, error):
    """Encode the current group observation."""
    return status_reply(state, error=error, output_pending=None if state in ("finished", "cancelled") else False)


@portable
@depends_on(observe_group, parse_direct_identity, direct_status, read_boot_id)
def cancel_process(remote_id, *, timeout=1.0):
    """Stop the verified original Linux group, including surviving descendants."""
    import os
    import signal
    import time

    pid, start, boot = parse_direct_identity(remote_id, ("linux",))
    if type(timeout) not in (int, float) or not 0 <= timeout <= 30:
        raise ValueError("Cancellation timeout must be between 0 and 30 seconds")
    observations = observe_group(pid, start, boot, read_boot_id)
    state, error = next(observations)
    if state != "running":
        return direct_status(state, error)

    for signum, duration in ((signal.SIGTERM, timeout), (signal.SIGKILL, min(1.0, max(0.1, timeout)))):
        try:
            os.killpg(pid, signum)
        except ProcessLookupError:
            if signum == signal.SIGTERM:
                return direct_status("finished", "Process exited before cancellation; exit status unavailable")
            return direct_status("cancelled", None)
        deadline = time.monotonic() + duration
        for state, error in observations:
            remaining = deadline - time.monotonic()
            if state != "running" or remaining <= 0:
                break
            time.sleep(min(0.05, remaining))
        if state != "running":
            break
    if state == "finished":
        return direct_status("cancelled", None)
    return direct_status(state, "Cancellation signal sent; termination not yet verified"
                         if state == "running" else error)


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
