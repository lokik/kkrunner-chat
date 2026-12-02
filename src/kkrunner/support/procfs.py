"""Portable Linux process identity observations."""

from kkrunner.support.decorators import depends_on, portable


@portable
def read_proc_stat(path):
    """Return (alive, group ID, session ID, start ticks) from Linux procfs."""
    with open(path, "rb") as source:
        fields = source.read().rsplit(b")", 1)[1].decode("ascii").split()
    start = int(fields[19])
    if start < 0:
        raise ValueError("Invalid kernel start time")
    return fields[0] not in ("Z", "X", "x"), int(fields[2]), int(fields[3]), start


@portable
def read_boot_id():
    """Return a verified canonical kernel boot UUID."""
    from uuid import UUID

    with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as source:
        boot = source.read().strip()
    if str(UUID(boot)) != boot:
        raise ValueError("Invalid kernel boot identity")
    return boot


@portable
@depends_on(read_proc_stat)
def read_process_stat(pid):
    """Distinguish a missing PID from inaccessible procfs data."""
    import os

    try:
        return read_proc_stat(f"/proc/{pid}/stat")
    except FileNotFoundError:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return None
        except OverflowError as exc:
            raise ValueError("Invalid process PID") from exc
        raise
