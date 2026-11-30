"""Portable Linux process identity observations."""

from kkrunner.support.decorators import portable


@portable
def read_proc_stat(path):
    """Read procfs fields after the parenthesized process name."""
    with open(path, "rb") as source:
        return source.read().rsplit(b")", 1)[1].decode("ascii").split()


@portable
def read_boot_id():
    """Return a verified canonical kernel boot UUID."""
    from uuid import UUID

    with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as source:
        boot = source.read().strip()
    if str(UUID(boot)) != boot:
        raise ValueError("Invalid kernel boot identity")
    return boot
