"""Persistable process identity using kernel start time on Linux."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from uuid import UUID

from kkrunner.support.procfs import read_boot_id, read_process_stat


# One microsecond covers epoch-float roundoff on non-Linux platforms.
_TIME_TOLERANCE = 1e-6


@dataclass(frozen=True)
class ProcessIdentity:
    """PID and creation time, scoped to a kernel boot on Linux.

    Linux start_time is an integer kernel tick count; elsewhere it is epoch seconds.

    Construct from read() or deserialize with from_dict(); the internal constructor
    takes already interpreted values.
    Reads are observations, not an atomic guarantee that a process remains alive.
    Failed or unstable reads never establish identity. Non-Linux creation times
    retain the platform's wall-clock and timestamp-resolution limitations.
    """

    pid: int
    start_time: int | float
    time_basis: str
    boot_id: str | None = None

    def to_dict(self):
        return vars(self).copy()

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise ValueError("Invalid process identity")
        try:
            identity = cls(**value)
            pid, start, basis, boot = identity.pid, identity.start_time, identity.time_basis, identity.boot_id
            if type(pid) is int and pid > 0:
                if basis == "linux-ticks":
                    if type(start) is int and start >= 0 and str(UUID(boot)) == boot:
                        return identity
                elif (basis == "epoch" and boot is None and type(start) in (int, float)
                      and math.isfinite(start) and start >= 0):
                    return identity
        except (ValueError, TypeError, AttributeError, OverflowError):
            pass
        raise ValueError("Invalid process identity")

    @classmethod
    def read(cls, pid):
        """Read a live identity, return None for an absent/dead process, or raise on probe failure."""
        if type(pid) is not int or pid <= 0:
            return None
        observed = _read_process_identity(pid)
        return cls(pid, *observed) if observed is not None else None

    def is_running(self) -> bool | None:
        """True for the original live process, False for confirmed absence, None if unverified."""
        if (self.time_basis == "linux-ticks") != sys.platform.startswith("linux"):
            return None
        try:
            current = _read_process_identity(self.pid)
        except (OSError, ValueError, IndexError, OverflowError, RuntimeError):
            return None
        if current is None:
            return False
        start, basis, boot = current
        return (start == self.start_time and boot == self.boot_id if basis == "linux-ticks"
                else math.isclose(start, self.start_time, rel_tol=0.0, abs_tol=_TIME_TOLERANCE))


def _read_process_identity(pid):
    """Read observed start time, clock and boot without constructing an identity."""
    if sys.platform.startswith("linux"):
        boot_id = read_boot_id()
        observed = read_process_stat(pid)
        if observed is not None and observed[0]:
            return observed[3], "linux-ticks", boot_id
        return None

    import psutil

    try:
        process = psutil.Process(pid)
        created = process.create_time()
        if process.status() in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD) or not process.is_running():
            return None
        if type(created) not in (int, float) or not math.isfinite(created) or created < 0:
            raise ValueError("Invalid process creation time")
        return created, "epoch", None
    except psutil.NoSuchProcess:
        return None
    except psutil.Error as exc:
        raise OSError(str(exc)) from exc
