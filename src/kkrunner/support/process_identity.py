"""Persistable process identity using kernel start time on Linux."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from uuid import UUID

from kkrunner.support.procfs import read_boot_id, read_proc_stat


# One microsecond covers epoch-float roundoff on non-Linux platforms.
_TIME_TOLERANCE = 1e-6


def _same_time(first, second):
    return math.isclose(first, second, rel_tol=0.0, abs_tol=_TIME_TOLERANCE)


@dataclass(frozen=True)
class ProcessIdentity:
    """PID and creation time, scoped to a kernel boot on Linux.

    Linux start_time is an integer kernel tick count; elsewhere it is epoch seconds.

    Reads are observations, not an atomic guarantee that a process remains alive.
    Failed or unstable reads never establish identity. Non-Linux creation times
    retain the platform's wall-clock and timestamp-resolution limitations.
    """

    pid: int
    start_time: int | float
    time_basis: str
    boot_id: str | None = None

    def __post_init__(self):
        if type(self.pid) is not int or self.pid <= 0:
            raise ValueError("Invalid process identity")
        if self.time_basis == "linux-ticks":
            if type(self.start_time) is not int or self.start_time < 0:
                raise ValueError("Invalid process identity")
            try:
                valid_boot = str(UUID(self.boot_id)) == self.boot_id
            except (ValueError, TypeError, AttributeError):
                valid_boot = False
            if not valid_boot:
                raise ValueError("Invalid process identity: invalid kernel boot identity")
        elif (
            self.time_basis != "epoch"
            or self.boot_id is not None
            or type(self.start_time) not in (int, float)
            or not math.isfinite(self.start_time)
            or self.start_time < 0
        ):
            raise ValueError("Invalid process identity")

    def to_dict(self):
        return {
            "pid": self.pid, "start_time": self.start_time,
            "time_basis": self.time_basis, "boot_id": self.boot_id,
        }

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise ValueError("Invalid process identity")
        try:
            return cls(**value)
        except (OverflowError, TypeError) as exc:
            raise ValueError("Invalid process identity") from exc

    @classmethod
    def read(cls, pid):
        """Read a live identity, return None for an absent/dead process, or raise on probe failure."""
        if type(pid) is not int or pid <= 0:
            return None
        if sys.platform.startswith("linux"):
            boot_id = read_boot_id()
            try:
                fields = read_proc_stat(f"/proc/{pid}/stat")
            except FileNotFoundError:
                # A hidden or unmounted procfs can also report ENOENT.
                import os
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    return None
                raise
            if fields[0] in ("Z", "X", "x"):
                return None
            return cls(pid, int(fields[19]), "linux-ticks", boot_id)

        import psutil

        try:
            process = psutil.Process(pid)
            created = process.create_time()
            if process.status() in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD) or not process.is_running():
                return None
            return cls(pid, created, "epoch")
        except psutil.NoSuchProcess:
            return None
        except psutil.Error as exc:
            raise OSError(str(exc)) from exc

    def is_running(self) -> bool | None:
        """True for the original live process, False for confirmed absence, None if unverified."""
        if (self.time_basis == "linux-ticks") != sys.platform.startswith("linux"):
            return None
        try:
            current = self.read(self.pid)
        except (OSError, ValueError, IndexError, OverflowError, RuntimeError):
            return None
        return (
            current is not None
            and current.boot_id == self.boot_id
            and (
                current.start_time == self.start_time if self.time_basis == "linux-ticks"
                else _same_time(current.start_time, self.start_time)
            )
        )
