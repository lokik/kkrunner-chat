"""Slurm-native status and submission recovery."""

from __future__ import annotations

import hashlib
import re
import subprocess
from datetime import datetime

from kkrunner.backends.support.scheduler import scheduler_status
from kkrunner.execution import ExecutionStatus, RunState


_SLURM_STATE_MAP = {
    "PENDING": RunState.QUEUED,
    "CONFIGURING": RunState.QUEUED,
    "SUSPENDED": RunState.QUEUED,
    "REQUEUED": RunState.QUEUED,
    "REQUEUE_FED": RunState.QUEUED,
    "REQUEUE_HOLD": RunState.QUEUED,
    "SPECIAL_EXIT": RunState.QUEUED,
    "RESV_DEL_HOLD": RunState.QUEUED,
    "STOPPED": RunState.RUNNING,
    "SIGNALING": RunState.RUNNING,
    "STAGE_OUT": RunState.RUNNING,
    "RUNNING": RunState.RUNNING,
    "COMPLETING": RunState.RUNNING,
    "RESIZING": RunState.RUNNING,
    "COMPLETED": RunState.FINISHED,
    "CANCELLED": RunState.CANCELLED,
    "CANCELED": RunState.CANCELLED,
    "BOOT_FAIL": RunState.FAILED,
    "DEADLINE": RunState.FAILED,
    "FAILED": RunState.FAILED,
    "NODE_FAIL": RunState.FAILED,
    "OUT_OF_MEMORY": RunState.FAILED,
    "PREEMPTED": RunState.FAILED,
    "REVOKED": RunState.FAILED,
    "TIMEOUT": RunState.FAILED,
}


def scheduler_command(command, cluster, *args):
    return (command, *(("-M", cluster) if cluster else ()), *args)


def _scheduler_output(argv):
    return subprocess.run(
        tuple(argv), check=True, capture_output=True, text=True, timeout=30,
    ).stdout


def _slurm_state(value):
    value = (value or "").strip().upper().split("+", 1)[0].split(" ", 1)[0]
    return _SLURM_STATE_MAP.get(value, RunState.UNKNOWN)


def _slurm_exit_code(value):
    if not value:
        return None
    code, _, signal = value.partition(":")
    try:
        return -int(signal) if signal and int(signal) else int(code)
    except ValueError:
        return None


def _controller_statuses(identities, cluster=None):
    """Observe retained controller facts for full identities in one request."""
    ids = {identity[0] for identity in identities}
    args = ("--oneliner", "show", "job")
    if len(ids) == 1:
        args += (next(iter(ids)),)
    output = _scheduler_output(scheduler_command("scontrol", cluster, *args))
    records = {}
    for line in output.splitlines():
        # Only read the fixed, whitespace-free status fields. Paths and
        # comments can contain strings that look like subsequent fields.
        if not line.startswith("JobId="):
            continue
        fields = {}
        for match in re.finditer(r"(?:^|\s)(JobId|JobName|Name|JobState|ExitCode)=(\S+)", line):
            fields.setdefault(match.group(1), match.group(2))
        identity = (fields.get("JobId"), fields.get("JobName", fields.get("Name")))
        if identity in identities:
            records[identity] = _unambiguous_facts(
                records.get(identity), _facts(fields.get("JobState"), fields.get("ExitCode")),
                "Ambiguous Slurm controller states",
            )
    return records


def submission_marker(run_id):
    """Short, scheduler-safe lookup marker for an arbitrary valid Run ID."""
    return "kkrunner:" + hashlib.blake2s(run_id.encode("utf8"), digest_size=16).hexdigest()


def _identity_rows(output, columns):
    """Read pipe-delimited scheduler rows for individual native jobs."""
    for line in output.splitlines():
        fields = line.split("|")
        if len(fields) == columns:
            native_id, name = (field.strip() for field in fields[:2])
            if re.fullmatch(r"[1-9][0-9]*", native_id):
                yield (native_id, name), fields[2:]


def _accounting_rows(cluster, *filters, fields=()):
    """Query native job identities, optionally with additional accounting facts."""
    columns = ("JobIDRaw", "JobName%64", *fields)
    output = _scheduler_output(scheduler_command(
        "sacct", cluster, "--local", "-X", "--duplicates", "-n", "-P", *filters,
        "--format=" + ",".join(columns),
    ))
    return _identity_rows(output, len(columns))


def _slurm_time(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone()
    return parsed.strftime("%Y-%m-%dT%H:%M:%S")


def _facts(state, code=None, message=None):
    state = _slurm_state(state)
    return_code = _slurm_exit_code(code) if state.is_terminal else None
    return scheduler_status(state, return_code, message)


def _unambiguous_facts(previous, facts, message):
    if previous is None or previous == facts:
        return facts
    return ExecutionStatus(RunState.UNKNOWN, message=message)


def _queue_statuses(cluster, accepts):
    """Observe matching controller identities without choosing conflicting rows."""
    output = _scheduler_output(scheduler_command(
        "squeue", cluster, "--local", "--noheader", "--me",
        "--states=all", "--format=%i|%j|%T",
    ))
    observed = {}
    for identity, (state,) in _identity_rows(output, 3):
        if not accepts(identity):
            continue
        observed[identity] = _unambiguous_facts(
            observed.get(identity), _facts(state), "Ambiguous Slurm queue states",
        )
    return observed


def statuses(identities, cluster=None):
    """Return facts only for the requested (numeric ID, unique job name).

    Controller state takes precedence over accounting, which may lag or
    describe an earlier attempt. No missing or mismatched identity proves
    completion. Each scheduler command is issued at most once per batch.
    """
    identities = set(identities)
    if not identities:
        return {}
    try:
        results = _queue_statuses(cluster, identities.__contains__)
    except (OSError, subprocess.SubprocessError) as exc:
        return {key: ExecutionStatus(RunState.UNKNOWN, message=str(exc)) for key in identities}
    # Retain terminal queue facts as fallback, but seek their exit codes.
    missing = identities - {key for key, facts in results.items() if not facts.state.is_terminal}
    if not missing:
        return results
    try:
        controller = _controller_statuses(missing, cluster)
    except (OSError, subprocess.SubprocessError):
        pass
    else:
        results.update(controller)
        missing.difference_update(controller)
    if not missing:
        return results
    try:
        rows = _accounting_rows(
            cluster, "-j", ",".join(sorted({key[0] for key in missing})),
            fields=("State%32", "ExitCode", "Submit"),
        )
    except (OSError, subprocess.SubprocessError):
        rows = ()
    # Duplicates include old IDs and earlier requeue attempts. Match the
    # marker first, then choose the newest submission of that identity.
    accounting = {}
    for key, (state, code, submitted) in rows:
        if key not in missing:
            continue
        submitted = submitted.strip()
        facts = _facts(state, code)
        previous = accounting.get(key)
        if previous is None or submitted > previous[0]:
            accounting[key] = (submitted, facts)
        elif submitted == previous[0]:
            accounting[key] = (submitted, _unambiguous_facts(
                previous[1], facts, "Ambiguous Slurm accounting attempts",
            ))
    results.update({key: facts for key, (_, facts) in accounting.items()})
    for key in identities - results.keys():
        results[key] = ExecutionStatus(
            RunState.UNKNOWN, message=f"No matching retained Slurm state for job {key[0]}",
        )
    return results


def recover(run_id, *, submitted_at=None, cluster=None):
    """Recover the full native identity and any unambiguous active controller state."""
    marker = submission_marker(run_id)
    matches = {
        identity: facts if facts.state in (RunState.QUEUED, RunState.RUNNING) else None
        for identity, facts in _queue_statuses(cluster, lambda identity: identity[1] == marker).items()
    }
    if not matches and submitted_at is not None:
        matches = dict.fromkeys(
            identity for identity, _ in
            _accounting_rows(cluster, f"--starttime={_slurm_time(submitted_at)}")
            if identity[1] == marker
        )
    if len(matches) > 1:
        raise RuntimeError(f"Multiple Slurm jobs carry KKRunner run id {run_id!r}")
    # Missing rows are not proof that no submission occurred.
    return next(iter(matches.items()), None)
