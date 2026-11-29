"""Slurm-native status and submission recovery."""

from __future__ import annotations

import hashlib
import re
import subprocess
from datetime import datetime

from kkrunner.execution import ExecutionStatus, FailurePhase, RunState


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


def _slurm_details(native_ids, cluster=None):
    """Fetch retained controller records in one request, even without accounting."""
    ids = set(native_ids)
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
        if fields.get("JobId") in ids:
            records.setdefault(fields["JobId"], fields)
    return records


def submission_marker(run_id):
    """Short, scheduler-safe lookup marker for an arbitrary valid Run ID."""
    return "kkrunner:" + hashlib.blake2s(run_id.encode("utf8"), digest_size=16).hexdigest()


def _slurm_current_matches(run_id, cluster=None):
    marker = submission_marker(run_id)
    output = _scheduler_output(scheduler_command(
        "squeue", cluster, "--local", "--noheader", "--me", "--states=all", "--format=%i|%j",
    ))
    matches = []
    for line in output.splitlines():
        fields = line.split("|")
        if len(fields) == 2:
            native_id, name = (field.strip() for field in fields)
            if name == marker and re.fullmatch(r"[1-9][0-9]*", native_id):
                matches.append(native_id)
    return tuple(matches)


def _slurm_time(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone()
    return parsed.strftime("%Y-%m-%dT%H:%M:%S")


def _slurm_accounting_matches(run_id, submitted_at, cluster=None):
    marker = submission_marker(run_id)
    output = _scheduler_output(
        scheduler_command(
            "sacct", cluster,
            "--local", "-X", "--duplicates",
            "-n",
            "-P",
            f"--starttime={_slurm_time(submitted_at)}",
            "--format=JobIDRaw,JobName%64",
        )
    )
    matches = []
    for line in output.splitlines():
        fields = line.split("|")
        if len(fields) == 2:
            native_id, name = (field.strip() for field in fields)
            if name == marker and re.fullmatch(r"[1-9][0-9]*", native_id):
                matches.append(native_id)
    return tuple(matches)


def _facts(state, code=None, message=None):
    state = _slurm_state(state)
    return_code = _slurm_exit_code(code) if state.is_terminal else None
    if state == RunState.FINISHED and return_code not in (None, 0):
        state = RunState.FAILED
    return ExecutionStatus(state, return_code,
                           FailurePhase.EXECUTION if state == RunState.FAILED else None,
                           message=message)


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
        output = _scheduler_output(scheduler_command(
            "squeue", cluster, "--local", "--noheader", "--me",
            "--states=all", "--format=%i|%j|%T",
        ))
    except (OSError, subprocess.SubprocessError) as exc:
        return {key: ExecutionStatus(RunState.UNKNOWN, message=str(exc)) for key in identities}
    queue = {}
    for line in output.splitlines():
        fields = line.strip().split("|")
        if len(fields) == 3:
            identity = (fields[0], fields[1])
            if identity in identities:
                queue[identity] = _facts(fields[2])
    results = {key: facts for key, facts in queue.items() if not facts.state.is_terminal}
    missing = identities - results.keys()
    if not missing:
        return results
    try:
        details = _slurm_details({key[0] for key in missing}, cluster)
    except (OSError, subprocess.SubprocessError):
        details = {}
    for key in missing:
        record = details.get(key[0], {})
        if record.get("JobName", record.get("Name")) == key[1]:
            results[key] = _facts(record.get("JobState"), record.get("ExitCode"))
    missing = identities - results.keys()
    if not missing:
        return results
    try:
        output = _scheduler_output(scheduler_command(
            "sacct", cluster, "--local", "-X", "--duplicates", "-n", "-P", "-j",
            ",".join(sorted({key[0] for key in missing})),
            "--format=JobIDRaw,JobName%64,State%32,ExitCode,Submit",
        ))
    except (OSError, subprocess.SubprocessError):
        output = ""
    # Duplicates include old IDs and earlier requeue attempts. Match the
    # marker first, then choose the newest submission of that identity.
    accounting = {}
    for line in output.splitlines():
        fields = line.split("|")
        if len(fields) != 5:
            continue
        key = (fields[0].strip(), fields[1].strip())
        if key not in missing:
            continue
        submitted = fields[4].strip()
        facts = _facts(fields[2], fields[3])
        previous = accounting.get(key)
        if previous is None or submitted > previous[0]:
            accounting[key] = (submitted, facts)
        elif submitted == previous[0] and facts != previous[1]:
            accounting[key] = (submitted, ExecutionStatus(
                RunState.UNKNOWN, message="Ambiguous Slurm accounting attempts",
            ))
    results.update({key: facts for key, (_, facts) in accounting.items()})
    for key in identities - results.keys():
        results[key] = queue.get(key, ExecutionStatus(
            RunState.UNKNOWN, message=f"No matching retained Slurm state for job {key[0]}",
        ))
    return results


def recover(run_id, *, submitted_at=None, cluster=None):
    """Recover only the native ID; paths were persisted before submission."""
    matches = set(_slurm_current_matches(run_id, cluster))
    if not matches and submitted_at is not None:
        matches = set(_slurm_accounting_matches(run_id, submitted_at, cluster))
    if len(matches) > 1:
        raise RuntimeError(f"Multiple Slurm jobs carry KKRunner run id {run_id!r}")
    # Missing rows are not proof that no submission occurred.
    return next(iter(matches), None)
