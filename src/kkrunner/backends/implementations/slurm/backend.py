"""Native Slurm operations. No PSI/J, agent, job wrapper files or exit receipts."""
from __future__ import annotations

import os
import re
import shlex
import subprocess
from uuid import uuid4

from kkrunner.backends.contracts import Backend, SubmissionNotStarted
from kkrunner.backends.support.messages import normalize_request, status_reply, validate_status_ids
from kkrunner.backends.support.process import mpi_launcher_arguments
from kkrunner.backends.support.scheduler import prepare_outputs, scheduler_payload
from kkrunner.execution import RunState
from kkrunner.remote.handles import decode_handle, encode_handle

from . import scheduler


def _handle(native_id, cluster, name):
    return encode_handle("slurm", {"native_id": native_id, "cluster": cluster, "name": name})


def decode_slurm_handle(value):
    data = decode_handle(value, "slurm")
    native_id, name, cluster = data.get("native_id"), data.get("name"), data.get("cluster")
    if not (isinstance(native_id, str) and re.fullmatch(r"[1-9][0-9]*", native_id)
            and isinstance(name, str) and re.fullmatch(r"kkrunner:[0-9a-f]{32}", name)):
        raise ValueError("Invalid remote execution id")
    try:
        SlurmBackend.validate_options(cluster=cluster)
    except ValueError as exc:
        raise ValueError("Invalid remote execution id") from exc
    return cluster, (native_id, name)


def _submission(request, options, name):
    cluster = options["cluster"]
    if os.environ.get("SBATCH_ARRAY_INX") or os.environ.get("SBATCH_WAIT"):
        raise ValueError("Slurm job arrays and SBATCH_WAIT are not supported")
    if not cluster and (os.environ.get("SBATCH_CLUSTERS") or os.environ.get("SLURM_CLUSTERS")):
        raise ValueError("Select one Slurm cluster using the backend cluster option")
    argv, stdin, mpi = scheduler_payload(request)
    if mpi is not None:
        argv = [*mpi_launcher_arguments(mpi.get("launcher") or ["srun"], mpi.get("process_count")), *argv]
    # Slurm interprets percent substitutions in I/O filename patterns.
    def filename(path):
        return (path or "/dev/null").replace("%", "%%")
    args = scheduler.scheduler_command(
        "sbatch", cluster, "--parsable", "--open-mode=append",
        "--chdir=" + request["directory"],
        "--input=" + filename(stdin),
        "--output=" + filename(request["output_file"]),
        "--error=" + filename(request["error_file"]),
        "--job-name=" + name,
    )
    count = mpi.get("process_count") if mpi is not None else 1
    if count is not None:
        args += (f"--ntasks={count}",)
    script = "#!/bin/sh\nexec " + shlex.join(argv) + "\n"
    return args, script


class SlurmBackend(Backend):
    """Native batch jobs on one Slurm cluster per execution target."""

    name = "slurm"
    default_detached = True

    @classmethod
    def validate_options(cls, *, cluster=None, **options):
        super().validate_options(**options)
        if cluster is not None and (
            not isinstance(cluster, str) or re.fullmatch(r"[A-Za-z0-9_.-]+", cluster) is None
        ):
            raise ValueError("Select exactly one Slurm cluster")
        return {"cluster": cluster}

    @staticmethod
    def submit(request):
        try:
            options = SlurmBackend.validate_options(**dict(request.get("backend_options") or {}))
            request = normalize_request(request)
            name = scheduler.submission_marker(request.get("submission_key") or uuid4().hex)
            args, script = _submission(request, options, name)
            prepare_outputs(request)
        except Exception as exc:
            raise SubmissionNotStarted(str(exc)) from exc
        # After launching sbatch a missing reply is uncertain submission.
        try:
            result = subprocess.run(args, input=script, text=True, capture_output=True,
                                    check=True, timeout=60)
        except FileNotFoundError as exc:
            raise SubmissionNotStarted(str(exc)) from exc
        match = re.fullmatch(r"([1-9][0-9]*)(?:;([A-Za-z0-9_.-]+))?", result.stdout.strip())
        if match is None:
            raise RuntimeError("Invalid sbatch --parsable submission reply")
        native_id, cluster = match.groups()
        return {"remote_id": _handle(native_id, cluster or options["cluster"], name),
                **status_reply(RunState.QUEUED)}

    @staticmethod
    def status(remote_ids):
        validate_status_ids(remote_ids)
        keys, groups = [], {}
        for ref in remote_ids:
            cluster, identity = decode_slurm_handle(ref)
            keys.append((cluster, identity))
            groups.setdefault(cluster, set()).add(identity)
        observed = {cluster: scheduler.statuses(ids, cluster) for cluster, ids in groups.items()}
        return [observed[cluster][identity] for cluster, identity in keys]

    @staticmethod
    def cancel(remote_id):
        cluster, identity = decode_slurm_handle(remote_id)
        try:
            scheduler._scheduler_output(scheduler.scheduler_command(
                "scancel", cluster, "--ctld", "--job-name=" + identity[1], identity[0],
            ))
        except subprocess.CalledProcessError:
            facts = scheduler.statuses({identity}, cluster)[identity]
            if not RunState(facts["state"]).is_terminal:
                raise
            return facts
        # scancel acceptance is not proof of termination.
        return scheduler.statuses({identity}, cluster)[identity]

    @staticmethod
    def recover(run_id, backend_options, *, submitted_at=None):
        options = SlurmBackend.validate_options(**backend_options)
        cluster = options["cluster"]
        recovered = scheduler.recover(run_id, submitted_at=submitted_at, cluster=cluster)
        if recovered is None:
            return None
        (native_id, name), status = recovered
        receipt = {"remote_id": _handle(native_id, cluster, name)}
        if status is not None:
            receipt["status"] = status
        return receipt
