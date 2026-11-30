"""Native Slurm operations. No PSI/J, agent, job wrapper files or exit receipts."""
from __future__ import annotations

import asyncio
import os
import re
import shlex
import subprocess
from uuid import uuid4

from kkrunner.backends.contracts import Backend, BackendCapability, SubmissionNotStarted
from kkrunner.backends.support.messages import normalize_request, status_reply, native_status_reply
from kkrunner.backends.support.process import mpi_launcher_arguments
from kkrunner.backends.support.scheduler import prepare_outputs, scheduler_payload
from kkrunner.execution import RunState
from kkrunner.remote.handles import decode_handle, encode_handle
from kkrunner.support.growing_file_tail import controlled_named_files

from . import scheduler


def _handle(native_id, cluster, name):
    return encode_handle({"kind": "slurm", "native_id": native_id, "cluster": cluster, "name": name})


def _submission(request, options, name):
    cluster = options["cluster"]
    if os.environ.get("SBATCH_ARRAY_INX") or os.environ.get("SBATCH_WAIT"):
        raise ValueError("Slurm job arrays and SBATCH_WAIT are not supported")
    if not cluster and (os.environ.get("SBATCH_CLUSTERS") or os.environ.get("SLURM_CLUSTERS")):
        raise ValueError("Select one Slurm cluster using the backend cluster option")
    argv, stdin, mpi = scheduler_payload(request)
    if mpi is not None:
        argv = [*mpi_launcher_arguments(mpi["launcher"] or ["srun"], mpi["process_count"]), *argv]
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
    count = mpi["process_count"] if mpi is not None else 1
    if count is not None:
        args += (f"--ntasks={count}",)
    script = "#!/bin/sh\nexec " + shlex.join(argv) + "\n"
    return args, script


def _statuses(handles):
    """Observe validated handles, retaining native facts until the reply boundary."""
    keys = [(handle.get("cluster"), (handle["native_id"], handle["name"])) for handle in handles]
    groups = {}
    for cluster, identity in keys:
        groups.setdefault(cluster, set()).add(identity)
    observed = {cluster: scheduler.statuses(ids, cluster) for cluster, ids in groups.items()}
    return [observed[cluster][identity] for cluster, identity in keys]


class SlurmBackend(Backend):
    """Native batch jobs on one Slurm cluster per execution target."""

    name = "slurm"
    default_options = (("cluster", None),)
    execution_mode = "managed"
    default_detached = True
    _supports = frozenset({
        BackendCapability.REATTACH, BackendCapability.RECOVER,
        BackendCapability.STATUS, BackendCapability.BATCH_STATUS,
        BackendCapability.CANCEL, BackendCapability.INDEPENDENT_OUTCOME,
    })

    @classmethod
    def validate_options(cls, **options):
        options = super().validate_options(**options)
        cluster = options["cluster"]
        if cluster is not None and (
            not isinstance(cluster, str) or re.fullmatch(r"[A-Za-z0-9_.-]+", cluster) is None
        ):
            raise ValueError("Select exactly one Slurm cluster")
        return options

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
    def status(remote_id):
        return SlurmBackend.status_many([remote_id])[0]

    @staticmethod
    def status_many(remote_ids):
        handles = [decode_handle(ref, expected_kind="slurm") for ref in remote_ids]
        return [native_status_reply(facts) for facts in _statuses(handles)]

    @staticmethod
    def cancel(remote_id):
        handle = decode_handle(remote_id, expected_kind="slurm")
        try:
            scheduler._scheduler_output(scheduler.scheduler_command(
                "scancel", handle.get("cluster"), "--ctld", "--job-name=" + handle["name"], handle["native_id"],
            ))
        except subprocess.CalledProcessError:
            facts = _statuses([handle])[0]
            if not facts.state.is_terminal:
                raise
            return native_status_reply(facts)
        # scancel acceptance is not proof of termination.
        return native_status_reply(_statuses([handle])[0])

    @staticmethod
    def recover(run_id, request, *, submitted_at=None):
        options = SlurmBackend.validate_options(**dict(request.get("backend_options") or {}))
        cluster = options["cluster"]
        recovered = scheduler.recover(run_id, submitted_at=submitted_at, cluster=cluster)
        if recovered is None:
            return None
        native_id, status = recovered
        receipt = {
            "remote_id": _handle(native_id, cluster, scheduler.submission_marker(run_id)),
            "directory": request["directory"],
            "output_file": None,
            "error_file": None,
        }
        if status is not None:
            receipt["status"] = native_status_reply(status)
        return receipt

    @staticmethod
    async def follow(remote_id, stdout, stderr, *, stdout_offset=0, stderr_offset=0,
                     poll_interval=0.2, stdout_path=None, stderr_path=None, output=True, control=None):
        """Tail named files; the client supplies the shared scheduler completion."""
        decode_handle(remote_id, expected_kind="slurm")
        if control is None:
            raise ValueError("Slurm follow requires client-managed completion")
        finished = asyncio.get_running_loop().create_future()

        return await controlled_named_files(
            {"out": stdout_path, "err": stderr_path}, {"out": stdout, "err": stderr},
            {"out": stdout_offset, "err": stderr_offset},
            finished, poll_interval, output=output, control=control,
            complete=finished.set_result,
        )
