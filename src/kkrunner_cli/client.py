"""Human-facing client for persisted runs and explicit backend handles.

Only this module understands a local RunStore. The target-side agent has no
run selection, store, or application-specific parser.
"""

import argparse
import json
import sys


def parser(root):
    root.add_argument("--store", help="local RunStore directory for run IDs")
    root.add_argument("--host", help="SSH execution host (required for remote-id over SSH)")
    root.add_argument("--ssh-option", action="append", default=[], help="SSH option, repeatable")
    root.add_argument("--agent", default="kkrunner-agent", help="target-side agent executable")
    actions = root.add_subparsers(dest="action", required=True)
    for name in ("status", "follow", "cancel"):
        action = actions.add_parser(name)
        identity = action.add_mutually_exclusive_group(required=True)
        identity.add_argument("run_id", nargs="?", help="persisted client run ID")
        identity.add_argument("--remote-id", help="opaque backend handle, without a RunStore")
        if name == "follow":
            action.add_argument("--from-start", action="store_true",
                                help="replay old output (default: only new output)")
            action.add_argument("--stdout-path", help="explicit backend stdout file (remote-id only)")
            action.add_argument("--stderr-path", help="explicit backend stderr file (remote-id only)")


def _facts(status):
    return {
        "state": status.state.value,
        "return_code": status.return_code,
        "error": status.message,
        "failure_phase": None if status.failure_phase is None else status.failure_phase.value,
    }


def _record_facts(record):
    return {
        "state": record.state.value, "file_state": record.file_state.value,
        "return_code": record.return_code, "error": record.message,
        "failure_phase": None if record.failure_phase is None else record.failure_phase.value,
        "file_failure_phase": None if record.file_failure_phase is None else record.file_failure_phase.value,
        "file_error": record.file_message,
    }


def _record(args):
    if args.store is None:
        raise ValueError("run_id requires --store pointing to the client RunStore")
    from kkrunner.runs.records import RunStore
    return RunStore(args.store).get(args.run_id)


def _emit_output(data, kind):
    stream = sys.stderr.buffer if kind == "err" else sys.stdout.buffer
    stream.write(data)
    stream.flush()


def _direct(args, *, action):
    from kkrunner.remote.service import status_remote, cancel_remote, follow_remote
    if not args.host:
        if action == "status":
            return status_remote(args.remote_id)
        if action == "cancel":
            return cancel_remote(args.remote_id)
        offset = 0 if args.from_start else None
        return follow_remote(args.remote_id, sys.stdout.buffer, sys.stderr.buffer,
                             stdout_offset=offset, stderr_offset=offset,
                             stdout_path=args.stdout_path, stderr_path=args.stderr_path)
    from kkrunner.targets import SshTarget
    from kkrunner.remote.protocol import json_request
    transport = SshTarget(args.host, options=args.ssh_option)
    if action != "follow":
        from kkrunner.support.async_utils import run_coro_sync
        return run_coro_sync(json_request(transport, (args.agent,), action, args.remote_id))
    return _follow_remote(transport, (args.agent,), args.remote_id,
                          args.from_start, args.stdout_path, args.stderr_path)


def _follow_remote(transport, command, remote_id, from_start, stdout_path, stderr_path):
    from kkrunner.remote.protocol import control_command
    from kkrunner.targets.implementations.ssh.follow import follow_framed_command
    from kkrunner.support.async_utils import run_coro_sync

    async def observe():
        options = []
        if stdout_path:
            options.extend(("--stdout-path", stdout_path))
        if stderr_path:
            options.extend(("--stderr-path", stderr_path))
        if from_start:
            options.extend(("--stdout-offset", "0", "--stderr-offset", "0"))
        else:
            options.extend(("--live-stdout", "--live-stderr"))
        proc = await transport.start(control_command(command, "follow", remote_id, *options, "--framed"))
        return await follow_framed_command(proc, _emit_output)

    return run_coro_sync(observe())


def _persisted(args):
    if args.host:
        raise ValueError("--host is only for --remote-id; persisted runs use their recorded transport")
    if args.action == "follow" and (args.stdout_path or args.stderr_path):
        raise ValueError("Explicit stream paths require --remote-id")
    record = _record(args)
    if record.state.is_terminal and (args.action != "follow" or not record.is_active):
        if args.action == "follow":
            if args.from_start:
                seen = set()
                for entry, output in ((record.files.stdout, sys.stdout.buffer),
                                      (record.files.stderr, sys.stderr.buffer)):
                    if entry is not None and entry.local_path and entry.local_path not in seen:
                        seen.add(entry.local_path)
                        with open(entry.local_path, "rb") as source:
                            while data := source.read(65536):
                                output.write(data)
                                output.flush()
        return _record_facts(record)
    if record.execution.backend_id is None:
        if args.action == "follow" or args.action == "cancel":
            raise RuntimeError("Run has not been submitted")
        return _record_facts(record)
    if args.action == "cancel":
        from kkrunner.runs.manager import RunManager

        return _record_facts(RunManager(record.store).cancel(record))
    execution = record.execution
    if args.action == "status":
        from kkrunner.client import ExecutionClient, JobAttachment

        client = ExecutionClient.from_config(execution.target, execution.backend)
        attachment = JobAttachment(execution, record.files)
        return {**_record_facts(record), **_facts(client.status(attachment)[0])}

    if not execution.available:
        raise ValueError("Unsupported backend or transport; only local history is available")

    from kkrunner.backends import backend_class
    from kkrunner.support.async_utils import run_coro_sync
    from kkrunner.targets.contracts import Operation

    stdout, stderr = record.files.stream_paths(remote=not execution.target.is_local)
    return run_coro_sync(execution.target.follow(
        Operation.for_backend(backend_class(execution.backend.name), "follow"),
        execution.backend_id, _emit_output, stdout_path=stdout, stderr_path=stderr,
        stdout_offset=0 if args.from_start and stdout is not None else None,
        stderr_offset=0 if args.from_start and stderr is not None else None,
    ))


def run(args):
    if args.remote_id:
        if args.store:
            raise ValueError("--store cannot be combined with --remote-id")
        result = _direct(args, action=args.action)
    else:
        result = _persisted(args)
    if args.action != "follow":
        print(json.dumps(result), flush=True)
    return result


def main(argv=None):
    root = argparse.ArgumentParser(prog="kkrunner", description="Inspect, follow, and cancel execution runs.")
    parser(root)
    args = root.parse_args(argv)
    try:
        return run(args)
    except (ValueError, FileNotFoundError) as exc:
        root.error(str(exc))


if __name__ == "__main__":
    main()
