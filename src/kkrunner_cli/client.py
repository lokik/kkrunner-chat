"""Human-facing client for persisted runs and explicit backend handles.

Run selection and local RunStore access are client-side concerns.
"""

import argparse
import json
import sys


def parser(root):
    root.add_argument("--store", help="local RunStore directory for run IDs")
    root.add_argument("--host", help="SSH execution host (required for remote-id over SSH)")
    root.add_argument("--ssh-option", action="append", default=[], help="SSH option, repeatable")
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
    from kkrunner.backends import backend_class
    from kkrunner.remote.handles import decode_handle
    from kkrunner.support.async_utils import run_coro_sync
    from kkrunner.targets import LocalTarget, SshTarget
    from kkrunner.targets.contracts import Operation

    backend = backend_class(decode_handle(args.remote_id)["kind"])
    target = SshTarget(args.host, options=args.ssh_option) if args.host else LocalTarget()
    operation = Operation.for_backend(backend, action)
    if action != "follow":
        return run_coro_sync(target.call(operation, args.remote_id))
    offset = 0 if args.from_start else None
    return run_coro_sync(target.follow(
        operation, args.remote_id, _emit_output,
        stdout_offset=offset, stderr_offset=offset,
        stdout_path=args.stdout_path, stderr_path=args.stderr_path,
    ))


def _persisted(args):
    if args.host:
        raise ValueError("--host is only for --remote-id; persisted runs use their recorded transport")
    if args.action == "follow" and (args.stdout_path or args.stderr_path):
        raise ValueError("Explicit stream paths require --remote-id")
    from kkrunner.runs.observation import follow_record, record_facts

    record = _record(args)
    if args.action == "follow":
        from kkrunner.support.async_utils import run_coro_sync

        return run_coro_sync(follow_record(record, _emit_output, from_start=args.from_start))
    if record.state.is_terminal:
        return record_facts(record)
    if record.execution.backend_id is None:
        if args.action == "cancel":
            raise RuntimeError("Run has not been submitted")
        return record_facts(record)
    if args.action == "cancel":
        from kkrunner.runs.manager import RunManager

        return record_facts(RunManager(record.store).cancel(record))
    execution = record.execution
    from kkrunner.client import ExecutionClient

    client = ExecutionClient.from_config(execution.target, execution.backend)
    return {**record_facts(record), **_facts(client.status(execution)[0])}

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
