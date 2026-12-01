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


def _record(args):
    if args.store is None:
        raise ValueError("run_id requires --store pointing to the client RunStore")
    from kkrunner.runs.records import RunStore
    return RunStore(args.store).get(args.run_id)


def _emit_output(data, kind):
    stream = sys.stderr.buffer if kind == "err" else sys.stdout.buffer
    stream.write(data)
    stream.flush()


def _direct(args):
    from kkrunner.backends import backend_for_handle
    from kkrunner.backends.config import BackendConfig
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
    from kkrunner.support.client_loop import run_on_client_loop_sync
    from kkrunner.targets import LocalTarget, SshTarget
    from kkrunner.targets.contracts import Operation

    backend = backend_for_handle(args.remote_id)
    target = SshTarget(args.host, options=args.ssh_option) if args.host else LocalTarget()
    execution = ExecutionMetadata(target, WorkingDirectory("."), args.remote_id,
                                  backend=BackendConfig(backend.name))
    if args.action == "status":
        from kkrunner.backends.support.messages import status_reply
        from kkrunner.client.backend_execution import status_executions
        status, = status_executions(execution)
        return status_reply(status.state, status.return_code, failure_phase=status.failure_phase,
                            error=status.message, output_pending=status.output_pending,
                            file_error=status.file_error)
    if args.action == "cancel":
        return target.call(Operation.for_backend(backend, "cancel"), args.remote_id)
    offset = 0 if args.from_start else None
    from kkrunner.client.backend_execution import follow_native
    return run_on_client_loop_sync(
        follow_native, execution, _emit_output, subscription=None,
        stdout_offset=offset, stderr_offset=offset,
        stdout_path=args.stdout_path, stderr_path=args.stderr_path,
    )


def _persisted(args):
    if args.host:
        raise ValueError("--host is only for --remote-id; persisted runs use their recorded transport")
    if args.action == "follow" and (args.stdout_path or args.stderr_path):
        raise ValueError("Explicit stream paths require --remote-id")
    from kkrunner.runs.observation import follow_record, record_facts, status_record

    record = _record(args)
    if args.action == "follow":
        return follow_record(record, _emit_output, from_start=args.from_start)
    if args.action == "status":
        return status_record(record)
    from kkrunner.runs.manager import RunManager

    return record_facts(RunManager(record.store).cancel(record))

def run(args):
    if args.remote_id:
        if args.store:
            raise ValueError("--store cannot be combined with --remote-id")
        result = _direct(args)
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
