"""One-shot target-side control agent; no user-facing run selection."""

import json
import sys

help = "Control KKRunner execution on this machine."
description = "Inspect, follow and cancel remote execution handles."


def parser(argument_parser):
    argument_parser.add_argument("--protocol-version", type=int, required=True,
                                help="control protocol version supplied by an execution client")
    actions = argument_parser.add_subparsers(dest="remote_action", required=True)
    status = actions.add_parser("status")
    status.add_argument("remote_id")
    cancel = actions.add_parser("cancel")
    cancel.add_argument("remote_id")
    follow = actions.add_parser("follow")
    follow.add_argument("remote_id")
    follow.add_argument("--stdout-path")
    follow.add_argument("--stderr-path")
    follow.add_argument("--live", action="store_true")
    follow.add_argument("--stdout-offset", type=int, default=0)
    follow.add_argument("--stderr-offset", type=int, default=0)
    follow.add_argument("--live-stdout", action="store_true")
    follow.add_argument("--live-stderr", action="store_true")
    follow.add_argument("--framed", action="store_true")


def _print_json(value):
    print(json.dumps(value), flush=True)



def run(args, global_args=None):
    from kkrunner.remote.protocol import check_control_protocol

    check_control_protocol(args.protocol_version)
    from kkrunner.remote.service import cancel_remote, follow_remote, status_remote

    if args.remote_action == "status":
        _print_json(status_remote(args.remote_id))
    elif args.remote_action == "cancel":
        _print_json(cancel_remote(args.remote_id))
    elif args.remote_action == "follow":
        if args.framed:
            from kkrunner.remote.stream import STREAM_MAGIC

            stream = sys.stdout.buffer
            stream.write(STREAM_MAGIC)
            stream.flush()
            from kkrunner.remote.stream import FramedSink
            stdout = FramedSink(stream, "out")
            stderr = FramedSink(stream, "err")
        else:
            stdout = sys.stdout.buffer
            stderr = sys.stderr.buffer
        outcome = follow_remote(
            args.remote_id,
            stdout,
            stderr,
            stdout_offset=None if args.live or args.live_stdout else args.stdout_offset,
            stderr_offset=None if args.live or args.live_stderr else args.stderr_offset,
            stdout_path=args.stdout_path,
            stderr_path=args.stderr_path,
        )
        if args.framed:
            from kkrunner.remote.stream import encode_terminal_frame

            stream.write(encode_terminal_frame(outcome))
            stream.flush()
    else:
        raise ValueError("Unknown remote action: {}".format(args.remote_action))


def main(argv=None):
    import argparse

    root = argparse.ArgumentParser(prog="kkrunner-agent", description=description)
    parser(root)
    args = root.parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
