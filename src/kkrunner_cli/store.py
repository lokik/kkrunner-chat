"""Local, offline run store maintenance commands."""

import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from kkrunner.runs.manager import RunManager
from kkrunner.runs.records import CorruptRunRecord, RunStore
from kkrunner.support.durability import fsync_directory


def parser(root):
    actions = root.add_subparsers(dest="store_action", required=True)
    actions.add_parser("check", help="check the layout and active run records")
    forget = actions.add_parser("forget", help="forget a run without stopping it")
    forget.add_argument("run_id", help="run ID or corrupt active record filename")
    forget.add_argument("--force", action="store_true", help="allow forgetting active or corrupt records")
    archive = actions.add_parser("archive", help="archive a store offline; close all clients first")
    archive.add_argument("zip", help="new ZIP file outside the store")
    archive.add_argument("--delete", action="store_true", help="delete the store after a successful archive")
    archive.add_argument("--yes", action="store_true", help="confirm deletion without prompting")


def _check(store):
    errors = []
    active = []
    try:
        for directory in (store.directory, store.directory / "active"):
            if directory.exists():
                # Path.glob may silently skip unreadable directories.
                next(directory.iterdir(), None)
        for record in store.active_records(on_error=errors.append):
            active.append({"id": record.id, "state": record.state.value})
    except (CorruptRunRecord, OSError) as exc:
        errors.append(exc)
    return {"store": str(store.directory), "active": active, "errors": [str(error) for error in errors]}


def _forget(store, identity, force):
    manager = RunManager(store)
    if force:
        errors = []
        for _ in store.active_records(on_error=errors.append):
            pass
        for error in errors:
            if identity in (error.path.name, error.path.stem):
                manager.forget(error, force=True)
                return
    manager.forget(identity, force=force)


def _write_tree(archive, root, directory):
    for path in directory.iterdir():
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"Cannot archive special file {path}")
        archive.write(path, path.relative_to(root))
        if path.is_dir():
            _write_tree(archive, root, path)


def _archive(source, destination):
    destination = destination.expanduser()
    destination = destination.parent.resolve() / destination.name
    if destination.is_relative_to(source):
        raise ValueError("Archive must be outside the run store")
    if not source.is_dir():
        raise FileNotFoundError(f"No run store at {source}")

    # Publish only a complete ZIP, without replacing an existing destination.
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
                _write_tree(archive, source, source)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.link(temporary, destination)
            fsync_directory(destination.parent)
        finally:
            stream.close()
            temporary.unlink()
    return destination


def _confirm_delete(source):
    if not sys.stdin.isatty():
        raise ValueError("Deletion requires an interactive confirmation or --yes")
    print(f"Delete {source}? Running calculations will not be stopped. "
          "All clients using this store must be closed. [y/N]: ", end="", file=sys.stderr, flush=True)
    try:
        return input().strip().lower() in ("y", "yes")
    except EOFError:
        return False


def run(args):
    if args.host or args.ssh_option:
        raise ValueError("Store maintenance is local; SSH options are not supported")
    store = RunStore(args.store)
    source = store.directory
    if args.store_action == "check":
        result = _check(store)
    elif args.store_action == "forget":
        _forget(store, args.run_id, args.force)
        result = {"forgotten": args.run_id}
    else:
        if args.yes and not args.delete:
            raise ValueError("--yes requires --delete")
        if args.delete and any(path.is_relative_to(source) for path in (Path.home().resolve(), Path.cwd())):
            raise ValueError("Cannot delete the home or working directory or one of its ancestors")
        print("Archive offline: close all clients using this store before continuing.", file=sys.stderr)
        destination = _archive(source, Path(args.zip))
        print(f"Store archived to {destination}", file=sys.stderr)
        deleted = args.delete and (args.yes or _confirm_delete(source))
        if deleted:
            shutil.rmtree(source)
            fsync_directory(source.parent)
        result = {"archive": str(destination), "deleted": deleted}
    print(json.dumps(result), flush=True)
    if args.store_action == "check" and result["errors"]:
        raise SystemExit(1)
    return result
