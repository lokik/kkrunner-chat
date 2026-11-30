"""Portable filesystem queries, independent of targets and job execution."""

import errno
import os
import stat
from pathlib import Path


from kkrunner.files.fingerprints import stat_identity
from kkrunner.support.decorators import depends_on, portable


@portable
def _sources(sources):
    import os

    if isinstance(sources, (str, bytes, os.PathLike)):
        return (sources,)
    return sources


@portable
def file_digest(path, *, missing_ok=False):
    """SHA-256 of a file; optionally return None if the file is missing."""
    import hashlib

    digest = hashlib.sha256()
    try:
        with open(path, "rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    return digest.hexdigest()


@portable
def _file_kind(mode):
    import stat

    return ("directory" if stat.S_ISDIR(mode) else
            "file" if stat.S_ISREG(mode) else
            "symlink" if stat.S_ISLNK(mode) else "other")


@portable
@depends_on(_sources, file_digest, _file_kind, stat_identity)
def query_files(sources, *, root=None, digest=False, reject_file_aliases=False, grouped=False):
    """Return JSON-safe metadata, including root-constrained wildcard matches.

    Rooted callers may reject regular-file aliases using the same resolved
    path as the containment check. SSH can execute this function and its
    dependencies on a target without kkrunner.

    A digest mapping selects concrete paths to hash: None means unconditional,
    an integer means only when the observed file size matches that value.
    Paths absent from the mapping are metadata-only. Grouped rooted queries
    retain each original source's membership while observing each path once.
    """
    import errno
    import glob
    import os
    from pathlib import Path

    sources = _sources(sources)

    if reject_file_aliases and root is None:
        raise ValueError("Rejecting file aliases requires a source root")
    if grouped and root is None:
        raise ValueError("Grouped file queries require a source root")
    groups = {} if grouped else None
    if root is None:
        paths = (os.fsdecode(path) for path in sources)
        real_root = None
    else:
        absolute_root = Path(os.path.abspath(os.path.expanduser(os.fspath(root))))
        real_root = absolute_root.resolve()
        paths = {}
        expanded = {}
        for source in sources:
            given = Path(os.fspath(source)).expanduser()
            path = given if given.is_absolute() else absolute_root / given
            pattern = os.path.abspath(os.fspath(path))
            try:
                relative = os.path.relpath(pattern, absolute_root)
            except ValueError as exc:
                raise ValueError(f"File pattern {source!r} is outside source root {root}") from exc
            if relative == os.pardir or relative.startswith(os.pardir + os.sep):
                raise ValueError(f"File pattern {source!r} is outside source root {root}")
            if pattern not in expanded:
                if glob.has_magic(relative):
                    # The root is a concrete directory, not part of the glob.
                    rooted_pattern = os.path.join(glob.escape(os.fspath(absolute_root)), relative)
                    members = tuple(dict.fromkeys(os.path.abspath(match) for match in
                                                  sorted(glob.glob(rooted_pattern, recursive=True))))
                else:
                    members = (pattern,)
                expanded[pattern] = members
                paths.update(dict.fromkeys(members))
            if grouped:
                groups[os.fsdecode(source)] = expanded[pattern]

    observations = {}
    results = []
    for path in paths:
        if path in observations:
            results.append(observations[path].copy())
            continue
        try:
            info = os.stat(path)
            if real_root is not None:
                resolved = Path(path).resolve()
                try:
                    resolved.relative_to(real_root)
                except ValueError as exc:
                    raise ValueError(f"Expanded file {resolved} is outside source root {root}") from exc
            kind = _file_kind(info.st_mode)
            if reject_file_aliases and kind == "file" and os.fspath(resolved) != path:
                raise ValueError(f"Wildcard input contains a symbolic-link alias: {path}")
            item = {"path": path, "status": "ok", "size": info.st_size,
                    "mtime_ns": info.st_mtime_ns, "type": kind,
                    "fingerprint": list(stat_identity(info))}
            needs_digest = (
                path in digest and (digest[path] is None or digest[path] == info.st_size)
                if isinstance(digest, dict) else digest
            )
            if needs_digest and kind == "file":
                item["digest"] = file_digest(path)
                if stat_identity(os.stat(path)) != stat_identity(info):
                    raise OSError(errno.EAGAIN, "File changed while observing contents", path)
        except FileNotFoundError:
            item = {"path": path, "status": "missing"}
        except OSError as exc:
            item = {"path": path, "status": "error", "error": {"errno": exc.errno, "message": str(exc)}}
        observations[path] = item
        results.append(item)
    if grouped:
        return {source: [observations[path] for path in members]
                for source, members in groups.items()}
    return results


@portable
@depends_on(_file_kind)
def directory_entries(root):
    """Walk a complete tree in stable order without following symlinks.

    A read failure is not an empty directory. Both comparison and transfer
    must reject incomplete traversal.
    """
    import os

    def read_error(error):
        raise error

    for current, dirs, files in os.walk(root, followlinks=False, onerror=read_error):
        dirs.sort()
        for name in sorted((*dirs, *files)):
            path = os.path.join(current, name)
            info = os.lstat(path)
            yield os.path.relpath(path, root), _file_kind(info.st_mode), info


@portable
@depends_on(directory_entries)
def directory_members(paths, *, root=None):
    """Discover literal trees once, including empty directories and hidden files."""
    import os
    import stat
    from pathlib import Path

    boundary = None if root is None else Path(root).absolute()
    resolved_boundary = None if boundary is None else boundary.resolve()
    result = {}
    for value in dict.fromkeys(paths):
        path = Path(value).absolute()
        if boundary is not None:
            if '..' in path.relative_to(boundary).parts:
                raise ValueError(f"Directory outside source root: {path}")
            path.resolve().relative_to(resolved_boundary)
        try:
            info = path.lstat()
        except FileNotFoundError:
            result[value] = []
            continue
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"Declared directory is not a directory: {path}")
        members = [(os.fspath(path), "directory")]
        for relative, kind, _ in directory_entries(path):
            if kind not in ("file", "directory"):
                raise ValueError(f"Invalid directory member: {path / relative}")
            members.append((os.fspath(path / relative), kind))
        result[value] = members
    return result


@portable
def ensure_directories(paths, *, root, create=True):
    """Observe or create literal directories without following destination aliases."""
    import os
    import stat
    from pathlib import Path

    root = Path(root).absolute()
    boundary = root.resolve()
    result = {}
    for value in dict.fromkeys(paths):
        relative = Path(value).absolute().relative_to(root)
        if ".." in relative.parts:
            raise ValueError(f"Directory destination is outside root: {value}")
        path = boundary / relative
        if path.parent.resolve() != path.parent:
            raise ValueError(f"Directory destination crosses a symbolic link: {value}")
        try:
            mode = path.lstat().st_mode
        except (FileNotFoundError, NotADirectoryError):
            result[value] = False
        else:
            if not stat.S_ISDIR(mode):
                raise ValueError(f"Directory destination is not a directory: {value}")
            result[value] = True
    if create:
        for value, exists in result.items():
            if not exists:
                (boundary / Path(value).absolute().relative_to(root)).mkdir(parents=True, exist_ok=True)
                result[value] = True
    return result


@portable
def update_directory_digest(digest, name, kind, size):
    """Frame one directory member identically for observation and transfer."""
    import os

    relative = os.fsencode(name)
    digest.update(b"D" if kind == "directory" else b"F")
    digest.update(len(relative).to_bytes(8, "big"))
    digest.update(relative)
    if kind == "file":
        digest.update(size.to_bytes(8, "big"))


@portable
@depends_on(directory_entries, stat_identity, update_directory_digest)
def directory_digest(root):
    """Content digest of a tree, including dotfiles and empty directories.

    Return None for missing or nonregular trees, including symlinks.
    Reject detected changes during traversal; this is not an atomic snapshot.
    Propagate filesystem read failures. Portable to SSH without dependencies.
    """
    import errno
    import hashlib
    import os
    import stat

    root = os.fspath(root)
    try:
        info = os.lstat(root)
    except (FileNotFoundError, NotADirectoryError):
        return None
    if not stat.S_ISDIR(info.st_mode):
        return None
    observations = [(root, stat_identity(info))]
    digest = hashlib.sha256()
    for name, kind, info in directory_entries(root):
        if kind not in ("file", "directory"):
            return None
        path = os.path.join(root, name)
        identity = stat_identity(info)
        observations.append((path, identity))
        update_directory_digest(digest, name, kind, info.st_size)
        if kind == "file":
            with open(path, "rb") as stream:
                if stat_identity(os.fstat(stream.fileno())) != identity:
                    raise OSError(errno.EAGAIN, "Directory member changed while observing contents", path)
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
    # Checking only the root misses rewrites and membership changes deeper
    # in the tree. Recheck metadata, not content, of the observed members.
    for path, identity in reversed(observations):
        try:
            current = os.lstat(path)
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise OSError(errno.EAGAIN, "Directory member changed while observing contents", path) from exc
        if stat_identity(current) != identity:
            raise OSError(errno.EAGAIN, "Directory member changed while observing contents", path)
    return digest.hexdigest()


@portable
@depends_on(directory_digest)
def directory_digests(paths):
    """Capture each distinct directory content identity once per operation."""
    return {path: directory_digest(path) for path in dict.fromkeys(paths)}


def checked_files(results):
    """Raise genuine filesystem errors, leaving missing entries explicit."""
    for item in results:
        if item["status"] == "error":
            error = item["error"]
            raise OSError(error.get("errno") or errno.EIO, error["message"], item["path"])
    return results


def local_file_signature(path):
    """Return (size, mtime_ns) for a local regular file, or None."""
    try:
        info = os.stat(path)
    except FileNotFoundError:
        return None
    return (info.st_size, info.st_mtime_ns) if stat.S_ISREG(info.st_mode) else None


@portable
@depends_on(directory_entries, _file_kind)
def remote_file_cleanup(paths, root=None, *, expected=None, kinds=None):
    """Inspect or remove exact declared paths, including whole directories.

    Portable stdlib-only target operation. The client first checks that each
    requested path is listed in the persisted FileManifest, then passes its
    declared kind. A declared file must be a file; a declared directory must
    be a directory. Recursive deletion requires the snapshot of every child.
    Unexpected changes cause that directory to be skipped.
    Errors on one target do not interrupt cleanup of other selected targets.
    Resolve symbolic home paths on the target, retaining the original
    declaration as the request, confirmation and reply key. Confirmation
    uses the same named identity fields as the preview, including contents.
    """
    import os
    import shutil

    if root is not None:
        root = os.path.normpath(os.fspath(root))
        if not os.path.isabs(root):
            raise ValueError("Cleanup root must be absolute")
        real_root = os.path.realpath(root)

    def snapshot(path, info, kind):
        """Serialize a non-following stat observation."""
        return {
            "path": path, "kind": kind, "mtime_ns": info.st_mtime_ns,
            "size": info.st_size, "device": info.st_dev, "inode": info.st_ino,
        }

    def tree(path):
        # Keep the existing depth-first confirmation order.
        entries = sorted(directory_entries(path), key=lambda entry: entry[0].split(os.sep))
        return [snapshot(os.path.join(path, name), info, kind) for name, kind, info in entries]

    def snapshot_root(path):
        info = os.lstat(path)
        return snapshot(path, info, _file_kind(info.st_mode))

    results = []
    for given in paths:
        result = {"path": given}
        try:
            original = os.fspath(given)
            if original == "~" or original.startswith("~/"):
                original = os.path.expanduser(original)
            if not os.path.isabs(original):
                raise ValueError("Remote cleanup requires absolute paths")
            if ".." in original.split(os.sep):
                raise ValueError("Parent traversal is not allowed")
            path = os.path.normpath(original)
            if os.path.dirname(path) == path:
                raise ValueError("Refusing to clean up the filesystem root")
            if root is not None:
                relative = os.path.relpath(path, root)
                if relative in (".", "..") or relative.startswith(".." + os.sep):
                    raise ValueError("Path outside the allowed root")
                if os.path.commonpath((real_root, os.path.realpath(path))) != real_root:
                    raise ValueError("Resolved path outside the allowed root")
            else:
                relative = path.lstrip(os.sep)

            cursor = os.sep if root is None else root
            if root is not None and os.path.islink(root):
                raise ValueError("Cleanup root is a symbolic link")
            for part in relative.split(os.sep):
                cursor = os.path.join(cursor, part)
                if os.path.islink(cursor):
                    raise ValueError("Path or parent is a symbolic link")

            try:
                state = snapshot_root(path)
            except FileNotFoundError:
                result["status"] = "missing"
                results.append(result)
                continue
            declared_kind = "file" if kinds is None else kinds.get(given)
            if declared_kind not in ("file", "directory"):
                raise ValueError("Missing or invalid declared filesystem kind")
            if state["kind"] != declared_kind:
                raise ValueError(
                    f"Declared {declared_kind} is a {state['kind']}; refusing cleanup"
                )
            members = tree(path) if declared_kind == "directory" else []
            result.update(state)
            result["path"] = given
            result["contents"] = members
            if expected is None:
                result["status"] = "ok"
            else:
                confirmed = expected.get(given)
                if not isinstance(confirmed, dict) or any(
                    confirmed.get(key) != result.get(key)
                    for key in ("kind", "mtime_ns", "size", "device", "inode", "contents")
                ):
                    result["status"] = "changed"
                    result["message"] = "File or directory contents changed since confirmation"
                else:
                    # The reviewed tree was just compared in full. Recheck
                    # its root identity before deleting; a second tree walk
                    # would not make deletion atomic against external writers.
                    if snapshot_root(path) != state:
                        result["status"] = "changed"
                        result["message"] = "File or directory changed during cleanup"
                    else:
                        if state["kind"] == "directory":
                            shutil.rmtree(path)
                        else:
                            os.unlink(path)
                        result["status"] = "deleted"
        except (OSError, ValueError) as exc:
            result["status"] = "skipped"
            result["message"] = str(exc)
        results.append(result)
    return results
