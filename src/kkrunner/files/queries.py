"""Portable filesystem queries, independent of targets and job execution."""

import errno
import os
from pathlib import Path


from kkrunner.files.fingerprints import FileFingerprint, stat_identity
from kkrunner.files.paths import open_regular_file, quote_pattern_root
from kkrunner.support.decorators import depends_on, portable


@portable
def _sources(sources):
    import os

    if isinstance(sources, (str, bytes, os.PathLike)):
        return (sources,)
    return sources


@portable
@depends_on(open_regular_file, stat_identity)
def observe_file_contents(path, before=None):
    """Return the final path fingerprint and a digest only for stable contents."""
    import errno
    import hashlib
    import os

    path = os.path.expanduser(os.fsdecode(path))
    try:
        stream, info = open_regular_file(path, observed_mode=None if before is None else before[2])
    except ValueError as exc:
        raise OSError(errno.EINVAL, str(exc), path) from exc
    with stream:
        opened = stat_identity(info)
        before = opened if before is None else before
        content_digest = None
        if opened == before:
            digest = hashlib.sha256()
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
            if stat_identity(os.fstat(stream.fileno())) == before:
                content_digest = digest.hexdigest()
    after = stat_identity(os.stat(path))
    return after, content_digest if after == before else None


@portable
@depends_on(observe_file_contents)
def file_digest(path, *, missing_ok=False, before=None):
    """SHA-256 of stable contents, optionally tied to an existing fingerprint."""
    import errno

    try:
        _, digest = observe_file_contents(path, before)
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    if digest is None:
        raise OSError(errno.EAGAIN, "File changed while observing contents", path)
    return digest


@portable
def _file_kind(mode):
    import stat

    return ("directory" if stat.S_ISDIR(mode) else
            "file" if stat.S_ISREG(mode) else
            "symlink" if stat.S_ISLNK(mode) else "other")


@portable
@depends_on(quote_pattern_root)
def expand_file_patterns(sources, *, root=None):
    """Expand glob syntax, keeping an optional mapping root literal."""
    import glob
    import os
    from pathlib import Path

    boundary = None if root is None else Path(os.path.abspath(os.path.expanduser(os.fspath(root))))
    expanded = {}
    groups = {}
    for source in sources:
        given = Path(os.fspath(source)).expanduser() if boundary is not None else Path(source)
        path = given if boundary is None or given.is_absolute() else boundary / given
        pattern = os.path.abspath(path)
        if boundary is None:
            relative = pattern
            rooted_pattern = pattern
        else:
            try:
                relative = os.path.relpath(pattern, boundary)
            except ValueError as exc:
                raise ValueError(f"File pattern {source!r} is outside source root {root}") from exc
            if relative == os.pardir or relative.startswith(os.pardir + os.sep):
                raise ValueError(f"File pattern {source!r} is outside source root {root}")
            rooted_pattern = quote_pattern_root(pattern, boundary)
        if pattern not in expanded:
            expanded[pattern] = (tuple(dict.fromkeys(os.path.abspath(match) for match in
                                                    sorted(glob.glob(rooted_pattern, recursive=True))))
                                 if glob.has_magic(relative) else (pattern,))
        groups[os.fsdecode(source)] = expanded[pattern]
    return groups


@portable
@depends_on(file_digest, stat_identity)
def file_observation(path, info, *, digest=False):
    """Represent one filesystem observation using its existing stat evidence."""
    import stat

    fingerprint = stat_identity(info)
    item = {"status": "ok", "fingerprint": list(fingerprint)}
    if digest and stat.S_ISREG(info.st_mode):
        item["digest"] = file_digest(path, before=fingerprint)
    return item


@portable
@depends_on(_sources, file_observation)
def query_files(sources, *, digest=False):
    """Observe distinct literal paths in a path-keyed map, without expansion.

    A digest mapping selects concrete paths to hash: None means unconditional,
    an integer means only when the observed file size matches that value.
    """
    import os

    results = {}
    for source in _sources(sources):
        path = os.fsdecode(source)
        if path in results:
            continue
        try:
            info = os.stat(path)
            needs_digest = (
                path in digest and (digest[path] is None or digest[path] == info.st_size)
                if isinstance(digest, dict) else digest
            )
            item = file_observation(path, info, digest=needs_digest)
        except FileNotFoundError:
            item = {"status": "missing"}
        except OSError as exc:
            item = {"status": "error", "error": {"errno": exc.errno, "message": str(exc)}}
        results[path] = item
    return results


@portable
@depends_on(_file_kind)
def directory_entries(root):
    """Walk a complete tree in stable order without following symlinks.

    A read failure is not an empty directory. Discovery and cleanup must
    reject incomplete traversal.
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
def directory_members(paths, *, root=None, metadata=None):
    """Discover each outermost literal tree once, preserving requested membership."""
    import errno
    import os
    import stat
    from pathlib import Path

    boundary = None if root is None else Path(root).absolute()
    resolved_boundary = None if boundary is None else boundary.resolve()
    requested = {value: Path(value).absolute() for value in dict.fromkeys(paths)}
    for path in requested.values():
        if boundary is not None:
            if ".." in path.relative_to(boundary).parts:
                raise ValueError(f"Directory outside source root: {path}")
            path.resolve().relative_to(resolved_boundary)

    # A containing declaration already supplies the complete observation
    # of its descendants. Preserve lexical paths: aliases are not merged.
    trees = {}
    for path in sorted(set(requested.values()), key=lambda path: (len(path.parts), path)):
        parent = next((p for p in path.parents if p in trees), None)
        if parent is not None and ".." not in path.parts:
            outer = trees[parent]
            members = [(member, kind) for member, kind in outer
                       if member.is_relative_to(path)]
            if members and members[0][1] != "directory":
                raise ValueError(f"Declared directory is not a directory: {path}")
            if not members and any(kind == "file" and member in path.parents
                                   for member, kind in outer):
                raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), os.fspath(path))
        else:
            try:
                info = path.lstat()
            except FileNotFoundError:
                trees[path] = []
                continue
            if not stat.S_ISDIR(info.st_mode):
                raise ValueError(f"Declared directory is not a directory: {path}")
            members = [(path, "directory")]
            if metadata is not None:
                metadata[os.fspath(path)] = info
            for relative, kind, info in directory_entries(path):
                member = path / relative
                if kind not in ("file", "directory"):
                    raise ValueError(f"Invalid directory member: {member}")
                members.append((member, kind))
                if metadata is not None:
                    metadata[os.fspath(member)] = info
        trees[path] = members

    return {value: [(os.fspath(member), kind) for member, kind in trees[path]]
            for value, path in requested.items()}


@portable
@depends_on(directory_members, expand_file_patterns, _file_kind, file_observation)
def discover_members(declarations, *, root=None, reject_file_aliases=False, digest=None):
    """Resolve typed declarations into ordered lists of (absolute path, kind).

    The response is aligned with the request, including repeated declarations.
    A tree declaration includes its root and empty subdirectories.
    A directory checks only that literal directory, without walking it.
    Patterns select regular files; exact files are never interpreted as globs.
    When digest is a mapping, also return evidence for the selected members
    from the same observation; only requested regular files are hashed.
    """
    import os
    from pathlib import Path

    declarations = [(os.fsdecode(path), kind) for path, kind in declarations]
    if any(kind not in ("file", "pattern", "tree", "directory") for _, kind in declarations):
        raise ValueError("Invalid discovery declaration kind")
    if reject_file_aliases and root is None:
        raise ValueError("Rejecting file aliases requires a source root")

    boundary = None if root is None else Path(os.path.abspath(os.path.expanduser(os.fspath(root))))
    real_root = None if boundary is None else boundary.resolve()

    def literal(source):
        path = Path(source)
        if boundary is not None:
            path = path.expanduser()
            if not path.is_absolute():
                path = boundary / path
        return os.fspath(path.absolute())

    # Membership-only requests retain only kinds; evidence requests retain
    # the stat observations themselves, never a parallel metadata dictionary.
    observed = {}
    trees = directory_members(
        (literal(path) for path, kind in declarations if kind == "tree"), root=boundary,
        metadata=observed if digest is not None else None,
    )
    if digest is None:
        observed.update(member for members in trees.values() for member in members)
    observed.update((path, None) for path, members in trees.items() if not members)
    expanded = expand_file_patterns(
        (path for path, kind in declarations if kind == "pattern"), root=boundary,
    )
    followed = {}
    resolved = {}

    def kind_of(info):
        return _file_kind(info.st_mode) if digest is not None and info is not None else info

    def observe(path, *, follow=False):
        if follow:
            info = observe(path)
            if kind_of(info) != "symlink":
                return info
        observations = followed if follow else observed
        if path not in observations:
            try:
                info = (os.stat if follow else os.lstat)(path)
                observations[path] = info if digest is not None else _file_kind(info.st_mode)
            except (FileNotFoundError, NotADirectoryError):
                observations[path] = None
        return observations[path]

    def resolve(path):
        if path not in resolved:
            actual = Path(path).resolve()
            try:
                actual.relative_to(real_root)
            except ValueError as exc:
                raise ValueError(f"Expanded file {actual} is outside source root {root}") from exc
            resolved[path] = actual
        return resolved[path]

    def regular(path, *, pattern):
        kind = kind_of(observe(path, follow=True))
        if real_root is not None and kind is not None:
            actual = resolve(path)
            if pattern and reject_file_aliases and kind == "file" and os.fspath(actual) != path:
                raise ValueError(f"Wildcard input contains a symbolic-link alias: {path}")
        return kind == "file"

    groups = {}
    for path, kind in dict.fromkeys(declarations):
        if kind == "tree":
            members = trees[literal(path)]
        elif kind == "pattern":
            members = [(member, "file") for member in expanded[path] if regular(member, pattern=True)]
        else:
            member = literal(path)
            if boundary is not None:
                relative = Path(member).relative_to(boundary)
                if ".." in relative.parts:
                    raise ValueError(f"File outside source root: {member}")
            if kind == "directory":
                actual = kind_of(observe(member))
                if actual == "directory" and real_root is not None:
                    resolve(member)
                members = [(member, "directory")] if actual == "directory" else []
            else:
                members = [(member, "file")] if regular(member, pattern=False) else []
        groups[path, kind] = members
    members = [groups[key] for key in declarations]
    if digest is None:
        return members
    return members, {path: file_observation(path, observe(path, follow=kind == "file"),
                                            digest=path in digest)
                     for path, kind in dict.fromkeys(member for group in members for member in group)}


@portable
def ensure_directories(paths, *, root, create=True):
    """Validate all literal directories, then create all, none, or selected paths.

    The result records observed presence and explicit creations. Creating a
    selected child can also create a parent implicitly; callers needing final
    presence after further filesystem operations observe it separately.
    """
    import stat
    from pathlib import Path

    selected = None if create is True else set() if create is False else set(create)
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
    for value, exists in result.items():
        if not exists and (selected is None or value in selected):
            (boundary / Path(value).absolute().relative_to(root)).mkdir(parents=True, exist_ok=True)
            result[value] = True
    return result


def checked_files(results):
    """Decode target fingerprints and raise filesystem errors, keeping missing entries."""
    for path, item in results.items():
        if item["status"] == "error":
            error = item["error"]
            raise OSError(error.get("errno") or errno.EIO, error["message"], path)
        if item["status"] == "ok":
            item["fingerprint"] = FileFingerprint(*item["fingerprint"])
    return results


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
