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
def observe_file_contents(path, before=None, *, digest=True, sync=False):
    """Read and optionally synchronize one stable opened file."""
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
        stable = opened == before
        if stable and digest:
            hasher = hashlib.sha256()
            while chunk := stream.read(1024 * 1024):
                hasher.update(chunk)
            stable = stat_identity(os.fstat(stream.fileno())) == before
            if stable:
                content_digest = hasher.hexdigest()
        if sync and stable:
            os.fsync(stream.fileno())
        elif sync and not digest:
            raise OSError(errno.EAGAIN, "File changed before synchronization", path)
        after = stat_identity(os.stat(path))
        if sync and stable and after != before:
            raise OSError(errno.EAGAIN, "File changed during synchronization", path)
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
def expand_file_patterns(sources, *, boundary=None):
    """Expand glob syntax against an optional prepared lexical root."""
    import glob
    import os
    from pathlib import Path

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
                raise ValueError(f"File pattern {source!r} is outside source root {boundary}") from exc
            if relative == os.pardir or relative.startswith(os.pardir + os.sep):
                raise ValueError(f"File pattern {source!r} is outside source root {boundary}")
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
    if isinstance(digest, dict):
        digest = path in digest and digest[path] in (None, info.st_size)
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
            item = file_observation(path, info, digest=digest)
        except FileNotFoundError:
            item = {"status": "missing"}
        except OSError as exc:
            item = {"status": "error", "error": {"errno": exc.errno, "message": str(exc)}}
        results[path] = item
    return results


@portable
@depends_on(_file_kind)
def directory_entries(root, *, metadata=True, partial=False):
    """Walk in stable order, observing full metadata only when requested."""
    import os

    pending = [root]
    while pending:
        current = pending.pop()
        try:
            if os.path.islink(current):
                raise ValueError(f"Directory changed during traversal: {current}")
            with os.scandir(current) as scan:
                entries = sorted(scan, key=lambda entry: entry.name)
        except (OSError, ValueError) as exc:
            if not partial:
                raise
            yield os.fspath(current), "error", exc
            continue
        dirs = []
        for entry in entries:
            try:
                info = os.lstat(entry.path) if metadata else None
                kind = (_file_kind(info.st_mode) if metadata else
                        "directory" if entry.is_dir(follow_symlinks=False) else
                        "file" if entry.is_file(follow_symlinks=False) else
                        "symlink" if entry.is_symlink() else "other")
            except OSError as exc:
                if not partial:
                    raise
                yield entry.path, "error", exc
                continue
            yield entry.path, kind, info
            if kind == "directory":
                dirs.append(entry.path)
        pending.extend(reversed(dirs))


@portable
@depends_on(directory_entries)
def _directory_members(paths, *, boundary, real_root, observed, metadata, partial=False):
    """Discover prepared trees once, preserving requested membership."""
    import errno
    import os
    import stat
    from pathlib import Path

    requested = {value: Path(value) for value in paths}
    if boundary is not None:
        for path in requested.values():
            if ".." in path.relative_to(boundary).parts:
                raise ValueError(f"Directory outside source root: {path}")

    # Route each walked member directly to its declared ancestors.
    ordered = sorted(set(requested.values()))
    trees = {path: [] for path in ordered}
    errors = {}

    def fail(path, exc, *, subtree=True):
        if not partial:
            raise exc
        for owner in trees:
            if owner == path or subtree and (path.is_relative_to(owner) or owner.is_relative_to(path)):
                errors.setdefault(owner, str(exc))

    for index, path in enumerate(ordered):
        if path in errors:
            continue
        if ".." not in path.parts and any(p in trees for p in path.parents):
            if trees[path] and trees[path][0][1] != "directory":
                fail(path, ValueError(f"Declared directory is not a directory: {path}"), subtree=False)
            if not trees[path] and any(observed.get((os.fspath(p), False), (None,))[0] == "file"
                                       for p in path.parents):
                fail(path, NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), os.fspath(path)),
                     subtree=False)
            continue
        try:
            if real_root is not None:
                path.resolve().relative_to(real_root)
            info = path.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            fail(path, exc)
            continue
        if not stat.S_ISDIR(info.st_mode):
            fail(path, ValueError(f"Declared directory is not a directory: {path}"))
            continue
        name = os.fspath(path)
        trees[path].append((name, "directory"))
        observed[name, False] = "directory", info
        nested = index + 1 < len(ordered) and ordered[index + 1].is_relative_to(path) and ".." not in path.parts
        for name, kind, info in directory_entries(path, metadata=metadata, partial=partial):
            if kind not in ("file", "directory"):
                fail(Path(name), info if kind == "error" else ValueError(f"Invalid directory member: {name}"))
                continue
            observed[name, False] = kind, info
            for owner in ((member := Path(name)), *member.parents) if nested else (path,):
                if owner in trees:
                    trees[owner].append((name, kind))
                if owner == path:
                    break
    return {value: errors.get(path, trees[path]) for value, path in requested.items()}


@portable
@depends_on(_directory_members, expand_file_patterns, _file_kind, file_observation)
def discover_members(declarations, *, root=None, reject_file_aliases=False, digest=None, partial=False):
    """Resolve typed declarations into ordered lists of (absolute path, kind).

    The response is aligned with the request, including repeated declarations.
    A tree declaration includes its root and empty subdirectories.
    A directory checks only that literal directory, without walking it.
    Patterns select regular files; exact files are never interpreted as globs.
    With a digest policy, also return evidence from the same observation,
    using the same digest selection as query_files. For result discovery,
    partial=True returns a diagnostic string for each failed declaration.
    """
    import os
    from functools import cache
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

    observed = {}

    trees = _directory_members(
        (literal(path) for path, kind in declarations if kind == "tree"),
        boundary=boundary, real_root=real_root, observed=observed, metadata=digest is not None,
        partial=partial,
    )
    observed.update(((path, False), (None, None)) for path, members in trees.items() if members == [])
    expanded = expand_file_patterns(
        (path for path, kind in declarations if kind == "pattern"), boundary=boundary,
    )
    def observe(path, *, follow=False):
        if follow:
            item = observe(path)
            if item[0] != "symlink":
                return item
        key = path, follow
        if key not in observed:
            try:
                info = (os.stat if follow else os.lstat)(path)
                observed[key] = _file_kind(info.st_mode), info
            except (FileNotFoundError, NotADirectoryError):
                observed[key] = None, None
        return observed[key]

    @cache
    def resolve(path):
        actual = Path(path).resolve()
        try:
            actual.relative_to(real_root)
        except ValueError as exc:
            raise ValueError(f"Expanded file {actual} is outside source root {root}") from exc
        return actual

    def regular(path, *, pattern):
        kind, _ = observe(path, follow=True)
        if real_root is not None and kind is not None:
            actual = resolve(path)
            if pattern and reject_file_aliases and kind == "file" and os.fspath(actual) != path:
                raise ValueError(f"Wildcard input contains a symbolic-link alias: {path}")
        return kind == "file"

    groups = {}
    for path, kind in dict.fromkeys(declarations):
        try:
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
                    actual, _ = observe(member)
                    if actual == "directory" and real_root is not None:
                        resolve(member)
                    members = [(member, "directory")] if actual == "directory" else []
                else:
                    members = [(member, "file")] if regular(member, pattern=False) else []
        except OSError as exc:
            if not partial:
                raise
            members = str(exc)
        groups[path, kind] = members
    members = [groups[key] for key in declarations]
    if digest is None:
        return members
    return members, {path: file_observation(path, observe(path, follow=kind == "file")[1],
                                            digest=digest)
                     for path, kind in dict.fromkeys(member for group in members if not isinstance(group, str)
                                                     for member in group)}


@portable
def ensure_directories(paths, *, root, create=True, best_effort=False):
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
    result = dict.fromkeys(paths, False)
    pending = []
    for value in result:
        path = boundary / Path(value).absolute().relative_to(root)
        if ".." in path.parts:
            raise ValueError(f"Directory destination is outside root: {value}")
        try:
            if path.parent.resolve() != path.parent:
                raise ValueError(f"Directory destination crosses a symbolic link: {value}")
            try:
                mode = path.lstat().st_mode
            except (FileNotFoundError, NotADirectoryError):
                if selected is None or value in selected:
                    pending.append((value, path))
            else:
                if not stat.S_ISDIR(mode):
                    raise ValueError(f"Directory destination is not a directory: {value}")
                result[value] = True
        except (OSError, ValueError) as exc:
            if not best_effort:
                raise
            result[value] = str(exc)
    for value, path in pending:
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            if not best_effort:
                raise
            result[value] = str(exc)
        else:
            result[value] = True
    return result


def checked_files(results, *, best_effort=False):
    """Decode target fingerprints and raise filesystem errors, keeping missing entries."""
    for path, item in results.items():
        if item["status"] == "error":
            error = item["error"]
            if not best_effort:
                raise OSError(error.get("errno") or errno.EIO, error["message"], path)
        if item["status"] == "ok":
            item["fingerprint"] = FileFingerprint(*item["fingerprint"])
    return results


@portable
@depends_on(directory_entries, _file_kind, stat_identity)
def remote_file_cleanup(kinds, *, expected=None, require_all=False):
    """Review declared objects, then optionally delete the confirmed selection.

    Component order keeps each subtree contiguous. Preflight is not a
    transaction against external filesystem changes.
    """
    import os
    import shutil
    import stat
    from functools import cache
    from pathlib import PurePath

    def snapshot(path, kind, info):
        return {"path": str(path), "kind": kind, "status": "ok",
                "fingerprint": list(stat_identity(info))}

    @cache
    def observe(path):
        if path.parent != path and not stat.S_ISDIR(observe(path.parent).st_mode):
            raise ValueError(f"Not a directory or symbolic-link parent: {path.parent}")
        return os.lstat(path)

    results, selected = [], []
    for given, kind in kinds.items():
        result = {"path": given}
        results.append(result)
        original = os.fspath(given)
        path = PurePath(os.path.expanduser(original) if original == "~" or original.startswith("~/") else original)
        if not path.is_absolute() or ".." in path.parts or path.parent == path:
            result.update(status="skipped", message="Absolute path required; Parent traversal and filesystem root are forbidden")
            continue
        if path.anchor == "//":
            path = PurePath("/", *path.parts[1:])
        selected.append((path, kind, result))

    selected.sort(key=lambda item: item[0].parts)
    active, members = None, {}
    for path, kind, result in selected:
        try:
            if active is not None and path.is_relative_to(active):
                entry = members.get(path)
                if entry is None:
                    if any(members[p]["kind"] != "directory" for p in path.parents if p in members):
                        raise ValueError("Not a directory or symbolic-link parent")
                    raise FileNotFoundError(path)
            else:
                active, members = None, {}
                info = observe(path)
                entry = snapshot(path, _file_kind(info.st_mode), info)
            if kind not in ("file", "directory") or entry["kind"] != kind:
                raise ValueError(f"Declared {kind} is a {entry['kind']}; refusing cleanup")
            contents = []
            if kind == "directory":
                if active is None:
                    try:
                        members = {path: entry, **{
                            PurePath(name): snapshot(name, member_kind, info)
                            for name, member_kind, info in directory_entries(str(path))}}
                    except FileNotFoundError as exc:
                        raise ValueError("Incomplete directory observation") from exc
                    members = dict(sorted(members.items()))
                    active = path
                contents = [item for p, item in members.items() if p != path and p.is_relative_to(path)]
            result.update(entry, path=result["path"], contents=contents)
            if expected is not None and result != expected.get(result["path"]):
                result.update(status="changed", message="File or directory contents changed since confirmation")
        except FileNotFoundError:
            result["status"] = "missing"
        except (OSError, ValueError) as exc:
            result.update(status="skipped", message=str(exc))

    if expected is None:
        return results
    if require_all and any(item["status"] != "ok" for item in results):
        for item in results:
            if item["status"] == "ok":
                item.update(status="skipped", message="Another selected file changed or is unavailable")
        return results

    covered = None
    for path, kind, result in selected:
        if result["status"] != "ok":
            continue
        if covered is not None and path.is_relative_to(covered):
            if previous["status"] == "deleted":
                result["status"] = "deleted"
            else:
                result.update(status="skipped", message="Containing object was not deleted")
            continue
        covered, previous = path, result
        try:
            if list(stat_identity(os.lstat(path))) != result["fingerprint"]:
                result.update(status="changed", message="File or directory changed during cleanup")
            else:
                (shutil.rmtree if kind == "directory" else os.unlink)(str(path))
                result["status"] = "deleted"
        except (OSError, ValueError) as exc:
            result.update(status="skipped", message=str(exc))
    return results
