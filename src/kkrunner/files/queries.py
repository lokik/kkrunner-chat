"""Portable filesystem queries, independent of targets and job execution."""

import errno
import os
from pathlib import Path


from kkrunner.files.fingerprints import stat_identity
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
        hasher = None
        stable = opened == before
        if stable and digest:
            hasher = hashlib.sha256()
            while chunk := stream.read(1024 * 1024):
                hasher.update(chunk)
            stable = stat_identity(os.fstat(stream.fileno())) == before
        if sync and stable:
            os.fsync(stream.fileno())
        elif sync and not digest:
            raise OSError(errno.EAGAIN, "File changed before synchronization", path)
        after = stat_identity(os.stat(path))
        if sync and stable and after != before:
            raise OSError(errno.EAGAIN, "File changed during synchronization", path)
    return after, hasher.hexdigest() if hasher is not None and stable and after == before else None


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
@depends_on(file_digest)
def file_observation(path, fingerprint, *, digest=False):
    """Represent one filesystem observation using its existing stat evidence."""
    import stat

    item = {"fingerprint": list(fingerprint)}
    if isinstance(digest, dict):
        digest = path in digest and digest[path] in (None, fingerprint[3])
    if digest and stat.S_ISREG(fingerprint[2]):
        item["digest"] = file_digest(path, before=fingerprint)
    return item


@portable
def observation_error(exc):
    import errno

    return {"errno": (exc.errno or errno.EIO) if isinstance(exc, OSError) else None,
            "message": str(exc) or type(exc).__name__}


@portable
@depends_on(_sources, file_observation, observation_error, stat_identity)
def query_files(sources, *, digest=False, fingerprints=None):
    """Observe distinct literal paths in a path-keyed map, without expansion.

    A digest mapping selects concrete paths to hash: None means unconditional,
    an integer means only when the observed file size matches that value.
    Supplied fingerprints bind any requested content reads to earlier discovery.
    """
    import os

    results = {}
    fingerprints = fingerprints or {}
    for source in _sources(sources):
        path = os.fsdecode(source)
        if path in results:
            continue
        try:
            fingerprint = (tuple(fingerprints[path]) if path in fingerprints else stat_identity(os.stat(path)))
            item = file_observation(path, fingerprint, digest=digest)
        except FileNotFoundError as exc:
            item = observation_error(exc) if path in fingerprints else None
        except OSError as exc:
            item = observation_error(exc)
        results[path] = item
    return results


@portable
@depends_on(_file_kind)
def directory_entries(root, *, metadata=True):
    """Yield stable-order members or (path, None, error) for failed observations."""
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
            yield current, None, exc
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
                yield entry.path, None, exc
                continue
            yield entry.path, kind, info
            if kind == "directory":
                dirs.append(entry.path)
        pending.extend(reversed(dirs))


@portable
@depends_on(directory_entries, _file_kind, observation_error)
def _directory_members(paths, *, boundary, real_root, observed, metadata):
    """Discover prepared trees once, preserving requested membership."""
    import errno
    import os
    from itertools import chain
    from pathlib import Path

    trees = {Path(value): ([], None) for value in paths}
    if boundary is not None:
        for path in trees:
            if ".." in path.relative_to(boundary).parts:
                raise ValueError(f"Directory outside source root: {path}")

    def fail(path, error):
        # A failed traversal invalidates both containing and unreachable trees.
        error = observation_error(error)
        for owner, (members, previous) in trees.items():
            if previous is None and (owner.is_relative_to(path) or path.is_relative_to(owner)):
                trees[owner] = members, error

    ordered = sorted(trees)
    for index, path in enumerate(ordered):
        if ".." not in path.parts and any(p in trees for p in path.parents):
            continue
        name = os.fspath(path)
        try:
            if real_root is not None:
                path.resolve().relative_to(real_root)
            info = path.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            observed[name, False] = None, exc
            fail(path, exc)
            continue
        kind = _file_kind(info.st_mode)
        observed[name, False] = kind, info
        if kind != "directory":
            continue
        nested = index + 1 < len(ordered) and ordered[index + 1].is_relative_to(path) and ".." not in path.parts
        for name, kind, info in chain(((name, kind, info),), directory_entries(path, metadata=metadata)):
            observed.setdefault((name, False), (kind, info))
            if kind not in ("file", "directory"):
                fail(Path(name), info if kind is None else ValueError(f"Invalid directory member: {name}"))
                continue
            for owner in ((member := Path(name)), *member.parents) if nested else (path,):
                if owner in trees:
                    trees[owner][0].append((name, kind))
                if owner == path:
                    break
    for path, (members, error) in trees.items():
        if members and members[0][1] == "directory":
            continue
        if error is None:
            for parent in (path, *path.parents):
                kind, _ = observed.get((os.fspath(parent), False), (None, None))
                if kind is not None and kind != "directory":
                    error = observation_error(ValueError(f"Declared directory is not a directory: {path}") if parent == path
                                              else NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), os.fspath(path)))
                    break
            else:
                observed.setdefault((os.fspath(path), False), (None, None))
        trees[path] = [], error
    return {os.fspath(path): result for path, result in trees.items()}


@portable
@depends_on(_directory_members, expand_file_patterns, _file_kind, file_observation, observation_error, stat_identity)
def discover_members(declarations, *, root=None, reject_file_aliases=False, digest=None, compare_sizes=None):
    """Resolve each declaration to (ordered concrete members, error or None).

    The response is aligned with the request, including repeated declarations.
    A tree declaration includes its root and empty subdirectories.
    A directory checks only that literal directory, without walking it.
    Patterns select regular files; exact files are never interpreted as globs.
    With a digest policy, each concrete member is (path, kind, observation).
    Overlapping declarations reuse the same observation, including its digest.
    Comparison sizes request a digest only when the observed size matches.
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
    )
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
            except OSError as exc:
                observed[key] = None, exc
        item = observed[key]
        if isinstance(item[1], Exception):
            raise item[1]
        return item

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
        if kind == "tree":
            groups[path, kind] = trees[literal(path)]
            continue
        error = None
        try:
            if kind == "pattern":
                members = []
                for member in expanded[path]:
                    try:
                        if regular(member, pattern=True):
                            members.append((member, "file"))
                    except OSError as exc:
                        error = error or observation_error(exc)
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
            members, error = [], observation_error(exc)
        groups[path, kind] = members, error
    results = [groups[key] for key in declarations]
    if digest is None:
        return results
    if not isinstance(digest, bool):
        digest = (compare_sizes or {}) | dict.fromkeys(
            path for request in digest for path, _ in groups[tuple(request)][0])
    elif not digest and compare_sizes:
        digest = compare_sizes
    @cache
    def member_observation(path, kind):
        try:
            return file_observation(path, stat_identity(observe(path, follow=kind == "file")[1]), digest=digest)
        except OSError as exc:
            return observation_error(exc)

    return [([(path, kind, member_observation(path, kind)) for path, kind in members], error)
            for members, error in results]


@portable
def ensure_directories(paths, *, root, create=True, best_effort=False):
    """Validate literal directories before optionally creating missing ones."""
    import stat
    from pathlib import Path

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
            mode = path.lstat().st_mode
        except (FileNotFoundError, NotADirectoryError):
            if create:
                pending.append((value, path))
        except OSError as exc:
            result[value] = str(exc)
        else:
            if stat.S_ISDIR(mode):
                result[value] = True
            elif best_effort and not stat.S_ISLNK(mode):
                result[value] = f"Directory destination is not a directory: {value}"
            else:
                raise ValueError(f"Directory destination is not a directory: {value}")
    for value, path in pending:
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            result[value] = str(exc)
        else:
            result[value] = True
    return result


def decode_file(path, item):
    """Decode one wire observation, preserving absence and per-file errors."""
    from kkrunner.files.versions import FileVersion

    if item is None:
        return None
    if "errno" in item:
        return OSError(item["errno"] or errno.EIO, item["message"], path)
    return FileVersion.from_dict(item)


def decode_files(results):
    for path, item in results.items():
        results[path] = decode_file(path, item)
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
                        members = {path: entry}
                        for name, member_kind, info in directory_entries(str(path)):
                            if member_kind is None:
                                raise info
                            members[PurePath(name)] = snapshot(name, member_kind, info)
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
