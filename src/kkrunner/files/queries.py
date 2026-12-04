"""Portable filesystem queries, independent of targets and job execution."""

import errno
import os
from pathlib import Path


from kkrunner.files.fingerprints import stat_identity
from kkrunner.files.paths import (_split_glob_prefix, directory_entry_path, local_path_identities, open_regular_file,
                                  path_matches, quote_pattern_root)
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
def directory_entries(root):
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
                info = entry.stat(follow_symlinks=False)
                kind = _file_kind(info.st_mode)
            except OSError as exc:
                yield entry.path, None, exc
                continue
            yield entry.path, kind, info
            if kind == "directory":
                dirs.append(entry.path)
        pending.extend(reversed(dirs))


@portable
@depends_on(_file_kind, file_observation, observe_file_contents, stat_identity,
            directory_entry_path, local_path_identities, path_matches, quote_pattern_root, _split_glob_prefix)
def discover_manifest(declarations, *, remote=False, upload=False, roots=None, separate=False, source=None,
                      policy="always", retain=False, protected=(), cache_protection=(), uncertain=(),
                      digest_regular=True, primary=None, strict=False, require_inputs=False,
                      membership_only=False, versions=None, excluded=(), sync=False, directory=None):
    """Build the manifest on this filesystem, synchronizing in place if source is supplied.

    Declarations and results contain ordinary FileEntry fields in wire form.
    Source entries are immutable. Each visited pathname is decided here, not
    returned for further discovery or synchronization by the caller.
    """
    import errno
    import os
    import stat
    from pathlib import Path
    from functools import cache

    destination = source is not None
    mirror = destination and policy in ("always", "changed")
    clear = mirror and not separate
    root, other_root = (roots[::-1] if remote else roots) if roots else (None, None)
    boundary = Path(root).resolve() if root else None
    here, there = ("remote_path", "local_path") if remote else ("local_path", "remote_path")
    result, diagnostics, transfers = {}, [], {}
    remaining, seen, matched = {}, set(), set()
    published = {}
    versions = versions or {}
    excluded = set(excluded)
    tree_roots = {Path(entry[here]) for _, entry, _ in declarations
                  if entry[here] is not None and entry["kind"] in ("tree", "directory")}

    @cache
    def key(path):
        if not destination or remote or not separate:
            return path
        member = Path(path)
        # A tree owns its lexical namespace. An existing symlink to be
        # replaced must not redirect planned transfers of its descendants.
        result = path if member in tree_roots or not tree_roots.isdisjoint(member.parents) else directory_entry_path(path)
        if root and not Path(result).is_relative_to(root):
            raise ValueError(f"Destination {result} is outside mapped root {root}")
        return result

    def checked(path, *, follow=True):
        if not os.path.isabs(path) or os.path.normpath(path) != path:
            raise ValueError(f"Noncanonical discovery path: {path}")
        if root and (not Path(path).is_relative_to(root) or not (Path(path).resolve() if follow else Path(directory_entry_path(path))).is_relative_to(boundary)):
            raise ValueError(f"Expanded file {path} is outside source root {root}")
        return path

    def member_key(entry):
        return entry["remote_path"] if upload and roots else entry["local_path"] or entry["remote_path"]

    def publish(role, entry):
        if role == "cache" and entry["local_path"] is not None and not entry["cache_only"]:
            entry = dict(entry, cache_only=True)
        role = "input" if upload else role
        index = (role == "input", member_key(entry))
        previous = result.get(index)
        if previous is not None:
            previous_role, old = previous
            if previous_role != role:
                raise ValueError(f"Conflicting result roles: {index[1]}")
            if (old["local_path"], old["remote_path"], old["kind"]) != (
                    entry["local_path"], entry["remote_path"], entry["kind"]):
                raise ValueError(f"Conflicting concrete member identity: {index[1]}")
            merged = entry if entry["availability_state"] == "failed" or old["availability_state"] != "failed" else old
            entry = dict(merged, optional=old["optional"] and entry["optional"],
                         write=old["write"] or entry["write"], cache_only=old["cache_only"] and entry["cache_only"])
        result[index] = (role, entry)

    def concrete(role, declaration, name, kind, required):
        if declaration["kind"] in ("pattern", "tree"):
            if declaration[there] is None:
                other = None
            elif declaration["kind"] == "tree":
                other = str(Path(declaration[there]) / Path(name).relative_to(declaration[here]))
            else:
                other = str(Path(other_root) / Path(name).relative_to(root))
            fields = {here: name, there: other}
        else:
            fields = {}
        other = fields.get(there, declaration[there])
        if root and other is not None and (not Path(other).is_relative_to(other_root)
                                            or kind == "file" and other == other_root):
            raise ValueError(f"Mapped member outside destination root: {other}")
        return dict(declaration, **fields, kind=kind, optional=not required,
                    cache_only=role == "cache" or declaration["cache_only"],
                    write=declaration["write"] if role == "input" or declaration["kind"] == kind else False)

    def changed(entry, state, version=None, message=None):
        return dict(entry, availability_state=state, availability_message=message, version=version)

    def wants_digest(entry):
        return not entry["cache_only"] and (digest_regular or entry["local_path"] == primary)

    def version_at(path, info, digest, *, durable=False):
        fingerprint = stat_identity(info)
        if not durable:
            return file_observation(path, fingerprint, digest=digest)
        after, hashed = observe_file_contents(path, fingerprint, digest=digest, sync=True)
        if after != fingerprint or digest and hashed is None:
            raise OSError(errno.EAGAIN, "File changed during synchronization", path)
        version = {"fingerprint": list(after)}
        if digest:
            version["digest"] = hashed
        return version

    def retained(entry, version):
        if version and not wants_digest(entry):
            version = {"fingerprint": version["fingerprint"]}
        return changed(entry, "available", version)

    @cache
    def pattern(path):
        return quote_pattern_root(path, root or directory)

    def deletion_parent(path):
        parent = Path(path).parent
        anchor = Path(root) if root else Path(os.path.commonpath((str(parent), directory or str(parent))))
        if parent.resolve() != (boundary if root else anchor.resolve()) / parent.relative_to(anchor):
            raise ValueError(f"Directory output crosses a symbolic link: {path}")

    def pattern_entries(expression, onerror, *, deleting=False):
        """Enumerate with the existing matcher; propagate directory read errors."""
        prefix, suffix = _split_glob_prefix(expression, complete_components=True)
        if not suffix:
            yield prefix, None
            return
        base = prefix.rstrip(os.sep) or os.sep
        depth = len(Path(expression).parts)
        recursive = "**" in Path(expression).parts

        def walk(path, ancestors):
            try:
                info = os.stat(path)
            except (FileNotFoundError, NotADirectoryError):
                return
            except OSError as exc:
                onerror(path, exc)
                return
            try:
                identity = info.st_dev, info.st_ino
                if identity in ancestors:
                    raise OSError(errno.ELOOP, "Symbolic-link cycle in wildcard", path)
                if deleting:
                    deletion_parent(os.path.join(path, ".member"))
                with os.scandir(path) as scan:
                    for child in scan:
                        name = child.path
                        if path_matches(name, expression):
                            yield name, child
                        if ((recursive or len(Path(name).parts) < depth)
                                and path_matches(name, expression, prefix=True)
                                and child.is_dir(follow_symlinks=not deleting)):
                            checked(name)
                            yield from walk(name, ancestors | {identity})
            except OSError as exc:
                onerror(path, exc)

        yield from walk(base, set())

    def raise_error(path, exc):
        raise exc

    @cache
    def protection(entries):
        exact, trees, inodes = set(), set(), set()
        for path, kind in entries:
            if path is None:
                continue
            names = (name for name, _ in pattern_entries(pattern(path), raise_error)) if kind == "pattern" else (path,)
            for name in names:
                identities = local_path_identities(name)
                (trees if kind in ("tree", "directory") else exact).update(identities)
                if clear:
                    try:
                        info = os.stat(name)
                    except (FileNotFoundError, NotADirectoryError):
                        continue
                    inodes.add((info.st_dev, info.st_ino))
                    if stat.S_ISDIR(info.st_mode):
                        trees.update(identities)
        return exact, trees, inodes

    protected_exact, protected_trees, protected_inodes = protection(tuple(tuple(x) for x in protected)) if mirror or not destination and not upload else (set(), set(), set())
    cache_exact, cache_trees, _ = protection(tuple(tuple(x) for x in cache_protection)) if not upload and (not destination or mirror) else (set(), set(), set())
    uncertain_exact, uncertain_trees, _ = protection(tuple(tuple(x) for x in uncertain)) if mirror else (set(), set(), set())
    keep_parents = {str(parent) for name in protected_exact | protected_trees | uncertain_exact | uncertain_trees | excluded
                    for parent in Path(name).parents}

    def is_protected(path, *, output=False, unlink=False, prune=False):
        if not (protected_exact or protected_trees or output and (cache_exact or cache_trees)
                or protected_inodes or prune and (uncertain_exact or uncertain_trees)):
            return False
        # Unlinking a symlink affects its directory entry, not its referent.
        names = (path, directory_entry_path(path)) if unlink else local_path_identities(path)
        for name in names:
            if name in protected_exact or output and name in cache_exact or prune and name in uncertain_exact:
                return True
            if prune and any(Path(name).is_relative_to(tree) for tree in uncertain_trees):
                return True
            if any(Path(name).is_relative_to(tree) for tree in protected_trees):
                return True
            if unlink and any(Path(protected_name).is_relative_to(name) for protected_name in protected_exact | protected_trees):
                return True
            if output and any(Path(name).is_relative_to(tree) for tree in cache_trees):
                return True
        if protected_inodes and not unlink:
            try:
                info = os.stat(path)
            except (FileNotFoundError, NotADirectoryError):
                return False
            return (info.st_dev, info.st_ino) in protected_inodes
        return False

    # Identical declarations combine their requiredness before visiting their member.
    unique = {}
    for role, entry, required in declarations:
        identity = (role, entry["local_path"], entry["remote_path"], entry["kind"])
        if identity in unique:
            _, old, previous_required = unique[identity]
            required |= previous_required
            current = entry if old["availability_state"] == "skipped" or entry["availability_state"] == "failed" else old
            entry = dict(current, write=entry["write"] or old["write"])
        unique[identity] = role, entry, required
    active, failed_directories = [], {}
    for role, entry, required in unique.values():
        entry = dict(entry, optional=not required) if entry["local_path"] is not None else entry
        path, kind, state = entry[here], entry["kind"], entry["availability_state"]
        if destination and separate and not remote and kind == "pattern" and entry[there] is not None:
            # The authoritative source fixes the destination wildcard namespace.
            # The originally declared local alias may have changed since submission.
            path = str(Path(root) / Path(entry[there]).relative_to(other_root))
        if not destination and state == "failed" and kind == "directory" and path is not None:
            failed_directories[Path(path)] = entry["availability_message"] or "Directory unavailable"
        recorded = (separate and not upload and state == "available"
                    and (entry["version"] is not None or entry["cache_only"]))
        if recorded and destination and path is not None:
            name = key(path)
            if name in published and published[name] != entry["version"]:
                raise ValueError(f"Conflicting recorded identities at {path}")
            published[name] = entry["version"]
        if state in ("failed", "skipped") or recorded or path is None or entry["local_path"] is None or destination and separate and entry[there] is None:
            if not destination:
                if kind in ("file", "directory"):
                    publish(role, changed(entry, "skipped") if path is None and entry["local_path"] is not None and not recorded else entry)
                elif state == "failed":
                    diagnostics.append((role, entry))
            continue
        if not os.path.isabs(path) or os.path.normpath(path) != path or root and not Path(path).is_relative_to(root):
            raise ValueError(f"Discovery path {path} is outside source root {root}")
        if destination and kind == "file":
            path = key(path)
        active.append((path, role, entry, required))

    if clear:
        # Validate explicit declarations before the first deletion. No traversal here.
        for path in excluded:
            if is_protected(path):
                raise ValueError(f"Output stream conflicts with input/cache: {path}")
        for path, _, entry, _ in active:
            kind = entry["kind"]
            if kind == "pattern":
                continue
            try:
                mode = os.lstat(path).st_mode
            except (FileNotFoundError, NotADirectoryError):
                mode = 0
            link = stat.S_ISLNK(mode)
            if is_protected(path, unlink=link) or link and path in keep_parents:
                raise ValueError(f"Explicit output conflicts with input/cache: {path}")
            if kind in ("directory", "tree") and not link:
                physical = Path(path).resolve()
                if physical == Path("/") or Path(directory).resolve().is_relative_to(physical):
                    raise ValueError(f"Refusing to clear a root or working directory: {path}")
                if mode and not stat.S_ISDIR(mode):
                    raise ValueError(f"Declared directory output is not a directory: {path}")
                if any(Path(name).is_relative_to(physical) for name in protected_exact | protected_trees):
                    raise ValueError(f"Directory output contains input/cache: {path}")
            elif kind == "file" and mode and not (link or stat.S_ISREG(mode)):
                raise IsADirectoryError(path)
            deletion_parent(path)

    if destination:
        for role, entry in source:
            path = entry[here]
            if path is None or entry["local_path"] is None or entry["remote_path"] is None:
                publish(role, entry)
                continue
            if root and not Path(path).is_relative_to(root):
                raise ValueError(f"Destination {path} is outside mapped root {root}")
            path = key(path)
            if entry["availability_state"] != "available":
                if entry["availability_state"] == "failed":
                    protected_exact.add(path)
                    keep_parents.update(map(str, Path(path).parents))
                if not retain or mirror or entry["availability_state"] == "failed":
                    publish(role, entry)
                continue
            aliases = remaining.setdefault(path, [])
            if aliases:
                first_role, first = aliases[0]
                if first_role != role or first["cache_only"] != entry["cache_only"]:
                    raise ValueError(f"Conflicting result roles: {path}")
                if (first[there], first["kind"]) != (entry[there], entry["kind"]):
                    raise ValueError(f"Different result sources map to {path}")
            aliases.append((role, entry))
            keep_parents.update(map(str, Path(path).parents))
        # Already captured output identities are authoritative, including aliases.
        for path, version in published.items():
            for role, entry in remaining.pop(path, ()):
                publish(role, changed(entry, "available", version))
            seen.add(path)

    def failed(index, message):
        _, role, declaration, required = active[index]
        matched.add(index)
        if strict and (upload or role == "input"):
            if "has wrong type" in message:
                raise ValueError(message)
            raise OSError(message)
        if declaration["kind"] in ("tree", "pattern"):
            value = (role, changed(declaration, "failed", message=message))
            if value not in diagnostics:
                diagnostics.append(value)
        else:
            publish(role, changed(declaration, "failed", declaration["version"], message))

    def remove(path, info):
        # Deletion is executed here, before visiting another member.
        deletion_parent(path)
        if path == root or is_protected(path, unlink=stat.S_ISLNK(info.st_mode)):
            raise ValueError(f"Unsafe synchronization destination: {path}")
        (os.rmdir if stat.S_ISDIR(info.st_mode) else os.unlink)(path)

    def synchronize(path, kind, info, aliases):
        entry = aliases[0][1]
        directory = entry["kind"] == "directory"
        version, state = entry["version"], "skipped"
        try:
            if info is not None and kind != entry["kind"]:
                if mirror:
                    remove(path, info)
                    info = None
                elif policy != "never":
                    raise OSError(f"Conflicting destination type: {path}")
                else:
                    info = None
            actual = None
            if info is not None and not directory and policy == "changed":
                fingerprint = version["fingerprint"]
                if version.get("digest") is not None and info.st_size == fingerprint[3]:
                    actual = version_at(path, info, True, durable=sync and not entry["cache_only"])
            same = info is not None and (directory or actual is not None and actual.get("digest") == version.get("digest"))
            if policy != "never" and (policy == "always" or info is None or policy == "changed" and not same):
                if is_protected(path):
                    raise ValueError(f"Transfer destination conflicts with input/cache: {path}")
                state = "pending"
                transfers[path] = tuple(member_key(member) for _, member in aliases)
            elif info is not None and (retain or directory or policy == "changed" and same):
                if not directory:
                    if actual is None:
                        actual = version_at(path, info, wants_digest(entry), durable=sync and not entry["cache_only"])
                version, state = actual, "available"
            else:
                version = None
            for role, member in aliases:
                identity = {"fingerprint": version["fingerprint"]} if upload and version and not wants_digest(member) else version
                publish(role, changed(member, state, identity))
        except OSError as exc:
            if strict:
                raise
            for role, member in aliases:
                publish(role, changed(member, "failed", member["version"], str(exc)))

    def visit(path, info, kind, owners):
        """One filesystem member: decide, remove or publish before continuing."""
        name = key(path) if destination else path
        if name in seen:
            return
        seen.add(name)
        selected = []
        for index in owners:
            declared, role, declaration, required = active[index]
            expected = declaration["kind"]
            if expected == "pattern" and kind != "file" and not (mirror and kind == "symlink"):
                continue
            matched.add(index)
            if role == "output" and (expected == "pattern" or expected == "tree" and path != declared) and is_protected(path, output=True, unlink=mirror and kind == "symlink"):
                continue
            if not destination and (expected == "tree" and path == declared and kind != "directory"
                    or expected in ("file", "directory") and kind != expected):
                if len(owners) > 1:
                    raise ValueError(f"Conflicting concrete member identity: {path}")
                failed(index, f"Declared {expected} has wrong type (expected {'directory' if expected == 'tree' else expected}): {path}")
                continue
            selected.append(index)
        if destination:
            aliases = remaining.pop(name, ())
            if aliases:
                synchronize(name, kind, info, aliases)
                return
            if mirror:
                if selected and name not in keep_parents and path not in excluded and not is_protected(path, unlink=kind == "symlink", prune=True):
                    remove(name, info)
                return
            if not retain:
                return
            selected = [i for i in selected if active[i][2]["kind"] in (kind, "tree", "pattern")]
        if not selected:
            return
        entries = []
        for i in selected:
            _, role, declaration, required = active[i]
            entry = concrete(role, declaration, path, kind, required)
            if entry["local_path"] in excluded:
                publish(role, changed(entry, "skipped"))
            else:
                entries.append((role, entry))
        if not entries:
            return
        try:
            version = None
            if kind == "file" and not membership_only:
                expected = versions.get(path) or next((entry["version"] for _, entry in entries if entry["version"] is not None), None)
                digest = ((not separate or destination or policy != "never") and any(wants_digest(entry) for _, entry in entries)
                          or not destination and separate and policy == "changed")
                if expected and expected.get("digest") is not None:
                    digest = True
                durable = sync and any(not e["cache_only"] for _, e in entries)
                if (expected and expected.get("digest") is not None
                        and expected.get("fingerprint") is not None
                        and tuple(expected["fingerprint"]) == stat_identity(info)):
                    if durable:
                        version_at(path, info, False, durable=True)
                    version = expected
                else:
                    version = version_at(path, info, digest, durable=durable)
                if expected and (expected["digest"] != version.get("digest") if expected.get("digest") is not None
                                 else tuple(expected["fingerprint"]) != tuple(version["fingerprint"])):
                    raise OSError(f"File identity changed before capture: {path}")
            for role, entry in entries:
                if destination or not separate:
                    publish(role, retained(entry, version))
                else:
                    publish(role, changed(entry, "available", version))
        except OSError as exc:
            if strict:
                raise
            for role, entry in entries:
                publish(role, changed(entry, "failed", entry["version"], str(exc)))

    def owners(path, kind):
        return [i for i, (name, _, entry, _) in enumerate(active) if (
            entry["kind"] == "tree" and Path(path).is_relative_to(name)
            or entry["kind"] == "pattern" and kind == "file" and path_matches(path, pattern(name))
            or entry["kind"] in ("file", "directory") and path == name)]

    def inspect(path, *, tree=False, pattern_member=False, entry=None):
        name = key(path) if destination else path
        if name in seen:
            return
        if failed_directories:
            for parent in Path(path).parents:
                if parent in failed_directories:
                    inspect_failed(path, OSError(failed_directories[parent]))
                    return
        try:
            info = os.lstat(path) if entry is None else entry.stat(follow_symlinks=False)
        except (FileNotFoundError, NotADirectoryError) as exc:
            if entry is not None or tree and not destination and isinstance(exc, NotADirectoryError):
                inspect_failed(path, exc)
            return
        except OSError as exc:
            inspect_failed(path, exc)
            return
        try:
            kind = _file_kind(info.st_mode)
            if mirror and kind == "symlink":
                checked(path, follow=False)
                visit(path, info, kind, owners(path, "file"))
                return
            if kind == "symlink" and not tree:
                try:
                    info = os.stat(path)
                except FileNotFoundError:
                    if pattern_member:
                        return
                    raise
                kind = _file_kind(info.st_mode)
                if kind != "file" and not pattern_member:
                    raise OSError(errno.EINVAL, "Invalid file object", path)
            checked(path)
            if pattern_member and kind != "file":
                return
            if kind not in ("file", "directory"):
                raise OSError(errno.EINVAL, "Invalid directory member", path)
            selected = owners(path, kind)
            if strict and not destination and root and any(active[i][2]["kind"] == "pattern" for i in selected) and os.path.realpath(path) != path:
                raise ValueError(f"Wildcard input contains a symbolic-link alias: {path}")
            if tree and kind == "directory":
                if mirror:
                    if path != root:
                        deletion_parent(path)
                    if os.path.islink(path) and path != root:
                        raise OSError(errno.EAGAIN, "Directory changed during traversal", path)
                with os.scandir(path) as scan:
                    for child in scan:
                        inspect(child.path, tree=True, entry=child)
            visit(path, info, kind, selected)
        except OSError as exc:
            inspect_failed(path, exc)

    def inspect_failed(path, exc):
        if strict:
            raise exc
        affected = set(owners(path, "file")) | set(owners(path, "directory"))
        affected.update(i for i, (name, _, entry, _) in enumerate(active)
                        if entry["kind"] == "pattern" and path_matches(path, pattern(name), prefix=True))
        for index in affected:
            failed(index, str(exc))
        if destination:
            name = key(path)
            for candidate in tuple(remaining):
                if Path(candidate).is_relative_to(name):
                    for role, entry in remaining.pop(candidate):
                        publish(role, changed(entry, "failed", entry["version"], str(exc)))

    if not destination or mirror or retain:
        # Traverse outer declared trees once. Directories are handled on exit.
        trees = sorted({path for path, _, entry, _ in active if entry["kind"] == "tree"}, key=lambda p: len(Path(p).parts))
        walked = set()
        for path in trees:
            if not any(str(parent) in walked for parent in Path(path).parents):
                inspect(path, tree=True)
                walked.add(path)
        for path, _, entry, _ in active:
            if entry["kind"] == "pattern":
                for name, entry in pattern_entries(pattern(path), inspect_failed, deleting=mirror):
                    inspect(name, pattern_member=True, entry=entry)
            elif entry["kind"] != "tree":
                inspect(path)
    else:
        walked = set()
    if destination:
        if policy != "never" or retain:
            # Literal counterparts not covered by a traversed tree, including
            # wrong-type objects not selected by a wildcard.
            for path in tuple(remaining):
                if path not in seen and not any(str(parent) in walked for parent in (Path(path), *Path(path).parents)):
                    inspect(path)
        for path, aliases in remaining.items():
            synchronize(path, None, None, aliases)
    else:
        for index, (path, role, entry, required) in enumerate(active):
            if index in matched:
                continue
            kind = entry["kind"]
            if required and (role != "input" or require_inputs):
                message = (f"Local input {kind} did not match any files: {path}" if kind in ("tree", "pattern") and role == "input"
                           else f"Declared {role} {kind} did not match any files: {path}" if kind in ("tree", "pattern")
                           else f"{'Local' if separate else 'Shared'} input {kind} does not exist: {path}" if role == "input"
                           else f"Declared remote output {kind} was not created or disappeared: {path}" if remote
                           else f"Required output {kind} is missing: {path}")
                if strict and (upload or role == "input"):
                    raise FileNotFoundError(message)
                failed(index, message)
            elif not upload and role != "input" and (kind in ("file", "directory") or kind == "tree" and role == "output"):
                publish(role, changed(concrete(role, entry, path, "directory" if kind == "tree" else kind, required), "skipped"))
    return list(result.values()), diagnostics, transfers


@portable
@depends_on(discover_manifest, quote_pattern_root)
def clear_target_outputs(request):
    """Prepare an empty output namespace through ordinary destination discovery."""
    streams = {path for path in (request.get("output_file"), request.get("error_file")) if path}
    def name(path, kind):
        return quote_pattern_root(path, request.get("pattern_root")) if kind == "pattern" else path

    declarations = [("output", {"local_path": name(path, kind), "remote_path": None, "kind": "tree" if kind == "directory" else kind,
                                 "availability_state": "pending", "availability_message": None,
                                 "optional": True, "cache_only": False, "version": None, "write": False}, False)
                    for path, kind in request.get("output_declarations", ())]
    if not declarations and not streams:
        return
    protected = [(name(path, kind), kind) for path, kind in request.get("protected_declarations", ())]
    if request.get("stdin"):
        protected.append((request["stdin"], "file"))
    discover_manifest(declarations, source=[], policy="always", protected=protected,
                      directory=request["directory"], excluded=streams, strict=True)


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
