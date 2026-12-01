"""Local pathname resolution and declaration checks, independent of execution."""

import glob
import os
import posixpath
import re
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from functools import lru_cache
from pathlib import Path, PurePath, PurePosixPath

from kkrunner.support.decorators import portable



def normalized_local_path(path):
    """Absolute lexical file identity, without resolving filesystem aliases."""
    return os.path.abspath(os.path.expanduser(os.fsdecode(path)))


def file_path(value, directory=None, *, required=False):
    """Resolve a named file or path without performing any file I/O."""
    if value is None:
        return None
    if not isinstance(value, (str, bytes, os.PathLike)):
        value = getattr(value, "name", value)
    if isinstance(value, int):
        if required:
            raise ValueError("A named file or path is required")
        return None
    try:
        path = os.fspath(value)
    except TypeError as exc:
        if required:
            raise ValueError("A named file or path is required") from exc
        return None
    if directory is not None and not os.path.isabs(path):
        path = os.path.join(directory, path)
    return os.path.abspath(path)


@portable
def open_regular_file(path, source_directory=None, *, observed_mode=None):
    """Open a regular file, reusing an existing pathname mode if provided.

    The returned descriptor stat is always fresh and must describe a regular file.
    """
    import os
    import stat
    from pathlib import Path

    path = Path(path).expanduser()
    if source_directory is not None:
        root = Path(os.path.abspath(Path(source_directory).expanduser()))
        path = Path(os.path.abspath(root / path))
        try:
            path.relative_to(root)
            path = path.resolve()
            path.relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError(f"Source {path} is outside mapped root {root}") from exc
    if not stat.S_ISREG(path.stat().st_mode if observed_mode is None else observed_mode):
        raise ValueError(f"Source is not a regular file: {path}")
    # Nonblocking open also avoids waiting on a FIFO substituted after stat.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
                 | getattr(os, "O_BINARY", 0))
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Source is not a regular file: {path}")
        return os.fdopen(fd, "rb"), info
    except BaseException:
        os.close(fd)
        raise


def relative_local_path(path, resolved_root):
    """Resolve a local path against an already canonical mapping root."""
    path = Path(path).expanduser().resolve()
    try:
        return path.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(
            f"Local path {path} is outside mapped root {resolved_root}; specify local_root/remote_root explicitly"
        ) from exc


def mapped_member_path(path, local_root, remote_root):
    """Project a selected local member name without following symbolic links."""
    return str(PurePosixPath(remote_root).joinpath(*Path(path).relative_to(local_root).parts))


def discovered_paths(declaration, path, *, remote=False, map_other=None):
    """Map a discovered name using its declared tree roots or workspace mapping."""
    path = os.fspath(path)
    if declaration.kind == "tree":
        root = declaration.remote_path if remote else declaration.local_path
        relative = (PurePosixPath if remote else Path)(path).relative_to(root)
        if ".." in relative.parts:
            raise ValueError(f"Directory member outside declaration: {path}")
        if map_other is not None:
            other_root = declaration.local_path if remote else declaration.remote_path
            other = (Path if remote else PurePosixPath)(other_root).joinpath(*relative.parts)
        else:
            other = None
    else:
        other = map_other(path) if map_other is not None else None
    local, target = (other, path) if remote else (path, other)
    return (None if local is None else normalized_local_path(local),
            None if target is None else os.fspath(target))


def has_file_magic(path, *, literal_root=None):
    """Return whether a pathname contains wildcard syntax outside its literal root."""
    if literal_root is not None:
        try:
            path = Path(os.fsdecode(path)).relative_to(literal_root)
        except ValueError:
            pass
    return glob.has_magic(os.fspath(path))


@portable
def quote_pattern_root(path, root):
    """Treat a committed mapping root literally, leaving its suffix a glob."""
    import glob
    import os

    if root is None:
        return path
    root = os.fspath(root)
    prefix = root.rstrip(os.sep) + os.sep
    if path == root:
        return glob.escape(root)
    if path.startswith(prefix):
        return glob.escape(prefix) + path[len(prefix):]
    return path


def rooted_literal_pattern(path, root):
    """Quote a concrete target name for a rooted query, leaving the root literal."""
    if not posixpath.isabs(path):
        return glob.escape(path)
    return posixpath.join(root, glob.escape(posixpath.relpath(path, root)))


def expand_local_candidates(path):
    """Enumerate path candidates; preserve exact names even when absent.

    No root validation or symlink resolution happens here. The operation
    consuming the paths is responsible for enforcing its own safety policy.
    """
    path = os.fspath(path)
    if has_file_magic(path):
        return tuple(sorted(glob.glob(path, recursive=True)))
    return (path,)



def path_matches(path, pattern, *, include_hidden=False, prefix=False):
    """Match a pathname, or test whether a glob can reach inside its tree."""
    path, pattern = os.path.normpath(path), os.path.normpath(pattern)
    if not has_file_magic(pattern):
        return path == pattern or (prefix and PurePath(path) in PurePath(pattern).parents)
    components, parts = PurePath(path).parts, PurePath(pattern).parts

    def match(i, j):
        while True:
            if prefix and i == len(components):
                return True
            if j == len(parts):
                return i == len(components)
            if parts[j] == "**":
                return match(i, j + 1) or (
                    i < len(components)
                    and (include_hidden or not components[i].startswith("."))
                    and match(i + 1, j)
                )
            if not (
                i < len(components)
                and (include_hidden or not components[i].startswith(".") or parts[j].startswith("."))
                and fnmatchcase(components[i], parts[j])
            ):
                return False
            i += 1
            j += 1

    # Only globstar can revisit a matching state.
    if "**" in parts:
        match = lru_cache(None)(match)
    return match(0, 0)


@portable
def directory_entry_path(path):
    """Resolve parent aliases without following the final directory entry."""
    import os

    path = os.path.abspath(path)
    return os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))


def local_path_identities(path):
    """Preserve both the directory-entry name and the resolved local pathname."""
    path = os.path.abspath(path)
    return tuple(dict.fromkeys((path, os.path.realpath(path))))


def declaration_matches(path, declaration, *, pattern=False, directory=False, include_hidden=False):
    """Test a concrete pathname against a file, directory tree or glob."""
    if pattern and not directory:
        return path_matches(path, declaration, include_hidden=include_hidden)
    path, declaration = os.path.normpath(path), os.path.normpath(declaration)
    # Directory declarations are literal, including hidden descendants.
    return path == declaration or (directory and PurePath(declaration) in PurePath(path).parents)


def paths_overlap(first, second, *, first_pattern=None, second_pattern=None,
                  first_directory=False, second_directory=False):
    """Conservative overlap of exact files, directory trees and glob declarations."""
    first, second = os.path.normpath(first), os.path.normpath(second)
    first_magic = not first_directory and first_pattern is not False and has_file_magic(first)
    second_magic = not second_directory and second_pattern is not False and has_file_magic(second)
    if first_directory and second_directory:
        if first == second:
            return True
        a, b = PurePath(first), PurePath(second)
        return a in b.parents or b in a.parents
    if first_directory or second_directory:
        root, other, wildcard = ((first, second, second_magic) if first_directory
                                 else (second, first, first_magic))
        return (path_matches(root, other, include_hidden=True, prefix=True) if wildcard
                else declaration_matches(other, root, directory=True))
    if not first_magic and not second_magic:
        return first == second
    if not first_magic:
        return path_matches(first, second, include_hidden=True)
    if not second_magic:
        return path_matches(second, first, include_hidden=True)
    if first == second:
        return True

    # A recursive wildcard may match zero path components. The literal
    # prefix before the first wildcard is still a necessary prefix.
    a, _ = _split_glob_prefix(first)
    b, _ = _split_glob_prefix(second)
    return a.startswith(b) or b.startswith(a)


def _split_glob_prefix(pattern, *, complete_components=False):
    """Decode literal glob tokens, stopping at the first wildcard."""
    end = re.match(r"(?:[^*?\[]|\[[*?\[]\])*", pattern).end()
    if complete_components and end < len(pattern):
        end = pattern.rfind(os.sep, 0, end) + 1
    return re.sub(r"\[([*?\[])\]", r"\1", pattern[:end]), pattern[end:]


@dataclass(frozen=True)
class FileReference:
    """An ephemeral filesystem reference, with its declaration semantics."""

    path: str
    pattern: bool = False
    directory: bool = False
    pattern_root: str | None = None

    def matches(self, path):
        """Whether a concrete discovery candidate belongs to this declaration."""
        return declaration_matches(path, quote_pattern_root(self.path, self.pattern_root),
                                   pattern=self.pattern, directory=self.directory)

    def overlaps(self, other):
        return paths_overlap(
            quote_pattern_root(self.path, self.pattern_root),
            quote_pattern_root(other.path, other.pattern_root),
            first_pattern=self.pattern, second_pattern=other.pattern,
            first_directory=self.directory, second_directory=other.directory,
        )


def reference_projector(directory, manifest, *, remote, local_root=None):
    mapping = manifest.mapping if manifest is not None else None
    root = local_root if mapping is None else mapping.remote_root if remote else mapping.local_root

    def project(entry):
        path = entry.remote_path if remote else entry.local_path
        if path is None:
            return None
        if remote:
            path = os.path.normpath(os.path.join(directory.remote, path)
                                   if not os.path.isabs(path) and directory is not None else path)
        pattern = entry.is_pattern()
        return FileReference(path, pattern, entry.kind in ("directory", "tree"),
                             root if pattern else None)

    return project


def file_references(entries, directory=None, *, remote=False, manifest=None):
    """Project all names on one filesystem without expanding declarations."""
    project = reference_projector(directory, manifest, remote=remote)
    return frozenset(ref for entry in entries if (ref := project(entry)) is not None)


def local_references(references, identities):
    """Expand lexical local references with resolved names, never glob members."""
    selected = set()
    for ref in references:
        selected.add(ref)
        root, suffix = ref.path, ""
        if ref.pattern:
            # Resolve only the literal path, never a pathname containing glob
            # expressions. The resolved prefix may itself contain metacharacters.
            root, suffix = _split_glob_prefix(
                quote_pattern_root(ref.path, ref.pattern_root), complete_components=True,
            )
            root = os.path.normpath(root)
        for path in identities(root):
            if path != root:
                selected.add(replace(ref, path=os.path.join(path, suffix) if suffix else path,
                                     pattern_root=path if ref.pattern else None))
    return selected
