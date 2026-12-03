"""Local file discovery shared by process and PSI/J runners.

Discovery depends only on filesystem observations. The caller decides whether
the producer's output streams are safe to consider published.
"""

from __future__ import annotations

import os
from pathlib import Path
from itertools import chain

from kkrunner.files.versions import FileVersionCaptureError
from kkrunner.support.durability import directory_sync_errors
from kkrunner.files.paths import local_path_identities
from kkrunner.files.queries import expand_file_patterns
from kkrunner.support.decorators import depends_on, portable


def output_exclusion(files, inputs, *, remote=False):
    """Resolve protected names once for matching prepared discovery candidates."""
    from kkrunner.files.paths import file_references, local_references

    protected = file_references(chain(inputs, files.outputs.caches, files.outputs.uncollected),
                                remote=remote, manifest=files)
    if not remote:
        protected = set(local_references(protected, local_path_identities))
    exact = {ref.path for ref in protected if not ref.pattern and not ref.directory}
    other = tuple(ref for ref in protected if ref.pattern or ref.directory)

    def excluded(path):
        if not protected:
            return False
        candidates = (path,) if remote else local_path_identities(path)
        return not exact.isdisjoint(candidates) or any(
            ref.matches(candidate) for ref in other for candidate in candidates
        )

    return excluded


@portable
@depends_on(local_path_identities, expand_file_patterns)
def prepare_target_outputs(request):
    """Protect target inputs and caches, then clear stale outputs of a validated request.

    Standalone target-side operation with the same rules for direct-local and
    direct-SSH execution. The portable path helper is sent with the operation.
    """
    import os
    import shutil
    import stat
    from pathlib import Path

    def mode_at(path):
        try:
            return os.lstat(path).st_mode
        except (FileNotFoundError, NotADirectoryError):
            return 0

    streams = {p for p in (request.get("output_file"), request.get("error_file")) if p}
    declarations = request.get("output_declarations", ())
    if not streams and not declarations:
        return
    protection = request.get("protected_declarations", ())
    expanded = expand_file_patterns(path for path, kind in (*protection, *declarations) if kind == "pattern")
    candidates = {request["stdin"]: False} if request.get("stdin") else {}
    for path, kind in protection:
        for name in expanded[path] if kind == "pattern" else (path,):
            candidates[name] = candidates.get(name, False) or kind in ("directory", "tree")

    protected, protected_inodes, protected_directories = set(), set(), set()
    for candidate, directory in candidates.items():
        names = local_path_identities(candidate)
        protected.update(names)
        try:
            info = os.stat(candidate)
        except FileNotFoundError:
            pass
        else:
            protected_inodes.add((info.st_dev, info.st_ino))
            directory = directory or stat.S_ISDIR(info.st_mode)
        if directory:
            protected_directories.update(names)

    def is_protected(path):
        if not protected:
            return False
        names = local_path_identities(path)
        if not protected.isdisjoint(names) or any(
                os.path.commonpath((root, name)) == root
                for root in protected_directories for name in names):
            return True
        if not protected_inodes:
            return False
        try:
            info = os.stat(path)
        except FileNotFoundError:
            return False
        return (info.st_dev, info.st_ino) in protected_inodes

    for path in streams:
        if is_protected(path):
            raise ValueError("Output stream conflicts with input/cache: " + path)
    # Validate every declaration before deleting anything: a later collision
    # must not leave a partially cleared directory after a preflight failure.
    removable = {}
    for declaration, kind in dict.fromkeys(map(tuple, declarations)):
        directory = kind in ("directory", "tree")
        wildcard = kind == "pattern"
        if directory:
            root = os.path.commonpath((declaration,))
            if root == os.sep or os.path.commonpath((root, request["directory"])) == root:
                raise ValueError("Refusing to clear a root or working directory: " + declaration)
            mode = mode_at(declaration)
            if stat.S_ISLNK(mode) or any(stat.S_ISLNK(mode_at(parent)) for parent in Path(declaration).parents[:-1]):
                raise ValueError("Directory output crosses a symbolic link: " + declaration)
            if mode and not stat.S_ISDIR(mode):
                raise ValueError("Declared directory output is not a directory: " + declaration)
            if any(os.path.commonpath((root, candidate)) == root for candidate in protected):
                raise ValueError("Directory output contains input/cache: " + declaration)
        matches = expanded[declaration] if wildcard else (declaration,)
        for path in matches:
            if path in streams or (wildcard and path in removable):
                continue
            if is_protected(path):
                if wildcard:
                    continue
                raise ValueError("Explicit output conflicts with input/cache: " + path)
            if not directory and not wildcard and (mode := mode_at(path)) and not (
                    stat.S_ISLNK(mode) or stat.S_ISREG(mode)):
                raise IsADirectoryError(path)
            removable[path] = directory

    for path, directory in removable.items():
        mode = mode_at(path)  # Fresh evidence after preflight.
        if directory and stat.S_ISDIR(mode):
            shutil.rmtree(path)
        elif stat.S_ISLNK(mode) or stat.S_ISREG(mode):
            os.unlink(path)


def ancestor_error(path, failures):
    p = Path(path)
    return next((failures[parent] for parent in (p, *p.parents) if parent in failures), None)


def member_directory_errors(members, *, root=None):
    """Synchronize the namespaces of acquired (path, kind) pairs."""
    directories = {directory for path, kind in members
                   for directory in ((path,) if kind == "directory" else ())
                   + ((os.path.dirname(path),) if path != root else ())}
    return directory_sync_errors(directories, root=root)


def materialize_local_manifest(files, *, require_outputs=False):
    """Freeze external membership before parsing, using the ordinary collector."""
    from kkrunner.client.file_session import collect_files
    from kkrunner.targets import LocalTarget

    if files.mapping is not None:
        raise ValueError("External capture requires a local file manifest")
    if files.input_declarations is None and files.outputs.declarations is None:
        return files
    return collect_files(LocalTarget(), files, phase="external", sync=False,
                         require_outputs=require_outputs, membership_only=True)[0]


def capture_local_manifest(files, *, versions=None, excluded=(), require_outputs=False):
    """Capture external files through the same collection operation."""
    from kkrunner.client.file_session import collect_files
    from kkrunner.targets import LocalTarget

    if files.mapping is not None:
        raise ValueError("External capture requires a local file manifest")
    if files.outputs.captured_at is not None:
        return files
    if any(entry.version is not None for entry in chain(files.inputs, files.outputs.entries)):
        raise FileVersionCaptureError("External capture requires a new manifest without recorded identities")
    return collect_files(LocalTarget(), files, phase="external", sync=False,
                         require_outputs=require_outputs, versions=versions, excluded=excluded)[0]
