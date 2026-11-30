"""Atomic publication of locally staged files, independent of their source."""

from contextlib import contextmanager

from kkrunner.support.decorators import depends_on, portable
from kkrunner.files.fingerprints import stat_identity


@portable
@depends_on(stat_identity)
def _staged_local_file(destination, *, overwrite=True,
                       expected_identity=None, published=None):
    """One local staging and publication path for all stable file transfers.

    Internal temporary names are transport-private; the caller reserves the
    declared destination. Verification runs before the final atomic operation.
    The expected identity callback supplies the staged content's fingerprint;
    the publication callback receives its verified final fingerprint.
    """
    import os
    from pathlib import Path
    from uuid import uuid4

    if (expected_identity is None) != (published is None):
        raise ValueError("Publication identity requires both callbacks")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        yield temporary
        if published is not None:
            expected = expected_identity()
            before = stat_identity(temporary.stat())
            if tuple(expected) != before:
                raise OSError("Staged file identity changed before publication")
        if overwrite:
            os.replace(temporary, destination)
        else:
            # Atomically publish without replacing even an external writer's file.
            os.link(temporary, destination)
    except BaseException:
        # Cleanup failure must not mask a transfer or verification failure.
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    else:
        if not overwrite:
            temporary.unlink(missing_ok=True)
        if published is not None:
            after = stat_identity(destination.stat())
            # Rename/link changes ctime; the other identity fields must agree.
            if before[:-1] != after[:-1]:
                raise OSError("Staged file identity changed during publication")
            published(after)


staged_local_file = contextmanager(_staged_local_file)


@portable
def publish_directory(staged, destination):
    """Publish a complete staged tree, retaining the old tree until publication."""
    import os
    import stat
    import tempfile
    from uuid import uuid4

    staged, destination = os.fspath(staged), os.fspath(destination)
    try:
        staged_mode = os.lstat(staged).st_mode
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise ValueError(f"Invalid staged directory: {staged}") from exc
    if not stat.S_ISDIR(staged_mode):
        raise ValueError(f"Invalid staged directory: {staged}")
    try:
        destination_mode = os.lstat(destination).st_mode
    except FileNotFoundError:
        os.replace(staged, destination)
        return
    if not stat.S_ISDIR(destination_mode):
        raise ValueError(f"Directory destination is not a regular directory: {destination}")
    backup = os.path.join(os.path.dirname(destination), ".kkrunner-backup-" + uuid4().hex)
    os.replace(destination, backup)
    try:
        os.replace(staged, destination)
    except BaseException:
        os.replace(backup, destination)
        raise
    # The old tree is now disposable. Use TemporaryDirectory's permission-
    # aware cleanup (also used for staging) rather than plain rmtree, which
    # fails on read-only subdirectories. Keep the backup outside this context
    # until publication has succeeded, so rollback failure cannot delete it.
    with tempfile.TemporaryDirectory(prefix=".kkrunner-cleanup-",
                                     dir=os.path.dirname(destination) or ".") as cleanup:
        os.replace(backup, os.path.join(cleanup, "previous"))


@portable
@depends_on(publish_directory)
def _staged_directory(destination):
    """Create and publish one private tree on the destination filesystem."""
    import tempfile
    from pathlib import Path

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".kkrunner-tree-", dir=destination.parent) as stage:
        tree = Path(stage).resolve() / "tree"
        tree.mkdir()
        yield tree
        publish_directory(tree, destination)


staged_directory = contextmanager(_staged_directory)
