"""Atomic publication of locally staged files, independent of their source."""

from contextlib import contextmanager

from kkrunner.support.decorators import depends_on, portable
from kkrunner.files.fingerprints import stat_identity


@portable
@depends_on(stat_identity)
def _staged_local_file(destination, *, overwrite=True, receipt=None):
    """One local staging and publication path for all stable file transfers.

    Internal temporary names are transport-private; the caller reserves the
    declared destination. Verification runs before the final atomic operation.
    If a receipt is supplied, the writer sets its fingerprint before leaving
    the context; successful publication replaces it with the final fingerprint.
    """
    import os
    from pathlib import Path
    from uuid import uuid4

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        yield temporary
        if receipt is not None:
            before = stat_identity(temporary.stat())
            if receipt.fingerprint != before:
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
        if receipt is not None:
            after = stat_identity(destination.stat())
            # Rename/link changes ctime; the other identity fields must agree.
            if before[:-1] != after[:-1]:
                raise OSError("Staged file identity changed during publication")
            receipt.fingerprint = after


staged_local_file = contextmanager(_staged_local_file)
