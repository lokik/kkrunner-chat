Remote execution
==================

The target supplied to ``Run.create()`` selects the execution location. The backend independently
selects direct execution, a KKRunner supervisor, native Slurm or PSI/J. Direct execution
needs Python on the target. Managed helpers import the installed KKRunner library there; native Slurm needs
Slurm command-line tools, while PSI/J needs its optional dependency and scheduler.
No separate agent endpoint or persistent agent service is required.

.. code-block:: python

   from pathlib import Path
   from kkrunner import ExecutionSpec, RunManager, RunStore
   from kkrunner.backends import SupervisedBackend
   from kkrunner import Run
   from kkrunner import FileMapping
   from kkrunner.targets import SshTarget

   directory = Path("remote-example").absolute()
   directory.mkdir(exist_ok=True)
   manager = RunManager(RunStore(directory / "runs"))
   target = SshTarget("user@cluster")
   spec = ExecutionSpec.from_declarations(
       ["python3", "-c", "print(42)"],
       directory=directory, output_file="stdout.txt",
       mapping=FileMapping(local_root=directory, remote_root="/absolute/remote/work"),
   )
   run = Run.create(spec, backend=SupervisedBackend, target=target, tracked=manager)
   run.run()

For a one-shot command use ``kkrunner.run(argv, target=target)``.
For a scheduler use ``Run.create(spec, backend="slurm", target=target)``.
The target and file preparation stay the same. Direct execution can reconnect to
saved output by polling files, but cannot recover the original exit status
once the submitting observer is lost. Declare separate stdout and stderr
files to recover both output channels.

Select the target Python environment on the transport:

.. code-block:: python

   target = SshTarget("user@cluster", python_command=("/opt/kkrunner/bin/python",))

Select storage identity in the run's file mapping, independently of this
connection:

.. code-block:: python

   mapping = FileMapping(
       local_root=directory,
       remote_root="/absolute/remote/work",
       filesystem_id="cluster-home",
   )
   # Pass mapping=mapping when constructing ExecutionSpec.

A consistent ``FileMapping.filesystem_id`` declares that aliases or shared mounts name the
same target filesystem, independently of backend and SSH options. Workspace
mapping belongs to each run's ``ExecutionSpec.mapping``. The target directory and complete
file footprint are resolved before reservation; uploads, output opening and
submission start after reservation. Declare every read, write and cache;
undeclared executable side effects cannot be protected by file reservations.
For a workspace shared with the client (e.g. NFS), set
``FileMapping(shared_filesystem=True, ...)``. Live FOLLOW is observation only. The backend
writes stdout/stderr, and all output files are synchronized together at
completion, never from streamed chunks.

By default, the SSH transport pools up to four SSH sessions, each with a
persistent remote Python interpreter. Portable functions and their transitive
dependencies are installed once per live interpreter under stable names derived
from their module and qualified names. The client tracks installed identities;
the remote side uses ordinary Python globals, without a separate registry.
Idle interpreters close after 120 seconds. The pool is shared across endpoint
clients using identical transport settings, irrespective of execution backend.
The sessions are independent of persistent run records and require only
Python on the remote machine. Long-lived streaming FOLLOW/execution observers
and bulk shell-based transfers continue using independent SSH commands; they
do not consume RPC worker capacity. Configure the positive concurrency limit
``pool_size`` and ``pool_idle_seconds`` on ``SshTarget``.
Portable code is immutable for the lifetime of a session: close the pool after
reloading code. Explicitly closing the transport closes its shared pool;
closing an individual client does not. The first RPC response confirms that
a new interpreter is usable; there is no separate startup timeout. An explicit
``rpc_timeout`` bounds the complete synchronous RPC wait. Transport diagnostics
are captured in temporary files for all SSH operation transports. After each
completed pooled RPC, a session whose diagnostics exceed 64 KiB or cannot
be measured is closed instead of reused; the completed result is preserved. Active calls and live
observations have no hard diagnostic file quota (verbose SSH options can
increase disk usage). Error messages retain at most the last 64 KiB.

The SSH transport selects native portable direct methods or generates an
import-only wrapper for managed backend methods, then transfers the
``@portable``-marked source and its declared dependencies.
Direct uses its own method. Managed backends use generated, import-only
helpers. Local execution calls the original methods, without another Python
interpreter. ``DirectOperations`` and ``ManagedOperations`` define static
namespace interfaces, with JSON request/reply types in
``kkrunner.backends.support.messages``. Client decorators and type
annotations are erased when extracting source; direct-backend portability is
validated by tests rather than during source delivery.

Managed FOLLOW forwards calculation frames and terminal facts, keeping SSH
diagnostics separate. Disconnecting a follower preserves the supervisor and
calculation; explicit backend cancellation is a separate operation. Direct
stdout/stderr use nonblocking descriptor writes so output backpressure cannot
stall its cancellation reader. Pending output may continue draining after
calculation termination.

File-layer operations are synchronous and transfer exact files. Wildcards are
expanded on the source side and paths remain relative to the selected root.
Durable run completion, synchronization and receipt acknowledgements remain
client responsibilities. See :doc:`persistent-runs` for recovery requirements.

Exact batch transfers
---------------------

File-layer batch functions take one iterable of
(source, destination, digest policy) tuples, with one directory
per filesystem. The paths are exact, not patterns. For example::

    from kkrunner.files.transport import put_files

    put_files(
        target, [("TAU/a.dat", "TAU/a.dat", False),
                 ("TAU/b.dat", "TAU/b.dat", False),
                 ("input.pot", "start.pot", True)],
        source_directory="/home/user/project",
        destination_directory="/scratch/project",
    )

False omits hashing; True requests the content digest. For ``get_files()``
a SHA-256 digest string requires matching contents before publication.
The file layer expands patterns;
targets never expand them a second time. SSH streams the compact file list
through standard input, not command-line arguments, and sends one archive per
batch. Each received file is staged on its destination filesystem and published
only after the archive is complete. Publication is atomic per file, not a
filesystem-wide transaction.

SSH archive compression
-----------------------

``SshTarget(compression="auto")`` selects Zstandard if the actual local and
configured remote Python both support tarfile's streaming Zstandard codec
(Python 3.14 or newer), otherwise gzip. The remote capability probe is cached
for the life of the transport. Explicit options are ``"gz"``, ``"bz2"``,
``"xz"`` and ``"zstd"``; an unsupported explicit codec is an error. Pass
``None`` for uncompressed archives. Batch and directory transfers use the
same Python standard-library streaming implementation; external tar or zstd
programs are not required.
