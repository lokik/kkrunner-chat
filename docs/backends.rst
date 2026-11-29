Choose an execution backend
=============================

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Backend
     - Use
     - Requirements and limits
   * - ``DirectBackend``
     - A direct subprocess on the client machine
     - Boot-scoped status and safe Linux cancellation; output-only reattachment, but no durable exit receipt.
   * - ``SupervisedBackend``
     - A reconnectable process on the client machine
     - POSIX process groups and Unix sockets, plus retained supervisor receipts.
   * - ``SlurmBackend``
     - A Slurm scheduler visible from the execution target
     - Slurm command-line tools; no PSI/J dependency.
   * - ``PsijBackend``
     - A scheduler visible from the client
     - PSI/J extra and scheduler configuration; scheduler IDs are backend facts.


The backend identifiers are ``direct``, ``kkrunner`` (the
supervised-process implementation), ``slurm`` and ``psij``. The choice of backend
is separate from whether the application stores a persistent run record.

Location and execution mode are independent. ``ExecutionClient(BackendClass)``
and ``ExecutionClient(BackendClass, target=transport)`` select an immutable
``BackendConfig``; both also accept a backend name or a configuration.
The default is Direct. ``client.backend`` is the configuration shared by
the client, execution binding and run record. Backend classes supply static
native operations; they are not instantiated. Location never selects supervision.
``ExecutionMetadata.target`` is an immutable ``LocalTarget`` or ``SshTarget``
combining connection settings with the operations that use them. ``ExecutionMetadata.backend`` separately stores a
``BackendConfig`` with an allowed name and immutable options. Neither field
contains a Python class name.


Target-side backend code and SSH helpers
----------------------------------------

All target backend operations are declared as static methods on their
backend class. The SSH transport selects ``client.backend.implementation``, either
transmits the direct portable method or generates an import-only helper for
managed backends, and transfers only the selected definition. The helper
does **not** create a new job state machine.

.. list-table::
   :header-rows: 1
   :widths: 18 24 38 20

   * - Backend
     - SSH mode
     - Target requirements
     - Target-side implementation
   * - Direct
     - Portable source (identity helper)
     - SSH and Python 3; no KKRunner installation
     - The same asynchronous process operation used by local execution;
       shared MPI resolution and output protection run before it
   * - Supervised
     - Import-only helper
     - Installed KKRunner and a POSIX execution host
     - Dedicated supervisor worker, socket streams, durable receipts and
       status/recovery operations
   * - Slurm
     - Import-only helper
     - Installed KKRunner and Slurm commands
     - Native sbatch, scancel, batched squeue/controller status, sacct and recovery
   * - PSI/J
     - Import-only helper
     - Installed KKRunner with `psij-python` and the scheduler integration
     - PSI/J public submission, attach, callback and cancellation APIs

Transferring the full managed runtime would duplicate installed
dependencies and complicate persistence and recovery. Their helper source
contains only delegated method imports; actual code is imported on the target
host. Direct SSH is deliberately independent and sends the compact worker
source. Target-side invocation functions live in
``kkrunner.targets.implementations.ssh.bootstrap``; the SSH command
assembly lives in ``kkrunner.targets.implementations.ssh.rpc`` and shared
reply decoding in ``kkrunner.targets.rpc``. Calculation stream FOLLOW uses framed data to
distinguish native stdout/stderr from SSH diagnostics and delivers a terminal
receipt.

Functions delivered as source must be explicitly marked with ``@portable``.
They may share other top-level functions through ``@depends_on``, both from
``kkrunner.support.decorators``::

    @portable
    def observe_process(identity):
        # Imports needed on the target belong inside the function body.
        ...

    @staticmethod
    @portable
    @depends_on(observe_process)
    def status(identity):
        return observe_process(identity)

Local calls use the original functions directly. SSH requires the
``@portable`` marker and includes each declared dependency once, including
transitive dependencies. It strips client-only decorators and annotations
before execution. Runtime source extraction does not validate closures,
undeclared module globals or non-literal defaults. Instead,
``tests/test_direct_portability.py`` discovers all direct-backend static
methods and checks those constraints and the complete dependency graph.
Cycles and conflicting dependency names are rejected during assembly.
Only explicitly selected sources are transferred; imports inside functions
must still be available on the target. Direct status, FOLLOW and cancellation
share the same process-group observation in this way.

Direct SSH execution
--------------------

``ExecutionClient`` with ``backend=DirectBackend`` creates a connection-owned client ``Job``. No
supervisor runs on the target; a minimal one-shot
Python worker provides separate live stdout/stderr, cancellation and target-side
file writing. File staging and synchronization still use ``FileSession``.
Both directions of transfer use SSH; portable file metadata queries and
atomic upload publication execute source-transferred, stdlib-only Python functions.
The same generic ``Job`` uses a transport-bound backend execution interface
locally and over SSH. The backend reports acceptance and terminal status;
SSH frames carry those facts alongside output, separately from transport
diagnostics and the SSH command's exit status. The target Python command can be
configured with ``SshTarget(python_command=("python3.12",))``.

.. code-block:: python

   from kkrunner import Run, ExecutionSpec
   from kkrunner.backends import DirectBackend
   from kkrunner.client import ExecutionClient, SshTarget
   from kkrunner.client import StagingSpec

   client = ExecutionClient(DirectBackend, target=SshTarget("alice@cluster.example"))
   spec = ExecutionSpec(
       argv=("python3", "-c", "print('hello', flush=True)"),
       directory="/home/alice/work/job",
       output_file="/home/alice/work/job/output.txt",
       staging=StagingSpec(
           local_root="/home/alice/work",
           remote_root="/scratch/alice/runs",
       ),
   )
   result = client.create_run(spec, tracked=False).run()

Use ``ExecutionClient(SupervisedBackend, target=transport)`` when a job
needs retained completion status and recovery after disconnection. Persistence
of run metadata is a separate choice: a ``RunManager`` can persist either
backend. Direct SSH retains process identity for STATUS queries and permits
output-only reattachment from named stream files, but cannot recover an
unknown submission or reconstruct an exit code lost with the original session. The portable FOLLOW observer
does not own or restart the calculation; detaching it leaves the process
running. If its process (including surviving group members) has exited, the persisted
Run becomes FINISHED with an unknown return code and available files are
retrieved. This does not prove successful execution; postprocessing requires
confirmed success. If the SSH host cannot be queried, the job remains UNKNOWN.
Never automatically retry after uncertain connection loss.

Local and scheduler execution
-------------------------------

Use ``ExecutionClient(DirectBackend).create_run(spec, tracked=False)`` for an untracked run. Use
``Run.create(spec, backend='kkrunner', tracked=True)`` for durable local
supervision; the execution mode does not depend on whether a submission key
was supplied. The same manager interface accepts a scheduler client:

.. code-block:: python

   from kkrunner.backends import BackendConfig
   from kkrunner.client import ExecutionClient

   client = ExecutionClient("slurm")
   # manager and spec are created as in the persistent-run example.
   run = client.create_run(spec, tracked=manager)
   run.submit()

Native Slurm uses ``sbatch --parsable`` with a script supplied on standard input.
The script uses ``exec`` so the batch exit code reflects the application or MPI
launcher; no submission script, exit-code file or persistent observer is created
by KKRunner on the target. Named output files are owned by Slurm. Site defaults
and standard SBATCH environment options provide resource configuration;
an optional ``cluster`` backend option selects one cluster. KKRunner owns the native
job name, using it as a stable submission marker and matching it together with
the numeric job ID in status, recovery and cancellation. Do not rename these jobs.
Cancellation requests use the controller and the job-name filter. On older Slurm
versions the CLI may evaluate this filter client-side rather than atomically. Arrays and multi-cluster
selection are not supported. MPI defaults to srun for this backend; explicit
launchers are honored. A missing return code remains unknown.

Active waits share one scheduler-status batch per client process and configured
target (grouped by cluster), at most once per minute after an initial query.
If every waiter has received output during the preceding minute, the batch is
deferred, up to five minutes since the last query. When every waited job is
queued, consecutive queued batches back off from one to five minutes.
A silent, unsubscribed or newly attached job can require the normal batch;
no extra file monitoring or output transfer is started for this optimization.
The scheduler remains the sole authority for terminal state.
Explicit refresh and cancellation may request immediate status separately.
Retained controller records are consulted in one batch before accounting;
two consecutive unknown observations end the wait without marking the job
finished. File subscription is independent of scheduler status, including over
SSH, and does not create scheduler polling in the output follower.

Use ``ExecutionClient("psij", backend_options={"executor_name": "pbs"})`` for
a generic PSI/J executor. This backend does not interpret scheduler internals,
create Slurm-specific recovery metadata or query scheduler commands directly.
It inherits PSI/J's status accuracy, polling, retention and auxiliary-file
behavior. Its optional dependency is required only when executing it.
A scheduler job is only the backend part of a run: downloads and application
processing may continue after that job exits.

Target identity and reuse
-----------------------------

:class:`~kkrunner.client.SshTarget` and
:class:`~kkrunner.client.LocalTarget` contain immutable connection settings. :class:`~kkrunner.backends.BackendConfig` stores
the separate backend selection. :class:`~kkrunner.client.ClientPool` keys clients
by both values and reconstructs supported clients after restart. Per-run launch
policy belongs in ``StagingSpec`` and must not split the transport's identity.
Close explicitly owned pools when their application scope ends.

.. _backend-recovery:

Recovery capabilities
-----------------------

A configured backend exposes an immutable set of capabilities through
``client.backend.supports``. ``REATTACH`` means reconnecting with a known
job ID is supported; ``RECOVER`` means the selected configuration implements
submission discovery without a known job ID. ``BackendConfig("slurm")`` supports both. PSI/J supports reattachment but not ``RECOVER``. ``INDEPENDENT_OUTCOME`` distinguishes
backends that can report the terminal execution outcome independently of the
original observer from liveness-only status (Direct). Backend capabilities describe
available operations, not guaranteed success or retention of scheduler records.


Reconnecting with a stored backend ID and recovering an interrupted submission
are different operations. A crash during submission can leave a ``submitting``
record without that ID, even though the backend accepted the command.

.. list-table::
   :header-rows: 1
   :widths: 23 32 45

   * - Backend
     - Reconnect with a known ID
     - Recover submission without an ID
   * - Raw local subprocess
     - No durable reconnect guarantee.
     - Unsupported. Use a managed run when recovery is required.
   * - Managed local execution
     - Supported through the supervisor and its durable receipts.
     - Supported while the service retains the receipt indexed by the run ID.
   * - Native Slurm
     - Supported through the scheduler, subject to job retention.
     - Searches live jobs by the KKRunner run marker; completed jobs require
       retained Slurm accounting records.
   * - PSI/J
     - Uses the selected PSI/J backend's attach/status capabilities.
     - Backend discovery is not implemented.
   * - SSH direct
     - Limited: with a saved process identity and output paths, status checks
       and output-only reattachment are supported, but completed exit status
       cannot be reconstructed after the original session ends.
     - Unsupported: an unknown submission cannot be discovered.
   * - SSH with installed supervisor (kkrunner) or scheduler backend
     - Supported through the target service and its backend.
     - Uses a retained target receipt first. Without one, only the target's
       local Slurm recovery is implemented, with the same accounting limits.

Managed recovery requires the service state and working/output files to remain
available. Slurm discovery needs ``squeue`` on the scheduler host.
Discovery after completion also needs ``sacct`` and a recorded submission
time. Recovery retains the working directory and stream paths already
persisted before submission; it does not depend on scheduler path metadata.
The scheduler
must retain the corresponding records. SSH runs need those tools on the target.
These requirements concern discovery without an ID; they are not blanket
requirements for every attach operation.

``RunManager.recover_submitting(record)`` attempts recovery of a stale
``submitting`` record. Missing receipts, unavailable accounting and temporarily
missing accounting rows do not prove that submission failed. If the backend
cannot yet resolve acceptance, the record stays ``submitting`` and its file
reservation remains held. Unsupported recovery changes the state to ``unknown``
without proving non-submission or releasing reservations. The manager does not automatically submit a second
command. Multiple matching scheduler jobs raise an error rather than selecting
one arbitrarily. Inspect the backend and restore its state before deciding
whether a new submission is safe.

MPI
-----

.. code-block:: python

   from kkrunner import ExecutionSpec
   from kkrunner.execution import MpiSpec

   spec = ExecutionSpec(["serial-program"], mpi_argv=["mpi-program"], mpi=MpiSpec.from_value(4))

The launcher is resolved on the execution host. Explicit required MPI cannot
fall back to serial execution. Autodetection may allow serial fallback and emit
:class:`~kkrunner.runs.MpiNotFoundWarning`; select that policy deliberately. KKRunner
does not supply MPI libraries or repair a binary's runtime linkage.

Architecture boundary
---------------------

Backend classes define static target operations; ``BackendConfig`` owns
the immutable options and derives capabilities. Backend implementations neither
create client Jobs nor receive client file manifests. ``ExecutionClient``
holds the configuration and invokes its implementation's static methods. The SSH transport sends
portable direct backend methods as source or builds import-only wrappers for
managed backends; no SSH-specific helper is exposed by backend classes.
The client creates the ``Job`` and composes it with a file session as ``RunParts``.

The file session prepares mapped paths and a manifest, but does not decide
which backend runs or whether the submission is detached. The client builds
the backend request and selects durability policy. ``Run`` owns completion,
synchronization and application artifact verification; ``RunManager`` persists
durable state and history.

Backend status queries report backend facts only. A remote backend reporting
finished does not itself imply the client Run is complete: RunManager
maps it to downloading until the Run synchronizes output and finishes
optional postprocessing.

Direct local and direct SSH execution share the same client Job lifecycle.
Their adapters receive command specifications and processes and report transport
observations; required application output verification belongs to the client,
not to a native Job. The host-side MPI launcher decision and safe deletion of
stale output files are shared with supervised and scheduler launch paths.
SSH-direct transfers these independent native functions as source when no
KKRunner is installed on the target.

``RunParts`` owns the transfer-resource handoff to the Run completion observer,
including failed attachment cleanup. Supervised execution retains an independent
supervisor for receipts and recovery. A new supervised Job uses
``submit_and_follow``: the launching operation creates a socketpair and passes
one endpoint to the supervisor. The initial follower is installed before the
program starts, without waiting for a later connection. The submission receipt
is still persisted before releasing the supervisor. Local and SSH clients use
the same streaming-call contract for acceptance, output and terminal facts.
Later attachment uses the named FOLLOW socket. Cancelling observation closes
only the follower; a detached calculation continues. The separate backend
``cancel`` operation terminates the calculation. Standalone ``submit`` starts a
detached calculation without an observer. PSI/J observation uses native status
callbacks and releases them on detach. Slurm waits batch queries on the client and signal completion to the optional file follower.

Runtime ownership and immutable declarations
--------------------------------------------

The public ``Run.spec`` is the original execution declaration, not a scratch
space for active file streams or transport resources. For direct processes the
``Job`` retains the original specification and the adapter acquires runtime
output streams from its FileSession and invokes the backend MPI preflight
immediately before launching the process.
For all runs, ``FileSession`` owns client-side stream handles and
transfer offsets, without replacing the immutable specification.

Live backend identifiers and process/connection handles belong to the
``Job`` (and its adapter) whether or not a ``RunManager`` persists them.
A persistent ``RunRecord`` stores only the identity needed to reconnect
supported jobs. Attached specifications can be partial (``argv=None``) and
describe known file paths, never newly opened runtime stream objects.
