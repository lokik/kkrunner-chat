Client, connection and backend
==============================

``ExecutionClient`` provides access to a configured backend through a transport.
It can serve multiple runs and composes a backend binding and ``FileSession``
for each ``Run``. There is one client implementation for local and SSH execution:

.. code-block:: python

   from kkrunner import ExecutionSpec, Run
   from kkrunner.backends import DirectBackend, BackendConfig
   from kkrunner.client import ExecutionClient
   from kkrunner.targets import SshTarget

   local = ExecutionClient(DirectBackend)
   remote = ExecutionClient(
       BackendConfig("psij", {"executor_name": "slurm"}),
       target=SshTarget("user@cluster"),
   )
   run = local.create_run(ExecutionSpec(["python3", "-c", "print(42)"]), tracked=False)
   run.run()

The transport owns local invocation versus SSH RPC, including streaming
FOLLOW. Both targets use the same backend methods. An SSH application
error is decoded separately from a broken transport; a confirmed
``SubmissionNotStarted`` remains a confirmed non-submission across SSH.
An interrupted transport remains uncertain and is never retried as a new job.

Transports live under ``kkrunner.targets``. Their concrete implementations
are organized symmetrically in ``implementations/local/`` and
``implementations/ssh/``, each with a ``target.py`` and ``call.py``.
Shared transport contracts and invocation helpers remain in the parent package.
``LocalTarget`` and
``SshTarget`` combine immutable connection settings with the actual calls;
there is no separate endpoint type. ``ExecutionMetadata.target`` stores the target,
whose dataclass fields serialize to JSON, including an explicit ``kind`` tag.
``Target.to_dict()`` exposes the same connection settings.
``ExecutionClient.from_config(target, backend)`` reconstructs supported clients from
objects or JSON dictionaries. Only local/ssh targets and the backend names
direct/kkrunner/psij are allowed; records never contain arbitrary Python imports.
Persistent unsupported custom targets are rejected before a Run is created.
Execution clients are reconstructed from saved configurations as needed.
The SSH transport reuses a
bounded pool of persistent SSH/Python sessions for short RPC calls, shared
by all clients with equal SSH configurations. Each idle session expires at
its own deadline, managed by one process-wide sleeping timeout thread.
Empty pools and their executors are removed automatically.
Explicit ``SshTarget.close()`` closes that configuration's shared sessions;
it is not a client shutdown operation. Streaming operations and file
transfers keep their own processes and stream handles.

A single FileSession handles local and remote files. It owns live client file
handles and finalizes the sole FileManifest. Local execution needs no copying;
SSH execution stages inputs, relays live output only to observers and
synchronizes all declared result files (including stdout/stderr) after native
completion. The local copies are not written during observation.
Managed backends wait for terminal status without following stdout/stderr
unless an output listener is registered. An initial supervised attached
connection can own the execution lifetime without subscribing to output.
Use ``add_output_listener(callback)`` and ``remove_output_listener(callback)``
on a Run to change its listeners. Adding the first or removing the
last listener changes the output subscription on the existing connection.
Removing an absent listener is harmless; a callback already in progress
may finish. Waiting for native completion continues independently.
Named streams resume from their previous byte cursor; live-only bytes
emitted without a subscriber cannot be recovered.
Each new calculation creates fresh named output files. A previous
reader holding an open file descriptor can continue reading its original
file after the pathname has been reused. A file observer opens a stream
on demand and retains that descriptor across subscription pauses until
observation ends; it does not read or watch the file while unsubscribed.
Already-open handles supplied by the caller retain their existing semantics. A late subscription that
crosses the terminal reply completes its named-stream replay without another
backend status query, but only if the existing terminal message does not
confirm that the output subscription was drained.
Only Direct attached convenience calls display unredirected console
streams automatically. For managed and detached Direct calls, an explicit
output listener requests live output.
Direct attached retains the native stream semantics of a session-owned
process. Direct detached writes its named files independently; the same
portable backend tails those files for local and SSH calls only when a
listener requests output, including during an already running execution. After
staging, transfer selections and cache baselines come from the manifest rather
than independently maintained lists. Snapshots and manual retrieval are in the
file-access layer, with the client delegating those requests.

``Run.state`` exposes committed native facts without I/O.
``Run.refresh()`` refreshes and returns the current RunState, whether or not
the Run is tracked. Use ``run.record`` for its record (stored only if tracked) and
``run.file_state`` for independent collection and processing progress.
Run drives native operations directly through its backend binding. It owns
client completion, exceptions, cancellation coordination and output listeners.
A Run is a caller-owned, one-operation handle: serialize ``run()``,
``submit()``, ``wait()`` and ``close()``. A standalone ``submit()`` may be
followed by one ``wait()``; do not repeat completion to retrieve a result.
Use the returned result (or ``run.result`` / ``run.exception`` after the
operation returns). To retry or observe again, create or attach a fresh
handle as appropriate. These lifecycle methods are not mutually thread-safe.
Cancellation, stopping observation and output listener changes may be
requested concurrently. Before native submission, cancellation only latches
the cancellation decision; the submission caller releases its resources.
If the caller abandons an unstarted Run instead, it must call ``close()``.
File ownership and reservation checks between tracked runs are unchanged.
Preprocessing, input validation, result processing and submission/completion
callbacks execute in worker threads, not on the asyncio event loop. They
are synchronous functions and must not require a particular caller thread.
Cancellation of the async operation waits for any executing callback before
releasing its file reservation or application resources. A completed result
processing attempt publishes its actual outcome even if the async caller
was cancelled while the processor was running. All Run lifecycle operations
use one lazy process-local client asyncio loop, also used by Slurm polling.
The synchronous API waits directly for that loop; the asynchronous API
awaits its result from any caller loop. No per-Run event loop is created.
Output listeners still run on the observation path and must return promptly.
Do not call synchronous Run lifecycle methods from an output listener on
the internal loop. Use an application thread for such work.
Native execution facts and producer publication evidence are held only in
the RunRecord.
``Run.backend_id``, ``Run.detached`` and ``Run.files`` expose the committed
record, not a second live snapshot. FileSession uses a working manifest while
staging or collecting and publishes it at the existing operation boundaries.
A terminal native status can arrive while files are still waiting for
publication. Refreshing an untracked Run updates native facts. The caller
drives the untracked Run's completion with ``run()`` or ``wait()``.

Native identities are opaque references stored only in RunRecord.
Submission returns the identity and status; native observation, status queries
and cancellation consume that identity explicitly. Run never reads or serializes
a PID. STATUS, REATTACH and RECOVER are explicit capabilities. Recording a
direct process identity allows output-only reattachment from saved files,
not resubmission or recovery of the original exit code. Linux identities also
support verified cancellation after restart. The direct backend can query that
process independently over local or SSH transport.
When process termination is verified, Direct can report FINISHED with
``return_code=None``. File reservations follow the file lifecycle. Code that
requires a successful native execution must check for return code zero.

FileMapping owns the projection of paths and manifests. The configured mapping freezes the local root and resolves the target root before
reservation, without transferring files or opening output files.
FileSession uses the committed mapping and transfer policies directly and adds
transfer results and cache baselines after staging. The recorded FileMapping
does not contain input or output synchronization policies: those belong to
the calculation's manifest. Run applies the resolved directory and manifest
to its record before RunManager reserves it; ExecutionClient never rewrites a
RunRecord. Native status replies use one decoder and return shared ExecutionStatus values in request order. Backend identity remains in ExecutionMetadata.

Tracking is opt-in for every backend: ``tracked=True`` uses the default
RunManager, and ``tracked=manager`` selects a specific manager. The default
``tracked=False`` keeps the run record exclusively in the Run, without a store. Backend identities and
reattachment capabilities are independent of this choice. An optional
``preprocess`` callback on ``create_run()`` runs before staging and submission
whether or not tracking is enabled. Tracked runs reserve the declared
writable input and output paths before preprocessing. Untracked runs do not
take these reservations; use a manager backed by ``MemoryRunStore`` for
conflict protection without disk history.

Execution intent and staging
----------------------------

``ExecutionSpec.mpi`` is a :class:`~kkrunner.execution.MpiSpec`. FilePlan defines the file declarations, mapping and independent transfer
policies. ExecutionSpec owns a FilePlan and adds the command and MPI options.
For example:

.. code-block:: python

   from kkrunner import ExecutionSpec, FileMapping, FilePlan
   from kkrunner.execution import MpiSpec

   spec = ExecutionSpec(
       ["serial-program"],
       mpi_argv=["mpi-program"],
       mpi=MpiSpec.from_value(4),
       file_plan=FilePlan(
           directory="/home/user/work/run",
           mapping=FileMapping(local_root="/home/user/work", remote_root="/scratch/runs"),
       ),
   )

The client projects this declaration to an ``ExecutionRequest`` with target
paths and MPI options only. Backend code never reconstructs a client
``ExecutionSpec`` and never receives local roots or synchronization policy.
Shared state/MPI values live in ``kkrunner.execution`` without importing the
client, targets, file manifests or run monitoring. There is no second native
specification object alongside the JSON request.

``FileMapping.filesystem_id`` identifies the target storage namespace for file
reservations and is persisted with ``FileMapping``. It does not belong to SSH
connection settings: one connection can reach multiple filesystems and several
connections can reach the same storage. Local copying onto the same file,
including a hardlink or symlink alias, preserves that file without replacing it.
