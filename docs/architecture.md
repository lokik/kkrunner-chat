# Execution boundary and public contract

KKRunner owns ExecutionSpec/ExecutionOutcome, FileSpec,
RunState/FailurePhase, ExecutionMetadata/WorkingDirectory, RunRecord/RunStore,
FileEntry/FileMapping/FileManifest, FileState/FileVersion/FileFingerprint,
ExecutionResources. The root `kkrunner` package exports
the small, backend-independent API; specialized types live in `kkrunner.runs`,
`kkrunner.backends`, `kkrunner.client`, `kkrunner.targets` and `kkrunner.files`.
`RunManager` tracks runs in an explicit RunStore without requiring a project.
A ProjectRepository organizes runs in projects; project membership is selected
per run, not by constructing another manager. Each public class has one name that
describes its role.

Concrete transport implementations live in
`kkrunner.targets.implementations.local` and
`kkrunner.targets.implementations.ssh`. Both packages separate their
transport class (`target.py`) from the per-execution call (`call.py`);
shared contracts and invocation helpers remain in `kkrunner.targets`.


Applications own input preparation, executable selection, file-template
resolution, parsers, result types and their own metadata namespace. KKRunner
depends on platformdirs, psutil on non-Linux platforms, and optional psij-python.

FileSpec is an immutable declaration of a pathname and filesystem policy.
Applications own file templates, callbacks and descriptive metadata.
FileEntry is a resolved persistent location plus transfer/publication state.
Local file identities are absolute, lexically normalized names, never resolved
symlink targets. FileManifest.from_declarations resolves relative declarations against the supplied working
directory; standalone FileEntry paths use the caller's current directory.
Normalize before observing content or metadata, including `..`.
Aliases are resolved separately when checking containment and conflicts.
FileVersion stores only fingerprint and digest; the owning entry or observation
supplies the path. Refresh and currentness take that path explicitly.

FileManifest owns the authoritative declarations, cache baselines and captured
versions. `input_file` identifies the main input for tracking and transfer;
`stdin` selects the file connected to the process's standard input.
Read/write conflicts derive exclusively from the manifest; task names
have no locking meaning. Clients must declare every read/write/cache footprint.

RunRecord owns run identity, backend identity, manifest, namespaced
JSON metadata, native and file state, and `processing_required`.
Metadata is recursively immutable. RunStore.save creates a new record with a
unique ID; typed RunRecord lifecycle operations use one internal atomic
transaction and never recreate forgotten history. The caller's reservation
check runs after admission validation and before publication. Date sharding does not permit multiple records
with the same ID.
Only the current RunRecord schema and storage layout are supported. Active
records belong in `active/`; terminal history is sharded by creation date.
Development records and old layouts are not migrated. Before upgrading from
an incompatible schema or layout, finish or recover active calculations with
their original KKRunner version, then archive the old store or select a new
empty one. An unmarked store with dated shards is rejected for active queries
and reservations; the layout marker is initialized only for a store without
dated shards. User configuration and Project generation/versioning are separate
contracts.

Native state covers submission, execution and confirmed termination.
The file lifecycle covers preprocessing, waiting for published output,
collection and optional postprocessing. UNKNOWN is recoverable native
uncertainty. Download and processing failures can be reopened without
resubmission. Captured files awaiting a callback are READY. An interrupted
POSTPROCESSING phase requires explicit retry. A caller waiting for required
processing receives ProcessingPending until it can obtain the application result.
The callback return object is not persisted; historical applications reconstruct
it from the recorded application metadata and verified files.

Postprocessing claims a per-run filesystem lock, captures/verifies files,
publishes the attempt, calls the processor and commits success/failure before
releasing ownership. Other clients may monitor but cannot process concurrently.
OS lock release after process death makes an interrupted POSTPROCESSING attempt
recoverable. A live owner is never displaced based on a timeout. All clients of
a store must share the same reliable file-locking namespace. Callbacks may be
repeated after a crash and must tolerate that (idempotence or transactional side
effects); exactly-once side effects are not promised.

A native execution binding supplies submission, observation and cancellation operations.
`ExecutionStatus` describes backend facts, with no downloading or postprocessing.
`backend_id` is an opaque identity scoped by the configured backend, rather than a client `run_id`.
Execution metadata and the file manifest supply the context for reattachment
without exposing a durable record to a backend. A client `Run` owns submission, observation, cancellation, execution completion
and optional result processing. The client supplies the native binding; `Run`
owns the binding and its RunRecord. File preparation and collection operate on
mapped file data and the target. `RunManager` coordinates persisted lifecycle
transitions and file availability in the same store. Native termination and file completion can be
published independently. Live completion and recovery use the same file
progression rules.

Backend facts and durable submission/outcome receipts are not a second run
record. RunRecord remains the authority for file completion, with or without a store. A tracked
client acknowledges the terminal receipt after recording file progress that
allows it to resume without that receipt. Untracked convenience calls that
return only the result acknowledge it after file finalization. Explicit Run
handles retain access to the receipt through their backend reference.
The supervisor persists its identity and initial state in one receipt before
launching the producer, and updates that same receipt until completion.
Recovery uses the unique submission key to find it. Status polling does not
reconcile historical receipts. The explicit reconcile_acknowledgements()
method retries the final receipt acknowledgement without changing recorded
outcomes.
Recoverable download failures retain their backend outcome receipt until retry
finishes; otherwise a later attach would lose authoritative backend completion. JSON writes use atomic replacement, file and directory
fsync on POSIX; portable Windows directory durability is weaker as documented
in `kkrunner.support.durability`. Invalid records raise errors, including during enumeration.

Run accepts an explicit owned_resources=ExecutionResources(...) argument for
additional application resources. It releases them after output finalization,
postprocessing and durable completion, or when launch is definitively prevented.
The same lifecycle handles cancellation during staging and submission; there is
no outer runner proxy. The active submission owns application stream handles
and closes them before postprocessing. Additional owned resources remain available through
postprocessing and survive uncertain execution or pending processing. An unstarted
Run can be closed explicitly; closing prevents later submission. The resource
ownership is process-local and is not stored in RunRecord.
Managed execution uses file paths on the execution host; the supervisor owns
process lifetime beyond client detach.
Temporary directories must remain available for backend execution and processing;
clients must not delete them on mere loss of observation.

Target operations use the same backend methods for local and SSH execution.
Managed backends require compatible KKRunner and the desired executable on the
execution host. PSI/J additionally requires its scheduler integration. Portable
Direct and filesystem operations can be delivered to the remote interpreter by SSH.

Application-specific preparation and historical result loading stay outside the
runner. Applications retain their own parser and result-format registries and
reconstruct results from namespaced metadata and verified files. They must retain
working directories and files for as long as execution or processing needs
them. See the application guide for its storage policy and temporary-file rules.

## Reservations and filesystems

For runs managed through the same RunStore, submission reserves declared file
paths until the run reaches a terminal state. This applies with or without
projects; untracked (`tracked=False`) executions do not take these reservations.
Preprocessing runs before staging for both tracked and untracked executions;
only tracked runs reserve the declared paths before invoking the callback.
A memory-backed store provides reservations without durable history.

Before reservation the SSH client resolves absolute target paths without
staging or opening outputs. Only after the complete footprint has been durably
reserved may uploads and submission begin. Reservations check local read/write
paths (including uploads and downloaded/streamed results) independently of the
backend, and check the target filesystem as well. Local process and local PSI/J
therefore share the local filesystem namespace. SSH connections to the same
host share a target namespace regardless of SSH flags, remote command or backend.

For host aliases or shared mounts, pass filesystem_id to FileMapping. The ID belongs to the run
file mapping, independently of its connection. Matching IDs declare one shared target filesystem; distinct
IDs declare distinct ones. A client must use the same identity consistently.
The API does not infer that different host aliases refer to the same mount.

Required output files must exist after successful execution. A missing optional
output is skipped; a missing required local output is an FILES failure.
A transfer failure remains a DOWNLOAD failure. The backend's return code remains
an execution fact and is not changed to conceal a file/processing failure.

## Completion callbacks and platform support

A completion callback receives the committed record and result of the observation. When a Run
finishes normally, its required processing has already completed. The caller
runs the callback before returning from `run()` or `wait()`.

Managed local execution and the direct-process remote service use POSIX process
groups and Unix sockets. Linux and macOS are covered by CI; Windows-specific
locking/durability code alone does not provide a managed supervisor on Windows.

A native supervisor handle records the PID and start identity. On Linux,
`support.process_identity.ProcessIdentity` reads the integer start ticks and
kernel boot UUID directly from procfs, as Direct does for process groups.
Ticks are compared exactly; no conversion through wall-clock time is needed.
Linux handles must contain a canonical boot UUID and the `linux-ticks` time
basis. Older seconds-based Linux handles are rejected, not reinterpreted.

On other platforms the identity uses psutil's public `create_time()` and
`is_running()` with an absolute timestamp tolerance of one microsecond.
Timestamp precision and behavior under clock adjustment depend on the platform.

A liveness query distinguishes the original live process, confirmed absence
(including a changed identity or a dead/zombie process), and an unavailable
observation. A missing procfs entry is checked against PID existence, since
procfs visibility may be restricted. An unavailable observation does not
prove that the supervisor exited or that output publication failed. Confirmed
native termination and pending output remain valid; without confirmed native
facts, the status is UNKNOWN. A published terminal receipt is authoritative.
These observations do not guarantee that the process remains alive after
the check, and process identities are not cryptographically unique.

## Package ownership

| Package | Responsibility |
| --- | --- |
| `kkrunner.runs` | Run contracts, execution identity, immutable metadata, durable records, reservations and processing lifecycle. |
| `kkrunner.backends` | Direct, supervised, Slurm and PSI/J implementations, common process/MPI support, and backend contracts. |
| `kkrunner.client` | Native backend operations, output observers and file preparation/collection. |
| `kkrunner.targets` | Local and SSH invocation and transport ownership. |
| `kkrunner.remote` | Stateless target protocol service and framed stream delivery; no client execution facade. |
| `kkrunner.projects` | Project repository, project-bound manager and explicit project-manager resolution. |
| `kkrunner.files` | FileSpec, manifests, transfer policy, pathname declarations, captured versions and file availability. |
| `kkrunner.support` | Shared durability, locking, asynchronous and growing-stream utilities. |

The root package exposes common execution entry points, including Run,
targets and backends. BackendConfig holds immutable options
and derives capabilities; implementation classes expose static target operations.

ExecutionMetadata retains the BackendConfig stored in a
run record. The whitelisted backend name selects its static implementation. Client Jobs, staging, file synchronization and attachment
belong to `kkrunner.client`.

SSH transmits the selected portable operation or generates an import-only
wrapper for a selected installed method. The wrapper preserves whether the
method is synchronous or asynchronous. The backend declares its own
persistence and reattachment capabilities.

`DirectBackend.stream` is one self-contained asynchronous implementation. Its
local invocation receives explicit streams and control; its SSH invocation
receives framed sinks from the remote invocation bootstrap. Only the target
operation starts the calculation, terminates its process group and interprets
its outcome. It publishes acceptance with an opaque session identity and
returns native status, including confirmed cancellation and launch failures.
`Run` uses its native execution binding for submit, observe, status and
cancel, without inspecting PID, exit codes or backend execution modes.
`client.backend_execution` binds those operations to the selected transport;
session-bound and managed semantics are selected once at composition.
`targets.calls` owns local coroutine/control resources or the SSH
command and framed delivery. A calculation's exit code is payload data,
independent of the SSH command's exit status. No additional local interpreter
or worker thread runs the direct backend.

Native supervisor and scheduler internals live in `backends/implementations`.
Slurm and PSI/J are independent implementations. Slurm submits scripts on
stdin, shares batched status waits on the client and leaves output following
independent of scheduler queries. PSI/J uses only its public API. The supervisor remains an independent process with its existing
release barrier. Its output pump publishes synchronously to LIVE followers;
per-follower asynchronous REPLAY catches up from the spool and returns to LIVE
without yielding between the EOF check and mode switch.

Local managed FOLLOW awaits the existing backend coroutine. SSH runs a Python
follower that invokes that coroutine and sends framed calculation output and
terminal facts; transport stderr carries diagnostics. `targets.follow`
owns reading and reaping that SSH follower. `Run.stop_observation()` cancels
only its observation task. The supervisor/calculation survives; `Run.cancel()`
invokes the separate backend cancellation operation. PSI/J uses native status
callbacks and growing-file observation, unregistering callbacks on detach.

Generic file operations and shared support do not own the run lifecycle.
Shared execution vocabulary lives in kkrunner.execution without client
imports. FileManifest owns declarations and synchronization policy. ExecutionSpec adds the command, MPI options, directory, configured mapping and live I/O resources; backends consume
only the target ExecutionRequest with MPI options and target paths. File reservations
use generic path matching and the persisted transport/mapping namespace.
The manifest and execution identity are separate models. A pre-launch manifest
holds named and auxiliary input declarations; preprocessing replaces their tuple
with the selected literal members and consumes the declarations. None denotes consumed declarations, distinct from an empty declaration tuple.
The persisted manifest is decoded at the history boundary; runtime collections
contain typed immutable entries and are not re-decoded during publication.
OutputFiles owns the declared roles. Discovery consumes its declarations and publishes concrete membership, including an empty selection.
Collection and capture consume this committed membership; they cannot freeze
an unresolved declaration set implicitly.
Collected members are literal paths; uncollected expressions remain only as
footprint entries. Availability and captured versions can change without
reopening discovery. The capture timestamp belongs to OutputFiles; an
unresolved output declaration cannot represent a captured result.
OutputFiles stores all output members in one tuple, with named stream members
in its stable prefix. stdout_index and stderr_index select these members,
including remote-only names; both roles may select the same immutable member.
Discovery, mapping and publication preserve the prefix. Cache members remain
separate because their transfer and provenance policy differs.
Cache declarations and observations use one collection:
exact paths own their pre-launch baselines immediately; remote-only observations
are bound to expanded cache members at discovery, or retained for cleanup.
Named primary input and stdin roles select paths in the same input collection.
The requested path survives even when no member was materialized. Roles remain
available for outcome interpretation and native request preparation.
`runs` owns persistence and end-to-end completion; backend implementations report
execution facts. `projects` adds project membership to that existing lifecycle.
A scheduler job is the backend part of a run, while a run also includes staging,
transfer and any required result processing.

## Short-lived filesystem observations

`kkrunner.files.FileOperations` provides short-lived synchronous local
filesystem observations. It offers `exists`, `is_file`,
`fingerprint`, `listdir` (sorted names), `capture_version`. It delegates content
identity to `FileVersion` instead of introducing a second hashing or
provenance format. A caller constructs one per import or work batch and
discards it afterwards; it is not part of `RunManager` or persistent history.

Each instance caches fingerprints and directory listings. Metadata-only
`capture_version(digest=False)` uses that same fingerprint observation.
`refresh=True` replaces a cached observation, and a failed refresh evicts
stale metadata. Content capture observes the current file through `FileVersion`,
reusing a previous digest when its fingerprint is unchanged and retaining the
confirmed fingerprint in the cache. Failed content capture drops cached metadata.
A refreshed directory listing invalidates its cached fingerprint.
`invalidate()` clears the cache.

`FileVersion.state(path)` is the sole live currentness check. It must not be
replaced by an observation cached for batch import.
Each refreshed observation is independent. Callers must refresh dependent
directory queries separately or invalidate the whole cache when a
filesystem mutation may affect multiple cached entries.

This is a **local filesystem** abstraction, not a transfer session or a
replacement for `kkrunner.files.queries` and `LocalTarget`/
`SshTarget`. Their metadata queries, SSH portability, remote paths, file transfer,
cleanup and run lifecycles remain separate. Decisions about which scientific result owns a file are made by
the application, not by FileOperations.

## Portable remote file operations

Portable `query_files()` observes concrete paths only, including literal
wildcard characters in filenames. Its optional digest selection hashes only
the requested regular files. Observations are keyed by exact pathname, with an
`ok`, `missing`, or `error` status in each value. Successful observations include the
fingerprint (device, inode, mode, size, mtime and ctime in nanoseconds).
OS errors retain their errno and message and are raised by the transport.

Portable `discover_members()` resolves typed file, directory, pattern and tree
declarations into concrete membership. It confines rooted discovery, follows
regular-file aliases within the root and rejects unsafe tree members. The
root itself is literal. During cache baseline capture the same operation
returns the same path-keyed observation format from its existing
metadata, without a second target request. An observation batch is not an
atomic filesystem snapshot.

`kkrunner.files.queries` owns these filesystem operations and imports no
transport, backend, or application code. Local and SSH targets share this
implementation. Discovery returns metadata in the same response; cache baselines
query all patterns and exact paths together in one request instead of probing
each match. File queries and execution share the command configured on the SSH
transport, including custom Python environments.

Single-file uploads retain temporary-file staging and atomic publication
through the target's file-transfer implementation. Downloads still verify
source signatures before and after copying. No GNU `stat`, `sha256sum`, or
`touch -d` commands are needed. Bulk transfers retain the existing tar pipeline.

There is no remote package-installation bootstrap in KKRunner. Target KKRunner
must already be installed for remote execution and these stateless file
operations. Raw command execution and tar uploads do not invoke the service.
Neither a persistent file server nor an OS-specific fallback is required.

A direct supervisor can fail to launch a process and close its socket before a
new follower receives the protocol greeting. Only an entirely empty greeting,
zero or live-only offsets, and a durable `failed` / `launch` receipt permit
recovery from that race. Partial greetings, truncated frames, invalid offsets,
and malformed protocol data still raise errors. Managed local observation also
preserves protocol validation errors after terminal completion; a receipt does
not make malformed wire data valid. Declared stdout/stderr files are truncated
before launch, so a failed launch cannot expose output from a previous run.

## Independent persistence, detachment and recovery

`Run.create(spec, target=None, backend=None, tracked=False, detached=None)` selects client-side
record storage and process lifetime independently. `tracked=True` uses
`RunManager.get_default()`, while an explicit manager (including a project
manager) controls where the record is stored. Pass it explicitly as `tracked=manager`
when selecting a store other than the user-level default.

All backends default to untracked execution. Direct local and direct SSH
default to attached execution; supervisor and scheduler jobs are detached.
Tracking is independent of backend identity, process lifetime and recovery.

A detached direct process outlives the client's connection, but it need not
have a durable backend identity. The target never silently creates stdout or
stderr files; declared file paths receive output directly and undeclared
streams may be discarded. For detached SSH direct execution, the connected observer can still wait,
cancel, retrieve declared streams and complete normal client processing.
Once the client disconnects, the target process survives but its exit code and
client-side synchronization are no longer guaranteed. A recoverable backend
is required for reliable reattachment and completion after client loss. Detached
execution does not provide a second Run lifecycle.

Submission identity belongs to the backend, not the client RunRecord ID.
The supervisor retains its single receipt through final file settlement.
Slurm recovers identities from the scheduler. Direct backends cannot prove the result of an uncertain
submission after the connection is lost: they preserve UNKNOWN rather than
claiming success or automatically launching again. Cross-process exclusive
postprocessing requires the RunStore coordination available to persisted runs;
a memory-only Run has no cross-client processing lease.

Explicit `detached=False` cannot change a supervisor or scheduler into a
client-owned process: such a backend rejects an unsupported policy rather
than pretending that a lost client will terminate the job.

## Backend identity, client attachments and Run clients

A backend accepts a serializable execution request or an opaque job handle.
The outer `backend:payload` envelope selects the backend without interpreting
its payload. Each backend owns its native identity codec and validation;
shared JSON/Base64 helpers know no native identity fields. Direct handles
retain a portable, backend-local process or session representation.
The same handle is used locally and over SSH, including PSI/J; the client does
not unpack it into a scheduler ID and reconstruct it from transport options.
A `Run` exposes its committed `backend_id` from RunRecord without interpreting
the handle. A native binding does not store a copy: submission returns the
handle with its status, and observe/status/cancel receive the committed handle
as an argument. Native scheduler IDs remain native backend facts.

Reattachment takes execution metadata and persisted file declarations directly.
Status, cancellation and submission recovery need only execution metadata.
Clients project the target request and
stream paths; native operations do not receive a `RunRecord` or `FileManifest`.
`Run` opens or reuses the native invocation through its target.
The owning `Run` drives native operations and records their replies; backends
never manufacture client handles. `Run` also owns client completion and
exceptions. Its output decoder/listener registry has no lifecycle policy.
The native observation atomically records the outcome and final producer decision.
WAITING means the final decision is not yet known; FINALIZING means it is known
but the file reservation is still active. The manifest determines whether discovery
or collection remains. Only the file owner can finalize and release the reservation.

`BackendCapability.REATTACH` explicitly describes native reattachment. Manager
checks this capability rather than inferring support from the presence of a
method. Recovery returns `RecoveryResult` with found/indeterminate/
unsupported semantics; having an identity does not imply recovery support.
Direct execution can reattach to named output files and observe process
liveness, but cannot recover the original exit code or an uncertain
submission. Supervisor recovery needs retained receipts; native Slurm searches scheduler
metadata. PSI/J does not implement submission discovery. Unsupported or uncertain recovery never
authorizes a duplicate submission.

| Role | Implementations |
| --- | --- |
| Static target operations | `DirectBackend`, `SupervisedBackend`, `SlurmBackend`, `PsijBackend` |
| Native observation and cancellation | `Run` |
| Output decoding and listener delivery | `client.output.OutputObservers` |
| Native facts and file progress | `RunRecord` |
| Local and SSH session composition | `Target` |
| Resolved pathname mapping and manifest projection | `files.manifest.FileMapping` |
| Backend execution semantics bound to a transport | `client.backend_execution`, `client.contracts.BackendExecution` |
| Live invocation/control resources and transport diagnostics | `targets.calls` |
| Managed output delivery and SSH follower cleanup | `targets.follow` |
| Immutable connection settings, calls and file transport | `targets.LocalTarget`, `targets.SshTarget` |
| Persistence and end-to-end completion | `RunManager`, `Run`, `RunStore` |

The backend contract and pure identity/status/recovery values live in
`backends.contracts`. The output subscription contract lives in `client.contracts`. `targets.contracts.Operation` describes which
backend method or standalone function to call. SSH assembles remote commands
in its own RPC module. `targets.rpc` encodes arguments and decodes replies.
The target-side `@portable` entry points (`_json_reply`, `_stream_call`,
`_async_call`) live in the SSH transport's `bootstrap` module. Short RPCs
install missing function sources in reusable Python sessions; live and binary
operations send their bootstrap source with the independent SSH command.
Portable operations run without importing KKRunner on the target.
The SSH `source` module requires an explicit `@portable`
marker and extracts the selected function's source and its `@depends_on`
dependencies when building a remote command. Detailed portability validation
of direct-backend methods belongs to `tests/test_direct_portability.py`, not
to import time or every SSH call; local operation references do not require
source delivery.
`backends.contracts.decode_job_status` decodes native replies for both live
backend bindings and endpoint-wide queries. Both layers use the same `ExecutionStatus`; identity stays in execution metadata.
Submission, native-state publication, cancellation, file preparation and
collection, and result processing use synchronous caller-owned orchestration.
One-shot target RPCs use synchronous transport, including file metadata,
cleanup and archive transfer. Asyncio remains internal to live native
observation, concurrent stream I/O and shared Slurm polling. Explicit Slurm
status requests join that shared polling mechanism; the public caller does not
need to construct an event loop.

There is one client Run across direct, supervisor and scheduler modes. Native
PSI/J objects serve a single target operation and do not duplicate Run lifecycle
state. There is no second local direct implementation, separate client job
object, or process-based local FOLLOW fallback.


## Orthogonal location and backend selection

`Run.create(spec, backend=BackendClass, target=...)` is the standard construction API.
LocalTarget calls the selected static operation directly; SshTarget delivers
its actual portable method or import-only helper. ExecutionMetadata.target holds the
immutable LocalTarget or SshTarget under client/targets; these serialize
their connection settings directly. ExecutionMetadata.backend is a separate BackendConfig. Persistent custom targets without a supported reconstruction
are rejected before creating a Run.

File preparation resolves declarations and returns the native request and
captured input membership; collection works with the mapped result files.
Neither operation owns a separate run lifecycle. Local finalization does not
copy files. Effective transfer policies use the committed manifest; the pending
mapping is discarded when the resolved mapping is committed. FileMapping contains only
the filesystem namespace (roots, filesystem identity and shared-filesystem
flag). Input and output synchronization policies are separate fields of the
calculation's manifest, persisted alongside the mapping for later collection.

File operations use the target recorded in ExecutionMetadata. Snapshot and
cleanup functions do not construct an execution backend or retain a separate
target reference. Historical retrieval verifies captured digests and persists
file availability under RunManager's ownership. Target home-directory lookup
belongs to the target. Historical operations use the committed FileMapping,
never a new staging declaration.

A direct execution receives an opaque session identity from its backend;
the client Run never reads or serializes a PID. STATUS, REATTACH and RECOVER capabilities are independent
of having an identity. Losing a direct observer does not provide an exit code
or prove successful completion.
