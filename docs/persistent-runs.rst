Persistent runs and recovery
==============================

A calculation can keep running after its controlling Python client exits.
With a supported backend, KKRunner can reconnect to that existing process or
scheduler job and continue monitoring, file downloads and result processing.
Reconnecting does not restart a process that has been killed. Keep the run
store, working files and backend service available; :ref:`backend-recovery`
describes the requirements for each backend.

A **run** includes the command execution and any transfers or application
processing needed to obtain its result. A scheduler **job** is the execution
part of that run. The backend process may have finished while the run is still
downloading files or processing results.

:class:`~kkrunner.RunStore` stores durable :class:`~kkrunner.runs.RunRecord` objects
in a directory. Each record contains a stable run ID, backend identity, file
manifest and lifecycle state. Run IDs have the form ``YYYYMMDD-<suffix>``,
with the creation date (UTC for newly generated IDs) and a generated UUID.
An explicit ``run_id`` must use the same format and match the creation date.
The ID determines the only two possible record paths, under ``active/`` or
its ``YYYY-MM-DD/`` history directory. Individual lookups and mutations do
not enumerate unrelated history. The old ID format and store layout are not
supported; finish or recover old runs with their original KKRunner version
and use a new store.
:class:`~kkrunner.RunManager` creates managed
runs backed by that store and returns a :class:`~kkrunner.Run`.
Tracking is opt-in for every backend: ``tracked=True`` uses the default
manager, while ``tracked=manager`` selects a specific one. Without a run
record, backend handles and backend-level observation remain independent of
client history; see :doc:`command-line`.
Use ``Run.create(spec, backend='kkrunner', tracked=manager)`` and
``run.submit()`` to start one.
After restarting the client, reopen the same store and call
``manager.attach(run_id)`` to continue a nonterminal run.

Projects optionally group these runs by name and working directory.
A repository-configured :class:`~kkrunner.RunManager` checks project membership
when a new run is reserved; persistence does not require a project. See :doc:`projects`.

Reservations use recorded file ownership only. A conflicting submission or
historical retry raises ``DuplicateSubmissionError`` with the conflicting
reservations. It does not query their backends or implicitly recover them.
To reconcile stale tracked runs, call ``manager.refresh()`` explicitly (or
pass the conflicting store-bound run records), then retry the operation.
Create a fresh Run for a rejected submission. Temporary file reservations
normally expire with their owners and cannot be refreshed. A new tracked Run
reserves preprocessing paths before any application callback or staging;
the separate ``RunRecord.begin_submission()`` transaction establishes the
native submission boundary immediately before contacting the backend.

A reservation is a read/write projection of the current file snapshot, not
another stored record. Staging and result discovery freeze declaration
membership; the selected names must remain within the original lexical
scope. This is a contract of the staging and discovery operations, not a
separate conflict scan on every record update. Collection releases producer-only names and writes, and processing
retains only the selected local inputs, results and caches (including
aliases on a shared filesystem). These ordinary phase changes do not reserve
again. A historical retry which reactivates file access must check and
publish its new reservation under the store transaction. Conflict checks do
not enumerate wildcard members or query remote symbolic-link aliases.
Save-only preprocessing protects local names, using the configured literal
mapping root when present, without contacting the target.

Result processing
-------------------

``process_result`` consumes an :class:`~kkrunner.ExecutionOutcome` and returns
an application result. It is separate from the completion-notification callback.
``processing_required=True`` allows supplying the processor after reconnect.
If the processor is unavailable or another client owns/performed processing,
``wait()`` raises :class:`~kkrunner.ProcessingPending`; it must not substitute a
raw outcome for the application's result type.

This example lets the command finish, then recreates the client and supplies
its missing result processor. The command is not submitted again:

.. testcode::

   import sys
   import tempfile
   from pathlib import Path
   from kkrunner import ExecutionSpec, ProcessingPending, RunManager, RunStore
   from kkrunner.backends import SupervisedBackend
   from kkrunner import Run

   workspace = tempfile.TemporaryDirectory()
   directory = Path(workspace.name)
   manager = RunManager(RunStore(directory / "runs"))
   run = Run.create(
       ExecutionSpec.from_declarations(
           [sys.executable, "-c", "print(43)"],
           directory=directory, output_file="stdout.txt",
       ), backend=SupervisedBackend, tracked=manager,
       processing_required=True,
   )
   try:
       run.run()
   except ProcessingPending:
       print(manager.store.get(run.id).file_state.value)

   # Recreate the client; the processor is application-owned and not persisted.
   resumed = RunManager(RunStore(directory / "runs"))
   completed, result = resumed.retry_postprocessing(
       run.id, lambda outcome: int(Path(outcome.output_file).read_text()),
   )
   print(result, completed.file_state.value)

.. testoutput::

   ready
   43 postprocessed

.. testcleanup::

   workspace.cleanup()

Processing ownership uses an OS lock. Publishing native status does not
require file ownership; collecting and processing files does. A crash can cause a later
explicit retry to repeat application side effects, so processors should be
idempotent or use their own transactions. Exactly-once external side effects
are not guaranteed. The returned Python object is not serialized in the record;
applications reconstruct historical results from metadata and verified files.

Lifecycle and recovery decisions
----------------------------------

The native ``state`` and the client ``file_state`` are independent. Native
execution progresses from ``new`` through submission and running to
``finished``, ``failed`` or ``cancelled``. Native ``launch`` failure means that the calculation never started;
the backend identity independently records whether submission was accepted.
The file lifecycle starts in ``waiting``, enters ``preprocessing`` during
preparation, then waits for producer publication before ``finalizing`` and ``ready``;
processing ends in ``postprocessed`` (with a processor) or ``done``
(without one). File preparation, transfer or processing failures set
``file_state`` to ``failed`` without changing the native outcome.
A failed preparation has native state ``new`` and file failure phase ``files``. A run
remains active for reservation purposes until its file lifecycle is terminal.
The processor receives the native outcome, including unsuccessful exits.
``failed`` and ``cancelled`` are terminal. ``unknown`` means observation is
uncertain; it is not evidence that the backend stopped.

A verified direct-process termination can have no recoverable OS exit code.
``finished`` with ``return_code=None`` therefore does not assert exit code zero.
An already known exit code is retained when a later observation only establishes
liveness. Application readers may still parse historical OUT files without a
known OS outcome. The processing claim selects the confirmed native snapshot
for that attempt. If cancellation is already confirmed at the claim, the file
state becomes ``done`` directly and the processor is not invoked. A later
native refinement is independent of an already claimed attempt: it updates the
record without restarting the processor or rewriting its returned snapshot.
``postprocessed`` describes the completed application attempt, not the native
exit classification. If a processing claim is interrupted, the stored state
remains authoritative: an unpublished claim leaves the previous state intact,
while a published claim retains its reservation in ``postprocessing``.
The caller can explicitly retry either case without running the native job
again. An interruption during the processor likewise retains the confirmed
claim, whereas an ordinary processor exception publishes a failed attempt.
No compensating record update is attempted.

Unknown backend names and transport kinds remain readable execution metadata.
Their local files and captured versions can be browsed, but target operations
are unavailable until a supported implementation is supplied. Refresh leaves
these records unchanged, and nonterminal records retain their file reservations.
Malformed records still raise ``CorruptRunRecord`` by default; an explicit
``on_error`` handler may report and skip them in history viewers.

* ``run.stop_observation()`` detaches this observer without cancelling execution.
* ``run.cancel()`` cancels locally until ``begin_submission()`` commits.
  After that boundary it waits for an accepted backend identity if necessary,
  requests backend cancellation and publishes the reply in the requesting thread.
  It returns the native status (or ``None`` if there is no reply), and raises
  cancellation errors directly. Call it from a
  worker thread when the UI or an application event loop must remain responsive.
  Do not call it synchronously from a shared client-loop output callback.
  ``manager.cancel(id)`` records the native reply without downloading result
  files. Use the existing observer or ``manager.collect_files(id)`` once
  output publication is confirmed.
* ``manager.refresh()`` reconciles backend facts and durable terminal receipts.
  Explicit ``manager.refresh(records)`` accepts store-bound records returned by
  a store or tracked run. Use the owning store to load serialized snapshots
  before refreshing; the manager does not infer a storage namespace.
* ``run.refresh()`` observes native facts and settles confirmed local or shared
  files for both tracked and untracked runs. Like the default manager refresh,
  it defers separate remote downloads and never invokes the application processor.
  Serialize it with ``run()``, ``submit()``, ``wait()`` and ``close()`` on the same handle.
  Use ``manager.collect_files(id)`` or ``run.wait()`` for explicit collection.
* ``manager.attach(id, process_result=...)`` opens a saved execution without
  claiming its files or contacting its backend. ``wait()`` acquires exclusive
  file ownership, reloads the record and observes only work still needed.
  Several handles may be opened; only one may own the files at a time.
  The attached handle uses the record's owning store, not a RunManager.
  Constructing a handle does not validate native observation eligibility.
  Wait uses the current record and requires a backend reference and supported
  native configuration only for work that still needs a native observation.
  Confirmed collection and a ready processing attempt may be completed without
  observing the backend.
* ``manager.collect_files(id)`` completes confirmed output collection or
  explicitly retries a failed download under one file ownership lock.
  It does not attach to a backend job. If a processor is required, use
  ``manager.retry_postprocessing(id, processor)`` after collection.
* ``manager.retrieve_result_files(id)`` restores missing historical copies without
  overwriting existing files or changing captured content identities. The
  original capture and history retain their durability contract; restored
  local copies are repeatable filesystem operations, not a new durable capture.
  A restored copy lost after a system crash can be retrieved again if its
  source is still available. Actual transfer failures remain diagnostic.
* ``manager.retry_postprocessing(id, processor)`` processes ready files or
  retries failed/interrupted processing without constructing an execution
  client or submitting the command again. Returns the committed record and
  processor result as a pair. Receipt cleanup can be reconciled
  separately.
* ``manager.forget(run, force=True)`` removes history even while a live client
  owns its files. It also accepts temporary or unreadable-record blockers from
  ``DuplicateSubmissionError.conflicts``. An unreadable active entry blocks
  submission even when its accesses are unknown; force removes the exact
  selected history file, even if it has since become readable. Nothing is
  stopped and calculation files are not deleted. Ordinary reservation checks
  remain mandatory.

Waiting on a completed record returns its confirmed execution and file facts.
An application result already processed by another observer must be loaded
from history; failed or interrupted attempts require explicit retry. A recoverable failed
download retains its backend outcome receipt until retry settles. Other terminal
outcomes are acknowledged once their durable file snapshot or terminal file
state is committed. A purely local processing retry need not contact the
backend; ``manager.reconcile_acknowledgements()`` can retry a lost acknowledgement.

Recovery after a crash during submission depends on the backend. See
:ref:`backend-recovery` for the distinction between reconnecting with a known
backend ID and discovering a submission whose ID was never saved.

Store and metadata contracts
------------------------------

``RunStore.save`` creates a new record and rejects an existing ID.
Use its atomic update API for subsequent changes. Updating or completing a
missing record raises ``FileNotFoundError``; only explicit creation can
reuse a forgotten ID. A date shard does not create
a separate ID namespace. Invalid or duplicate records raise
:class:`~kkrunner.runs.CorruptRunRecord`; they are not silently ignored.

Nonterminal records reside in ``active/``; terminal records reside in the
date shard of their creation timestamp. Each run has exactly one JSON
record. Active-only queries and reservation checks do not scan dated
history. Completion publishes the terminal state before moving the record
to history; reopening moves it back before publishing a nonterminal state.
An interrupted move may leave a terminal record in ``active/``; readers
still classify it by its recorded state, not by its location.

Unmarked date-only stores and unsupported record schemas are rejected; there
is no implicit migration. Before switching incompatible versions, finish or
recover old active runs with their original KKRunner version. Then archive
the old store or explicitly select a new empty store. An active record with
an unsupported schema is not silently ignored during reservation checks.

Metadata is namespaced JSON data, recursively immutable after record creation.
It cannot change run identity, choose parsers, or execute code. Put the
application's reconstruction parameters in its namespace and keep executable
callbacks in the application process.
