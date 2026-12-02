Declare the files a run uses
==============================

A :class:`~kkrunner.files.FileManifest` lists the files a run may read, create or modify. KKRunner
constructs it from declarations and uses it
for transfers, output checks, captured file versions and managed-run
reservations. Declare all files the program uses; these declarations do not
restrict the process's filesystem access.

File paths are relative to the directory passed to ``FileManifest.from_declarations`` or ``ExecutionSpec.from_declarations``. Use a plain filename
such as ``"stdout.txt"`` for a file in that directory, or an absolute path
for a file elsewhere.

* ``input_file`` identifies the program's main input file for tracking and
  transfer. The command must still pass its name to the program if needed;
  this field does not redirect standard input.
* ``stdin`` supplies the file whose contents the process reads through standard
  input. For example, ``stdin="input.txt"`` opens that file as the process's
  stdin. It may name the same file as ``input_file``.
* ``output_file`` and ``error_file`` save the process's stdout and stderr.
* ``input_files`` declares additional files read by the program.
* ``output_files`` declares additional files created by the program.
* ``cache_files`` declares files the program may both read and rewrite.
  Regular remote caches are collected when their filesystem fingerprint changes
  relative to the pre-run observation; this does not require reading their contents.
  A directory cache uses the same per-file fingerprints for its discovered
  members; directory entries compare existence and kind only. Cache directories are
  discovered again after execution, including newly created members. Pre-run
  observations are synchronization evidence, not membership or deletion rights.

.. testcode::

   import sys
   import tempfile
   from pathlib import Path
   from kkrunner import FileSpec
   from kkrunner.files import FileManifest

   workspace = tempfile.TemporaryDirectory()
   directory = Path(workspace.name)
   (directory / "input.txt").write_text("input")
   manifest = FileManifest.from_declarations(
       directory=directory,
       input_file="input.txt",
       stdin="input.txt",
       output_file="stdout.txt",
       output_files=(FileSpec("optional.log", optional=True),),
       cache_files=("cache.bin",),
   )
   print(Path(manifest.input.local_path).name)
   print(len(manifest.inputs), len(manifest.outputs.entries), len(manifest.outputs.caches))
   print(manifest.outputs.entries[1].optional)

.. testoutput::

   input.txt
   1 2 1
   True

.. testcleanup::

   workspace.cleanup()

``FileSpec`` is an immutable typed declaration and its filesystem policy.
``FileSpec("result[1].dat")`` names a literal file, even when its spelling
contains glob metacharacters. Use ``FileSpec("result*.dat", kind="pattern")``
for a wildcard, or ``kind="directory"`` for a literal directory and its
descendants. Bare string and path declarations in the plural file fields
remain shorthand: glob metacharacters in the supplied name select a pattern.
Named primary input and stream roles cannot use a pattern declaration.
Resolve application templates and callbacks before constructing a FileSpec;
descriptive application metadata stays with the application. An optional
declared file may be absent after successful execution.

For an output created by the program but not useful as a result, declare
``FileSpec("unused.dos", collect=False)``. It remains a write path for
managed-run reservations and is cleared before launch just like other outputs.
Unlike collected outputs, it is not checked for existence, downloaded, hashed,
captured in the result versions, listed as a result file, or available for
``snapshot_file``. This does not protect old results of *finished* runs:
reservations only cover active runs. ``collect=False`` is only valid in
``output_files``; it does not mean the producer will refrain from writing the
file. The default is ``collect=True``. Output wildcards also exclude declared
inputs and caches (including the contents of declared input/cache directories):
these retain their own role instead of becoming result files.

Output wildcards and directories are resolved once, after execution and before
collection. Required declarations must match at discovery; files excluded by
other declared roles are not collected. Each selected file then retains its
own requiredness (required if any matching output declaration is required).
A required selected file that disappears before collection is a file failure,
not a reason to expand the wildcard again. Optional selected files and caches
may be skipped. Retrying a failed collection uses the same concrete paths and
retains already published files. Successful wildcard discovery replaces
the declaration with its selected concrete members; only those members
have file availability and captured content identities.

Reservations
--------------

Reservations prevent a managed run from overwriting files another managed run
still needs. They cover the declared read and write paths, including caches,
stdout/stderr and transfer destinations; sharing a working directory does not
reserve the entire directory.

A tracked run reserves its files during ``run()`` or ``submit()``,
before uploads, opening outputs or starting the command. The reservation lasts
until the managed run reaches a terminal state, including any transfers and
required result processing. Detaching observation does not release it.

Coordination applies to runs in the same ``RunStore``, even when different
manager instances or projects use that store. A RunManager associated with a
ProjectRepository uses the same mechanism. Untracked ``tracked=False`` calls and separate stores do
not coordinate these reservations.

Historical result retrieval and save-only preprocessing check active runs in
the configured stores and use scoped, process-local file reservations.
All run managers in the process check these reservations automatically;
callers need no special memory-backed manager or
project assignment. No fictitious calculation is added to application
history. Other processes cannot see these temporary reservations. Historical
retrieval never replaces existing destination files. It restores only concrete
recorded paths; unresolved wildcard declarations are not expanded during
historical retrieval. Pattern discovery belongs to staging and final collection.

Two active runs may read the same file. A write conflicts with another run's
read or write. Cache declarations participate in both roles. Local uploads,
download destinations and backend output paths are checked independently of
the backend. Remote paths are also checked in their target filesystem namespace.
A :class:`~kkrunner.runs.DuplicateSubmissionError` reports an active conflict.

For host aliases or shared mounts, supply the same ``filesystem_id`` to
:class:`~kkrunner.files.FileMapping`. It is persisted in FileMapping and
does not partition connection identity. KKRunner does not infer shared mounts
from different hostnames. Distinct IDs declare distinct target filesystems.

Shared filesystem
-----------------

A local target never transfers files: its working files already reside on
the client filesystem. SSH supports file transfer, but only a separate
target filesystem needs staging and retrieval. The target's
``supports_file_transfer`` capability describes the transport; the run's
mapping determines whether that capability is used.

Set ``FileMapping(shared_filesystem=True, local_root=..., remote_root=...)``
when both roots refer to the same mounted files. Transfer policies are retained
but do not apply; input and result versions are captured locally, without
remote digest comparisons. Reservations include producer reads and writes in
the mapped local namespace, including uncollected outputs. The backend still
runs on the remote host. There is no separate copy for historical retrieval
or remote-only cleanup. The caller declares the mount identity; KKRunner does
not try to detect it. Ordinary ``never`` does not imply a shared filesystem.

Transfers and captured contents
---------------------------------

:class:`~kkrunner.files.FileMapping` provides the local/remote roots.
:class:`~kkrunner.files.FileManifest` owns input and output transfer policies. ``changed`` transfers differing contents; ``always`` transfers every
existing source; ``missing`` fills only missing destinations; ``never`` disables
that transfer direction. Missing required inputs remain errors. STDOUT and STDERR
are synchronized as ordinary result files after completion; live observation
never creates or updates local copies. Local input handles are flushed before
staging, but uploading to a separate filesystem does not force local input
copies or their parent directories to disk. This does not change the durability
of recorded execution state or local/shared file capture. Under ``never``, matching existing
local outputs remain available without copying; missing or different copies
are skipped.

Tracked runs (including memory-backed tracking) capture SHA-256 content
identities. An untracked run, including one with a result processor, on a
local or shared filesystem captures regular-file fingerprints instead of
reading file contents solely for provenance. A supplied input validator
still receives full input digests. A metadata-only version can recognize
unchanged regular-file metadata but cannot establish content equality
after a metadata change. On separate filesystems, plain untracked runs
reuse digests already obtained by regular input transfers or content
comparison, without hashing retained auxiliary inputs solely for provenance.
The named main input still has content identity so the returned local
input path is not mistaken for different target contents.
Directory declarations freeze their concrete members before input staging
or terminal output collection. Each regular member follows the ordinary
file policy, and empty directories are retained. Destination-only files
are not deleted by synchronization. Captured identities belong to regular
files; directories record existence only. A directory remains a recursive
reservation even when its members have been resolved.
Historical applications should check ``record.files.outputs.state()`` before interpreting
captured files. It distinguishes current, missing, overwritten and unavailable
files. A missing required declaration is a ``DISCOVERY`` failure; a later local
collection failure is a ``FILES`` failure and a failed remote transfer is a
``DOWNLOAD`` failure. Optional missing outputs
are recorded as skipped.

Read files during a running calculation
----------------------------------------

``snapshot_file(record, file)`` reads the currently visible contents
of a declared output, saved stdout/stderr stream, or cache. It works while the
calculation is running and after completion. Pass the current ``run.record``
for a live Run, independently of whether it is tracked.

.. code-block:: python

   from kkrunner.client.file_access import snapshot_file

   # Given a saved RunRecord (load it from the store if necessary):
   current_bytes = snapshot_file(record, "progress.dat")
   # Or use the record of a live Run:
   current_bytes = snapshot_file(run.record, "progress.dat")
   copy_path = snapshot_file(
       run.record, "progress.dat", destination="/tmp/progress-snapshot.dat",
   )

The selected file is given using the **local** working-directory namespace,
including for remote runs. A wildcard declaration may select an existing
concrete filename, but the snapshot request must name one file. Inputs or
undeclared paths cannot be read through this API.

Without ``destination``, the result is ``bytes``, which loads the contents
into memory. With ``destination``, the result is a ``pathlib.Path``; files
are streamed to a temporary destination and atomically published on success.
Snapshot destinations must not overlap declared run files. The original
files, persisted run state, availability and historical checksums are not
modified. The remote source is read **on the execution host**, independently
of any local output already synchronized.

**A snapshot is not a consistent point-in-time copy.** The producer may
continue appending or rewriting while it is being read. This observational
API intentionally differs from the verified, terminal-only
``RunManager.retrieve_result_files()`` and final output synchronization.
