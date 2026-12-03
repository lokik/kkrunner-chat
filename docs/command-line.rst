Command-line interfaces
=======================

The package installs ``kkrunner``, a client that reads a local ``RunStore``
and selects runs by their tracked ``run_id`` or explicit backend handles.
It does not submit or supervise jobs.

Client commands
---------------

.. code-block:: console

   kkrunner --store /path/to/runs status RUN_ID
   kkrunner --store /path/to/runs follow RUN_ID --from-start
   kkrunner --store /path/to/runs cancel RUN_ID

If omitted, ``--store`` selects the default user run store. Specify the
project run store explicitly when maintaining project history.

To work with a backend handle directly (without the metadata, download state,
and postprocessing ownership of a saved run), use ``--remote-id`` with
``job.backend_id``.
These commands use the same backend operations as the Python API, locally if
``--host`` is omitted or through the SSH target when a host is supplied.

.. code-block:: console

   kkrunner status --remote-id HANDLE
   kkrunner --host user@cluster status --remote-id HANDLE
   kkrunner --host user@cluster follow --remote-id HANDLE --from-start
   kkrunner --host user@cluster cancel --remote-id HANDLE

Handles have a backend-name prefix (``direct:``, ``kkrunner:``, ``slurm:`` or
``psij:``). The remainder is opaque to the CLI; do not construct or edit it.
Older handle formats are not supported.

A handle alone cannot identify a ``RunStore``, application result, or
a stream file location. For direct process or scheduler handles, following
saved streams may require ``--stdout-path`` and ``--stderr-path``. Run-ID operations use recorded
endpoint and stream paths instead.
Following a saved run leaves its file collection and history to the run owner.
Replaying finished output uses only captured local stream versions that remain
current; replaced output is not presented as the historical calculation.

Store maintenance
-----------------

.. code-block:: console

   kkrunner store check
   kkrunner store forget RUN_ID --force
   kkrunner --store /path/to/runs store archive backup.zip --delete

Check reports active records and layout or record errors. Forget removes
history without cancelling the execution; use the corrupt active record's
filename with ``--force`` if its ID cannot be decoded.

Close all clients using the store before archiving. Archive writes a new ZIP
outside the store without interpreting its contents. Without ``--delete``
the original remains untouched. Deletion requires confirmation after successful
archiving; ``--yes`` skips the prompt. Running jobs are not cancelled.
If interrupted during archive writing, remove the incomplete ZIP and retry.

Help and parser construction remain lightweight. Applications may provide
their own CLI over KKRunner's backend and persistence APIs.
