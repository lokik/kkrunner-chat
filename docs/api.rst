API reference
=============

The root package provides common execution entry points. Execution
technology lives in :mod:`kkrunner.backends`; local/SSH transport belongs
to :mod:`kkrunner.targets` and file synchronization to :mod:`kkrunner.client`.
The remote service protocol does not expose a client execution facade.

Common entry points
-------------------

.. currentmodule:: kkrunner

.. autosummary::
   :toctree: _generated

   run
   ExecutionSpec
   ExecutionOutcome
   Run
   RunManager
   RunStore
   MemoryRunStore
   RunState
   RunFileState
   FileSpec
   ProcessingPending

Execution and durable records
-----------------------------

.. currentmodule:: kkrunner.runs

.. autosummary::
   :toctree: _generated

   MpiSpec
   MpiNotFoundWarning
   ExecutionStatus
   FailurePhase
   RunRecord
   CorruptRunRecord
   ActiveRunDeletionError
   RunStoreProtocol
   DuplicateSubmissionError
   ExecutionMetadata
   WorkingDirectory

File declarations and materialized membership
---------------------------------------------

.. currentmodule:: kkrunner.files

.. autosummary::
   :toctree: _generated

   FileEntry
   FileMapping
   FilePlan
   InputFiles
   OutputDeclarations
   OutputFiles
   FileManifest
   FileSyncPolicy
   FileAvailabilityState
   FileFingerprint
   FileState
   FileVersion
   FileVersionCaptureError
   FileOperations

Backends and their execution contracts
--------------------------------------

.. currentmodule:: kkrunner.backends

.. autosummary::
   :toctree: _generated

   DirectBackend
   SupervisedBackend
   SlurmBackend
   PsijBackend
   BackendConfig

.. currentmodule:: kkrunner.backends.contracts

.. autosummary::
   :toctree: _generated

   Backend
   ObservationUnavailable
   UnsupportedCapability

File access and targets
-----------------------

.. currentmodule:: kkrunner.client.file_access

.. autosummary::
   :toctree: _generated

   snapshot_file
   inspect_remote_files
   delete_remote_files

.. currentmodule:: kkrunner.targets

.. autosummary::
   :toctree: _generated

   Target
   LocalTarget
   SshTarget

Projects
--------

.. currentmodule:: kkrunner.projects

.. autosummary::
   :toctree: _generated

   Project
   ProjectRepository
   ProjectRepositoryError
   ProjectConflictError
   ProjectDeleteError
   default_projects_directory

Implementation interfaces
-------------------------

These modules expose native execution and resource-ownership
helpers. They are not re-exported by the public facades.

.. currentmodule:: kkrunner

.. autosummary::
   :toctree: _generated

   client.output.OutputObservers
