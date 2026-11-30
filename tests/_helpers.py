"""Client setup shared by integration tests."""

import asyncio


def native_run(execution, files=None, *, client=None, record=None, initial_status=None,
               backend_id=None, submission_key=None, detached=False, spec=None, **options):
    """Construct a test fixture around an injected native execution binding."""
    from dataclasses import replace

    from kkrunner import ExecutionSpec, Run, RunFileState, RunState
    from kkrunner.client import ExecutionClient
    from kkrunner.execution import ExecutionStatus
    from kkrunner.runs.records import RunRecord

    client = ExecutionClient() if client is None else client
    if files is None:
        spec = ExecutionSpec(("true",)) if spec is None else spec
        files = client.file_session(spec)
    if record is None:
        record = RunRecord.new(
            directory=files.working_directory,
            target=client.target, backend=client.backend, files=files.files,
            detached=detached, processing_required=options.get("process_result") is not None,
            submission_key=submission_key,
        )
        if backend_id is not None:
            record = replace(record, file_state=RunFileState.WAITING,
                             execution=record.execution.submitted(backend_id))
            if initial_status is None:
                initial_status = ExecutionStatus(RunState.UNKNOWN)
    return Run(execution, files, client=client, record=record, spec=spec,
               initial_status=initial_status, **options)


def native_job(execution, *, detached=True, **options):
    """Exercise native operations on a real Run without performing file orchestration."""
    return native_run(execution, detached=detached, **options)._job


def create_job_parts(client, spec, *, submission_key=None):
    execution, files = client.create_run_parts(spec)
    return native_job(execution, client=client, files=files, spec=spec, submission_key=submission_key,
                      detached=client.default_detached), files


def prepare_native_submission(job, request):
    """Stage a native-only test; execute() commits the actual submission boundary."""
    from kkrunner import RunFileState

    run = job._run
    run._record = run.record.update_files(file_state=RunFileState.PREPROCESSING)
    return request


async def open_job_parts(endpoint, execution, manifest, *, output_listener=None):
    binding, files, status = await endpoint.open_run_parts_async(execution, manifest)
    return native_job(binding, initial_status=status, client=endpoint, files=files,
                      backend_id=execution.backend_id,
                      output_listener=output_listener), files


def open_job(endpoint, record, **options):
    part_job, part_files = asyncio.run(open_job_parts(endpoint, record.execution, record.files, **options))
    return part_job, part_files


def local_execution_request(spec):
    """Prepare a local wire request from the same manifest as FileSession."""
    from kkrunner.client.execution_request import target_request
    from kkrunner.files.manifest import FileManifest
    from kkrunner.runs.model import WorkingDirectory

    directory = WorkingDirectory(spec.directory)
    return target_request(spec, directory, FileManifest.from_spec(spec, directory=directory.local))


def use_test_client(manager, client):
    """Inject a test double only for its saved configuration."""
    original = manager.client_for

    def client_for(record):
        if (record.execution.target == client.target
                and record.execution.backend == client.backend):
            return client
        return original(record)

    manager.client_for = client_for


def save_snapshot(record, **fields):
    """Prepare a saved test fixture without exercising calculation orchestration."""
    from dataclasses import replace
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc).isoformat()
    if "file_state" in fields and fields["file_state"].is_terminal:
        fields.setdefault("finished_at", now)
    return record.store.update(record, lambda current: replace(current, updated_at=now, **fields))


def native_observation(job, *, starting=False):
    session = job._run._file_session
    return job.configure_observation(**(
        session.observation(starting=starting) if session is not None
        else dict(stream_offsets={}, stream_paths=(None, None))
    ))


def drive_native(job, *, request=None, submit_only=False):
    """Synchronous test driver for one native operation, not a second Run API."""
    session = job._run._file_session
    from functools import partial
    local_io = (partial(session.local_call_io, job._run.spec)
                if request is not None and session is not None and session.is_local else None)
    asyncio.run(job.execute(request=request, submit_only=submit_only, local_io=local_io,
                            follow_options=native_observation(job, starting=request is not None)))
    return job._run.record
