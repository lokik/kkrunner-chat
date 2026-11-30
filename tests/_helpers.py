"""Client setup shared by integration tests."""

import asyncio


def native_job(execution, *, initial_status=None, client=None, files=None, backend_id=None, **options):
    """Exercise native operations on a real Run without performing file orchestration."""
    from kkrunner import ExecutionSpec, Run
    from kkrunner.client import ExecutionClient

    client = ExecutionClient() if client is None else client
    if files is None:
        files = client.file_session(ExecutionSpec(("true",)))
    return Run(execution, files, client=client, initial_status=initial_status,
               backend_id=backend_id, **options)._job


def create_job_parts(client, spec, *, submission_key=None):
    from dataclasses import replace

    execution, files = client.create_run_parts(spec)
    job = native_job(execution, client=client, files=files)
    record = job._run.record
    job._run._record = replace(
        record, execution=replace(record.execution, submission_key=submission_key),
    )
    return job, files


def prepare_native_submission(job, request, **observation):
    """A native-only test explicitly crosses the same Run submission boundary."""
    from kkrunner import RunFileState

    job.configure_submission(request, **observation)
    run = job._run
    run._record = run.record.update_files(file_state=RunFileState.PREPROCESSING)
    run._record = run.record.begin_submission()


async def open_job_parts(endpoint, execution, manifest, *, output_listener=None):
    binding, files, status = await endpoint.open_run_parts_async(execution, manifest)
    return native_job(binding, initial_status=status, client=endpoint, files=files,
                      backend_id=execution.backend_id,
                      output_listener=output_listener), files


def open_job(endpoint, record, **options):
    part_job, part_files = asyncio.run(open_job_parts(endpoint, record.execution, record.files, **options))
    part_job.configure_observation(**part_files.observation())
    return part_job, part_files


def local_execution_request(spec):
    """Prepare a local wire request from the same manifest as FileSession."""
    import os

    from kkrunner.client.execution_request import local_request
    from kkrunner.files.manifest import FileManifest

    return local_request(spec, os.path.abspath(spec.directory), FileManifest.from_spec(spec))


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


def drive_native(job, *, submit_only=False):
    """Synchronous test driver for one native operation, not a second Run API."""
    return asyncio.run(job.execute(submit_only=submit_only))
