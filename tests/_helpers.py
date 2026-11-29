"""Client setup shared by integration tests."""

import asyncio


def open_job(endpoint, record, **options):
    part_job, part_files = asyncio.run(endpoint.open_run_parts_async(record.execution, record.files, **options))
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
                and record.execution.backend == client.backend_config):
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
