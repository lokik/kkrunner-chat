"""Client setup shared by integration tests."""

import asyncio


def execution_configuration(backend=None, *, target=None, backend_options=None):
    """Test data for configuring several independent operations."""
    from types import SimpleNamespace
    from kkrunner.backends import configured_backend
    from kkrunner.targets import configured_target

    return SimpleNamespace(backend=configured_backend(backend, options=backend_options),
                           target=configured_target(target))


def reserve_submitting(manager, record):
    """Prepare a fixture at the real post-preprocessing submission boundary."""
    return manager.reserve(record).begin_submission()


def configured_run(config, spec, **options):
    from kkrunner import Run
    return Run.create(spec, backend=config.backend, target=config.target, **options)


def configured_command(config, argv, **options):
    from kkrunner import run
    return run(argv, backend=config.backend, target=config.target, **options)


def cancel_execution(execution):
    from kkrunner.client.backend_execution import cancel_native

    return cancel_native(execution)


def native_call_run(backend, target, *, spec=None, submission_key=None, backend_id=None, detached=False):
    """Use a real Run for native operation tests without staging any files."""
    from dataclasses import replace
    from kkrunner import Run, RunState, RunFileState
    from kkrunner.runs.records import RunRecord

    record = RunRecord.new(directory=".", target=target, backend=backend,
                           submission_key=submission_key, detached=detached)
    if backend_id is not None:
        record = replace(record, execution=record.execution.submitted(backend_id),
                         state=RunState.RUNNING, file_state=RunFileState.WAITING)
    return Run(record=record, spec=spec)


def live_cancel(function):
    """Test double for a process-owning live cancellation operation."""
    from functools import wraps

    @wraps(function)
    def cancel(*args, **kwargs):
        from kkrunner.support.client_loop import wait_on_client_loop

        return wait_on_client_loop(
            function, *args, cancel_on_interrupt=False, **kwargs,
        )

    return cancel


def dated_id(name=None, created_at=None):
    from datetime import datetime, timezone
    from uuid import uuid4

    created = datetime.now(timezone.utc) if created_at is None else datetime.fromisoformat(created_at)
    return f"{created.date().isoformat().replace('-', '')}-{name or uuid4().hex}"


def file_fixture(target, files):
    from types import SimpleNamespace

    return SimpleNamespace(target=target, files=files)


def attached_file_fixture(target, files):
    from kkrunner.client.file_session import validate_collection

    validate_collection(target, files)
    return file_fixture(target, files)


def mapped_file_session(client, plan):
    """Prepare a mapped manifest for direct staging and collection tests."""
    from kkrunner import ExecutionSpec
    from kkrunner.client.file_session import map_submission

    run = configured_run(client, ExecutionSpec(("true",), file_plan=plan))
    directory, files = map_submission(client.target, run.record.files, run.record.execution.directory, run._submission_mapping)
    return directory, file_fixture(client.target, files)


def native_run(operations=None, files=None, *, client=None, record=None, initial_status=None,
               backend_id=None, submission_key=None, detached=False, spec=None, **options):
    """Construct a Run, optionally injecting native operation test doubles."""
    from dataclasses import replace

    from kkrunner import ExecutionSpec, Run, RunFileState, RunState
    from kkrunner.execution import ExecutionStatus
    from kkrunner.runs.records import RunRecord

    if client is None:
        client = execution_configuration()
    if files is None and record is None:
        spec = ExecutionSpec(("true",)) if spec is None else spec
        declared = configured_run(client, spec)
        files = declared.record.execution.directory, file_fixture(client.target, declared.record.files)
    if record is None:
        directory, files = files
        record = RunRecord.new(
            directory=directory,
            target=client.target, backend=client.backend, files=files.files,
            detached=detached, processing_required=options.get("process_result") is not None,
            submission_key=submission_key,
        )
        if backend_id is not None:
            record = replace(record, file_state=RunFileState.WAITING,
                             execution=record.execution.submitted(backend_id))
            if initial_status is None:
                initial_status = ExecutionStatus(RunState.UNKNOWN)
    mapping = None if spec is None else spec.file_plan.mapping.canonicalized(client.target)
    if initial_status is not None:
        record = record.update_native(initial_status)
    run = Run(record=record, spec=spec, submission_mapping=mapping, **options)
    if operations is not None:
        inject_native_operations(run, operations)
    return run


def inject_native_operations(run, operations):
    """Replace only the native I/O operations provided by a test double."""
    for name, method in (("submit", "_submit_native"), ("_observe", "_observe_native"),
                         ("cancel", "_cancel_native"), ("close", "_close_call")):
        if hasattr(operations, name):
            def invoke(*args, _name=name, **kwargs):
                return getattr(operations, _name)(*args, **kwargs)
            setattr(run, method, invoke)


def create_native_run_parts(client, spec, *, submission_key=None):
    from dataclasses import replace

    run = configured_run(client, spec)
    if submission_key is not None:
        run._record = replace(run.record, execution=replace(run.record.execution, submission_key=submission_key))
    return run, file_fixture(client.target, run.record.files)


def prepare_native_submission(job, request):
    """Stage a native-only test; _execute_native() commits the actual submission boundary."""
    from kkrunner import RunFileState

    job._record = job.record.update_files(file_state=RunFileState.PREPROCESSING)
    return request


def open_native_run_parts(endpoint, execution, manifest, *, output_listener=None):
    from dataclasses import replace
    from kkrunner import RunFileState
    from kkrunner.runs.records import RunRecord

    from kkrunner.client.backend_execution import status_executions

    status, = status_executions(execution)
    record = RunRecord.new(directory=execution.directory, target=execution.target,
                           backend=execution.backend, files=manifest, detached=True)
    record = replace(record, execution=execution, file_state=RunFileState.WAITING)
    return native_run(initial_status=status, client=endpoint, record=record,
                      output_listener=output_listener)


def open_native_run(endpoint, record, **options):
    return open_native_run_parts(endpoint, record.execution, record.files, **options)


def local_execution_request(spec):
    """Prepare a local wire request from the same manifest as staging."""
    from kkrunner.client.execution_request import require_named_files, target_request
    from kkrunner.files.manifest import FileManifest
    from kkrunner.runs.model import WorkingDirectory

    from kkrunner.client.file_session import _resolve_inputs
    from kkrunner.targets import LocalTarget

    directory = WorkingDirectory(spec.file_plan.directory)
    files = FileManifest.from_plan(spec.file_plan, directory=directory.local)
    require_named_files(spec.file_plan, files)
    plan, _ = _resolve_inputs(LocalTarget(), files)
    return target_request(spec, directory, files, selected_entries=plan.values())


def use_test_native(monkeypatch, client):
    """Inject native operation fakes for one saved backend/target configuration."""
    from kkrunner.client import backend_execution as native

    def matches(execution):
        return execution.target == client.target and execution.backend == client.backend

    status, recover, acknowledge = native.status_executions, native.recover_submission, native.acknowledge_native

    def query(*executions):
        if hasattr(client, "status") and executions and all(matches(execution) for execution in executions):
            return client.status(*executions)
        return status(*executions)

    def recovery(execution, **options):
        if (hasattr(client, "recover_submission") and matches(execution) and execution.available
                and execution.submission_key is not None
                and hasattr(execution.backend.implementation, "recover")):
            return client.recover_submission(execution, **options)
        return recover(execution, **options)

    def receipt(execution, operation):
        if hasattr(client, operation) and matches(execution):
            identity = execution.submission_key if operation == "acknowledge_submission" else execution.backend_id
            if identity is None or not execution.available or not hasattr(execution.backend.implementation, operation):
                return False
            return getattr(client, operation)(execution)
        return acknowledge(execution, operation)

    monkeypatch.setattr(native, "status_executions", query)
    monkeypatch.setattr(native, "recover_submission", recovery)
    monkeypatch.setattr(native, "acknowledge_native", receipt)


def save_snapshot(record, **fields):
    """Prepare a saved test fixture without exercising calculation orchestration."""
    from dataclasses import replace
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc).isoformat()
    if "file_state" in fields and fields["file_state"].is_terminal:
        fields.setdefault("finished_at", now)
    return record.store.update(record, lambda current: replace(current, updated_at=now, **fields))


def drive_native(job, *, request=None, submit_only=False):
    """Synchronous test driver for one native operation, not a second Run API."""
    job._execute_native(request=request, submit_only=submit_only)
    return job.record


def discover_fixture(fixture, status):
    from kkrunner.client.file_session import discover_results

    from kkrunner.execution import RunState

    fixture.files, error = discover_results(
        fixture.target, fixture.files, require_outputs=status.state == RunState.FINISHED and status.return_code == 0,
    )
    if error is not None:
        raise error
    return fixture.files


def collect_fixture(fixture, **kwargs):
    from kkrunner.client.file_session import collect_results

    fixture.files, error = collect_results(fixture.target, fixture.files, **kwargs)
    if error is not None:
        raise error
    return fixture.files


def discover_and_collect(fixture, status, **kwargs):
    discover_fixture(fixture, status)
    return collect_fixture(fixture, **kwargs)


def input_versions(files):
    """Read the recorded versions directly from the actual input members."""
    return tuple(entry.version for entry in files.inputs if entry.version is not None)


def input_version(files, path):
    """Select the recorded member at an absolute lexical test pathname."""
    from os import fspath

    return next((entry.version for entry in files.inputs
                 if entry.local_path == fspath(path) and entry.version is not None), None)

def named_outputs(entries=(), caches=(), *, stdout=None, stderr=None, **options):
    """Build test fixtures with a named prefix and optional ordinary members."""
    from kkrunner.files import OutputFiles

    streams = []
    indices = []
    for entry in (stdout, stderr):
        if entry is None:
            indices.append(None)
            continue
        if entry not in streams:
            streams.append(entry)
        indices.append(streams.index(entry))
    return OutputFiles((*streams, *(entry for entry in entries if entry not in streams)),
                       caches, stdout_index=indices[0], stderr_index=indices[1], **options)


def ordinary_outputs(outputs):
    """Select non-stream results in assertions specifically about that role."""
    return tuple(entry for entry in outputs.entries
                 if entry is not outputs.stdout and entry is not outputs.stderr)
