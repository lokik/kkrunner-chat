"""Client setup shared by integration tests."""

import asyncio
from functools import wraps
from contextlib import contextmanager


def async_test(test):
    """Run an asynchronous scenario in its own event loop, with normal pytest fixtures."""
    @wraps(test)
    def run(*args, **kwargs):
        return asyncio.run(test(*args, **kwargs))
    return run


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


def mapped_file_session(client, spec):
    """Prepare a mapped manifest for direct staging and collection tests."""
    from dataclasses import replace
    from kkrunner.client.file_session import map_submission

    run = configured_run(client, spec)
    directory, files = map_submission(client.target, run.record.files, run.record.execution.directory,
                                      spec.mapping, run._submission_root)
    session = file_fixture(client.target, files)
    session.record = replace(run.record, files=files, execution=replace(run.record.execution, directory=directory))
    return directory, session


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
        spec = ExecutionSpec.from_declarations(("true",)) if spec is None else spec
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
    if initial_status is not None:
        record = record.update_native(initial_status)
    run = Run(record=record, spec=spec, **options)
    if operations is not None:
        inject_native_operations(run, operations)
    return run


def inject_native_operations(run, operations):
    """Replace only the native I/O operations provided by a test double."""
    for name, method in (("submit", "_send_submission"), ("cancel", "_request_cancel")):
        if hasattr(operations, name):
            def invoke(*args, _name=name, **kwargs):
                return getattr(operations, _name)(*args, **kwargs)
            setattr(run, method, invoke)
    if hasattr(operations, "_observe"):
        from copy import copy
        from dataclasses import replace

        execution = run.record.execution
        target = copy(execution.target)
        original_follow = target.follow

        async def follow(operation, identity, on_output, *, subscription=None, **options):
            if operation.method == "follow":
                return await operations._observe(run.record, follow_options=options)
            return await original_follow(operation, identity, on_output, subscription=subscription, **options)

        object.__setattr__(target, "follow", follow)
        run._record = replace(run.record, execution=replace(execution, target=target))


def prepare_native_submission(job, request):
    """Stage a native-only test; _execute() commits the actual submission boundary."""
    from kkrunner import RunFileState

    job._record = job.record.update_files(file_state=RunFileState.PREPROCESSING)
    return request


def project_request(spec, directory, files, *, selected, backend=None, detached=False, submission_key=None):
    """Project a complete request for a direct native-boundary test."""
    from kkrunner.runs.records import RunRecord

    record = RunRecord.new(directory=directory, files=files, backend=backend,
                           submission_key=submission_key, detached=detached)
    return spec.to_request(record, selected=selected)


def local_execution_request(spec):
    """Prepare a local wire request from the same manifest as staging."""
    from kkrunner.runs.model import WorkingDirectory
    from kkrunner.files.availability import materialize_inputs

    directory = WorkingDirectory(spec.directory)
    files = spec.files
    spec.require_named_files()
    plan, _, _ = materialize_inputs(files)
    return project_request(spec, directory, files, selected=plan)


def save_snapshot(record, *, backend_id=None, store=None, **fields):
    """Prepare or update a saved fixture at the required lifecycle checkpoint."""
    from dataclasses import replace
    from datetime import datetime, timezone

    if backend_id is not None:
        fields["execution"] = record.execution.submitted(backend_id)
    now = datetime.now(timezone.utc).isoformat()
    if "file_state" in fields and fields["file_state"].is_terminal:
        fields.setdefault("finished_at", now)
    if store is not None:
        return store.save(replace(record, updated_at=now, **fields))
    return record.store._update(record, lambda current: replace(current, updated_at=now, **fields))


def drive_native(job, *, request=None, submit_only=False, on_submitted=None):
    """Isolate native observation from application file finalization."""
    from unittest.mock import patch

    def finish(*, error=None, **_):
        if error is not None:
            raise error

    with patch.object(job, "_finish", finish):
        job._execute(request=request, submit_only=submit_only, on_submitted=on_submitted)
    return job.record


def discover_fixture(fixture, status):
    from kkrunner.client.file_session import discover_results

    from kkrunner.execution import RunState

    fixture.files, error, _ = discover_results(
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

def named_outputs(entries=(), caches=(), *, stdout=None, stderr=None, concrete=False, **options):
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
    members = (*streams, *(entry for entry in entries if entry not in streams))
    groups = (dict(declarations=None, members=members) if concrete
              else dict(declarations=members))
    return OutputFiles(**groups, caches=caches,
                       stdout_index=indices[0], stderr_index=indices[1], **options)


def selected_outputs(outputs):
    """Construct a test fixture at the concrete membership boundary."""
    from dataclasses import replace
    return replace(outputs, declarations=None, members=outputs.entries)


def ordinary_outputs(outputs):
    """Select non-stream results in assertions specifically about that role."""
    return tuple(entry for entry in outputs.entries
                 if entry is not outputs.stdout and entry is not outputs.stderr)


def capture_output_fixture(files, *, require_outputs=True):
    """Build a historical output checkpoint from the actual discovery/capture phases."""
    from kkrunner.files.availability import discover_result_files, snapshot_result_files

    files, observed = discover_result_files(files, require_outputs=require_outputs)
    return snapshot_result_files(files, sync=False, observed=observed)


async def follow_backend(backend, identity, stdout, stderr, **options):
    """Observe through the actual client recovery and invocation boundary."""
    import asyncio
    from types import SimpleNamespace
    from kkrunner.client.backend_execution import follow_saved_execution
    from kkrunner.targets import LocalTarget

    target = LocalTarget()
    execution = SimpleNamespace(backend=SimpleNamespace(implementation=backend, name=backend.name),
                                target=target, backend_id=identity, available=True)
    sinks = {"out": stdout, "err": stderr}
    return await asyncio.to_thread(
        follow_saved_execution, execution, lambda data, kind: sinks[kind].write(data),
        from_start=True, **options,
    )


def emit_to(stdout, stderr):
    from kkrunner.files.streams import deliver_output
    sinks = {"out": stdout, "err": stderr}

    async def emit(kind, data, *, offset=None):
        await deliver_output(sinks[kind], data)

    return emit


async def capture_stream(operation, argument, stdout=None, stderr=None, *, started=None, **options):
    """Observe producer messages directly; client receipt semantics have their own tests."""
    from kkrunner.remote.stream import FrameDecoder
    from kkrunner.backends.contracts import ObservationUnavailable
    from kkrunner.targets.contracts import Operation

    sink = emit_to(stdout, stderr)
    terminal = None

    async def emit(kind, data, *, offset=None):
        nonlocal terminal
        if kind == "started":
            if started is not None:
                started(data)
        elif kind == "terminal":
            terminal = data
        else:
            await sink(kind, data)

    if Operation.standalone(operation).framed:
        decoder = FrameDecoder(emit)
        await operation(argument, write=decoder.write, **options)
        decoder.finish()
    else:
        await operation(argument, emit=emit, **options)
    if terminal is None:
        raise ObservationUnavailable("Execution stream ended without terminal frame")
    return terminal


def submission_pair():
    import socket
    return tuple(connection.detach() for connection in socket.socketpair())


async def read_frames(source):
    """Decode the supervisor's complete wire stream."""
    from kkrunner.remote.stream import FrameDecoder, MAX_CHUNK
    decoder = FrameDecoder(None)
    while chunk := await source.read(MAX_CHUNK):
        for kind, offset, data in decoder.feed(chunk):
            yield kind, offset, data
    decoder.finish()


def paired_directories(tmp_path, names=("local", "remote")):
    """Create the two independent filesystem roots used by transfer scenarios."""
    first, second = (tmp_path / name for name in names)
    first.mkdir()
    second.mkdir()
    return first, second


def wait_until(predicate, *, timeout=5, interval=.01, message="Condition not reached"):
    import time
    deadline = time.monotonic() + timeout
    while not (result := predicate()):
        assert time.monotonic() < deadline, message
        time.sleep(interval)
    return result


async def async_wait_until(predicate, timeout=5, *, interval=.01):
    async def poll():
        while not (result := predicate()):
            await asyncio.sleep(interval)
        return result
    return await asyncio.wait_for(poll(), timeout)


async def retire_task(task):
    """Cancel and drain an unfinished scenario task during cleanup."""
    if not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def assert_observation_available(store, record):
    owner = store.observation_lock(record)
    assert owner.acquire(blocking=False)
    owner.release()


def forbidden(message):
    """Fail immediately if an operation outside the tested lifecycle is reached."""
    import pytest
    def fail(*args, **kwargs):
        pytest.fail(message)
    return fail


@contextmanager
def released_call(pool, release, function, *args, **kwargs):
    """Always release a blocked operation before the executor joins it."""
    future = pool.submit(function, *args, **kwargs)
    try:
        yield future
    finally:
        release()
