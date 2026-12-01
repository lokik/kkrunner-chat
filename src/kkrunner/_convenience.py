"""Simple command execution without a configured client."""

from kkrunner.files.manifest import FileMapping, FileSyncPolicy


def run(
    argv, *, target=None, backend=None, directory=".", input_file=None, output_file=None,
    stdin=None, error_file=None, input_files=(), output_files=(), cache_files=(),
    mpi_argv=None, mpi=None, mapping=FileMapping(),
    input_sync=FileSyncPolicy.CHANGED, output_sync=FileSyncPolicy.CHANGED, mpi_uses_stdin=True,
    tracked=False, detached=None, project_id=None, process_result=None, output_listener=None,
):
    """Run a command and wait for completion."""
    import sys

    from kkrunner.runs.base import ExecutionSpec
    from kkrunner.runs.run import Run

    spec = ExecutionSpec.from_declarations(
        argv, directory=directory, input_file=input_file, output_file=output_file,
        stdin=stdin, error_file=error_file, input_files=input_files,
        output_files=output_files, cache_files=cache_files,
        mapping=mapping, input_sync=input_sync, output_sync=output_sync,
        mpi_argv=mpi_argv, mpi=mpi, mpi_uses_stdin=mpi_uses_stdin,
    )
    run = Run.create(
        spec, backend=backend, target=target, tracked=tracked, detached=detached,
        project_id=project_id, process_result=process_result, output_listener=output_listener,
    )
    del spec
    # Managed jobs and detached Direct do not implicitly subscribe to
    # files. Only a native attached Direct session has console streams.
    if (output_listener is None and run.record.execution.backend.name == "direct"
            and not run.detached and (output_file is None or error_file is None)):
        def console_output(text, kind):
            if kind == "out" and output_file is None:
                sys.stdout.write(text)
                sys.stdout.flush()
            elif kind == "err" and error_file is None:
                sys.stderr.write(text)
                sys.stderr.flush()

        run.add_output_listener(console_output)
    return run.run()
