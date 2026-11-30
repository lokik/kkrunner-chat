"""Tests for command/file targets."""

import asyncio
import hashlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from ._helpers import save_snapshot

from kkrunner import RunFileState
from kkrunner.files.versions import FileVersion, file_digest
from kkrunner.files.transport import query_target_files
from kkrunner.files import transport as file_transport
from kkrunner.targets import LocalTarget, SshTarget


def _download_one(target, source, destination, *, source_directory=None,
                        overwrite=True, expected_digest=None, **options):
    """Exercise a one-member batch and return its sole version."""
    source, destination = Path(source), Path(destination)
    root = Path(source.anchor) if source_directory is None else source_directory
    versions = file_transport.get_files(
        target, [(source, destination.name)], root, destination.parent,
        conditions={destination.name: (overwrite, expected_digest)}, **options,
    )
    version, = versions.values()
    return version


def test_local_transport_run_start_and_files(tmp_path):

    transport = LocalTarget()
    result = transport.run((sys.executable, "-c", "print('ok')"))
    assert result.stdout == b"ok\n"

    async def run_test():
        command = await transport.start(
            (sys.executable, "-c", "import sys; print('stream'); print('err', file=sys.stderr)")
        )
        stdout, stderr, returncode = await asyncio.gather(command.stdout.read(), command.stderr.read(), command.wait())
        assert returncode == 0
        assert stdout == b"stream\n"
        assert stderr == b"err\n"
        source = tmp_path / "source"
        source.write_bytes(b"content")
        assert await file_transport.snapshot_file(transport, source) == b"content"
        assert not transport.supports_file_transfer

    asyncio.run(run_test())


def test_local_transport_drains_stdout_and_stderr_concurrently():
    """Both pipes must be drained while the child is still running."""

    async def run_test():
        transport = LocalTarget()
        chunks = 64
        chunk_size = 8192
        command = await transport.start(
            (
                sys.executable,
                "-c",
                f"import sys\nchunk = b'x' * {chunk_size}\nfor _ in range({chunks}):\n    sys.stdout.buffer.write(chunk)\n    sys.stdout.buffer.flush()\n    sys.stderr.buffer.write(chunk)\n    sys.stderr.buffer.flush()\n",
            )
        )
        stdout, stderr, returncode = await asyncio.wait_for(
            asyncio.gather(command.stdout.read(), command.stderr.read(), command.wait()), timeout=10
        )
        assert returncode == 0
        expected_size = chunks * chunk_size
        assert len(stdout) == expected_size
        assert len(stderr) == expected_size

    asyncio.run(run_test())


def test_ssh_transport_quotes_remote_command():
    transport = SshTarget("cluster", options=("-p", "2222"))
    assert transport._command(("printf", "%s", "a b"), cwd="/tmp/a b") == [
        "ssh",
        "-p",
        "2222",
        "cluster",
        "cd '/tmp/a b' && exec printf %s 'a b'",
    ]


def test_transport_and_file_version_use_identical_digest(tmp_path):
    source = tmp_path / "large.bin"
    payload = b"one" * 400000 + b"two"
    source.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert file_digest(source) == expected
    assert file_digest(source, missing_ok=True) == expected
    assert FileVersion.capture(source, require_digest=True).digest == expected
    assert query_target_files(LocalTarget(), [source], digest=True)[0]["digest"] == expected


def test_transport_missing_file_is_optional_but_provenance_digest_is_strict(tmp_path):
    missing = tmp_path / "missing"
    assert file_digest(missing, missing_ok=True) is None
    assert query_target_files(LocalTarget(), [missing], digest=True)[0].get("digest") is None
    with pytest.raises(FileNotFoundError):
        file_digest(missing)


def test_ssh_and_local_globstar_agree_on_hidden_entries(tmp_path):
    """Exercise both targets, including Python glob's hidden-entry rules."""
    for name in (
        "shown/one.dat",
        "shown/.private.dat",
        ".hidden/other.dat",
        "shown/.hidden/deep.dat",
        "shown/nested/two.dat",
        "shown/nested/.another.dat",
    ):
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(name)

    def check():
        for pattern in (
            "**/*.dat",
            "shown/**/*.dat",
            "**/.*.dat",
            "**/.hidden/*.dat",
            ".hidden/*.dat",
            "shown/one.dat",
        ):
            local = query_target_files(LocalTarget(), pattern, root=tmp_path)
            remote = query_target_files(_LoopbackSshTransport(), pattern, root=tmp_path)
            assert remote == local

    check()


def test_strict_transfer_refuses_wildcard_symlink_outside_source_root(tmp_path):
    import pytest

    from kkrunner.files.paths import expand_local_candidates

    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "sensitive.dat"
    target.write_text("protected")
    alias = root / "alias.dat"
    alias.symlink_to(target)
    assert expand_local_candidates(str(root / "*.dat")) == (str(alias),)
    with pytest.raises(ValueError, match="outside source root"):
        query_target_files(LocalTarget(), str(root / "*.dat"), root=root)
    assert target.read_text() == "protected"


class _LoopbackSshTransport(SshTarget):
    """Exercise the real SSH transfer implementation without an SSH server."""

    def __init__(self, *, compression="auto"):
        super().__init__("local-test", compression=compression, python_command=(sys.executable,))

    def _command(self, argv, cwd=None):
        assert cwd is None
        return tuple((os.fspath(part) for part in argv))


def test_ssh_snapshot_returns_bytes_or_publishes_to_destination(tmp_path):
    source = tmp_path / "source with spaces"
    destination = tmp_path / "snapshot"
    payload = b"first\x00line\n" * 100000
    source.write_bytes(payload)
    destination.write_bytes(b"old snapshot")
    transport = _LoopbackSshTransport(compression=None)

    async def check():
        assert await file_transport.snapshot_file(transport, source) == payload
        assert await file_transport.snapshot_file(transport, source, destination=destination) == destination

    asyncio.run(check())
    assert destination.read_bytes() == payload
    assert source.read_bytes() == payload
    assert not tuple(tmp_path.glob(".snapshot.*.tmp"))


def test_ssh_batch_tar_upload_and_download_share_pipeline(tmp_path):
    source = tmp_path / "upload source"
    (source / "nested").mkdir(parents=True)
    (source / "nested" / "one.dat").write_text("one")
    (source / "nested" / "two.dat").write_text("two")
    remote = tmp_path / "remote target"
    downloaded = tmp_path / "download destination"
    transport = _LoopbackSshTransport()

    def check():
        sent = file_transport.put_files(transport, ("nested/one.dat", "nested/two.dat"), source, remote)
        assert len(sent) == 2
        assert sent == {str(remote / "nested" / name): file_digest(source / "nested" / name)
                        for name in ("one.dat", "two.dat")}
        received = file_transport.get_files(transport, ("nested/one.dat", "nested/two.dat"), remote, downloaded)
        assert len(received) == 2
        assert {path: version.digest for path, version in received.items()} == {
            str(downloaded / "nested" / name): file_digest(source / "nested" / name)
            for name in ("one.dat", "two.dat")
        }
        assert all(version.is_current() and version.fingerprint is not None
                   for version in received.values())

    check()
    for name in ("one.dat", "two.dat"):
        expected = (source / "nested" / name).read_text()
        assert (remote / "nested" / name).read_text() == expected
        assert (downloaded / "nested" / name).read_text() == expected


@pytest.mark.parametrize("upload", [False, True])
def test_ssh_archive_pipe_reports_remote_failure(upload):
    command = (sys.executable, "-c",
               "import sys; sys.stdin.buffer.read() if len(sys.argv) > 1 else sys.stdout.buffer.write(b'data'); "
               "sys.stderr.write('remote failed'); sys.exit(7)", *(("upload",) if upload else ()))

    def local(*, stream):
        if upload:
            stream.write(b"data")
        else:
            assert stream.read() == b"data"

    async def check():
        with pytest.raises(subprocess.CalledProcessError) as error:
            await asyncio.wait_for(_LoopbackSshTransport()._exchange_stream(
                command, local, upload=upload,
            ), timeout=5)
        assert error.value.returncode == 7
        assert b"remote failed" in error.value.stderr

    asyncio.run(check())


def test_ssh_archive_pipe_reaps_remote_after_early_local_failure(tmp_path):
    pid_file = tmp_path / "producer.pid"
    command = (sys.executable, "-c",
               f"import os; open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
               "chunk = b'x' * 1048576\nwhile True: os.write(1, chunk)")

    def local(*, stream):
        assert stream.read(1) == b"x"
        raise OSError("destination full")

    async def check():
        with pytest.raises(OSError, match="destination full"):
            await asyncio.wait_for(_LoopbackSshTransport()._exchange_stream(
                command, local, upload=False,
            ), timeout=5)
        if os.name == "posix":
            with pytest.raises(ProcessLookupError):
                os.kill(int(pid_file.read_text()), 0)

    asyncio.run(check())


def test_ssh_archive_pipe_preserves_remote_failure_after_eof():
    # SSH can close stdout before publishing its exit status. An EOF is a
    # channel boundary, not a reason to guess how long the process may take.
    command = (sys.executable, "-c",
               "import os, sys, time; os.close(1); time.sleep(1.2); "
               "sys.stderr.write('remote failed after EOF'); sys.exit(7)")

    def local(*, stream):
        assert stream.read() == b""
        raise EOFError("truncated archive")

    async def check():
        with pytest.raises(subprocess.CalledProcessError) as error:
            await asyncio.wait_for(_LoopbackSshTransport()._exchange_stream(
                command, local, upload=False,
            ), timeout=5)
        assert error.value.returncode == 7
        assert b"remote failed after EOF" in error.value.stderr

    asyncio.run(check())


def test_ssh_archive_pipe_stops_remote_on_early_parser_failure():
    command = (sys.executable, "-c",
               "import os, time; os.write(1, b'x'); time.sleep(30)")

    def local(*, stream):
        import tarfile
        assert stream.read(1) == b"x"
        raise tarfile.ReadError("invalid archive header")

    async def check():
        with pytest.raises(OSError, match="invalid archive header"):
            await asyncio.wait_for(_LoopbackSshTransport()._exchange_stream(
                command, local, upload=False,
            ), timeout=5)

    asyncio.run(check())


def test_ssh_archive_pipe_drains_stderr_during_copy():
    command = (sys.executable, "-c",
               "import sys; sys.stderr.buffer.write(b'e' * 262144); "
               "sys.stderr.buffer.flush(); sys.stdout.buffer.write(b'payload')")
    def local(*, stream):
        return stream.read()
    assert asyncio.run(asyncio.wait_for(_LoopbackSshTransport()._exchange_stream(
        command, local, upload=False,
    ), timeout=5)) == b"payload"


async def _wait_for_command_pid(path):
    for _ in range(500):
        if path.exists():
            contents = path.read_text().strip()
            if contents:
                return int(contents)
        await asyncio.sleep(0.01)
    raise AssertionError("Subprocess never reported its PID")


async def _cancel_and_check_reaped(task, pid):
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.skipif(os.name != "posix", reason="PID cleanup assertion is POSIX-only")
@pytest.mark.parametrize("factory", (LocalTarget, _LoopbackSshTransport))
def test_transport_run_cancellation_reaps_subprocess(tmp_path, factory):
    pid_file = tmp_path / "command.pid"

    async def check():
        command = (
            sys.executable,
            "-c",
            f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(30)",
        )
        from kkrunner.targets.base import _completed_process

        async def execute():
            process = await factory().start(command)
            return await _completed_process(process, command)

        task = asyncio.create_task(execute())
        pid = None
        try:
            pid = await _wait_for_command_pid(pid_file)
            await _cancel_and_check_reaped(task, pid)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            if pid is not None:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    asyncio.run(check())


@pytest.mark.skipif(os.name != "posix", reason="PID cleanup assertion is POSIX-only")
def test_ssh_archive_cancellation_reaps_remote_and_joins_worker(tmp_path):
    from threading import Event

    pid_file = tmp_path / "producer.pid"
    finished = Event()
    command = (sys.executable, "-c",
               f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
               "time.sleep(30)")

    def local(*, stream):
        try:
            stream.read()
        finally:
            finished.set()

    async def check():
        task = asyncio.create_task(_LoopbackSshTransport()._exchange_stream(command, local, upload=False))
        pid = None
        try:
            pid = await _wait_for_command_pid(pid_file)
            await _cancel_and_check_reaped(task, pid)
            assert finished.is_set()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            if pid is not None:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    asyncio.run(check())


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX shell and PID semantics")
@pytest.mark.parametrize("method", ["download", "snapshot_file"])
def test_ssh_file_download_cancellation_reaps_process_and_removes_temp(tmp_path, method, monkeypatch):
    pid_file = tmp_path / "download.pid"
    source = tmp_path / "source"
    destination = tmp_path / "downloaded"
    source.write_bytes(b"source bytes")
    destination.write_bytes(b"old destination")

    class SlowDownloadTransport(_LoopbackSshTransport):
        def _command(self, argv, cwd=None):
            if len(argv) > 2 and argv[1] == "-c" and (
                "kkrunner.complete" in argv[2] or "shutil.copyfileobj(source, stream)" in argv[2]
            ):
                return (
                    sys.executable,
                    "-c",
                    f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(30)",
                )
            return super()._command(argv, cwd)

    async def check():
        task = asyncio.create_task(file_transport.snapshot_file(SlowDownloadTransport(compression=None), source, destination=destination))
        pid = None
        try:
            pid = await _wait_for_command_pid(pid_file)
            await _cancel_and_check_reaped(task, pid)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            if pid is not None:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    if method == "download":
        # Interrupt the synchronous wait only after the actual remote process
        # starts. The real bridge must cancel and join its stream operation.
        from kkrunner.support import client_loop
        from time import monotonic, sleep

        submit = client_loop._submit

        def interrupt_wait(*args, **kwargs):
            future, cancel = submit(*args, **kwargs)

            class InterruptedWait:
                interrupted = False

                def done(self):
                    return future.done()

                def result(self):
                    if not self.interrupted:
                        self.interrupted = True
                        deadline = monotonic() + 5
                        while not pid_file.exists() or not pid_file.read_text().strip():
                            if future.done() or monotonic() >= deadline:
                                cancel()
                                pytest.fail("Remote producer did not start")
                            sleep(0.01)
                        raise KeyboardInterrupt
                    return future.result()

            return InterruptedWait(), cancel

        monkeypatch.setattr(client_loop, "_submit", interrupt_wait)
        with pytest.raises(KeyboardInterrupt):
            _download_one(SlowDownloadTransport(compression=None), source, destination)
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid_file.read_text()), 0)
    else:
        asyncio.run(check())
    assert destination.read_bytes() == b"old destination"
    assert not tuple(tmp_path.glob(".downloaded.*.tmp"))


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX shell tools")
@pytest.mark.parametrize("method", ["download", "snapshot_file"])
def test_ssh_file_download_reports_transport_io_failure(tmp_path, method):
    source = tmp_path / "source"
    source.write_bytes(b"source bytes")
    destination = tmp_path / "downloaded"

    class FailingDownloadTransport(_LoopbackSshTransport):
        def _command(self, argv, cwd=None):
            if len(argv) > 2 and argv[1] == "-c" and (
                "kkrunner.complete" in argv[2] or "shutil.copyfileobj(source, stream)" in argv[2]
            ):
                return (sys.executable, "-c", "import sys; sys.stderr.write('download failed'); sys.exit(17)")
            return super()._command(argv, cwd)

    with pytest.raises(OSError, match="exit status 17.*download failed") as failure:
        target = FailingDownloadTransport(compression=None)
        if method == "download":
            _download_one(target, source, destination)
        else:
            asyncio.run(file_transport.snapshot_file(target, source, destination=destination))
    assert isinstance(failure.value.__cause__, subprocess.CalledProcessError)
    assert not destination.exists()
    assert not tuple(tmp_path.glob(".downloaded.*.tmp"))


@pytest.mark.parametrize("digest", [False, True])
@pytest.mark.parametrize("status", ("ok", "missing", "error"))
def test_ssh_file_queries_distinguish_absence_and_errors(digest, status, monkeypatch):
    calls = []
    path = "folder name/result.out"
    item = {"path": path, "status": status, "size": 10, "mtime_ns": 1729000000250000000, "type": "file"}
    if status == "ok":
        item["digest"] = "1234abcd"
    elif status == "error":
        item["error"] = {"errno": 13, "message": "permission denied"}

    def run(argv, *, input=None, check=True, capture_output=False):
        assert capture_output
        calls.append((argv, json.loads(input), check))
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({"version": 1, "result": [item]}).encode(), stderr=b"")

    monkeypatch.setattr(subprocess, "run", run)

    def query():
        return query_target_files(_LoopbackSshTransport(), [path], digest=digest)

    if status == "error":
        with pytest.raises(PermissionError):
            query()
    else:
        assert query() == [item]
    assert len(calls) == 1
    command, payload, checked = calls[0]
    assert command[:2] == (sys.executable, "-c")
    from kkrunner.files.queries import query_files
    from kkrunner.targets.implementations.ssh.source import portable_bundle
    symbol, _ = portable_bundle(query_files)
    assert f"def {symbol}(" in command[2]
    assert payload == {
        "args": [[path]],
        "kwargs": {"root": None, "digest": digest},
    }
    assert checked is True

def test_ssh_file_query_reports_transport_io_failure():
    class Failed(SshTarget):
        def _command(self, argv, cwd=None):
            return (sys.executable, "-c", "import sys; sys.stderr.write('connection failed'); sys.exit(255)")

    with pytest.raises(OSError, match="exit status 255.*connection failed") as error:
        query_target_files(Failed("host"), "*.dat", root="/root")
    assert isinstance(error.value.__cause__, subprocess.CalledProcessError)


@pytest.mark.parametrize("compression", (None, "auto", "gz", "bz2", "xz", "zstd"))
def test_ssh_batch_exact_pairs_and_compression(tmp_path, compression):
    from kkrunner.files.transfer import archive_compressions
    if compression not in (None, "auto") and compression not in archive_compressions():
        pytest.skip(f"{compression} unavailable in this Python")

    source = tmp_path / "source"
    source.mkdir()
    original = source / "one.dat"
    original.write_bytes(b"content")
    timestamp = 1729000000123456789
    os.utime(original, ns=(timestamp, timestamp))
    remote, returned = tmp_path / "remote", tmp_path / "returned"
    transport = _LoopbackSshTransport(compression=compression)

    def check():
        file_transport.put_files(transport, [("one.dat", "nested/renamed.dat")], source, remote)
        file_transport.get_files(transport, [("nested/renamed.dat", "back.dat")], remote, returned)

    check()
    assert (remote / "nested/renamed.dat").read_bytes() == b"content"
    assert (returned / "back.dat").read_bytes() == b"content"
    assert (returned / "back.dat").stat().st_mtime_ns == timestamp


def test_ssh_batch_incomplete_archive_does_not_publish(tmp_path):
    source, remote = tmp_path / "source", tmp_path / "remote"
    source.mkdir()
    remote.mkdir()
    (source / "first").write_text("new")
    (remote / "first").write_text("old")
    with pytest.raises(OSError, match="missing|stream operation failed"):
        file_transport.put_files(_LoopbackSshTransport(),
            ["first", "missing"], source, remote,
        )
    assert (remote / "first").read_text() == "old"
    assert list(remote.iterdir()) == [remote / "first"]


def test_ssh_client_compression_roundtrips_from_transport():
    from kkrunner.client import ExecutionClient
    from kkrunner.backends import DirectBackend

    for compression in (None, "auto", "gz", "bz2", "xz", "zstd"):
        client = ExecutionClient(DirectBackend, target=SshTarget("cluster", compression=compression))
        assert client.target.compression == compression
        restored = ExecutionClient.from_config(client.target.to_dict(), client.backend)
        assert restored.target == client.target
        assert restored.target.compression == compression

@pytest.mark.parametrize("factory", (LocalTarget, _LoopbackSshTransport))
@pytest.mark.parametrize("check", (False, True))
@pytest.mark.parametrize("send_input", (False, True))
@pytest.mark.parametrize("returncode", (0, 7))
def test_transport_run_is_synchronous_and_preserves_completion(factory, check, send_input, returncode, monkeypatch):
    transport = factory()
    argv = (
        sys.executable,
        "-c",
        f"import sys; sys.stdout.buffer.write(sys.stdin.buffer.read()); sys.stderr.write('diagnostic'); sys.exit({returncode})",
    )
    monkeypatch.setattr(type(transport), "start",
                        lambda *a, **k: pytest.fail("A synchronous command must not start an async process"))

    def execute():
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        return transport.run(argv, input=b"payload" if send_input else None, check=check)

    if check and returncode:
        with pytest.raises(subprocess.CalledProcessError) as error:
            execute()
        assert error.value.returncode == returncode
        assert error.value.cmd == argv
        assert error.value.output == (b"payload" if send_input else b"")
        assert error.value.stderr == b"diagnostic"
    else:
        result = execute()
        assert result.returncode == returncode
        assert result.args == argv
        assert result.stdout == (b"payload" if send_input else b"")
        assert result.stderr == b"diagnostic"


def test_ssh_upload_reports_connection_failure(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes(b"payload")
    transport = SshTarget("unused", ssh="/missing-kkrunner-ssh-executable")

    with pytest.raises(FileNotFoundError, match="missing-kkrunner-ssh-executable"):
        file_transport.put_files(transport, [(source.name, "destination.txt")], source.parent, "/remote")


@pytest.mark.parametrize("started", [False, True])
def test_ssh_download_preserves_original_error_when_temp_unlink_fails(tmp_path, monkeypatch, started):
    source = tmp_path / "source"
    source.write_bytes(b"payload")

    class FailedProducer(_LoopbackSshTransport):
        def _stream_command(self, operation, **kwargs):
            command = super()._stream_command(operation, **kwargs)
            return (*command[:2], command[2] + "\nraise SystemExit(7)\n", *command[3:])

    transport = (FailedProducer(compression=None) if started else
                 SshTarget("unused", ssh="/missing-kkrunner-ssh-executable", compression=None))
    cleanup_calls = []
    unlink = Path.unlink

    def refuse_temporary_cleanup(self, *args, **kwargs):
        if self.parent == tmp_path and self.name.startswith(".result.") and self.suffix == ".tmp":
            cleanup_calls.append(True)
            raise PermissionError("cannot remove staged download")
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", refuse_temporary_cleanup)

    def check():
        error = OSError if started else FileNotFoundError
        match = "exit status 7" if started else "missing-kkrunner-ssh-executable"
        with pytest.raises(error, match=match):
            _download_one(transport, source, tmp_path / "result", overwrite=False)

    check()
    assert cleanup_calls == ([True] if started else [])
    assert not (tmp_path / "result").exists()


def test_agent_ssh_uses_raw_portable_file_operations(tmp_path):
    """File queries and upload publication must never invoke the agent."""
    import asyncio
    from kkrunner.files.versions import file_digest

    transport = _LoopbackSshTransport()
    transport.command = ("__must_not_invoke_agent__",)
    source = tmp_path / "sample"
    source.write_text("abc")
    destination = tmp_path / "published"
    mtime_ns = 1729000000123456789
    os.utime(source, ns=(mtime_ns, mtime_ns))

    def verify():
        entries = query_target_files(transport, [str(source)], digest=True)
        assert entries[0]["digest"] == file_digest(source)
        file_transport.put_files(transport, [(source.name, destination.name)], source.parent, destination.parent)

    verify()
    assert destination.read_text() == "abc"
    assert destination.stat().st_mtime_ns == mtime_ns


def test_ssh_client_retains_target_python_configuration():
    from kkrunner.client import ExecutionClient
    from kkrunner.backends import DirectBackend

    client = ExecutionClient(
        DirectBackend, target=SshTarget("cluster", python_command=("python3.12",)),
    )
    assert client.target.python_command == ("python3.12",)
    restored = ExecutionClient.from_config(client.target.to_dict(), client.backend)
    assert restored.target == client.target


@pytest.mark.parametrize("existing", [False, True])
def test_local_staging_verifies_before_atomic_publication(tmp_path, existing):
    from kkrunner.files.fingerprints import file_fingerprint
    from kkrunner.files.staging import staged_local_file

    destination = tmp_path / "artifact"
    if existing:
        destination.write_bytes(b"old")
    from types import SimpleNamespace
    receipt = SimpleNamespace(fingerprint=None)

    with pytest.raises(OSError, match="Staged file identity changed before publication"):
        with staged_local_file(destination, receipt=receipt) as temporary:
            temporary.write_bytes(b"new")
            expected = receipt.fingerprint = file_fingerprint(temporary)
            temporary.write_bytes(b"modified")
    assert receipt.fingerprint == expected
    assert destination.exists() == existing
    if existing:
        assert destination.read_bytes() == b"old"
    assert not list(tmp_path.glob(".*.tmp"))


def test_local_staging_requires_supplied_receipt_identity(tmp_path):
    from types import SimpleNamespace
    from kkrunner.files.staging import staged_local_file

    destination = tmp_path / "result"
    destination.write_bytes(b"old")
    with pytest.raises(OSError, match="Staged file identity changed before publication"):
        with staged_local_file(destination, receipt=SimpleNamespace(fingerprint=None)) as temporary:
            temporary.write_bytes(b"new")
    assert destination.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [destination]


def test_staged_identity_is_observed_once_before_and_after_publication(tmp_path, monkeypatch):
    from kkrunner.files.fingerprints import file_fingerprint
    from kkrunner.files.staging import staged_local_file

    destination = tmp_path / "artifact"
    from types import SimpleNamespace
    observed = []
    receipt = SimpleNamespace(fingerprint=None)
    stat = Path.stat

    def observe(path, *args, **kwargs):
        if path in (temporary, destination):
            observed.append(path)
        return stat(path, *args, **kwargs)

    with staged_local_file(destination, receipt=receipt) as temporary:
        temporary.write_bytes(b"new")
        receipt.fingerprint = file_fingerprint(temporary)
        monkeypatch.setattr(Path, "stat", observe)

    assert observed == [temporary, destination]
    monkeypatch.undo()
    assert receipt.fingerprint == file_fingerprint(destination)


def test_local_staging_does_not_replace_concurrent_destination(tmp_path):
    from kkrunner.files.staging import staged_local_file

    destination = tmp_path / "artifact"
    with pytest.raises(FileExistsError):
        with staged_local_file(destination, overwrite=False) as temporary:
            temporary.write_bytes(b"old result")
            destination.write_bytes(b"new result")
    assert destination.read_bytes() == b"new result"
    assert list(tmp_path.iterdir()) == [destination]


def test_large_batch_manifest_is_not_passed_in_argv(tmp_path):
    source, remote = tmp_path / "source", tmp_path / "remote"
    transport = _LoopbackSshTransport()
    names = ["TAU/" + str(i).zfill(8) + "x" * 100 for i in range(3000)]
    names.append("TAU/žluťoučký.dat")
    renamed = ("TAU/zdroj.dat", "TAU/cíl.dat")
    calls = []

    async def transfer(operation, *args, stream_from=None, stream_to=None, **kwargs):
        assert stream_to is None
        calls.append(operation)
        assert stream_from.keywords["files"] == tuple((name, name) for name in names) + (renamed,)
        assert kwargs["names"] == (*names, renamed[1])
        command = transport._stream_command(operation, input_stream=True)
        assert all(names[0] not in argument for argument in command)
        return dict.fromkeys((*names, renamed[1]), "0" * 64)

    transport.call_stream = transfer
    result = file_transport.put_files(transport,
        [*names, renamed], source_directory=source, destination_directory=remote,
    )
    assert len(calls) == 1
    assert len(result) == len(names) + 1
    assert result[str(remote / renamed[1])] == "0" * 64


@pytest.mark.parametrize("factory", [_LoopbackSshTransport])
def test_exact_batch_does_not_expand_wildcards_and_allows_rename(tmp_path, factory):
    source, remote = tmp_path / "source", tmp_path / "remote"
    source.mkdir()
    (source / "literal[1].dat").write_text("literal")
    (source / "literal1.dat").write_text("other")
    file_transport.put_files(factory(),
        ["literal[1].dat", ("literal[1].dat", "renamed")], source, remote,
    )
    assert (remote / "literal[1].dat").read_text() == "literal"
    assert (remote / "renamed").read_text() == "literal"
    assert not (remote / "literal1.dat").exists()


@pytest.mark.parametrize("local,remote,expected", [
    (["gz", "zstd"], ["gz", "zstd"], "zst"),
    (["gz"], ["gz", "zstd"], "gz"),
    (["gz", "zstd"], ["gz"], "gz"),
])
def test_auto_compression_negotiates_and_caches(monkeypatch, local, remote, expected):
    from kkrunner.files import transport as module

    probes = []
    queries = []

    def local_probe(candidates):
        probes.append(tuple(candidates))
        return [name for name in candidates if name in local]

    monkeypatch.setattr(module, "archive_compressions", local_probe)

    class Target(_LoopbackSshTransport):
        def call(self, operation, *args, **kwargs):
            assert operation.function is local_probe
            candidates, = args
            queries.append(tuple(candidates))
            return [name for name in candidates if name in remote]

    target = Target()
    assert module.archive_compression(target) == expected
    assert module.archive_compression(target) == expected
    candidates = ("zstd", "gz")
    supported = tuple(name for name in candidates if name in local)
    assert probes == [candidates]
    assert queries == [supported]
    target.close()
    assert module.archive_compression(target) == expected
    assert probes == [candidates, candidates]
    assert queries == [supported, supported]

    # Equal connection configurations do not share observations or lifetime.
    second = Target()
    assert second == target
    assert module.archive_compression(second) == expected
    assert probes == [candidates, candidates, candidates]
    assert queries == [supported, supported, supported]


def test_target_runtime_cache_is_not_persisted_and_close_clears_observations():
    target = SshTarget("cluster", pool_size=0)
    other = SshTarget("cluster", pool_size=0)
    config = target.to_dict()
    key = object()
    target.runtime_cache[key] = "observed"
    assert target == other
    assert target.to_dict() == config
    assert other.runtime_cache == {}
    target.close()
    assert target.runtime_cache == {}


def test_explicit_unsupported_compression_does_not_fall_back(monkeypatch):
    from kkrunner.files import transport as module

    def local_probe(candidates):
        assert candidates == ("zstd",)
        return ["zstd"]

    monkeypatch.setattr(module, "archive_compressions", local_probe)

    class Target(_LoopbackSshTransport):
        def call(self, operation, *args, **kwargs):
            assert operation.function is local_probe
            assert args == (["zstd"],)
            return []

    with pytest.raises(ValueError, match="zstd.*not supported"):
        module.archive_compression(Target(compression="zstd"))


@pytest.mark.parametrize("version,expected,imports", [
    ((3, 13), ["gz"], ["gzip", "lzma"]),
    ((3, 14), ["zstd", "gz"], ["compression.zstd", "gzip", "lzma"]),
])
def test_archive_compressions_uses_module_availability(monkeypatch, version, expected, imports):
    import importlib
    import tarfile
    from kkrunner.files.transfer import archive_compressions

    observed = []

    def import_module(name):
        observed.append(name)
        if name == "lzma":
            raise ImportError("codec not installed")

    def unexpected_archive(*args, **kwargs):
        pytest.fail("Codec availability does not require opening an archive")

    with monkeypatch.context() as patch:
        patch.setattr(sys, "version_info", version)
        patch.setattr(importlib, "import_module", import_module)
        patch.setattr(tarfile, "open", unexpected_archive)
        result = archive_compressions(("zstd", "gz", "xz"))
    assert result == expected
    assert observed == imports


def test_locally_unavailable_compression_needs_no_remote_probe(monkeypatch):
    from kkrunner.files import transport as module

    def local_probe(candidates):
        assert candidates == ("xz",)
        return []

    monkeypatch.setattr(module, "archive_compressions", local_probe)

    class Target(_LoopbackSshTransport):
        def call(self, operation, *args, **kwargs):
            pytest.fail("No remote codec can make a locally unsupported codec usable")

    with pytest.raises(ValueError, match="xz.*not supported"):
        module.archive_compression(Target(compression="xz"))


def test_legacy_persisted_compression_is_readable():
    from kkrunner.targets import target_from_dict

    for old, compression in ((False, None), (True, "zstd")):
        transport = target_from_dict({"kind": "ssh", "host": "cluster", "zstd": old})
        assert transport.compression == compression
        assert "zstd" not in transport.to_dict()



@pytest.mark.parametrize("compression", ["", "gz", "bz2", "xz", "zst"])
@pytest.mark.parametrize("damage", ["truncated", "extra_member", "extra_data"])
def test_archive_receiver_rejects_invalid_end_before_publication(tmp_path, compression, damage):
    import io
    import tarfile
    from kkrunner.files.transfer import archive_compressions, receive_and_publish_archive

    if compression and ("zstd" if compression == "zst" else compression) not in archive_compressions():
        pytest.skip(f"{compression} unavailable in this Python")

    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w|", format=tarfile.PAX_FORMAT) as archive:
        content = b"new"
        item = tarfile.TarInfo("result")
        item.size = len(content)
        item.pax_headers["kkrunner.mtime_ns"] = "1700000000000000000"
        archive.addfile(item, io.BytesIO(content))
        marker = tarfile.TarInfo(".kkrunner-complete")
        marker.pax_headers["kkrunner.complete"] = "1"
        archive.addfile(marker)
        if damage == "extra_member":
            archive.addfile(tarfile.TarInfo("unexpected"))
    data = archive_bytes.getvalue()
    if damage == "extra_data":
        # A second TAR archive after the original zero-block trailer must
        # not disappear in tarfile's read-ahead buffer.
        data += b"not TAR padding"

    if compression == "gz":
        import gzip
        data = gzip.compress(data)
    elif compression == "bz2":
        import bz2
        data = bz2.compress(data)
    elif compression == "xz":
        import lzma
        data = lzma.compress(data)
    elif compression == "zst":
        from compression.zstd import compress
        data = compress(data)
    if damage == "truncated":
        data = data[:-1]

    destination = tmp_path / "target"
    destination.mkdir()
    (destination / "result").write_text("old")
    transport = _LoopbackSshTransport(compression=None)
    from kkrunner.targets.contracts import Operation
    from kkrunner.targets.rpc import operation_payload

    command = transport._stream_command(Operation.standalone(receive_and_publish_archive), input_stream=True)
    payload = operation_payload((str(destination), compression), {"names": ["result"]}).encode() + b"\n"
    process = subprocess.run(command, input=payload + data, capture_output=True)
    assert process.returncode != 0
    assert (destination / "result").read_text() == "old"
    assert list(destination.iterdir()) == [destination / "result"]


def test_gzip_archive_crc_failure_does_not_publish(tmp_path):
    import gzip
    from kkrunner.files.transfer import send_archive, receive_and_publish_archive

    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    target.mkdir()
    (source / "file").write_bytes(b"new")
    (target / "file").write_bytes(b"old")
    transport = _LoopbackSshTransport(compression="gz")
    from kkrunner.targets.contracts import Operation
    from kkrunner.targets.rpc import operation_payload

    command = transport._stream_command(Operation.standalone(send_archive), input_stream=False)
    payload = operation_payload((str(source), "gz"), {"files": ["file"]}).encode() + b"\n"
    data = bytearray(subprocess.run(command, input=payload, capture_output=True, check=True).stdout)
    data[-8] ^= 1  # gzip CRC, not TAR payload
    with pytest.raises(gzip.BadGzipFile):
        gzip.decompress(data)
    command = transport._stream_command(Operation.standalone(receive_and_publish_archive), input_stream=True)
    payload = operation_payload((str(target), "gz"), {"names": ["file"]}).encode() + b"\n"
    result = subprocess.run(command, input=payload + data, capture_output=True)
    assert result.returncode != 0
    assert (target / "file").read_bytes() == b"old"
    assert list(target.iterdir()) == [target / "file"]


def test_archive_sender_rejects_rewrite_preserving_size_and_mtime(tmp_path, monkeypatch):
    import io
    import tarfile
    from kkrunner.files.transfer import send_archive

    source = tmp_path / "source"
    source.mkdir()
    path = source / "data"
    path.write_bytes(b"old")
    addfile = tarfile.TarFile.addfile

    def rewrite(archive, info, fileobj=None):
        addfile(archive, info, fileobj)
        if fileobj is not None:
            original = path.stat()
            path.write_bytes(b"new")
            os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
            # Also change the mode, so the change is observable even on
            # filesystems with coarse ctime resolution.
            path.chmod(original.st_mode ^ 0o100)

    monkeypatch.setattr(tarfile.TarFile, "addfile", rewrite)
    with pytest.raises(RuntimeError, match="File changed while transferring"):
        send_archive(source, stream=io.BytesIO(), files=("data",))


@pytest.mark.parametrize("failure_phase", ["discovery", "download"])
def test_historical_retrieval_continues_after_ssh_command_failure(tmp_path, monkeypatch, failure_phase):
    from pathlib import PurePosixPath
    from kkrunner import RunManager, RunState, RunStore
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.manifest import FileMapping

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    bad, good = local / "bad.dat", local / "good.dat"
    for path in (bad, good):
        (remote / path.name).write_text(path.name)

    def command(self, argv, cwd=None):
        assert cwd is None
        return tuple(os.fspath(part) for part in argv)

    monkeypatch.setattr(SshTarget, "_command", command)
    if failure_phase == "download":
        transfer = SshTarget._exchange_stream

        async def fail_selected(self, producer, local, *, upload, payload=None):
            if payload is not None:
                pairs = json.loads(payload)["kwargs"]["files"]
                if any(PurePosixPath(pair if isinstance(pair, str) else pair[0]).name == bad.name
                       for pair in pairs):
                    producer = (sys.executable, "-c",
                                "import sys; sys.stderr.write('connection lost'); sys.exit(255)")
            return await transfer(self, producer, local, upload=upload, payload=payload)

        monkeypatch.setattr(SshTarget, "_exchange_stream", fail_selected)
    if failure_phase == "discovery":
        original = SshTarget.run

        def run(self, argv, *, cwd=None, input=None, check=True):
            if input is not None and json.loads(input)["args"][0] == [str(remote / bad.name)]:
                raise subprocess.CalledProcessError(255, argv, stderr=b"connection lost")
            return original(self, argv, cwd=cwd, input=input, check=check)

        monkeypatch.setattr(SshTarget, "run", run)

    target = SshTarget("loopback", pool_size=0, python_command=(sys.executable,))
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(manager.new_record(
        directory=local, remote_directory=remote, target=target,
        files=FileManifest(
            outputs=tuple(FileEntry(str(path), str(remote / path.name)) for path in (bad, good)),
            mapping=FileMapping(str(local), str(remote)),
        ),
    ))
    record = save_snapshot(record, state=RunState.FAILED, file_state=RunFileState.DONE,
                                execution=record.execution.submitted("historical"))
    restored = manager.retrieve_result_files(record)
    assert not bad.exists()
    assert good.read_text() == good.name
    failed, available = restored.files.outputs
    assert failed.availability_state == "failed"
    assert "connection lost" in failed.availability_message
    assert available.availability_state == "available"



def test_native_path_resolution_uses_target_home_only_when_needed(tmp_path, monkeypatch):
    queries = []

    def home(self):
        queries.append(self.host)
        return "/remote/home"

    monkeypatch.setattr(SshTarget, "home_directory", home)

    target = SshTarget("cluster")
    assert target.resolve_path("/work/../data") == "/data"
    assert target.resolve_path("relative/../job") == "job"
    assert queries == []
    assert target.resolve_path("~/work/../job") == "/remote/home/job"
    assert queries == ["cluster"]
    assert LocalTarget().resolve_path(tmp_path / "sub/../job") == str(tmp_path / "job")


@pytest.mark.parametrize("overwrite", [True, False])
def test_local_staging_success_removes_only_remaining_temporary_name(tmp_path, monkeypatch, overwrite):
    from kkrunner.files.staging import staged_local_file

    destination = tmp_path / "published"
    if overwrite:
        destination.write_bytes(b"old")
    unlink = Path.unlink
    removed = []

    def remove(self, *args, **kwargs):
        if self.parent == tmp_path:
            # Successful publication must not attempt to remove a name that
            # has already been consumed by atomic replacement.
            assert self.exists()
            removed.append(self)
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", remove)
    with staged_local_file(destination, overwrite=overwrite) as temporary:
        temporary.write_bytes(b"new")
    assert destination.read_bytes() == b"new"
    assert list(tmp_path.iterdir()) == [destination]
    assert removed == ([] if overwrite else [temporary])


def test_exact_batch_upload_can_follow_in_root_symlink(tmp_path):
    source, remote = tmp_path / "source", tmp_path / "remote"
    source.mkdir()
    (source / "actual").write_bytes(b"contents")
    (source / "alias").symlink_to(source / "actual")
    file_transport.put_files(_LoopbackSshTransport(), ["alias"], source, remote)
    assert (remote / "alias").read_bytes() == b"contents"
    assert not (remote / "alias").is_symlink()

def test_relative_file_pairs_mixed_root_path_types():
    from pathlib import PurePosixPath, PureWindowsPath
    from kkrunner.files.transfer import relative_file_pairs

    source = PureWindowsPath("C:/calculation")
    target = PurePosixPath("/remote/job")
    pairs = relative_file_pairs(
        [source / "same.dat", ("same.dat", target / "same.dat"),
         (source / "nested" / "data.dat", target / "renamed.dat")],
        source, target, source_path=PureWindowsPath, destination_path=PurePosixPath,
    )
    assert pairs == (("same.dat", "same.dat"), ("nested/data.dat", "renamed.dat"))
    with pytest.raises(ValueError):
        relative_file_pairs([(source / "same.dat", "/outside/data.dat")],
                            source, target, source_path=PureWindowsPath, destination_path=PurePosixPath)


@pytest.mark.parametrize("method, arguments", [("status", ()), ("follow", (None, None))])
def test_installed_backend_calls_propagate_native_errors_through_ssh(method, arguments):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.targets.contracts import Operation

    operation = Operation.for_backend(SupervisedBackend, method)
    # Both synchronous status and asynchronous follow reject this handle.
    # The latter must be awaited by the remote JSON bootstrap rather than
    # serialized as a coroutine.
    with pytest.raises(ValueError, match="Invalid remote execution id"):
        asyncio.run(_LoopbackSshTransport().call_async(operation, ["!"] if method == "status" else "!", *arguments))


def test_ssh_single_download_shares_archive_and_retains_publication_guards(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"stable result")
    destination = tmp_path / "result"

    class Target(_LoopbackSshTransport):
        async def call_async(self, operation, *args, **kwargs):
            from kkrunner.files.queries import query_files
            assert operation.resolve() is not query_files
            return await super().call_async(operation, *args, **kwargs)

    transport = Target(compression=None)

    async def check():
        expected = hashlib.sha256(b"stable result").hexdigest()
        version = _download_one(transport, source, destination)
        assert version.digest == expected
        assert version.fingerprint is not None and version.is_current()
        assert destination.read_bytes() == b"stable result"
        destination.unlink()

        with pytest.raises(OSError, match="overwritten"):
            _download_one(transport, source, destination, expected_digest="wrong", overwrite=False)
        assert not destination.exists()

        version = _download_one(transport,
            source, destination, expected_digest=expected, overwrite=False,
        )
        assert version.digest == expected and version.is_current()
        destination.unlink()

        class FailedProducer(Target):
            def _stream_command(self, operation, **kwargs):
                command = super()._stream_command(operation, **kwargs)
                if operation.function.__name__ == "send_archive":
                    command = (*command[:2], command[2] + "\nraise SystemExit(7)\n", *command[3:])
                return command

        with pytest.raises(OSError, match="exit status 7"):
            _download_one(FailedProducer(compression=None),
                source, destination, expected_digest=expected, overwrite=False,
            )
        assert not destination.exists()
        assert not list(tmp_path.glob(".*.tmp"))

        class RewritingTarget(Target):
            async def _exchange_stream(self, producer, local, *, upload, payload=None):
                (_, name), = json.loads(payload)["kwargs"]["files"]
                assert name == destination.name
                receipt = await super()._exchange_stream(producer, local, upload=upload, payload=payload)
                staged, = tmp_path.glob(".result.*.tmp")
                staged.write_bytes(b"changed staged content")
                return receipt

        with pytest.raises(OSError, match="Staged file identity changed before publication"):
            _download_one(RewritingTarget(compression=None),
                source, destination, expected_digest=expected, overwrite=False,
            )
        assert not destination.exists()

        class RacingTarget(Target):
            async def _exchange_stream(self, producer, local, *, upload, payload=None):
                receipt = await super()._exchange_stream(producer, local, upload=upload, payload=payload)
                destination.write_bytes(b"another producer")
                return receipt

        with pytest.raises(FileExistsError):
            _download_one(RacingTarget(compression=None),
                source, destination, expected_digest=expected, overwrite=False,
            )
        assert destination.read_bytes() == b"another producer"
        assert not list(tmp_path.glob(".*.tmp"))

    asyncio.run(check())


def test_exact_ssh_download_allows_explicit_cross_directory_source_alias(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    target = tmp_path / "actual"
    target.write_bytes(b"payload")
    source = source_dir / "alias"
    source.symlink_to(target)
    result = tmp_path / "result"
    transport = _LoopbackSshTransport(compression=None)
    _download_one(transport, source, result)
    assert result.read_bytes() == b"payload"
    with pytest.raises(OSError):
        file_transport.get_files(transport, ("alias",), source_dir, tmp_path / "batch")
    assert not (tmp_path / "batch" / "alias").exists()
    confined = tmp_path / "confined"
    with pytest.raises(OSError):
        _download_one(transport, source, confined, source_directory=source_dir,
                                       overwrite=False)
    assert not confined.exists()

    inside = source_dir / "inside[*].dat"
    inside.write_bytes(b"inside")
    source.unlink()
    source.symlink_to(inside)
    version = _download_one(transport, source, confined, source_directory=source_dir,
                                             overwrite=False)
    assert version.is_current()
    assert confined.read_bytes() == b"inside"


def test_ssh_archive_pipe_returns_remote_receipt_after_input_eof():
    size = 3 * 1048576 + 17
    command = (sys.executable, "-c",
               f"import sys, json; data = sys.stdin.buffer.read(); "
               f"assert data == b'x' * {size}; json.dump(len(data), sys.stdout)")

    def local(*, stream):
        stream.write(b"x" * size)

    receipt = asyncio.run(asyncio.wait_for(
        _LoopbackSshTransport()._exchange_stream(command, local, upload=True), timeout=5,
    ))
    assert receipt == size


@pytest.mark.parametrize("names", [["extra"], ["result", "extra"], ["result", "result"], []])
@pytest.mark.parametrize("upload", [False, True])
def test_archive_receiver_rejects_unexpected_or_missing_members(tmp_path, names, upload):
    from kkrunner.files.transfer import send_archive, receive_archive, receive_and_publish_archive

    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    for name in ("result", "extra"):
        (source / name).write_bytes(b"new")
    transport = _LoopbackSshTransport(compression=None)
    from kkrunner.targets.contracts import Operation
    from kkrunner.targets.rpc import operation_payload

    producer = transport._stream_command(Operation.standalone(send_archive), input_stream=False)
    payload = operation_payload((str(source), ""), {"files": names}).encode() + b"\n"
    archive = subprocess.run(producer, input=payload, capture_output=True, check=True).stdout
    from io import BytesIO

    existing = destination / "result"
    existing.write_bytes(b"old")
    operation = receive_and_publish_archive if upload else receive_archive
    with pytest.raises(ValueError):
        operation(destination, stream=BytesIO(archive), names=["result"])
    assert existing.read_bytes() == b"old"
    assert list(destination.iterdir()) == [existing]


@pytest.mark.parametrize("batch", [False, True])
def test_ssh_download_publication_waits_for_producer_success(tmp_path, batch):
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    names = ("first", "second") if batch else ("first",)
    for name in names:
        (source / name).write_bytes(b"new")
        (destination / name).write_bytes(b"old")

    class FailedProducer(_LoopbackSshTransport):
        def _stream_command(self, operation, **kwargs):
            command = super()._stream_command(operation, **kwargs)
            if operation.function.__name__ == "send_archive":
                command = (*command[:2], command[2] + "\nraise SystemExit(7)\n", *command[3:])
            return command

    def download(target):
        if batch:
            return file_transport.get_files(target, names, source, destination)
        return {str(destination / names[0]): _download_one(target,
            source / names[0], destination / names[0],
        )}

    with pytest.raises(OSError, match="exit status 7"):
        download(FailedProducer(compression=None))
    assert {path.name: path.read_bytes() for path in destination.iterdir()} == {
        name: b"old" for name in names
    }
    received = download(_LoopbackSshTransport(compression=None))
    assert set(received) == {str(destination / name) for name in names}
    assert all(version.is_current() for version in received.values())
    assert {path.name: path.read_bytes() for path in destination.iterdir()} == {
        name: b"new" for name in names
    }


def test_download_publication_runs_on_caller_thread(tmp_path, monkeypatch):
    from threading import get_ident
    from kkrunner.support.client_loop import run_on_client_loop_sync

    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    (source / "file").write_bytes(b"payload")
    caller = get_ident()
    seen = []
    publish = file_transport.publish_archive

    def observe(receipts, **kwargs):
        assert get_ident() == caller
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        seen.append(True)
        # Another operation on the client loop is still possible while
        # publishing to the local filesystem.
        async def ping():
            return get_ident()
        assert run_on_client_loop_sync(ping) != caller
        return publish(receipts, **kwargs)

    monkeypatch.setattr(file_transport, "publish_archive", observe)
    versions = file_transport.get_files(_LoopbackSshTransport(compression=None),
                                        ["file"], source, destination)
    assert seen == [True]
    assert versions[str(destination / "file")].is_current()


@pytest.mark.parametrize("upload", [False, True])
def test_ssh_archive_only_compiles_remote_function(tmp_path, upload):
    from kkrunner.files.transfer import send_archive, receive_and_publish_archive

    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    (source / "file").write_bytes(b"payload")
    compiled = []

    class Target(_LoopbackSshTransport):
        def _stream_command(self, operation, **kwargs):
            compiled.append(operation.function)
            return super()._stream_command(operation, **kwargs)

    target = Target(compression=None)
    assert not hasattr(target, "put_file")
    assert not hasattr(file_transport, "put_file")
    assert not hasattr(target, "get_file")
    assert not hasattr(file_transport, "get_file")
    assert not hasattr(target, "put_files")
    assert not hasattr(target, "get_files")
    operation = file_transport.put_files if upload else file_transport.get_files
    operation(target, ["file"], source, destination)
    assert compiled == [receive_and_publish_archive if upload else send_archive]
    assert (destination / "file").read_bytes() == b"payload"


def test_archive_receive_and_publish_are_separate_operations(tmp_path):
    from io import BytesIO
    from kkrunner.files.fingerprints import stat_identity
    from kkrunner.files.transfer import send_archive, receive_archive, publish_archive, discard_archive

    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    (source / "file").write_bytes(b"payload")
    archive = BytesIO()
    send_archive(source, files=(("file", "result"),), stream=archive)
    archive.seek(0)
    result = destination / "result"
    result.write_bytes(b"old")

    receipts = receive_archive(destination, stream=archive, names=["result"])
    temporary, path, fingerprint, digest = receipts["result"]
    assert path == result
    assert result.read_bytes() == b"old"
    assert temporary.read_bytes() == b"payload"
    assert digest == hashlib.sha256(b"payload").hexdigest()
    assert fingerprint == stat_identity(temporary.stat())
    with pytest.raises(OSError, match="overwritten"):
        publish_archive(receipts, conditions={"result": (True, "wrong")})
    assert not receipts
    assert result.read_bytes() == b"old"
    assert list(destination.iterdir()) == [result]

    archive.seek(0)
    receipts = receive_archive(destination, stream=archive, names=["result"])
    assert publish_archive(receipts, conditions={"result": (True, digest)}) is receipts
    assert receipts == {"result": (None, result, stat_identity(result.stat()), digest)}
    discard_archive(receipts)
    assert receipts == {"result": (None, result, stat_identity(result.stat()), digest)}
    assert result.read_bytes() == b"payload"
    assert list(destination.iterdir()) == [result]

    archive.seek(0)
    receipts = receive_archive(destination, stream=archive, names=["result"])
    discard_archive(receipts)
    assert not receipts
    assert result.read_bytes() == b"payload"
    assert list(destination.iterdir()) == [result]


@pytest.mark.parametrize("reply", [{}, {"file": "bad digest"},
                                  {"file": ["0" * 64, []]}])
def test_ssh_upload_rejects_invalid_digest_receipt(tmp_path, reply):
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    (source / "file").write_bytes(b"payload")

    class Target(_LoopbackSshTransport):
        async def _exchange_stream(self, *args, **kwargs):
            return reply

    with pytest.raises(OSError, match="file transfer"):
        file_transport.put_files(Target(compression=None), ("file",), source, destination)


def test_stream_rpc_is_not_an_archive_protocol():
    from kkrunner.support.decorators import portable
    from kkrunner.targets.contracts import Operation

    @portable
    def read_stream(prefix, *, stream):
        print("diagnostic")
        return prefix + stream.read().decode("utf-8")

    @portable
    def write_stream(value, *, stream):
        print("diagnostic")
        stream.write(value.encode("utf-8"))

    target = _LoopbackSshTransport(compression=None)

    def produce(*, stream):
        stream.write(b"arbitrary data")

    def consume(*, stream):
        return stream.read()

    async def check():
        prefix = "x" * 300000 + "\\nž"
        assert await target.call_stream(Operation.standalone(read_stream), prefix,
                                        stream_from=produce) == prefix + "arbitrary data"
        assert await target.call_stream(Operation.standalone(write_stream), prefix,
                                        stream_to=consume) == prefix.encode("utf-8")
    asyncio.run(check())


def test_ssh_download_maps_one_source_to_multiple_destinations(tmp_path):
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    (source / "file").write_bytes(b"payload")

    class Target(_LoopbackSshTransport):
        async def call_stream(self, operation, *args, stream_to=None, **kwargs):
            assert kwargs["files"] == (("file", "first"), ("file", "nested/second"))
            return await super().call_stream(operation, *args, stream_to=stream_to, **kwargs)

    versions = file_transport.get_files(Target(compression=None),
        (("file", "first"), ("file", "nested/second")), source, destination,
    )
    assert list(versions) == [str(destination / "first"), str(destination / "nested/second")]
    for version in versions.values():
        assert version.digest == hashlib.sha256(b"payload").hexdigest()
        assert version.is_current()
        assert version.path.read_bytes() == b"payload"


@pytest.mark.parametrize("failure", ["publication", "archive"])
def test_ssh_download_reports_only_committed_publications(tmp_path, monkeypatch, failure):
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    names = ("first", "second", "third")
    for name in names:
        (source / name).write_bytes(b"new")
        (destination / name).write_bytes(b"old")
    if failure == "archive":
        (source / "second").unlink()
    else:
        replace = os.replace

        def fail_second(staged, final):
            if Path(final) == destination / "second":
                raise OSError("second publication failed")
            return replace(staged, final)

        monkeypatch.setattr(os, "replace", fail_second)
    published = {}
    with pytest.raises(OSError):
        file_transport.get_files(_LoopbackSshTransport(compression=None),
            names, source, destination, results=published,
        )
    # The complete archive is checked before any stage is published.
    # Publication preserves reverse order and stops at the first failure.
    expected = () if failure == "archive" else ("third",)
    assert set(published) == {str(destination / name) for name in expected}
    assert all(version.is_current() for version in published.values())
    assert {name: (destination / name).read_bytes() for name in names} == {
        name: b"new" if name in expected else b"old" for name in names
    }
    assert not list(destination.glob(".*.tmp"))


@pytest.mark.parametrize("batch", [False, True])
def test_ssh_metadata_only_download_does_not_hash_contents(tmp_path, monkeypatch, batch):
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    (source / "file").write_bytes(b"payload")

    def unexpected_hash(*args, **kwargs):
        pytest.fail("A metadata-only download must not compute SHA-256")

    monkeypatch.setattr(hashlib, "sha256", unexpected_hash)
    transport = _LoopbackSshTransport(compression=None)
    if batch:
        versions = file_transport.get_files(transport,
            (("file", "first"), ("file", "second")), source, destination, digest=False,
        )
    else:
        version = _download_one(transport, source / "file", destination / "first", digest=False)
        versions = {str(version.path): version}
    assert len(versions) == (2 if batch else 1)
    for version in versions.values():
        assert version.digest is None
        assert version.is_current()
        assert version.path.read_bytes() == b"payload"


def test_ssh_verified_download_cannot_disable_digest(tmp_path):
    with pytest.raises(ValueError, match="Expected digest requires"):
        _download_one(_LoopbackSshTransport(),
            tmp_path / "source", tmp_path / "destination",
            expected_digest="0" * 64, digest=False,
        )


@pytest.mark.parametrize("selection", [False, True, "subset"])
def test_upload_hashes_only_requested_destinations(tmp_path, selection):
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    (source / "file").write_bytes(b"payload")

    class Target(_LoopbackSshTransport):
        async def call_stream(self, operation, *args, **kwargs):
            from kkrunner.files.transfer import receive_and_publish_archive
            if operation.resolve() is receive_and_publish_archive:
                assert kwargs["digest"] == (
                    ["second"] if selection == "subset" else True if selection else []
                )
            return await super().call_stream(operation, *args, **kwargs)

    requested = [destination / "second"] if selection == "subset" else selection
    result = file_transport.put_files(Target(compression=None),
        (("file", "first"), ("file", "second")), source, destination, digest=requested,
    )
    expected = hashlib.sha256(b"payload").hexdigest()
    assert result == {
        str(destination / "first"): expected if selection is True else None,
        str(destination / "second"): expected if selection else None,
    }
    assert (destination / "first").read_bytes() == (destination / "second").read_bytes() == b"payload"


def test_archive_receiver_does_not_hash_unselected_uploads(tmp_path, monkeypatch):
    from io import BytesIO
    from kkrunner.files.transfer import send_archive, receive_and_publish_archive

    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    (source / "file").write_bytes(b"payload")
    archive = BytesIO()
    send_archive(source, files=(("file", "first"), ("file", "second")), stream=archive)
    archive.seek(0)
    original = hashlib.sha256
    hashes = []

    def observe(*args, **kwargs):
        hashes.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(hashlib, "sha256", observe)
    result = receive_and_publish_archive(destination, stream=archive, names=["first", "second"], digest=["second"])
    assert result == {"first": None, "second": original(b"payload").hexdigest()}
    assert hashes == [True]


def test_policy_loopback_uses_production_archive_operations(tmp_path, monkeypatch):
    from .transfer_helpers import LoopbackFileTransfer
    from kkrunner.files.transfer import send_archive, receive_and_publish_archive

    source, remote, destination = (tmp_path / name for name in ("source", "remote", "destination"))
    source.mkdir()
    (source / "file").write_bytes(b"payload")
    (source / "second").write_bytes(b"other payload")
    observed = []
    original = LoopbackFileTransfer.call_stream

    async def call_stream(self, operation, *args, **kwargs):
        observed.append(operation.resolve())
        return await original(self, operation, *args, **kwargs)

    monkeypatch.setattr(LoopbackFileTransfer, "call_stream", call_stream)
    target = LoopbackFileTransfer()

    def check():
        from kkrunner.files import transport

        def unexpected(*args, **kwargs):
            pytest.fail("A plain loopback must use the real batch boundary")

        monkeypatch.setattr(LoopbackFileTransfer, "put_files", unexpected)
        monkeypatch.setattr(LoopbackFileTransfer, "get_files", unexpected)
        names = ("file", "second")
        uploaded = transport.put_files(target, names, source, remote)
        assert uploaded == {
            str(remote / name): hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in names
        }
        downloaded = transport.get_files(target, names, remote, destination)
        for name in names:
            version = downloaded[str(destination / name)]
            assert version.digest == uploaded[str(remote / name)]
            assert version.is_current()
            assert version.path.read_bytes() == (source / name).read_bytes()
        with pytest.raises(FileNotFoundError):
            transport.get_files(target, ("missing",), remote, destination)

    check()
    assert observed == [receive_and_publish_archive, send_archive, send_archive]


@pytest.mark.parametrize("failure", ["digest", "exists"])
def test_archive_publication_conditions_apply_to_individual_members(tmp_path, failure):
    from io import BytesIO
    from kkrunner.files.transfer import send_archive, receive_archive, publish_archive

    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    (source / "blocked").write_bytes(b"first")
    (source / "accepted").write_bytes(b"second")
    (destination / "accepted").write_bytes(b"old")
    blocked = destination / "blocked"
    if failure == "exists":
        blocked.write_bytes(b"keep")
    archive = BytesIO()
    send_archive(source, stream=archive, files=["blocked", "accepted"])
    archive.seek(0)
    receipts = receive_archive(destination, stream=archive, names=["blocked", "accepted"])
    conditions = {
        "blocked": (False, "wrong" if failure == "digest" else file_digest(source / "blocked")),
        "accepted": (True, file_digest(source / "accepted")),
    }
    with pytest.raises(OSError if failure == "digest" else FileExistsError):
        publish_archive(receipts, conditions=conditions)
    assert set(receipts) == {"accepted"}
    assert receipts["accepted"][0] is None
    assert (destination / "accepted").read_bytes() == b"second"
    if failure == "exists":
        assert blocked.read_bytes() == b"keep"
    else:
        assert not blocked.exists()
    assert not list(destination.glob(".*.tmp"))


@pytest.mark.parametrize("compression", ["", "gz"])
def test_archive_reports_member_failures_without_blocking_other_publications(tmp_path, compression):
    from io import BytesIO
    from kkrunner.files.transfer import send_archive, receive_archive, publish_archive

    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    (source / "valid").write_bytes(b"valid")
    (source / "changed").write_bytes(b"new")
    (source / "collision").write_bytes(b"historical")
    (destination / "collision").write_bytes(b"keep")
    names = ["valid", "missing", "changed", "collision"]
    archive = BytesIO()
    send_archive(source, compression, stream=archive, files=names, allow_member_errors=True)
    archive.seek(0)
    receipts = receive_archive(destination, compression, stream=archive, names=names, best_effort=True)
    assert isinstance(receipts["missing"], str)
    assert not (destination / "valid").exists()
    assert publish_archive(receipts, conditions={
        "valid": (False, file_digest(source / "valid")),
        "missing": (False, "missing"),
        "changed": (False, "old"),
        "collision": (False, file_digest(source / "collision")),
    }, best_effort=True) is receipts
    assert receipts["valid"][0] is None
    assert {name for name, value in receipts.items() if isinstance(value, str)} == {
        "missing", "changed", "collision",
    }
    assert "overwritten" in receipts["changed"]
    assert (destination / "valid").read_bytes() == b"valid"
    assert (destination / "collision").read_bytes() == b"keep"
    assert not (destination / "changed").exists()
    assert not list(destination.glob(".*.tmp"))


def test_archive_member_failures_are_not_reported_from_invalid_archive(tmp_path):
    from io import BytesIO
    from kkrunner.files.transfer import send_archive, receive_archive

    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    (source / "valid").write_bytes(b"valid")
    archive = BytesIO()
    send_archive(source, stream=archive, files=["valid", "missing"], allow_member_errors=True)
    with pytest.raises(ValueError):
        receive_archive(destination, stream=BytesIO(archive.getvalue() + b"x"),
                        names=["valid", "missing"], best_effort=True)
    assert not list(destination.iterdir())


def test_get_files_batches_independently_verified_destinations(tmp_path):
    from .transfer_helpers import LoopbackFileTransfer
    from kkrunner.files.transfer import send_archive

    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    (source / "good").write_text("good")
    (source / "changed").write_text("new")
    operations = []

    class Target(LoopbackFileTransfer):
        async def call_stream(self, operation, *args, **kwargs):
            operations.append(operation.resolve())
            return await super().call_stream(operation, *args, **kwargs)

    good = destination / "nested" / "good"
    changed = destination / "changed"
    missing = destination / "missing"
    results = {}
    returned = file_transport.get_files(
        Target(), [("good", good), ("changed", changed), ("missing", missing)],
        source, destination, conditions={
            good: (False, file_digest(source / "good")),
            changed: (False, "old"),
            missing: (False, None),
        }, results=results, best_effort=True,
    )
    assert operations == [send_archive]
    assert returned is results
    assert list(results) == [str(good), str(changed), str(missing)]
    assert results[str(good)].is_current()
    assert "overwritten" in results[str(changed)]
    assert "not retrieved" in results[str(missing)]
    assert good.read_text() == "good"
    assert not changed.exists() and not missing.exists()


@pytest.mark.parametrize("compression", ["", "gz"])
@pytest.mark.parametrize("error_at", ["mkdir", "write", "metadata"])
@pytest.mark.parametrize("best_effort", [False, True])
def test_local_staging_failure_is_independent_only_in_best_effort_mode(
        tmp_path, monkeypatch, compression, error_at, best_effort):
    from io import BytesIO
    from kkrunner.files.transfer import send_archive, receive_archive, publish_archive

    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    (source / "bad").write_bytes(b"x" * (2 * 1024 * 1024))
    (source / "good").write_text("good")
    if error_at == "mkdir":
        (destination / "blocked").write_text("not a directory")
    elif error_at == "write":
        from contextlib import contextmanager

        open_file = Path.open

        class FailingWriter:
            def write(self, data):
                raise OSError("cannot write staged file")

        @contextmanager
        def fail_write(path, mode="r", *args, **kwargs):
            with open_file(path, mode, *args, **kwargs) as output:
                yield FailingWriter() if mode == "xb" and path.name.startswith(".bad.") else output

        monkeypatch.setattr(Path, "open", fail_write)
    else:
        chmod = os.chmod

        def fail_chmod(path, mode):
            if Path(path).name.startswith(".bad."):
                raise PermissionError("cannot set staged mode")
            return chmod(path, mode)

        monkeypatch.setattr(os, "chmod", fail_chmod)

    archive = BytesIO()
    names = ["blocked/bad", "good"]
    send_archive(source, compression, stream=archive,
                 files=[("bad", names[0]), ("good", names[1])])
    archive.seek(0)
    if not best_effort:
        with pytest.raises(OSError):
            receive_archive(destination, compression, stream=archive, names=names)
    else:
        receipts = receive_archive(destination, compression, stream=archive,
                                   names=names, best_effort=True)
        assert isinstance(receipts["blocked/bad"], str)
        assert not (destination / "good").exists()
        assert publish_archive(receipts, best_effort=True) is receipts
        assert receipts["good"][0] is None
        assert (destination / "good").read_text() == "good"
    assert not list(destination.rglob(".*.tmp"))
    assert not (destination / "blocked" / "bad").exists()


def test_local_staging_failure_does_not_hide_invalid_archive(tmp_path):
    from io import BytesIO
    from kkrunner.files.transfer import send_archive, receive_archive

    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    (source / "bad").write_bytes(b"x" * 32768)
    (source / "good").write_bytes(b"good")
    (destination / "blocked").write_text("keep")
    archive = BytesIO()
    send_archive(source, stream=archive,
                 files=[("bad", "blocked/bad"), ("good", "good")])
    with pytest.raises(ValueError):
        receive_archive(destination, stream=BytesIO(archive.getvalue() + b"x"),
                        names=["blocked/bad", "good"], best_effort=True)
    assert list(destination.iterdir()) == [destination / "blocked"]


def test_archive_read_error_is_not_a_member_staging_failure(tmp_path):
    from io import BytesIO
    from kkrunner.files.transfer import send_archive, receive_archive

    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    (source / "file").write_bytes(b"x" * (2 * 1024 * 1024))
    archive = BytesIO()
    send_archive(source, stream=archive, files=["file"])

    class BrokenStream(BytesIO):
        def read(self, size=-1):
            if self.tell() >= 10240:
                raise OSError("archive stream broken")
            return super().read(size)

    with pytest.raises(OSError, match="archive stream broken"):
        receive_archive(destination, stream=BrokenStream(archive.getvalue()),
                        names=["file"], best_effort=True)
    assert not list(destination.iterdir())


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX FIFOs")
@pytest.mark.parametrize("operation", ["archive", "snapshot"])
def test_file_read_rejects_fifo_substituted_after_stat(tmp_path, monkeypatch, operation):
    from io import BytesIO
    from kkrunner.files.snapshots import stream_snapshot
    from kkrunner.files.transfer import send_archive

    path = tmp_path / "source"
    path.write_bytes(b"regular")
    original_open = os.open

    def replace_before_open(name, flags, *args, **kwargs):
        if os.fsdecode(name) == str(path):
            assert flags & os.O_NONBLOCK
            path.unlink()
            os.mkfifo(path)
        return original_open(name, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", replace_before_open)
    with pytest.raises(ValueError, match="not a regular file"):
        if operation == "archive":
            send_archive(tmp_path, stream=BytesIO(), files=["source"])
        else:
            stream_snapshot(path, stream=BytesIO())


@pytest.mark.parametrize("selection", ["relative", "absolute", "scalar", "mapping"])
def test_digest_selection_normalizes_exact_destination_names(tmp_path, selection):
    from .transfer_helpers import LoopbackFileTransfer

    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    (source / "file").write_bytes(b"payload")
    selected = destination / "nested" / "renamed"
    digest = {
        "relative": ["nested/renamed"],
        "absolute": [selected],
        "scalar": selected,
        "mapping": {selected: None},
    }[selection]
    results = file_transport.get_files(
        LoopbackFileTransfer(), [("file", "other"), ("file", selected)],
        source, destination, digest=digest,
        conditions={selected: (False, hashlib.sha256(b"payload").hexdigest())},
    )
    assert results[str(selected)].digest == hashlib.sha256(b"payload").hexdigest()
    assert results[str(destination / "other")].digest is None


@pytest.mark.parametrize("option", ["digest", "conditions"])
@pytest.mark.parametrize("path", ["../outside", "unknown"])
def test_transfer_selection_rejects_unknown_destinations_before_rpc(tmp_path, option, path):
    from .transfer_helpers import LoopbackFileTransfer

    class Target(LoopbackFileTransfer):
        async def call_stream(self, *args, **kwargs):
            pytest.fail("Invalid destination selection must not start a transfer")

    options = {option: [path] if option == "digest" else {path: (False, None)}}
    with pytest.raises(ValueError):
        file_transport.get_files(
            Target(), ["file"], tmp_path / "source", tmp_path / "destination", **options,
        )


def test_archive_sender_reuses_opened_file_metadata(tmp_path, monkeypatch):
    from io import BytesIO
    import stat
    import tarfile
    from kkrunner.files.transfer import send_archive, receive_and_publish_archive

    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    path = source / "file"
    path.write_bytes(b"content")
    path.chmod(0o640)
    timestamp = 1700000000123456789
    os.utime(path, ns=(timestamp, timestamp))
    original = path.stat()
    name = "nested/" + "ž" * 60 + ".dat"

    def unexpected(*args, **kwargs):
        pytest.fail("Archive metadata must reuse the opened descriptor stat")

    monkeypatch.setattr(tarfile.TarFile, "gettarinfo", unexpected)
    archive = BytesIO()
    send_archive(source, stream=archive, files=[("file", name)])
    archive.seek(0)
    with tarfile.open(fileobj=archive, mode="r:") as contents:
        member = contents.next()
        assert member.name == name
        assert member.isreg()
        assert member.size == original.st_size
        assert member.mode == stat.S_IMODE(original.st_mode)
        assert member.pax_headers["kkrunner.mtime_ns"] == str(original.st_mtime_ns)
        assert not member.uname and not member.gname
    archive.seek(0)
    assert receive_and_publish_archive(destination, stream=archive, names=[name]) == {
        name: hashlib.sha256(b"content").hexdigest(),
    }
    received = destination / name
    assert received.read_bytes() == b"content"
    assert received.stat().st_mtime_ns == original.st_mtime_ns
    assert stat.S_IMODE(received.stat().st_mode) == stat.S_IMODE(original.st_mode)
