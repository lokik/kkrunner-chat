"""Tests for command/file targets."""

from kkrunner.runs.records import RunRecord
from tests._helpers import ordinary_outputs
import asyncio
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ._helpers import save_snapshot

from kkrunner import RunFileState
from kkrunner.files.versions import FileVersion, file_digest
from kkrunner.files.transport import query_target_files
from kkrunner.files import transport as file_transport, OutputFiles
from kkrunner.targets import LocalTarget, SshTarget


def _download_one(target, source, destination, *, source_directory=None,
                        overwrite=True, expected_digest=None, **options):
    """Exercise a one-member batch and return its sole version."""
    source, destination = Path(source), Path(destination)
    root = Path(source.anchor) if source_directory is None else source_directory
    versions = file_transport.get_files(
        target, [(source, destination.name)], root, destination.parent,
        overwrite=overwrite, expected_digests={destination.name: expected_digest} if expected_digest is not None else None, **options,
    )
    version, = versions.values()
    return version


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
            from kkrunner.files.queries import discover_members
            from kkrunner.targets.contracts import Operation

            args = [(pattern, "pattern")]
            local = discover_members(args, root=tmp_path)
            remote = _LoopbackSshTransport().call(Operation.standalone(discover_members), args, root=str(tmp_path))
            remote = [list(map(tuple, group)) for group in remote]
            assert remote == local

    check()


def test_strict_transfer_refuses_wildcard_symlink_outside_source_root(tmp_path):
    import pytest

    from kkrunner.files.queries import discover_members

    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "sensitive.dat"
    target.write_text("protected")
    alias = root / "alias.dat"
    alias.symlink_to(target)
    with pytest.raises(ValueError, match="outside source root"):
        discover_members([(str(root / "*.dat"), "pattern")], root=root)
    assert target.read_text() == "protected"


class _LoopbackSshTransport(SshTarget):
    """Exercise the real SSH transfer implementation without an SSH server."""

    def __init__(self, *, compression="auto"):
        super().__init__("local-test", compression=compression, python_command=(sys.executable,))

    def _command(self, argv, cwd=None):
        assert cwd is None
        return tuple((os.fspath(part) for part in argv))


@pytest.mark.parametrize("factory", [LocalTarget, _LoopbackSshTransport])
def test_snapshot_returns_bytes_or_publishes_to_destination(tmp_path, factory):
    source = tmp_path / "source with spaces"
    destination = tmp_path / "snapshot"
    payload = b"first\x00line\n" * 100000
    source.write_bytes(payload)
    destination.write_bytes(b"old snapshot")
    transport = factory()
    assert transport.supports_file_transfer is (factory is not LocalTarget)
    assert file_transport.snapshot_file(transport, source) == payload
    assert file_transport.snapshot_file(transport, source, destination=destination) == destination
    assert destination.read_bytes() == payload
    assert source.read_bytes() == payload
    assert not tuple(tmp_path.glob(".snapshot.*.tmp"))


@pytest.mark.parametrize("upload, failure", [
    (True, None), (False, None),
    (True, "remote"), (False, "remote"), (False, "remote_after_eof"),
    (False, "local_io"), (False, "local_parser"), (False, "interrupt"),
])
def test_binary_exchange_preserves_primary_outcome_and_reaps_process(tmp_path, upload, failure):
    import tarfile
    from threading import get_ident

    marker = tmp_path / "pid"
    size = 3 * 1048576 + 17
    caller = get_ident()
    program = f"import os,sys,time,json; open({str(marker)!r},'w').write(str(os.getpid())); "
    if failure == "remote_after_eof":
        program += "os.close(1); time.sleep(1.2); sys.stderr.write('remote failed'); sys.exit(7)"
    elif failure in ("local_io", "local_parser", "interrupt"):
        program += "os.write(1,b'x'); time.sleep(30)"
    else:
        program += "sys.stderr.buffer.write(b'e' * 262144); sys.stderr.buffer.flush(); "
        program += (
            f"data=sys.stdin.buffer.read(); assert data == b'x'*{size}; json.dump(len(data),sys.stdout); "
            if upload else f"sys.stdout.buffer.write(b'x'*{size}); "
        )
        if failure == "remote":
            program += "sys.stderr.write('remote failed'); sys.exit(7)"
    command = (sys.executable, "-c", program)

    def local(*, stream):
        assert get_ident() == caller
        if upload:
            stream.write(b"x" * size)
        elif failure == "remote_after_eof":
            assert stream.read() == b""
            raise EOFError("truncated archive")
        elif failure in ("local_io", "local_parser", "interrupt"):
            assert stream.read(1) == b"x"
            if failure == "interrupt":
                raise KeyboardInterrupt
            if failure == "local_parser":
                raise tarfile.ReadError("invalid archive header")
            raise OSError("destination full")
        else:
            assert stream.read() == b"x" * size
            return size

    target = _LoopbackSshTransport()
    if failure in ("remote", "remote_after_eof"):
        with pytest.raises(subprocess.CalledProcessError) as error:
            target._exchange_stream(command, local, upload=upload)
        assert error.value.returncode == 7
        assert b"remote failed" in error.value.stderr
    elif failure == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            target._exchange_stream(command, local, upload=upload)
    elif failure:
        with pytest.raises(OSError, match="destination full" if failure == "local_io" else "invalid archive header"):
            target._exchange_stream(command, local, upload=upload)
    else:
        assert target._exchange_stream(command, local, upload=upload) == size
    if os.name == "posix":
        with pytest.raises(ProcessLookupError):
            os.kill(int(marker.read_text()), 0)


async def _wait_for_command_pid(path):
    for _ in range(500):
        if path.exists():
            contents = path.read_text().strip()
            if contents:
                return int(contents)
        await asyncio.sleep(0.01)
    raise AssertionError("Subprocess never reported its PID")


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX shell and PID semantics")
@pytest.mark.parametrize("method", ["download", "snapshot_file"])
@pytest.mark.parametrize("failure", ["interrupt", "remote"])
def test_failed_download_preserves_destination_and_retires_transport(tmp_path, method, failure, monkeypatch):
    from kkrunner.targets.implementations.ssh.target import _StreamPipeReader

    marker = tmp_path / "download.pid"
    source, destination = tmp_path / "source", tmp_path / "downloaded"
    source.write_bytes(b"source bytes")
    destination.write_bytes(b"old destination")
    program = f"import os,sys,time; open({str(marker)!r},'w').write(str(os.getpid())); "
    program += "time.sleep(30)" if failure == "interrupt" else "sys.stderr.write('download failed'); sys.exit(17)"

    class FailedDownload(_LoopbackSshTransport):
        def _stream_command(self, operation, **kwargs):
            return (sys.executable, "-c", program)

    if failure == "interrupt":
        def interrupt(*args):
            asyncio.run(_wait_for_command_pid(marker))
            raise KeyboardInterrupt
        monkeypatch.setattr(_StreamPipeReader, "readinto", interrupt)
        monkeypatch.setattr(_StreamPipeReader, "readall", interrupt)

    target = FailedDownload(compression=None)
    def download():
        if method == "download":
            return _download_one(target, source, destination)
        return file_transport.snapshot_file(target, source, destination=destination)

    if failure == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            download()
    else:
        with pytest.raises(OSError, match="exit status 17.*download failed") as error:
            download()
        assert isinstance(error.value.__cause__, subprocess.CalledProcessError)
    assert destination.read_bytes() == b"old destination"
    assert not tuple(tmp_path.glob(".downloaded.*.tmp"))
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)


@pytest.mark.parametrize("digest", [False, True])
@pytest.mark.parametrize("status", ("ok", "missing", "error"))
def test_ssh_file_queries_distinguish_absence_and_errors(digest, status, monkeypatch):
    calls = []
    path = "folder name/result.out"
    item = {"path": path, "status": status}
    if status == "ok":
        import stat
        item.update(fingerprint=[1, 2, stat.S_IFREG | 0o644, 10,
                                              1729000000250000000, 1729000000250000000])
        if digest:
            item["digest"] = "1234abcd"
    elif status == "error":
        item["error"] = {"errno": 13, "message": "permission denied"}

    def run(argv, *, input=None, check=True, capture_output=False, timeout=None):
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
        expected = dict(item)
        if status == "ok":
            from kkrunner.files import FileFingerprint
            expected["fingerprint"] = FileFingerprint(*item["fingerprint"])
        assert query() == [expected]
    assert len(calls) == 1
    command, payload, checked = calls[0]
    assert command[:2] == (sys.executable, "-c")
    from kkrunner.files.queries import query_files
    from kkrunner.targets.implementations.ssh.source import portable_bundle
    symbol, _ = portable_bundle(query_files)
    assert f"def {symbol}(" in command[2]
    assert payload == {
        "args": [[path]],
        "kwargs": {"digest": digest},
    }
    assert checked is True

def test_ssh_file_query_reports_transport_io_failure():
    class Failed(SshTarget):
        def _command(self, argv, cwd=None):
            return (sys.executable, "-c", "import sys; sys.stderr.write('connection failed'); sys.exit(255)")

    with pytest.raises(OSError, match="exit status 255.*connection failed") as error:
        query_target_files(Failed("host"), "/root/file.dat")
    assert isinstance(error.value.__cause__, subprocess.CalledProcessError)


@pytest.mark.parametrize("compression", (None, "auto", "gz", "bz2", "xz", "zstd", "in_process"))
def test_archive_roundtrip_exact_members_preserves_content_and_metadata(tmp_path, compression, monkeypatch):
    from kkrunner.files.transfer import archive_compressions
    from .transfer_helpers import LoopbackFileTransfer
    import stat

    if compression not in (None, "auto", "in_process") and compression not in archive_compressions():
        pytest.skip(f"{compression} unavailable in this Python")
    target = LoopbackFileTransfer() if compression == "in_process" else _LoopbackSshTransport(compression=compression)
    source, remote, returned = (tmp_path / name for name in ("upload source", "remote target", "download destination"))
    source.mkdir()
    original = source / "literal[1].dat"
    original.write_bytes(b"content")
    (source / "literal1.dat").write_bytes(b"not selected")
    (source / "second.dat").write_bytes(b"other content")
    (source / "alias").symlink_to(original)
    timestamp = 1729000000123456789
    os.utime(original, ns=(timestamp, timestamp))
    original.chmod(0o640)
    long_name = "nested/" + "ž" * 60 + ".dat"
    upload = [("literal[1].dat", "literal[1].dat"), ("alias", long_name), "second.dat"]
    download = [("literal[1].dat", "first"), (long_name, "nested/back.dat"),
                (long_name, "copy"), "second.dat"]

    if compression == "in_process":
        import tarfile
        monkeypatch.setattr(tarfile.TarFile, "gettarinfo", lambda *a, **k: pytest.fail("Reuse opened descriptor metadata"))
    sent = file_transport.put_files(target, upload, source, remote)
    assert set(sent) == {str(remote / name) for name in ("literal[1].dat", long_name, "second.dat")}
    assert not (remote / "literal1.dat").exists()
    assert not (remote / long_name).is_symlink()
    from threading import get_ident
    caller = get_ident()
    receive, publish = file_transport.receive_archive, file_transport.publish_archive
    def in_caller(function):
        def invoke(*args, **kwargs):
            assert get_ident() == caller
            return function(*args, **kwargs)
        return invoke
    monkeypatch.setattr("kkrunner.support.client_loop._client_loop", lambda: pytest.fail("Transfer started client loop"))
    monkeypatch.setattr(file_transport, "receive_archive", in_caller(receive))
    monkeypatch.setattr(file_transport, "publish_archive", in_caller(publish))
    versions = file_transport.get_files(target, download, remote, returned)
    expected = {"first": b"content", "nested/back.dat": b"content", "copy": b"content",
                "second.dat": b"other content"}
    assert set(versions) == {str(returned / name) for name in expected}
    for name, data in expected.items():
        path = returned / name
        assert path.read_bytes() == data
        assert versions[str(path)].digest == hashlib.sha256(data).hexdigest()
        assert versions[str(path)].is_current(path)
        if name != "second.dat":
            assert path.stat().st_mtime_ns == timestamp
            assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert sent == {str(remote / name): hashlib.sha256(data).hexdigest()
                    for name, data in (("literal[1].dat", b"content"), (long_name, b"content"),
                                       ("second.dat", b"other content"))}
    if compression == "in_process":
        with pytest.raises(FileNotFoundError):
            file_transport.get_files(target, ("missing",), remote, returned)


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


@pytest.mark.parametrize("factory", (LocalTarget, _LoopbackSshTransport))
@pytest.mark.parametrize("check, send_input, returncode", [
    (True, False, 0), (True, True, 0), (False, True, 7), (True, True, 7),
])
def test_transport_run_is_synchronous_and_preserves_completion(factory, check, send_input, returncode, monkeypatch):
    transport = factory()
    argv = (
        sys.executable,
        "-c",
        f"import sys; sys.stderr.buffer.write(b'e'*262144); sys.stderr.buffer.flush(); "
        f"sys.stdout.buffer.write(sys.stdin.buffer.read()); sys.exit({returncode})",
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec",
                        lambda *a, **k: pytest.fail("A synchronous command must not start an async process"))

    def execute():
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        return transport.run(argv, input=b"x" * 524288 if send_input else None, check=check)

    if check and returncode:
        with pytest.raises(subprocess.CalledProcessError) as error:
            execute()
        assert error.value.returncode == returncode
        assert error.value.cmd == argv
        assert error.value.output == (b"x" * 524288 if send_input else b"")
        assert error.value.stderr == b"e" * 262144
    else:
        result = execute()
        assert result.returncode == returncode
        assert result.args == argv
        assert result.stdout == (b"x" * 524288 if send_input else b"")
        assert result.stderr == b"e" * 262144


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


@pytest.mark.parametrize("case, existing", [
    ("modified", False), ("modified", True), ("missing_receipt", True),
    ("collision", False), ("success", False), ("success", True),
])
def test_staged_file_publication_checks_receipt_and_preserves_destination(tmp_path, case, existing):
    from types import SimpleNamespace
    from kkrunner.files.fingerprints import file_fingerprint
    from kkrunner.files.staging import staged_local_file

    destination = tmp_path / "result"
    if existing:
        destination.write_bytes(b"old")
    receipt = SimpleNamespace(fingerprint=None)
    def stage():
        with staged_local_file(destination, overwrite=existing, receipt=receipt) as temporary:
            temporary.write_bytes(b"new")
            if case != "missing_receipt":
                receipt.fingerprint = file_fingerprint(temporary)
            if case == "modified":
                temporary.write_bytes(b"modified")
            elif case == "collision":
                destination.write_bytes(b"concurrent")
    if case == "success":
        stage()
        assert destination.read_bytes() == b"new"
        assert receipt.fingerprint == file_fingerprint(destination)
    elif case == "collision":
        with pytest.raises(FileExistsError):
            stage()
        assert destination.read_bytes() == b"concurrent"
    else:
        with pytest.raises(OSError, match="Staged file identity changed before publication"):
            stage()
        assert destination.exists() is existing
        if existing:
            assert destination.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == ([destination] if destination.exists() else [])


def test_large_batch_manifest_is_not_passed_in_argv(tmp_path):
    source, remote = tmp_path / "source", tmp_path / "remote"
    transport = _LoopbackSshTransport()
    names = ["TAU/" + str(i).zfill(8) + "x" * 100 for i in range(3000)]
    names.append("TAU/žluťoučký.dat")
    renamed = ("TAU/zdroj.dat", "TAU/cíl.dat")
    calls = []

    def transfer(operation, *args, stream_from=None, stream_to=None, **kwargs):
        assert stream_to is None
        calls.append(operation)
        assert stream_from.keywords["files"] == {**dict(zip(names, names)), renamed[1]: renamed[0]}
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


@pytest.mark.parametrize("codec, local_supported", [("zstd", True), ("xz", False)])
def test_explicit_unsupported_compression_does_not_fall_back(monkeypatch, codec, local_supported):
    from kkrunner.files import transport as module

    def local_probe(candidates):
        assert candidates == (codec,)
        return [codec] if local_supported else []

    monkeypatch.setattr(module, "archive_compressions", local_probe)
    probes = []

    class Target(_LoopbackSshTransport):
        def call(self, operation, *args, **kwargs):
            assert local_supported, "No remote probe needed for unsupported local codec"
            assert operation.function is local_probe
            assert args == ([codec],)
            probes.append(codec)
            return []

    with pytest.raises(ValueError, match=f"{codec}.*not supported"):
        module.archive_compression(Target(compression=codec))
    assert probes == ([codec] if local_supported else [])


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


@pytest.mark.parametrize("compression, damage, route", [
    *((codec, damage, "rpc") for codec in ("", "gz", "bz2", "xz", "zst")
      for damage in ("truncated", "extra_member", "extra_data")),
    ("gz", "crc", "rpc"),
    *(("", damage, route) for route in ("receive", "upload")
      for damage in ("missing", "extra", "duplicate")),
    ("", "source_error_and_trailer", "best_effort"),
    ("", "destination_error_and_trailer", "best_effort"),
    ("", "read_error", "best_effort"),
])
def test_invalid_archive_never_publishes_even_independent_members(tmp_path, compression, damage, route):
    from io import BytesIO
    import tarfile
    from kkrunner.files.transfer import archive_compressions, send_archive, receive_archive, receive_and_publish_archive
    from kkrunner.targets.contracts import Operation
    from kkrunner.targets.rpc import operation_payload

    if compression and ("zstd" if compression == "zst" else compression) not in archive_compressions():
        pytest.skip(f"{compression} unavailable in this Python")
    source, destination = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    destination.mkdir()
    old = destination / "result"
    old.write_bytes(b"old")
    (source / "result").write_bytes(b"new" if damage != "read_error" else b"x" * (2 * 1024 * 1024))
    (source / "extra").write_bytes(b"extra")
    files, names = {"result": "result"}, ["result"]
    if damage == "missing":
        names.append("missing")
    elif damage == "extra":
        files["extra"] = "extra"
    elif damage == "source_error_and_trailer":
        files["missing"] = "missing"
        names.append("missing")
    elif damage == "destination_error_and_trailer":
        old_block = destination / "blocked"
        old_block.write_bytes(b"keep")
        files["blocked/extra"] = "extra"
        names.append("blocked/extra")
    initial = {p.name: p.read_bytes() for p in destination.iterdir()}
    archive = BytesIO()
    send_archive(source, stream=archive, files=files, allow_member_errors=route == "best_effort")
    data = archive.getvalue()
    if damage in ("extra_member", "duplicate"):
        altered = BytesIO()
        with (tarfile.open(fileobj=BytesIO(data), mode="r:") as original,
              tarfile.open(fileobj=altered, mode="w:", format=tarfile.PAX_FORMAT) as writer):
            for member in original:
                payload = original.extractfile(member).read()
                writer.addfile(member, BytesIO(payload))
                if damage == "duplicate" and member.name == "result":
                    writer.addfile(member, BytesIO(payload))
            if damage == "extra_member":
                writer.addfile(tarfile.TarInfo("unexpected"))
        data = altered.getvalue()
    elif damage in ("extra_data", "source_error_and_trailer", "destination_error_and_trailer"):
        data += b"not TAR padding"

    if compression == "gz":
        import gzip
        data = gzip.compress(data)
        if damage == "crc":
            data = bytearray(data)
            data[-8] ^= 1
            with pytest.raises(gzip.BadGzipFile):
                gzip.decompress(data)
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

    if route == "rpc":
        target = _LoopbackSshTransport(compression=None)
        command = target._stream_command(Operation.standalone(receive_and_publish_archive), input_stream=True)
        payload = operation_payload((str(destination), compression), {"names": names}).encode() + b"\n"
        assert subprocess.run(command, input=payload + data, capture_output=True).returncode != 0
    elif route == "upload":
        with pytest.raises(ValueError):
            receive_and_publish_archive(destination, stream=BytesIO(data), names=names)
    elif damage == "read_error":
        class BrokenStream(BytesIO):
            def read(self, size=-1):
                if self.tell() >= 10240:
                    raise OSError("archive stream broken")
                return super().read(size)
        with pytest.raises(OSError, match="archive stream broken"):
            receive_archive(destination, stream=BrokenStream(data), names=names, best_effort=True)
    else:
        with pytest.raises(ValueError):
            receive_archive(destination, stream=BytesIO(data), names=names, best_effort=route == "best_effort")
    assert {p.name: p.read_bytes() for p in destination.iterdir()} == initial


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
        send_archive(source, stream=io.BytesIO(), files={"data": "data"})


@pytest.mark.parametrize("transport_failure", [False, True])
def test_historical_retrieval_distinguishes_member_and_batch_failure(tmp_path, monkeypatch, transport_failure):
    from kkrunner import RunManager, RunState, RunStore
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.manifest import FileMapping

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    bad, good = local / "bad.dat", local / "good.dat"
    (remote / good.name).write_text(good.name)

    def command(self, argv, cwd=None):
        assert cwd is None
        return tuple(os.fspath(part) for part in argv)

    monkeypatch.setattr(SshTarget, "_command", command)
    transfer = SshTarget._exchange_stream
    batches = []

    def observe(self, producer, local, *, upload, payload=None):
        assert not upload
        pairs = json.loads(payload)["kwargs"]["files"]
        assert {Path(source).name for source in pairs.values()} == {bad.name, good.name}
        batches.append(pairs)
        if transport_failure:
            producer = (sys.executable, "-c",
                        "import sys; sys.stderr.write('connection lost'); sys.exit(255)")
        return transfer(self, producer, local, upload=upload, payload=payload)

    monkeypatch.setattr(SshTarget, "_exchange_stream", observe)
    target = SshTarget("loopback", pool_size=0, compression=None, python_command=(sys.executable,))
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=target,
        files=FileManifest(
            outputs=OutputFiles(declarations=tuple(FileEntry(str(path), str(remote / path.name)) for path in (bad, good))),
            mapping=FileMapping(str(local), str(remote)),
        ),
    ))
    record = save_snapshot(record, state=RunState.FAILED, file_state=RunFileState.DONE,
                           execution=record.execution.submitted("historical"))
    restored = manager.retrieve_result_files(record)
    assert len(batches) == 1
    assert not bad.exists()
    failed, available = ordinary_outputs(restored.files.outputs)
    assert failed.availability_state == "failed"
    if transport_failure:
        assert not good.exists()
        assert available.availability_state == "failed"
        assert "connection lost" in failed.availability_message
        assert "connection lost" in available.availability_message
    else:
        assert good.read_text() == good.name
        assert available.availability_state == "available"
        assert failed.availability_message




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


def test_relative_file_map_mixed_root_path_types():
    from pathlib import PurePosixPath, PureWindowsPath
    from kkrunner.files.transfer import relative_file_map

    source = PureWindowsPath("C:/calculation")
    target = PurePosixPath("/remote/job")
    pairs = relative_file_map(
        [source / "same.dat", ("same.dat", target / "same.dat"),
         (source / "nested" / "data.dat", target / "renamed.dat")],
        source, target, source_path=PureWindowsPath, destination_path=PurePosixPath,
    )
    assert list(pairs.items()) == [("same.dat", "same.dat"), ("renamed.dat", "nested/data.dat")]
    with pytest.raises(ValueError):
        relative_file_map([(source / "same.dat", "/outside/data.dat")],
                            source, target, source_path=PureWindowsPath, destination_path=PurePosixPath)


def test_installed_backend_calls_propagate_native_errors_through_ssh():
    from kkrunner.backends import SupervisedBackend
    from kkrunner.targets.contracts import Operation

    operation = Operation.for_backend(SupervisedBackend, "status")
    with pytest.raises(ValueError, match="Invalid remote execution id"):
        asyncio.run(_LoopbackSshTransport().call_async(operation, ["!"]))


def test_installed_async_backend_operation_is_not_json_rpc():
    from kkrunner.backends import SupervisedBackend
    from kkrunner.targets.contracts import Operation

    # Import-only backend wrappers return the coroutine rather than declaring
    # themselves async. The same RPC contract rejects these as well.
    operation = Operation.for_backend(SupervisedBackend, "follow")
    with pytest.raises(TypeError, match="Native operation must be synchronous"):
        asyncio.run(_LoopbackSshTransport().call_async(operation, "!", None, None))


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
    assert version.is_current(confined)
    assert confined.read_bytes() == b"inside"


@pytest.mark.parametrize("names, failure", [
    (("first",), "remote"), (("first", "second"), "remote"),
    (("first",), "digest"), (("first",), "rewrite"), (("first",), "collision"),
    (("first",), "dangling_link"),
])
def test_download_publication_requires_successful_verified_transfer(tmp_path, names, failure):
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    for name in names:
        (source / name).write_bytes(b"new")
        if failure == "remote":
            (destination / name).write_bytes(b"old")
    expected = hashlib.sha256(b"new").hexdigest()
    digests = {name: "wrong" if failure == "digest" else expected for name in names}

    class Target(_LoopbackSshTransport):
        def _stream_command(self, operation, **kwargs):
            command = super()._stream_command(operation, **kwargs)
            if failure == "remote" and operation.function.__name__ == "send_archive":
                return (*command[:2], command[2] + "\nraise SystemExit(7)\n", *command[3:])
            return command

        def _exchange_stream(self, producer, local, *, upload, payload=None):
            result = super()._exchange_stream(producer, local, upload=upload, payload=payload)
            if failure == "rewrite":
                staged, = destination.glob(".first.*.tmp")
                staged.write_bytes(b"changed staged content")
            elif failure == "collision":
                (destination / "first").write_bytes(b"another producer")
            elif failure == "dangling_link":
                (destination / "first").symlink_to(destination / "missing")
            return result

    message = {"remote": "exit status 7", "digest": "overwritten",
               "rewrite": "Staged file identity changed before publication", "collision": "", "dangling_link": ""}
    with pytest.raises(FileExistsError if failure in ("collision", "dangling_link") else OSError, match=message[failure]):
        file_transport.get_files(Target(compression=None), names, source, destination,
                                 overwrite=failure == "remote", expected_digests=digests)
    if failure == "dangling_link":
        assert (destination / "first").is_symlink() and not (destination / "missing").exists()
        assert list(destination.iterdir()) == [destination / "first"]
        (destination / "first").unlink()
    assert {path.name: path.read_bytes() for path in destination.iterdir()} == (
        dict.fromkeys(names, b"old") if failure == "remote" else
        {"first": b"another producer"} if failure == "collision" else {}
    )
    versions = file_transport.get_files(_LoopbackSshTransport(compression=None),
        names, source, destination, expected_digests=dict.fromkeys(names, expected))
    assert set(versions) == {str(destination / name) for name in names}
    assert all(version.digest == expected and version.is_current(path) for path, version in versions.items())
    assert {path.name: path.read_bytes() for path in destination.iterdir()} == dict.fromkeys(names, b"new")


def test_archive_receive_and_publish_are_separate_operations(tmp_path):
    from io import BytesIO
    from kkrunner.files.fingerprints import stat_identity
    from kkrunner.files.transfer import send_archive, receive_archive, publish_archive, discard_archive

    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    (source / "file").write_bytes(b"payload")
    archive = BytesIO()
    send_archive(source, files={"result": "file"}, stream=archive)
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
        publish_archive(receipts, expected_digests={"result": "wrong"})
    assert not receipts
    assert result.read_bytes() == b"old"
    assert list(destination.iterdir()) == [result]

    archive.seek(0)
    receipts = receive_archive(destination, stream=archive, names=["result"])
    assert publish_archive(receipts, expected_digests={"result": digest}) is receipts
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
        def _exchange_stream(self, *args, **kwargs):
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

    def check():
        prefix = "x" * 300000 + "\\nž"
        assert target.call_stream(Operation.standalone(read_stream), prefix,
                                        stream_from=produce) == prefix + "arbitrary data"
        assert target.call_stream(Operation.standalone(write_stream), prefix,
                                        stream_to=consume) == prefix.encode("utf-8")
    check()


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
    assert all(version.is_current(path) for path, version in published.items())
    assert {name: (destination / name).read_bytes() for name in names} == {
        name: b"new" if name in expected else b"old" for name in names
    }
    assert not list(destination.glob(".*.tmp"))


@pytest.mark.parametrize("upload, selection, ssh", [
    *((upload, selection, False) for upload, selection in (
        (True, False), (True, True), (True, "absolute"),
        (False, False), (False, True), (False, "relative"),
        (False, "absolute"), (False, "scalar"), (False, "mapping"))),
    (True, False, True), (False, False, True), (True, "absolute", True), (False, "absolute", True),
])
def test_transfer_hashes_only_selected_exact_destinations(tmp_path, monkeypatch, upload, selection, ssh):
    from .transfer_helpers import LoopbackFileTransfer

    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    (source / "file").write_bytes(b"payload")
    selected = destination / "nested" / "renamed"
    requested = {"relative": ["nested/renamed"], "absolute": [selected],
                 "scalar": selected, "mapping": {selected: None}}.get(selection, selection)
    expected = hashlib.sha256(b"payload").hexdigest()
    original, hashes = hashlib.sha256, []

    def observe(*args, **kwargs):
        hashes.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(hashlib, "sha256", observe)
    pairs = [("file", "other"), ("file", selected)]
    target = _LoopbackSshTransport(compression=None) if ssh else LoopbackFileTransfer()
    if upload:
        digests = file_transport.put_files(target, pairs, source, destination, digest=requested)
    else:
        versions = file_transport.get_files(target, pairs, source, destination, digest=requested)
        assert all(version.is_current(path) for path, version in versions.items())
        digests = {path: version.digest for path, version in versions.items()}
    assert digests == {str(destination / "other"): expected if selection is True else None,
                       str(selected): expected if selection else None}
    if not ssh or not upload:
        assert len(hashes) == (2 if selection is True else int(bool(selection)))
    assert (destination / "other").read_bytes() == selected.read_bytes() == b"payload"


@pytest.mark.parametrize("matches", [False, True])
@pytest.mark.parametrize("compression", [None, "gz"])
@pytest.mark.parametrize("best_effort", [False, True])
def test_get_files_batches_independent_failures_and_required_digests(tmp_path, matches, compression, best_effort):
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    for name in ("valid", "verified", "collision"):
        (source / name).write_bytes(b"payload")
    (destination / "collision").write_bytes(b"keep")
    valid, verified = destination / "nested" / "good", destination / "verified"
    missing, collision = destination / "missing", destination / "collision"
    results = {}
    expected = hashlib.sha256(b"payload").hexdigest()
    target = _LoopbackSshTransport(compression=compression)

    def transfer(pairs):
        return file_transport.get_files(target, pairs, source, destination, overwrite=False, digest=False,
            expected_digests={verified: expected if matches else "0" * 64, collision: expected}
                if best_effort else {verified: expected if matches else "0" * 64},
            results=results, best_effort=best_effort)

    if best_effort:
        assert transfer([("valid", valid), ("verified", verified), "missing", "collision"]) is results
        assert list(results) == list(map(str, (valid, verified, missing, collision)))
        assert "not retrieved" in results[str(missing)] and isinstance(results[str(collision)], str)
    elif not matches:
        # Valid is published first, then the blocked digest stops strict publication.
        with pytest.raises(OSError, match="overwritten"):
            transfer([("verified", verified), ("valid", valid)])
        assert list(results) == [str(valid)]
    else:
        assert transfer([("verified", verified), ("valid", valid)]) is results
    assert results[str(valid)].digest is None and results[str(valid)].is_current(valid)
    assert valid.read_bytes() == b"payload"
    if matches:
        assert results[str(verified)].digest == expected and results[str(verified)].is_current(verified)
        assert verified.read_bytes() == b"payload"
    else:
        if best_effort:
            assert "overwritten" in results[str(verified)]
        assert not verified.exists()
    assert not missing.exists() and collision.read_bytes() == b"keep"
    assert not list(destination.rglob(".*.tmp"))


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
                 files={names[0]: "bad", names[1]: "good"})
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


@pytest.mark.parametrize("option", ["digest", "expected_digests"])
@pytest.mark.parametrize("path", ["../outside", "unknown"])
def test_transfer_selection_rejects_unknown_destinations_before_rpc(tmp_path, option, path):
    from .transfer_helpers import LoopbackFileTransfer

    class Target(LoopbackFileTransfer):
        def call_stream(self, *args, **kwargs):
            pytest.fail("Invalid destination selection must not start a transfer")

    options = {option: [path] if option == "digest" else {path: "0" * 64}}
    with pytest.raises(ValueError):
        file_transport.get_files(
            Target(), ["file"], tmp_path / "source", tmp_path / "destination", **options,
        )


def test_empty_archive_batch_does_not_start_stream(tmp_path, monkeypatch):
    from kkrunner.files import transport as module
    from .transfer_helpers import LoopbackFileTransfer

    def unexpected(*args, **kwargs):
        pytest.fail("Empty batch must not start a stream")

    monkeypatch.setattr(LoopbackFileTransfer, "call_stream", unexpected)
    target = LoopbackFileTransfer()
    assert module.put_files(target, (), tmp_path, tmp_path) == {}
    assert module.get_files(target, (), tmp_path, tmp_path) == {}
