"""Source dependencies work without an installed target package."""

import subprocess
import sys

import pytest

from kkrunner.targets.implementations.ssh.source import portable_bundle


def test_portable_output_notifications_wake_without_polling(tmp_path):
    from kkrunner.support.growing_file_tail import output_notifications

    # Execute the actual bundled watcher without imports from KKRunner.
    (entrypoint,), definitions = portable_bundle(output_notifications)
    script = "\n".join(source for _, source in definitions) + f"""
import asyncio
from pathlib import Path
import sys

async def check():
    path = Path(sys.argv[1])
    with {entrypoint}({{"out": path}}) as changed:
        if changed is None:
            print("unavailable")
            return
        path.write_bytes(b"output")
        await asyncio.wait_for(changed(), 2)
        print("notified")

asyncio.run(check())
"""
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script, str(tmp_path / "out")],
        capture_output=True, text=True, check=True, timeout=5,
    )
    if result.stdout.strip() == "unavailable":
        pytest.skip("Filesystem notifications unavailable")
    assert result.stdout.strip() == "notified"
