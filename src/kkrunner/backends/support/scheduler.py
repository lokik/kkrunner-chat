"""Shared scheduler named-file preparation."""

from pathlib import Path

from kkrunner.files.availability import prepare_target_outputs
from kkrunner.files.streams import open_new_output


def prepare_outputs(request):
    """Check declared inputs/caches and initialize scheduler-owned streams."""
    prepare_target_outputs(request)
    for path in {request.get("output_file"), request.get("error_file")} - {None}:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open_new_output(path):
            pass
