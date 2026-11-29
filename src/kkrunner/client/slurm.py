"""Shared, demand-driven Slurm waits across caller loops and SSH invocations.

A worker exists only while a target has waiters. It checks the scheduler at
most once per minute, deferring batches when all jobs show recent output or
remain queued. It never observes or copies files.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import Future
from threading import Condition, Thread
from time import monotonic

from kkrunner.backends.implementations.slurm.backend import SlurmBackend
from kkrunner.backends.support.messages import status_reply
from kkrunner.client.contracts import OutputSubscription
from kkrunner.execution import RunState
from kkrunner.targets.contracts import Operation


_POLL_INTERVAL = 60.0
_INITIAL_BATCH_DELAY = 0.05
_condition = Condition()
_groups = {}


class _Waiters:
    def __init__(self, target):
        self.target = target
        self.pending = {}
        self.thread = Thread(target=self._run, name="kkrunner-slurm-wait", daemon=True)

    def _run(self):
        states = {}
        last_query = 0.0
        queued_delay = _POLL_INTERVAL
        max_delay = 5 * _POLL_INTERVAL
        try:
            with _condition:
                _condition.wait_for(lambda: not self.pending, timeout=_INITIAL_BATCH_DELAY)
            while True:
                with _condition:
                    if not self.pending:
                        del _groups[self.target]
                        return
                    ids = list(dict.fromkeys(item[0] for item in self.pending.values()))
                    # Keep one batch for the whole target. Deferring individual
                    # jobs would not save the shared squeue query.
                    if all(identity in states for identity in ids):
                        elapsed = monotonic() - last_query
                        all_queued = all(states[identity] == RunState.QUEUED for identity in ids)
                        all_active = all(
                            states[identity] != RunState.UNKNOWN and recent is not None and recent()
                            for identity, _, recent in self.pending.values()
                        )
                        if elapsed < (max_delay if all_active else queued_delay if all_queued else 0):
                            _condition.wait_for(lambda: not self.pending, timeout=_POLL_INTERVAL)
                            continue
                was_queued = bool(states) and all(state == RunState.QUEUED for state in states.values())
                try:
                    replies = asyncio.run(self.target.call(
                        Operation.for_backend(SlurmBackend, "status_many"), ids,
                    ))
                    if len(replies) != len(ids):
                        raise ValueError("Slurm status batch cardinality mismatch")
                    observed = dict(zip(ids, replies))
                    states = {key: RunState(reply["state"]) for key, reply in observed.items()}
                except Exception as exc:
                    observed = {key: status_reply(RunState.UNKNOWN, error=str(exc)) for key in ids}
                    states = {key: RunState.UNKNOWN for key in ids}
                last_query = monotonic()
                queued_delay = (
                    min(queued_delay * 2, max_delay)
                    if was_queued and all(state == RunState.QUEUED for state in states.values())
                    else _POLL_INTERVAL
                )
                with _condition:
                    for future, (identity, unknown, recent) in list(self.pending.items()):
                        if identity not in observed:
                            continue
                        state = states[identity]
                        unknown = unknown + 1 if state == RunState.UNKNOWN else 0
                        if state.is_terminal or unknown >= 2:
                            self.pending.pop(future)
                            if future.set_running_or_notify_cancel():
                                future.set_result(observed[identity])
                        else:
                            self.pending[future] = (identity, unknown, recent)
                    if not self.pending:
                        del _groups[self.target]
                        return
                    _condition.wait_for(lambda: not self.pending, timeout=_POLL_INTERVAL)
        finally:
            with _condition:
                # Exceptional worker termination releases only its own waiters.
                if _groups.get(self.target) is self:
                    del _groups[self.target]
                for future in self.pending:
                    if future.set_running_or_notify_cancel():
                        future.set_result(status_reply(
                            RunState.UNKNOWN, error="Slurm observation worker stopped",
                        ))
                self.pending.clear()


async def wait_slurm(target, identity, *, recent_output=None):
    future = Future()
    with _condition:
        group = _groups.get(target)
        if group is None:
            group = _groups[target] = _Waiters(target)
            group.pending[future] = (identity, 0, recent_output)
            try:
                group.thread.start()
            except BaseException:
                del _groups[target]
                raise
        else:
            group.pending[future] = (identity, 0, recent_output)
    try:
        return await asyncio.wrap_future(future)
    finally:
        with _condition:
            group.pending.pop(future, None)
            _condition.notify_all()


async def follow_slurm(target, operation, identity, on_output, *, subscription=None, **options):
    """Keep the scheduler wait separate from optional named-file delivery."""
    if not (options.get("stdout_path") or options.get("stderr_path")):
        return await wait_slurm(target, identity)
    if subscription is None:
        subscription = OutputSubscription(True)
    last_output = float("-inf")

    def receive(data, kind):
        nonlocal last_output
        if data:
            last_output = monotonic()
        on_output(data, kind)

    completion = asyncio.create_task(wait_slurm(
        target, identity,
        recent_output=lambda: monotonic() - last_output < _POLL_INTERVAL,
    ))
    try:
        return await target.follow(
            operation, identity, receive, subscription=subscription,
            completion=completion, **options,
        )
    finally:
        completion.cancel()
        await asyncio.gather(completion, return_exceptions=True)
