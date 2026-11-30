"""Shared, demand-driven Slurm waits on the internal client event loop.

A polling task exists only while a target has waiters or an outstanding
query. Explicit status requests participate in the same batch, without
waiting for a terminal state. It never observes or copies files.
"""
from __future__ import annotations

import asyncio
import os
from functools import partial
from time import monotonic

from kkrunner.backends.contracts import decode_job_status
from kkrunner.backends.implementations.slurm.backend import SlurmBackend
from kkrunner.backends.support.messages import status_reply
from kkrunner.client.contracts import OutputSubscription
from kkrunner.client.backend_execution import query_status_replies
from kkrunner.execution import RunState
from kkrunner.remote.handles import decode_handle
from kkrunner.support.client_loop import run_on_client_loop
from kkrunner.support.growing_file_tail import controlled_named_files
from kkrunner.targets.contracts import Operation


_POLL_INTERVAL = 60.0
_INITIAL_BATCH_DELAY = 0.05
_groups = {}

if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_groups.clear)


class _Waiters:
    def __init__(self, target):
        self.target = target
        self.pending = {}
        self.idle = asyncio.Event()
        self.task = None

    async def _pause(self, delay):
        if not self.pending:
            return
        self.idle.clear()
        try:
            await asyncio.wait_for(self.idle.wait(), timeout=delay)
        except asyncio.TimeoutError:
            pass

    async def _run(self):
        observed = {}
        last_query = 0.0
        queued_delay = _POLL_INTERVAL
        max_delay = 5 * _POLL_INTERVAL
        try:
            # Keep the initial coalescing window even when a status request
            # arrives; explicit requests wake only subsequent polling delays.
            await asyncio.sleep(_INITIAL_BATCH_DELAY)
            while self.pending:
                ids = list(dict.fromkeys(item[0] for item in self.pending.values()))
                # Deferring individual jobs would not save the shared squeue query.
                was_queued = all(observed.get(identity) == RunState.QUEUED for identity in ids)
                if (all(unknown is not None for _, unknown, _ in self.pending.values())
                        and all(identity in observed for identity in ids)):
                    elapsed = monotonic() - last_query
                    all_active = all(
                        observed[identity] != RunState.UNKNOWN and recent is not None and recent()
                        for identity, _, recent in self.pending.values()
                    )
                    if elapsed < (max_delay if all_active else queued_delay if was_queued else 0):
                        await self._pause(_POLL_INTERVAL)
                        continue
                try:
                    replies = await query_status_replies(
                        partial(self.target.call_async, Operation.for_backend(SlurmBackend, "status")), ids,
                    )
                    replies = dict(zip(ids, replies))
                    observed = {key: decode_job_status(reply).state for key, reply in replies.items()}
                except Exception as exc:
                    # Invalid replies fail the whole observation; transport
                    # errors have already become UNKNOWN in the shared query.
                    for future, (identity, _, _) in list(self.pending.items()):
                        if identity in ids:
                            self.pending.pop(future)
                            if not future.done():
                                future.set_exception(exc)
                    observed = {}
                    continue
                last_query = monotonic()
                queued_delay = (
                    min(queued_delay * 2, max_delay)
                    if was_queued and all(state == RunState.QUEUED for state in observed.values())
                    else _POLL_INTERVAL
                )
                for future, (identity, unknown, recent) in list(self.pending.items()):
                    if identity not in observed:
                        continue
                    state = observed[identity]
                    if unknown is not None:
                        unknown = unknown + 1 if state == RunState.UNKNOWN else 0
                    if unknown is None or state.is_terminal or unknown >= 2:
                        self.pending.pop(future)
                        if not future.done():
                            future.set_result(replies[identity])
                    else:
                        self.pending[future] = (identity, unknown, recent)
                observed = {identity: observed[identity] for identity, _, _ in self.pending.values()
                            if identity in observed}
                del replies
                if all(unknown is not None for _, unknown, _ in self.pending.values()):
                    await self._pause(_POLL_INTERVAL)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            # A failing polling task must not stop the shared event loop.
            for future in self.pending:
                if not future.done():
                    future.set_exception(exc)
            self.pending.clear()
        finally:
            del _groups[self.target]
            for future in self.pending:
                if not future.done():
                    future.set_result(status_reply(
                        RunState.UNKNOWN, error="Slurm observation worker stopped",
                    ))
            self.pending.clear()


async def _observe_slurm(target, identities, unknown, recent_output=None):
    if not identities:
        return []
    loop = asyncio.get_running_loop()
    futures = [loop.create_future() for _ in identities]
    group = _groups.get(target)
    if group is None:
        group = _Waiters(target)
        coroutine = group._run()
        try:
            group.task = asyncio.create_task(coroutine)
        except BaseException:
            coroutine.close()
            raise
        _groups[target] = group
    # None denotes a single observation; an integer counts consecutive
    # unknown results for a completion waiter.
    group.pending.update((future, (identity, unknown, recent_output))
                         for future, identity in zip(futures, identities))
    if unknown is None:
        group.idle.set()
    try:
        return await asyncio.gather(*futures)
    finally:
        for future in futures:
            group.pending.pop(future, None)
        if not group.pending:
            group.idle.set()


async def status_slurm(target, identities):
    """Request fresh facts, joining an outstanding poll where possible."""
    if not identities:
        return []
    # Reject corrupt historical identities before they can invalidate a
    # shared batch containing unrelated live executions.
    for identity in identities:
        decode_handle(identity, expected_kind="slurm")
    return await run_on_client_loop(_observe_slurm, target, identities, None)


async def wait_slurm(target, identity, *, recent_output=None):
    facts, = await run_on_client_loop(_observe_slurm, target, [identity], 0, recent_output)
    return facts


async def follow_slurm(target, identity, on_output, *, subscription=None, **options):
    """Keep native scheduler coordination separate from optional file delivery."""
    decode_handle(identity, expected_kind="slurm")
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

    return await target.follow(
        Operation.standalone(controlled_named_files), None, receive, subscription=subscription,
        completion=partial(wait_slurm, target, identity,
                           recent_output=lambda: monotonic() - last_output < _POLL_INTERVAL),
        **options,
    )
