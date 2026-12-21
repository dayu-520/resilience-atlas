"""Background SSE run manager decoupling long-running tasks from HTTP connections.

Allows Literature RAG streams to run to completion in an
independent `asyncio.Task` even if the client disconnects, switches tabs, or
refreshes the browser.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

_RETENTION_SECONDS = 300.0


@dataclass
class BackgroundRun:
    run_key: str
    scope_snapshot: dict | None = None
    frames: list[str] = field(default_factory=list)
    done: bool = False
    error: str | None = None
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)
    task: asyncio.Task[None] | None = None
    created_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None


_RUNS: dict[str, BackgroundRun] = {}


def _prune_old_runs() -> None:
    now = time.monotonic()
    expired = [
        key
        for key, run in _RUNS.items()
        if run.done and run.finished_at is not None and (now - run.finished_at) > _RETENTION_SECONDS
    ]
    for key in expired:
        _RUNS.pop(key, None)


def get_background_run(run_key: str) -> BackgroundRun | None:
    _prune_old_runs()
    return _RUNS.get(run_key)


def start_background_sse(
    run_key: str,
    stream_factory: Callable[[], AsyncIterator[str]],
    *, scope_snapshot: dict | None = None,
) -> BackgroundRun:
    """Start an independent background task that buffers SSE frames."""
    _prune_old_runs()
    run = BackgroundRun(run_key=run_key, scope_snapshot=scope_snapshot)
    _RUNS[run_key] = run

    async def _runner() -> None:
        try:
            async for frame in stream_factory():
                async with run.cond:
                    run.frames.append(frame)
                    run.cond.notify_all()
        except Exception as exc:
            run.error = str(exc)
        finally:
            async with run.cond:
                run.done = True
                run.finished_at = time.monotonic()
                run.cond.notify_all()

    run.task = asyncio.create_task(_runner(), name=f"bg-sse:{run_key}")
    return run


async def subscribe_sse(run: BackgroundRun, from_index: int = 0) -> AsyncIterator[str]:
    """Subscribe to a BackgroundRun's SSE frames without cancelling the task on disconnect."""
    idx = max(0, from_index)
    while True:
        batch: list[str] = []
        is_done = False
        async with run.cond:
            while idx >= len(run.frames) and not run.done:
                await run.cond.wait()
            if idx < len(run.frames):
                batch = run.frames[idx:]
                idx = len(run.frames)
            is_done = run.done and idx >= len(run.frames)

        for frame in batch:
            yield frame
        if is_done:
            break
