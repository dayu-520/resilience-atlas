import asyncio

import pytest

from app.services.background_runs import get_background_run, start_background_sse, subscribe_sse


@pytest.mark.asyncio
async def test_background_sse_continues_after_subscriber_disconnect() -> None:
    async def slow_stream():
        for idx in range(5):
            await asyncio.sleep(0.02)
            yield f"event: delta\ndata: {{\"idx\": {idx}}}\n\n"

    run = start_background_sse("test:session-1", slow_stream)

    # First subscriber disconnects after receiving 1 event
    received_first = []
    sub = subscribe_sse(run)
    async for frame in sub:
        received_first.append(frame)
        break
    await sub.aclose()

    # Wait for background task to finish on its own
    assert run.task is not None
    await run.task

    assert run.done is True
    assert len(run.frames) == 5

    # Second subscriber (e.g. after reconnect/refresh) replays all 5 frames
    active = get_background_run("test:session-1")
    assert active is not None
    replayed = [frame async for frame in subscribe_sse(active, from_index=0)]
    assert len(replayed) == 5
