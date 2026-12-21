"""Bounded, process-local, content-free RAG measurements."""

from __future__ import annotations

from collections import Counter, deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from math import ceil
from time import perf_counter


@dataclass
class Trace:
    channel: str
    started: float = field(default_factory=perf_counter)
    counts: Counter[str] = field(default_factory=Counter)
    stages: dict[str, float] = field(default_factory=dict)
    status: str = "error"

    def mark(self, stage: str) -> None:
        self.stages.setdefault(stage, round((perf_counter() - self.started) * 1000, 2))


_current: ContextVar[Trace | None] = ContextVar("atlas_rag_trace", default=None)
_recent: deque[Trace] = deque(maxlen=500)


@contextmanager
def measure(channel: str):
    trace = Trace(channel)
    token = _current.set(trace)
    try:
        yield trace
    except BaseException:
        trace.status = "error"
        raise
    finally:
        trace.mark("total")
        _recent.append(trace)
        _current.reset(token)


def mark(stage: str) -> None:
    if trace := _current.get():
        trace.mark(stage)


def record_count(kind: str, count: int) -> None:
    if trace := _current.get():
        trace.counts[kind] += count


def record_call(kind: str) -> None:
    record_count("calls_" + kind, 1)


def metrics_snapshot() -> dict:
    rows = list(_recent)
    result = {}
    for channel in sorted({r.channel for r in rows}):
        group = [r for r in rows if r.channel == channel]
        counts = Counter()
        for r in group:
            counts.update(r.counts)
        timings = {}
        for stage in ("retrieval", "first_delta", "total"):
            vals = sorted(r.stages[stage] for r in group if stage in r.stages)
            if vals:
                timings[stage] = {
                    "n": len(vals),
                    "p50": vals[ceil(len(vals) * 0.5) - 1],
                    "p95": vals[ceil(len(vals) * 0.95) - 1],
                }
        result[channel] = {
            "n": len(group),
            "statuses": dict(Counter(r.status for r in group)),
            "counts": dict(counts),
            "elapsed_ms": timings,
        }
    return {"window": _recent.maxlen, "scope": "process", "channels": result}
