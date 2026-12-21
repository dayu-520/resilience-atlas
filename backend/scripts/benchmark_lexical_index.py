"""Offline synthetic benchmark. Run from backend with python -m scripts.benchmark_lexical_index."""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import time
import uuid

from app.rag.lexical import score_lexical_chunks
from app.rag.lexical_index import LexicalQuery, LexicalShard, ShardCache

TOPICS = (
    "地表径流与城市内涝防治",
    "高架起降场地面积",
    "通用机场规划和飞行服务站",
    "建筑退界与道路红线距离",
    "供水系统应急调度",
    "区域人口和公共服务覆盖率",
    "无人机航线安全评估",
    "岸线保护和生态修复",
)
SECTIONS = (
    "说明建设目标、年度工作安排及可量化的绩效评价方法，规范验收流程。",
    "规划范围包括南区和北区，分别统计设施类型、规模、数量以及服务半径。",
    "优先补齐存量设施短板，结合区域人口变化预测中长期服务需求。",
    "计算参数来自实地调研数据，并结合遥感影像和历史观测记录进行复核。",
)


def passage(i: int) -> str:
    header = f"模拟报告 第{i // 100}册 第{i % 100}页\n{TOPICS[i % 8]} 编号 SX-{i:06d}。"
    data = (
        f"表 {i % 23} 对照数据，样本 {i % 320} 个，最大距离 {100 + i % 500} m，达标率 {i % 97}%。"
    )
    return (header + data + (SECTIONS[i % 4] + SECTIONS[(i // 13) % 4]) * 7)[:350]


def peak_mib() -> float:
    if sys.platform == "win32":
        import ctypes

        class Counters(ctypes.Structure):
            _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
                (f"count{i}", ctypes.c_size_t) for i in range(8)
            ]

        counters = Counters()
        size = counters.size = ctypes.sizeof(counters)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(counters), size
        ):
            raise ctypes.WinError()
        return counters.count0 / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def run(n: int, rounds: int) -> None:
    cache = ShardCache()
    started = time.perf_counter()
    keys = list(range(0, n, 100))
    for key in keys:
        shard = LexicalShard()
        for i in range(key, min(key + 100, n)):
            shard.add(uuid.UUID(int=i), passage(i))
        cache.put(key, shard)
    build_sec = time.perf_counter() - started
    assert len(cache.entries) == len(keys), "cache cannot hold all synthetic shards"

    def search(text: str) -> list[int]:
        request = LexicalQuery(text)
        for order in keys:
            shard = cache.get(order)
            assert shard is not None
            request.consume(order, shard)
        return [cid.int for cid, _ in request.rank(30)]

    targets = [(91 + i * 1237) % n for i in range(rounds)]
    timings = {}
    for name, questions in {
        "code": [f"SX-{i:06d}" for i in targets],
        "mixed": [f"SX-{i:06d} {TOPICS[i % 8]} 最大距离" for i in targets],
        "common": ["设施服务范围和建设目标" for i in targets],
    }.items():
        elapsed, hits = [], 0
        for target, text in zip(targets, questions):
            start = time.perf_counter()
            ids = search(text)
            elapsed.append((time.perf_counter() - start) * 1000)
            hits += target in ids[:10]
        timings[name] = {
            "p50_ms": round(statistics.median(elapsed), 2),
            "p95_ms": round(sorted(elapsed)[math.ceil(0.95 * rounds) - 1], 2),
            "hits_at_10": hits if name != "common" else None,
        }

    print(
        json.dumps(
            {
                "chunks": n,
                "rounds": rounds,
                "build_sec": round(build_sec, 2),
                "cache_mib": round(cache.size / 2**20, 2),
                "peak_mib": round(peak_mib(), 2),
                "queries": timings,
            }
        ),
        flush=True,
    )
    if n == 10_000:
        for text in (
            "SX-000091",
            "SX-000091 建筑退界与道路红线距离 最大距离",
            "设施服务范围和建设目标",
        ):
            expected = search(text)
            start = time.perf_counter()
            baseline = score_lexical_chunks(text, range(n), text_getter=passage)
            ms = round((time.perf_counter() - start) * 1000, 2)
            assert expected == [idx for idx, _ in baseline[:30]]
            print(json.dumps({"baseline_ms": ms, "same_top30": True}), flush=True)
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=int, default=10_000)
    parser.add_argument("--rounds", type=int, default=20)
    args = parser.parse_args()
    run(args.chunks, args.rounds)
