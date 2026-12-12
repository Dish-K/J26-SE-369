"""Time the live and final passes on a long task, and how long they hold the event loop.
   python tools/measure_live_pass.py --minutes 60

WebSocket messages and the scheduler share one event loop, so any time a pass
holds that loop is time a pong or an ack waits. Extraction runs in a worker
thread; this measures what is left on the loop. It builds its own session and
removes every row it wrote when it ends. Needs the database.
"""

import argparse
import asyncio
import statistics
import sys
import time
import uuid
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.db.pool import close_db_pool, create_db_pool  # noqa: E402
from backend.app.telemetry.features import finish_task, live_pass, load_task  # noqa: E402
from backend.app.telemetry.ingest import Batch  # noqa: E402
from backend.app.telemetry.router import store_batch  # noqa: E402

PROBE_S = 0.005
BATCH_EVENTS = 500

_SESSION = (
    "INSERT INTO sessions (session_id, candidate_id, language, started_at) "
    "VALUES ($1, $2, 'python', $3)"
)
_TASK = (
    "INSERT INTO tasks (task_id, session_id, seq, origin, status, created_at, started_at) "
    "VALUES ($1, $2, 0, 'original', 'active', $3, $3)"
)
_SUBMIT = "UPDATE tasks SET status = 'submitted', submitted_at = $2 WHERE task_id = $1"
_TABLES = ("feature_vectors", "events", "ingested_batches", "tasks", "sessions")


def key_events(task_id: uuid.UUID, minutes: float, keys_per_second: float) -> list[dict]:
    # Steady typing: each key held 80 ms, evenly spaced over the whole task.
    gap_ms = 1000 / keys_per_second
    events = []
    at = 0.0
    while at < minutes * 60_000:
        for kind, perf_now in ((0, at), (1, at + 80)):
            events.append({"kind": kind, "perf_now": perf_now, "task_id": str(task_id),
                           "key_code": "KeyA", "key_class": 0})
        at += gap_ms
    return events


async def seed(connection, session_id, task_id, started: pd.Timestamp, events: list[dict]) -> None:
    await connection.execute(_SESSION, session_id, uuid.uuid4(), started.to_pydatetime())
    await connection.execute(_TASK, task_id, session_id, started.to_pydatetime())
    for batch_seq, first in enumerate(range(0, len(events), BATCH_EVENTS)):
        chunk = [dict(event, seq_in_batch=i) for i, event in enumerate(events[first:first + BATCH_EVENTS])]
        batch = Batch.model_validate(
            {"session_id": str(session_id), "load_seq": 0, "batch_seq": batch_seq, "events": chunk}
        )
        await store_batch(connection, batch, started.timestamp() * 1000)


async def probe(stop: asyncio.Event, delays: list[float]) -> None:
    # How late each short sleep wakes up is how long something else held the loop.
    while not stop.is_set():
        start = time.perf_counter()
        await asyncio.sleep(PROBE_S)
        delays.append((time.perf_counter() - start - PROBE_S) * 1000)


async def measure(work) -> tuple[object, float, float, float]:
    stop, delays = asyncio.Event(), []
    watcher = asyncio.create_task(probe(stop, delays))
    start = time.perf_counter()
    result = await work()
    elapsed_ms = (time.perf_counter() - start) * 1000
    stop.set()
    await watcher
    worst = max(delays, default=0.0)
    # Inclusive, so a short run with few samples never reports a p99 above its max.
    p99 = statistics.quantiles(delays, n=100, method="inclusive")[98] if len(delays) >= 2 else worst
    return result, elapsed_ms, worst, p99


async def run(minutes: float, keys_per_second: float) -> None:
    session_id, task_id = uuid.uuid4(), uuid.uuid4()
    started = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=minutes)).floor("10s")
    end = started + pd.Timedelta(minutes=minutes)
    events = key_events(task_id, minutes, keys_per_second)

    pool = await create_db_pool()
    try:
        async with pool.acquire() as connection:
            try:
                await seed(connection, session_id, task_id, started, events)
                print(f"task of {minutes:g} min, {len(events)} key events, {keys_per_second:g} keys/s")

                _, idle_ms, idle_worst, idle_p99 = await measure(lambda: asyncio.sleep(1))
                rows = [("idle loop, 1 s", "", idle_ms, idle_worst, idle_p99)]

                _, ms, worst, p99 = await measure(lambda: load_task(connection, task_id))
                rows.append(("read the task (every tick)", "", ms, worst, p99))

                due = end + pd.Timedelta(seconds=2)
                written, ms, worst, p99 = await measure(lambda: live_pass(connection, task_id, due))
                rows.append(("live pass, catching up", written, ms, worst, p99))

                # The steady state: one new window every 10 s.
                written, ms, worst, p99 = await measure(
                    lambda: live_pass(connection, task_id, due + pd.Timedelta(seconds=10))
                )
                rows.append(("live pass, one tick", written, ms, worst, p99))

                await connection.execute(_SUBMIT, task_id, end.to_pydatetime())
                written, ms, worst, p99 = await measure(lambda: finish_task(connection, task_id))
                rows.append(("final pass after submit", written, ms, worst, p99))

                print(f"\n{'step':<28}{'windows':>9}{'total ms':>11}{'loop max ms':>13}{'loop p99 ms':>13}")
                for name, windows, total, worst, p99 in rows:
                    print(f"{name:<28}{windows!s:>9}{total:>11.1f}{worst:>13.1f}{p99:>13.1f}")
            finally:
                for table in _TABLES:
                    await connection.execute(f"DELETE FROM {table} WHERE session_id = $1", session_id)
    finally:
        await close_db_pool(pool)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--minutes", type=float, default=60, help="length of the task")
    parser.add_argument("--keys-per-second", type=float, default=3, help="typing speed")
    args = parser.parse_args()
    asyncio.run(run(args.minutes, args.keys_per_second))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
