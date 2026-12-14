import asyncio
import logging
import time

import asyncpg
import pandas as pd

from backend.app.telemetry.clock_store import SessionLocks
from backend.app.telemetry.features import GRACE, finish_task, live_pass
from shared_features import WINDOW_STEP

logger = logging.getLogger(__name__)

# Survives a reload, a network drop or a laptop restart; a judgement value, not a measured one.
EXPIRE_AFTER = pd.Timedelta(minutes=10)

_OPEN_TASKS = "SELECT task_id, session_id, started_at FROM tasks WHERE status = 'active'"

# Only while still active, so a submit that landed after the read is kept.
_EXPIRE_TASK = "UPDATE tasks SET status = 'expired' WHERE task_id = $1 AND status = 'active'"

_UNFINISHED_SUBMISSIONS = """ SELECT task_id FROM tasks
  WHERE status = 'submitted'
    AND NOT EXISTS (
      SELECT 1 FROM feature_vectors
      WHERE feature_vectors.task_id = tasks.task_id AND run_id = 'final'
    )"""

def seconds_to_next_tick(now: float) -> float:
    # A tick falls 2 s after every 10 s boundary, when the windows that just ended become due.
    grace = GRACE.total_seconds()
    next_tick = ((now - grace) // WINDOW_STEP + 1) * WINDOW_STEP + grace
    return next_tick - now


async def run_tick(connection: asyncpg.Connection, locks: SessionLocks, now: pd.Timestamp) -> int:
    stored = 0
    for task in await connection.fetch(_OPEN_TASKS):
        try:
            disconnected = locks.disconnected_since(task["session_id"])
            if disconnected is None:
                stored += await live_pass(connection, task["task_id"], now)
            elif now - max(disconnected, task["started_at"]) >= EXPIRE_AFTER:
                await connection.execute(_EXPIRE_TASK, task["task_id"])
                logger.info("Task %s expired: its session was disconnected too long", task["task_id"])
        except Exception:
            # One broken task must not stop the others from getting their windows.
            logger.exception("Tick failed for task %s", task["task_id"])

    for task in await connection.fetch(_UNFINISHED_SUBMISSIONS):
        try:
            stored += await finish_task(connection, task["task_id"])
        except Exception:
            logger.exception("Final pass failed for task %s", task["task_id"])
    return stored


async def run_scheduler(pool: asyncpg.Pool, locks: SessionLocks) -> None:
    while True:
        await asyncio.sleep(seconds_to_next_tick(time.time()))
        try:
            async with pool.acquire() as connection:
                await run_tick(connection, locks, pd.Timestamp.now(tz="UTC"))
        except Exception:
            # The scheduler must outlive a failed tick, for example while the database restarts.
            logger.exception("Live feature tick failed")
