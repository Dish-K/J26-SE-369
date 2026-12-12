"""Prove a feature vector survives the trip through feature_vectors.features.
   python tools/verify_jsonb_roundtrip.py

The package tests check frames and the SQL verify scripts check constraints, but
neither checks that a vector written as JSONB comes back meaning the same thing:
a null turning into 0.0 on the way would pass both. This writes through the app's
own store_vectors and reads back the way C2 does, inside a transaction that is
rolled back, so it leaves no rows. Needs the database.
"""

import asyncio
import json
import sys
import uuid
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "telemetry"))

from backend.app.db.pool import close_db_pool, create_db_pool  # noqa: E402
from backend.app.telemetry.features import store_vectors  # noqa: E402
from conftest import T0, EventStream, tasks_frame  # noqa: E402
from shared_features import (  # noqa: E402
    FEATURE_NAMES,
    SCHEMA_VERSION,
    extract_features,
    frame_from_payloads,
)

SUBMITTED = T0 + pd.Timedelta(seconds=60)

_SESSION = (
    "INSERT INTO sessions (session_id, candidate_id, language, started_at) "
    "VALUES ($1, $2, 'python', $3)"
)
_TASK = (
    "INSERT INTO tasks (task_id, session_id, seq, origin, status, created_at, started_at, submitted_at) "
    "VALUES ($1, $2, 0, 'original', 'submitted', $3, $3, $4)"
)
_READ_BACK = (
    "SELECT session_id, task_id, window_start, window_end, run_id, schema_version, features "
    "FROM feature_vectors WHERE task_id = $1"
)


def build_vectors(session_id: uuid.UUID, task_id: uuid.UUID) -> pd.DataFrame:
    # Typing, a paste, a run and a long quiet stretch, so the payload has real values and real nulls.
    stream = EventStream(session_id=session_id, task_id=task_id)
    stream.types("KeyA", 1_000, 1_080).types("KeyB", 1_200, 1_265)
    stream.paste(2_000, start_line=12, end_line=12, inserted_len=400, inserted_lines=29)
    stream.run_started(3_000).run_finished(4_500)
    stream.blur(5_000).copy(5_200)
    stream.keydown("KeyC", 55_000)

    tasks = tasks_frame(task_id=task_id, session_id=session_id, submitted_at=SUBMITTED)
    return extract_features(stream.frame(), tasks, run_id="final")


async def round_trip(vectors: pd.DataFrame, session_id: uuid.UUID, task_id: uuid.UUID):
    pool = await create_db_pool()
    try:
        async with pool.acquire() as connection:
            transaction = connection.transaction()
            await transaction.start()
            try:
                await connection.execute(_SESSION, session_id, uuid.uuid4(), T0.to_pydatetime())
                await connection.execute(
                    _TASK, task_id, session_id, T0.to_pydatetime(), SUBMITTED.to_pydatetime()
                )
                written = await store_vectors(connection, vectors)
                rows = await connection.fetch(_READ_BACK, task_id)
            finally:
                await transaction.rollback()
    finally:
        await close_db_pool(pool)
    return written, rows


def main() -> int:
    session_id, task_id = uuid.uuid4(), uuid.uuid4()
    vectors = build_vectors(session_id, task_id)
    print(f"extracted {len(vectors)} windows at schema_version {SCHEMA_VERSION}")

    nulls = int(vectors[list(FEATURE_NAMES)].isna().sum().sum())
    print(f"{len(FEATURE_NAMES)} features per window, {nulls} nulls in total")
    if not nulls:
        sys.exit("the fixture produced no nulls, so it would not test the thing that matters")

    written, rows = asyncio.run(round_trip(vectors, session_id, task_id))
    print(f"wrote {written} rows with store_vectors, read back {len(rows)}, rolled back")

    payloads = [
        {
            "session_id": str(row["session_id"]),
            "task_id": str(row["task_id"]),
            "window_start": row["window_start"].isoformat(),
            "window_end": row["window_end"].isoformat(),
            "run_id": row["run_id"],
            "schema_version": row["schema_version"],
            # The shared pool has no JSON codec, so JSONB arrives as text.
            "features": json.loads(row["features"]),
        }
        for row in rows
    ]
    frame = frame_from_payloads(payloads)
    print(f"revalidated against FEATURE_SCHEMA: {frame.shape[0]} rows x {frame.shape[1]} columns")

    original = vectors.sort_values("window_start").reset_index(drop=True)
    returned = frame.sort_values("window_start").reset_index(drop=True)
    if len(original) != len(returned):
        sys.exit(f"{len(original)} windows written but {len(returned)} read back")
    for column in FEATURE_NAMES:
        pd.testing.assert_series_equal(
            original[column], returned[column],
            check_dtype=False, check_names=False,
            obj=f"feature {column!r} changed in transit",
        )

    print("JSONB ROUND TRIP VERIFIED: every value and every null survived")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
