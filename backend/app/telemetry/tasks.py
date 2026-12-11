from uuid import UUID, uuid4

import asyncpg

from backend.app.telemetry.ingest import Submit

_CLOSE_TASK = """
UPDATE tasks SET status = 'submitted', submitted_at = now()
WHERE task_id = $1 AND session_id = $2 AND status = 'active'
RETURNING submitted_at
"""

_STORE_SUBMISSION = """
INSERT INTO task_submissions (task_id, session_id, code_text, version_id, submitted_at, load_seq)
VALUES ($1, $2, $3, $4, $5, $6)
"""

_ALREADY_SUBMITTED = "SELECT 1 FROM task_submissions WHERE task_id = $1 AND session_id = $2"

_SESSION_TASKS = """
SELECT task_id, seq, question_text, status, condition
FROM tasks
WHERE session_id = $1
ORDER BY seq
"""

# SessionLocks allow one socket per session, so two starts never race past NOT EXISTS.
_START_TASK = """
UPDATE tasks SET status = 'active', started_at = now()
WHERE task_id = $1 AND session_id = $2 AND status = 'pending'
  AND NOT EXISTS (SELECT 1 FROM tasks WHERE session_id = $2 AND status = 'active')
RETURNING task_id
"""

_ACTIVE_TASK = "SELECT task_id FROM tasks WHERE session_id = $1 AND status = 'active'"

_LOCK_SESSION = "SELECT session_id FROM sessions WHERE session_id = $1 FOR UPDATE"

_ADD_QUESTION = """
INSERT INTO tasks
  (task_id, session_id, seq, origin, created_by, status, created_at, question_text, condition)
SELECT $1, $2, COALESCE(max(seq) + 1, 0), 'original', 'interviewer', 'pending', now(), $3, $4
FROM tasks
WHERE session_id = $2
"""

async def submit_task(
    connection: asyncpg.Connection, session_id: UUID, load_seq: int, submission: Submit
) -> bool:
    async with connection.transaction():
        submitted_at = await connection.fetchval(_CLOSE_TASK, submission.task_id, session_id)
        if submitted_at is None:
            # A resend after a lost reply gets the same answer; any other closed task is refused.
            return await connection.fetchval(
                _ALREADY_SUBMITTED, submission.task_id, session_id
            ) is not None

        await connection.execute(
            _STORE_SUBMISSION,
            submission.task_id,
            session_id,
            submission.code_text,
            submission.version_id,
            submitted_at,
            load_seq,
        )
        return True

async def session_tasks(connection: asyncpg.Connection, session_id: UUID) -> list[dict]:
    rows = await connection.fetch(_SESSION_TASKS, session_id)
    # send_json cannot encode a UUID.
    return [{**dict(row), "task_id": str(row["task_id"])} for row in rows]


async def start_task(connection: asyncpg.Connection, session_id: UUID, task_id: UUID) -> bool:
    return await connection.fetchval(_START_TASK, task_id, session_id) is not None


async def active_task(connection: asyncpg.Connection, session_id: UUID) -> UUID | None:
    return await connection.fetchval(_ACTIVE_TASK, session_id)


async def add_question(
    connection: asyncpg.Connection, session_id: UUID, question_text: str, condition: str | None
) -> UUID | None:
    task_id = uuid4()
    async with connection.transaction():
        # Locked, so two questions sent at once cannot take the same seq.
        if await connection.fetchval(_LOCK_SESSION, session_id) is None:
            return None
        await connection.execute(_ADD_QUESTION, task_id, session_id, question_text, condition)
    return task_id