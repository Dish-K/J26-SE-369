from datetime import UTC, datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.app.telemetry.clock import HANDSHAKE_SAMPLES, ClockSample

# Same kinds as events_task_scoped_have_task_chk, checked here so the error names the field.
TASK_SCOPED_KINDS = frozenset({0, 1, 2, 8, 9})
TYPING_KINDS = frozenset({0, 1, 2})

class Event(BaseModel):
    # time and gap_ms are set by the server, so the browser may not send them.
    model_config = ConfigDict(extra="forbid")

    seq_in_batch: int = Field(ge=0)
    kind: int = Field(ge=0, le=14)
    perf_now: float = Field(ge=0)
    task_id: UUID | None = None

    key_class: int | None = None
    key_code: str | None = None
    modifiers: int | None = None
    is_repeat: bool | None = None
    is_trusted: bool | None = None

    origin: int | None = None
    version_id: int | None = None
    change_index: int | None = None
    start_line: int | None = None
    start_col: int | None = None
    end_line: int | None = None
    end_col: int | None = None
    range_offset: int | None = None
    inserted_len: int | None = None
    removed_len: int | None = None
    inserted_lines: int | None = None
    doc_len: int | None = None
    paste_origin: int | None = None
    inserted_text: str | None = None

    env_state: int | None = None
    viewport_w: int | None = None
    viewport_h: int | None = None

    run_id: UUID | None = None
    exit_status: int | None = None
    browser_duration_ms: float | None = None
    sandbox_time_ms: float | None = None
    sandbox_memory_kb: int | None = None

    copied_len: int | None = None
    source_pane: int | None = None

    @model_validator(mode="after")
    def check_task_id(self) -> "Event":
        if self.kind in TASK_SCOPED_KINDS and self.task_id is None:
            raise ValueError(f"kind {self.kind} events need a task_id")
        return self

class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: UUID
    load_seq: int = Field(ge=0)
    batch_seq: int = Field(ge=0)
    events: list[Event] = Field(min_length=1)

class SessionStart(BaseModel):
    # The server sets the ids, the candidate and the language. (The browser won't send them)
    model_config = ConfigDict(extra="forbid")

    editor_profile: str = Field(min_length=1)
    editor_config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    user_agent: str | None = None
    platform: str | None = None
    screen_w: int | None = Field(default=None, gt=0)
    screen_h: int | None = Field(default=None, gt=0)
    viewport_w: int | None = Field(default=None, gt=0)
    viewport_h: int | None = Field(default=None, gt=0)
    device_pixel_ratio: float | None = Field(default=None, gt=0)
    locale: str | None = None
    timezone: str | None = None

class NewQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question_text: str = Field(min_length=1)
    # The study condition, which labels the question's windows for training; None outside a study.
    condition: Literal["no_ai", "ide_ai", "external_ai"] | None = None

class Hello(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: UUID

class Ping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t0: float

class ClockSamples(BaseModel):
    model_config = ConfigDict(extra="forbid")

    samples: list[ClockSample] = Field(min_length=HANDSHAKE_SAMPLES, max_length=HANDSHAKE_SAMPLES)

class Submit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: UUID
    code_text: str
    version_id: int = Field(ge=1)

class Start(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: UUID


# Read from Event, so the row values and the COPY column list cannot drift apart.
CLIENT_COLUMNS = tuple(Event.model_fields)
EVENT_COLUMNS = ("time", "session_id", "load_seq", "batch_seq", "gap_ms", *CLIENT_COLUMNS)

def event_rows(batch: Batch, previous_typing: dict[UUID, float], offset_ms: float) -> list[tuple]:
    last_typing = dict(previous_typing)
    rows = []

    # The array is capture order, which is the order gaps must be measured in.
    for event in batch.events:
        gap_ms = None
        # Only typing events carry a gap, so a tab switch does not split a pause.
        if event.kind in TYPING_KINDS:
            before = last_typing.get(event.task_id)
            if before is not None:
                gap_ms = event.perf_now - before
            last_typing[event.task_id] = event.perf_now

        # With a zero offset (until the Step 5 clock handshake) this reads as 1970.
        time = datetime.fromtimestamp((event.perf_now + offset_ms) / 1000, tz=UTC)
        values = [getattr(event, column) for column in CLIENT_COLUMNS]
        rows.append((time, batch.session_id, batch.load_seq, batch.batch_seq, gap_ms, *values))

    return rows
