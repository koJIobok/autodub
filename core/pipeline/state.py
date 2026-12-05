"""Persisted pipeline state — what ran, when, and against which config."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

STATE_PATH = "output/pipeline_state.json"

# Persisted statuses. `stale` is also derived at read time (see graph.py); it is
# persisted so that an explicit invalidation survives a restart.
PENDING = "pending"
RUNNING = "running"
DONE = "done"
ERROR = "error"
STALE = "stale"

_lock = threading.Lock()


def signature(path: str) -> Optional[str]:
    """Cheap fingerprint of an artifact: size + mtime.

    Enough to notice that a file was deleted, replaced, or hand-edited between
    runs, without hashing multi-hundred-megabyte audio.
    """
    try:
        st = os.stat(path)
    except OSError:
        return None
    return f"{st.st_size}:{int(st.st_mtime)}"


@dataclass
class StageRecord:
    status: str = PENDING
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    duration: Optional[float] = None
    config_hash: Optional[str] = None
    error: Optional[str] = None
    # artifact path -> signature at the time the stage completed
    output_sig: dict = field(default_factory=dict)

    @property
    def is_done(self) -> bool:
        return self.status == DONE


class PipelineState:
    """Stage records persisted to ``output/pipeline_state.json``.

    Reads are cheap and uncached on purpose: the Streamlit UI and the worker
    thread both touch this file, and the file is small.
    """

    def __init__(self, path: str = STATE_PATH):
        self.path = path

    # ------------------------------------------------------------------ io

    def _read(self) -> dict:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except (OSError, json.JSONDecodeError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def _write(self, raw: dict) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = f"{self.path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)

    # --------------------------------------------------------------- access

    def get(self, stage_id: str) -> StageRecord:
        raw = self._read().get(stage_id)
        if not isinstance(raw, dict):
            return StageRecord()
        known = {f for f in StageRecord.__dataclass_fields__}
        return StageRecord(**{k: v for k, v in raw.items() if k in known})

    def all(self) -> dict:
        return {sid: self.get(sid) for sid in self._read()}

    def set(self, stage_id: str, record: StageRecord) -> None:
        with _lock:
            raw = self._read()
            raw[stage_id] = asdict(record)
            self._write(raw)

    def update(self, stage_id: str, **changes) -> StageRecord:
        with _lock:
            raw = self._read()
            current = raw.get(stage_id)
            record = {} if not isinstance(current, dict) else dict(current)
            record.update(changes)
            raw[stage_id] = record
            self._write(raw)
        return self.get(stage_id)

    def drop(self, stage_id: str) -> None:
        with _lock:
            raw = self._read()
            raw.pop(stage_id, None)
            self._write(raw)

    def clear(self) -> None:
        with _lock:
            self._write({})

    # -------------------------------------------------------- transitions

    def mark_running(self, stage_id: str) -> None:
        self.update(
            stage_id,
            status=RUNNING,
            started_at=time.time(),
            finished_at=None,
            duration=None,
            error=None,
        )

    def mark_done(self, stage_id: str, config_hash: str, outputs) -> None:
        started = self.get(stage_id).started_at
        now = time.time()
        self.update(
            stage_id,
            status=DONE,
            finished_at=now,
            duration=(now - started) if started else None,
            config_hash=config_hash,
            error=None,
            output_sig={p: signature(p) for p in outputs},
        )

    def mark_error(self, stage_id: str, message: str) -> None:
        started = self.get(stage_id).started_at
        now = time.time()
        self.update(
            stage_id,
            status=ERROR,
            finished_at=now,
            duration=(now - started) if started else None,
            error=str(message)[:2000],
        )

    def mark_stale(self, stage_id: str) -> None:
        if self.get(stage_id).status == DONE:
            self.update(stage_id, status=STALE)

    def mark_pending(self, stage_id: str) -> None:
        self.update(
            stage_id,
            status=PENDING,
            started_at=None,
            finished_at=None,
            duration=None,
            error=None,
            output_sig={},
        )
