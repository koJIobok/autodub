"""Background stage runner with pause / stop / per-stage logging."""

from __future__ import annotations

import contextlib
import os
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Optional

from core.pipeline.graph import Pipeline, config_hash
from core.pipeline.stage import Stage

STAGE_LOG_DIR = "output/log/stages"


class StopTask(Exception):
    """Raised inside a stage when the user asked the run to stop."""


class _Tee:
    """Write-through stream that mirrors output into a per-stage log file.

    Stages run one at a time, but each may fan out to a thread pool whose
    workers print to the same global ``sys.stdout``. Replacing the stream for
    the duration of a stage therefore captures the worker output too.
    """

    def __init__(self, original, path: str):
        self._original = original
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._file = open(path, "w", encoding="utf-8", errors="replace")

    def write(self, data):
        with self._lock:
            try:
                self._original.write(data)
            except Exception:
                pass
            try:
                self._file.write(data)
            except Exception:
                pass
        return len(data)

    def flush(self):
        with self._lock:
            for stream in (self._original, self._file):
                try:
                    stream.flush()
                except Exception:
                    pass

    def isatty(self):
        try:
            return self._original.isatty()
        except Exception:
            return False

    @property
    def encoding(self):
        return getattr(self._original, "encoding", "utf-8")

    def close(self):
        with self._lock:
            try:
                self._file.close()
            except Exception:
                pass


def stage_log_path(stage_id: str) -> str:
    return os.path.join(STAGE_LOG_DIR, f"{stage_id}.log")


def read_stage_log(stage_id: str, tail: int = 400) -> str:
    """Last ``tail`` lines of a stage's captured output, or ''."""
    path = stage_log_path(stage_id)
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return ""
    return "".join(lines[-tail:])


@dataclass
class StageRunner:
    """Runs a queue of stages on a daemon thread, updating pipeline state.

    The UI polls the public attributes; the worker thread mutates them. Only
    plain reads and writes are involved, so no extra locking is needed.
    """

    state: str = "idle"  # idle | running | paused | stopped | completed | error
    queue: list = field(default_factory=list)  # list[Stage]
    current_index: int = -1
    current_id: str = ""
    current_label: str = ""
    error_msg: str = ""
    failed_id: str = ""
    started_at: Optional[float] = None

    _pause_event: threading.Event = field(default_factory=threading.Event)
    _stop_event: threading.Event = field(default_factory=threading.Event)
    _thread: Optional[threading.Thread] = None
    _pipeline: Optional[Pipeline] = None

    # Points at the runner executing on the worker thread so that deep core
    # code can call ``StageRunner.check_cancel()`` without holding a reference.
    _current: "StageRunner | None" = None

    def __post_init__(self):
        self._pause_event.set()

    # ------------------------------------------------------- cancellation

    @classmethod
    def check_cancel(cls) -> None:
        """Block while paused; raise :class:`StopTask` if a stop was requested.

        A no-op when nothing is running, so core modules stay usable from the
        CLI.
        """
        runner = cls._current
        if runner is None:
            return
        runner._pause_event.wait()
        if runner._stop_event.is_set():
            raise StopTask()

    # ------------------------------------------------------------ session

    @staticmethod
    def get(session_state, key: str = "_stage_runner") -> "StageRunner":
        if key not in session_state:
            session_state[key] = StageRunner()
        return session_state[key]

    # ------------------------------------------------------------ control

    def start(self, pipeline: Pipeline, stages: list) -> None:
        """Run ``stages`` (Stage objects or ids) in the given order."""
        if self.is_active:
            return

        resolved = [pipeline.get(s) if isinstance(s, str) else s for s in stages]
        if not resolved:
            return

        self._pipeline = pipeline
        self.queue = resolved
        self.current_index = -1
        self.current_id = ""
        self.current_label = ""
        self.error_msg = ""
        self.failed_id = ""
        self.started_at = time.time()
        self.state = "running"

        self._pause_event.set()
        self._stop_event.clear()

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def pause(self):
        if self.state == "running":
            self._pause_event.clear()
            self.state = "paused"

    def resume(self):
        if self.state == "paused":
            self._pause_event.set()
            self.state = "running"

    def stop(self):
        if self.is_active:
            self._stop_event.set()
            self._pause_event.set()  # unblock a paused thread so it can exit
            self.state = "stopped"

    def reset(self):
        if not self.is_active:
            self.state = "idle"
            self.queue = []
            self.current_index = -1
            self.current_id = ""
            self.current_label = ""
            self.error_msg = ""
            self.failed_id = ""
            self.started_at = None

    # ------------------------------------------------------------- status

    @property
    def is_active(self) -> bool:
        return self.state in ("running", "paused")

    @property
    def is_done(self) -> bool:
        return self.state in ("completed", "stopped", "error")

    @property
    def total(self) -> int:
        return len(self.queue)

    @property
    def progress(self) -> float:
        if not self.queue:
            return 0.0
        return min(max(self.current_index, 0) / len(self.queue), 1.0)

    @property
    def elapsed(self) -> float:
        return time.time() - self.started_at if self.started_at else 0.0

    def is_running_stage(self, stage_id: str) -> bool:
        return self.is_active and self.current_id == stage_id

    # ----------------------------------------------------------- internal

    def _run(self):
        import sys

        type(self)._current = self
        state = self._pipeline.state
        try:
            for i, stage in enumerate(self.queue):
                if self._stop_event.is_set():
                    self.state = "stopped"
                    return
                self._pause_event.wait()
                if self._stop_event.is_set():
                    self.state = "stopped"
                    return

                self.current_index = i
                self.current_id = stage.id
                self.current_label = stage.label

                state.mark_running(stage.id)
                tee_out = _Tee(sys.stdout, stage_log_path(stage.id))
                try:
                    with contextlib.redirect_stdout(tee_out):
                        with contextlib.redirect_stderr(tee_out):
                            stage.run()
                except StopTask:
                    state.mark_pending(stage.id)
                    self.state = "stopped"
                    return
                except Exception as exc:
                    traceback.print_exc(file=tee_out)
                    state.mark_error(stage.id, exc)
                    self.error_msg = str(exc)
                    self.failed_id = stage.id
                    self.state = "error"
                    return
                finally:
                    tee_out.flush()
                    tee_out.close()

                state.mark_done(
                    stage.id, config_hash(stage.config_keys), stage.outputs
                )
                # A fresh run of this stage supersedes whatever came after it.
                self._pipeline.invalidate(stage.id)

            self.current_index = len(self.queue)
            self.state = "completed"
        except StopTask:
            self.state = "stopped"
        except Exception as exc:  # runner-level failure, not a stage failure
            self.error_msg = str(exc)
            self.state = "error"
            traceback.print_exc()
        finally:
            if type(self)._current is self:
                type(self)._current = None
