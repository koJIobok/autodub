"""Pipeline graph — dependency resolution, effective status, invalidation."""

from __future__ import annotations

import hashlib
import json
import os
from typing import Iterable, Optional

from core.pipeline.stage import Stage
from core.pipeline.state import (
    DONE,
    ERROR,
    PENDING,
    RUNNING,
    STALE,
    PipelineState,
    signature,
)

# Extra derived status, never persisted: dependencies are not satisfied yet.
BLOCKED = "blocked"

STATUS_ICONS = {
    PENDING: "⚪",
    RUNNING: "🔄",
    DONE: "✅",
    ERROR: "❌",
    STALE: "🟠",
    BLOCKED: "🔒",
}


def config_hash(keys: Iterable[str]) -> str:
    """Fingerprint the config values a stage depends on.

    Missing keys hash as ``None`` rather than raising, so that renaming or
    removing a config key degrades to "stale" instead of crashing the UI.
    """
    from core.utils.config_utils import load_key

    values = {}
    for key in sorted(set(keys)):
        try:
            values[key] = load_key(key)
        except Exception:
            values[key] = None
    blob = json.dumps(values, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


class Pipeline:
    """An ordered graph of stages plus the logic that decides what to run."""

    def __init__(self, stages: list[Stage], state: Optional[PipelineState] = None):
        self.stages = list(stages)
        self._by_id = {s.id: s for s in self.stages}
        self.state = state or PipelineState()

        missing = {
            dep
            for s in self.stages
            for dep in s.depends_on
            if dep not in self._by_id
        }
        if missing:
            raise ValueError(f"Unknown dependencies: {sorted(missing)}")

    # ------------------------------------------------------------- lookup

    def __iter__(self):
        return iter(self.stages)

    def __len__(self):
        return len(self.stages)

    def __contains__(self, stage_id: str) -> bool:
        return stage_id in self._by_id

    def get(self, stage_id: str) -> Stage:
        return self._by_id[stage_id]

    def index(self, stage_id: str) -> int:
        return next(i for i, s in enumerate(self.stages) if s.id == stage_id)

    def by_group(self, group: str) -> list[Stage]:
        return [s for s in self.stages if s.group == group]

    # --------------------------------------------------------- traversal

    def downstream(self, stage_id: str) -> list[str]:
        """Every stage that transitively depends on ``stage_id``."""
        result: list[str] = []
        frontier = {stage_id}
        for stage in self.stages:  # stages are declared in topological order
            if stage.id in frontier:
                continue
            if any(dep in frontier for dep in stage.depends_on):
                frontier.add(stage.id)
                result.append(stage.id)
        return result

    def upstream(self, stage_id: str) -> list[str]:
        """Every stage ``stage_id`` transitively depends on, in run order."""
        needed: set[str] = set()

        def walk(sid: str):
            for dep in self._by_id[sid].depends_on:
                if dep not in needed:
                    needed.add(dep)
                    walk(dep)

        walk(stage_id)
        return [s.id for s in self.stages if s.id in needed]

    # ------------------------------------------------------------ status

    def resolve(self) -> tuple[dict[str, str], set]:
        """Effective status of every stage plus the set of "dirty" stages.

        Persisted status is overridden when reality disagrees with it:

        * outputs vanished from disk           -> ``pending``
        * a config key the stage reads changed -> ``stale``
        * an upstream stage is not ``done``    -> ``stale`` (or ``blocked``)

        A stage whose own outputs were edited on disk stays ``done`` — a hand
        edit to a glossary or a translation is the authoritative result, not a
        failure. It is reported as *dirty* instead, which drags everything
        downstream to ``stale`` so the edit actually propagates.
        """
        resolved: dict[str, str] = {}
        dirty: set = set()

        for stage in self.stages:
            record = self.state.get(stage.id)
            status = record.status

            if status == RUNNING:
                resolved[stage.id] = RUNNING
                continue

            if status in (DONE, STALE):
                if stage.outputs and stage.missing_outputs():
                    status = PENDING
                elif status == DONE:
                    edited = any(
                        record.output_sig.get(p) not in (None, signature(p))
                        for p in stage.outputs
                    )
                    if edited:
                        dirty.add(stage.id)
                    if record.config_hash != config_hash(stage.config_keys):
                        status = STALE

            # Dependencies drag their dependents down with them.
            blocked_by = []
            for dep in stage.depends_on:
                if dep in dirty:
                    blocked_by.append(dep)  # its result changed under us
                elif resolved.get(dep) != DONE and not self._by_id[dep].optional:
                    blocked_by.append(dep)

            if blocked_by:
                if status in (DONE, STALE):
                    status = STALE
                elif status != ERROR:
                    status = BLOCKED

            if status == STALE:
                dirty.add(stage.id)

            resolved[stage.id] = status

        return resolved, dirty

    def statuses(self) -> dict[str, str]:
        return self.resolve()[0]

    def status(self, stage_id: str) -> str:
        return self.statuses()[stage_id]

    def is_runnable(self, stage_id: str) -> bool:
        """True when every required dependency has completed."""
        statuses = self.statuses()
        stage = self._by_id[stage_id]
        return all(
            statuses.get(dep) in (DONE, STALE) or self._by_id[dep].optional
            for dep in stage.depends_on
        )

    def next_stage(self) -> Optional[Stage]:
        """First stage that still needs work, or None when the run is complete."""
        statuses = self.statuses()
        for stage in self.stages:
            if stage.optional and statuses[stage.id] == PENDING:
                continue
            if statuses[stage.id] != DONE:
                return stage
        return None

    def pending_from(self, stage_id: str) -> list[Stage]:
        """``stage_id`` and everything after it that is not already done."""
        statuses = self.statuses()
        start = self.index(stage_id)
        out = []
        for stage in self.stages[start:]:
            if stage.id == stage_id:
                out.append(stage)
                continue
            if stage.optional and statuses[stage.id] == PENDING:
                continue
            if statuses[stage.id] != DONE:
                out.append(stage)
        return out

    # ------------------------------------------------------ invalidation

    def invalidate(self, stage_id: str) -> list[str]:
        """Mark everything downstream of ``stage_id`` as stale.

        Downstream artifacts are deliberately left on disk: the user can still
        look at the previous result and decide whether to rebuild.
        """
        affected = self.downstream(stage_id)
        for sid in affected:
            self.state.mark_stale(sid)
        return affected

    def reset(self, stage_id: str, delete_outputs: bool = True) -> list[str]:
        """Prepare a stage for regeneration and invalidate its dependents."""
        stage = self._by_id[stage_id]
        if delete_outputs:
            for path in stage.outputs:
                _remove(path)
        self.state.mark_pending(stage_id)
        return self.invalidate(stage_id)

    def reset_from(self, stage_id: str) -> list[str]:
        """Reset a stage *and* wipe every downstream artifact as well."""
        affected = [stage_id] + self.downstream(stage_id)
        for sid in affected:
            for path in self._by_id[sid].outputs:
                _remove(path)
            self.state.mark_pending(sid)
        return affected


def _remove(path: str) -> None:
    """Delete a file or directory artifact, ignoring what is already gone."""
    import shutil

    if not os.path.exists(path):
        return
    try:
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        else:
            os.remove(path)
    except OSError:
        pass
