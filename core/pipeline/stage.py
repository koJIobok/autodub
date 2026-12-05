"""Stage definition — one regenerable step of the dubbing pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

# Stage groups, used by the UI to lay stages out in sections.
GROUP_INPUT = "input"
GROUP_TEXT = "text"
GROUP_DUB = "dub"

GROUP_ORDER = [GROUP_INPUT, GROUP_TEXT, GROUP_DUB]


@dataclass(frozen=True)
class Stage:
    """A single pipeline step.

    A stage is defined by what it *produces* (``outputs``) and what it depends
    on (``depends_on``). The engine never inspects the callable: re-running a
    stage means deleting its outputs and calling ``run`` again, and everything
    downstream is considered stale until it is re-run too.
    """

    id: str
    label: str  # human-readable, passed through translate()
    group: str
    run: Callable[[], None]
    outputs: Sequence[str] = field(default_factory=tuple)
    depends_on: Sequence[str] = field(default_factory=tuple)

    # config.yaml keys whose values feed this stage. When any of them changes
    # after the stage ran, the stage is reported as stale.
    config_keys: Sequence[str] = field(default_factory=tuple)

    # Stages that may legitimately be skipped (they never block downstream
    # stages from being considered runnable).
    optional: bool = False

    # Short one-line explanation shown on the stage card.
    description: str = ""

    # Optional callable returning a short summary of the produced artifact
    # (e.g. "312 строк"). Must not raise — the UI calls it on every rerender.
    summarize: Optional[Callable[[], str]] = None

    def existing_outputs(self) -> list[str]:
        return [p for p in self.outputs if os.path.exists(p)]

    def missing_outputs(self) -> list[str]:
        return [p for p in self.outputs if not os.path.exists(p)]

    def summary(self) -> str:
        if self.summarize is None:
            return ""
        try:
            return self.summarize() or ""
        except Exception:
            return ""
