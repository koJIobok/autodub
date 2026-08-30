"""Cheap, memoized one-line summaries of stage artifacts, for the UI.

Every helper is called on each Streamlit rerender, so results are cached by
(path, mtime) and every failure degrades to an empty string rather than raising.
"""

from __future__ import annotations

import json
import os
from typing import Callable, Optional

_cache: dict = {}


def _memo(path: str, compute: Callable[[], str]) -> str:
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return ""
    cached = _cache.get(path)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        value = compute() or ""
    except Exception:
        value = ""
    _cache[path] = (mtime, value)  # one entry per path keeps memory bounded
    return value


def rows(path: str, unit: str = "строк") -> str:
    """Row count of an .xlsx artifact."""

    def compute():
        import pandas as pd

        return f"{len(pd.read_excel(path))} {unit}"

    return _memo(path, compute)


def lines(path: str, unit: str = "строк") -> str:
    """Non-empty line count of a text artifact."""

    def compute():
        with open(path, "r", encoding="utf-8") as f:
            n = sum(1 for line in f if line.strip())
        return f"{n} {unit}"

    return _memo(path, compute)


def srt_blocks(path: str) -> str:
    def compute():
        with open(path, "r", encoding="utf-8") as f:
            n = len([b for b in f.read().strip().split("\n\n") if b.strip()])
        return f"{n} субтитров"

    return _memo(path, compute)


def json_count(path: str, key: str, unit: str) -> str:
    def compute():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        value = data.get(key)
        n = len(value) if hasattr(value, "__len__") else 0
        return f"{n} {unit}"

    return _memo(path, compute)


def media_info(path: str) -> str:
    """Duration + size of an audio/video artifact."""

    def compute():
        from core.asr_backend.audio_preprocess import get_audio_duration

        size_mb = os.path.getsize(path) / (1024 * 1024)
        duration = get_audio_duration(path)
        if duration:
            return f"{_hms(duration)} · {size_mb:.0f} МБ"
        return f"{size_mb:.0f} МБ"

    return _memo(path, compute)


def file_size(path: str) -> str:
    def compute():
        size_mb = os.path.getsize(path) / (1024 * 1024)
        return f"{size_mb:.0f} МБ"

    return _memo(path, compute)


def dir_files(path: str, unit: str = "файлов") -> str:
    """File count in a directory artifact (not memoized — dirs have no useful mtime)."""
    try:
        return f"{len(os.listdir(path))} {unit}"
    except OSError:
        return ""


def input_summary(path: str) -> str:
    def compute():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        name = os.path.basename(data.get("path", ""))
        kind = "видео" if data.get("type") == "video" else "аудио"
        return f"{kind} · {name}"

    return _memo(path, compute)


def speakers_summary(path: str) -> str:
    def compute():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        speakers = data.get("speakers", [])
        if not speakers:
            return "спикеры не размечены"
        return f"{len(speakers)} спикер(ов)"

    return _memo(path, compute)


def segment_summary(path: str) -> str:
    def compute():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        n = data.get("count", 0)
        p95 = data.get("duration_p95")
        worst = data.get("max_duration")
        parts = [f"{n} чанков"]
        if p95:
            parts.append(f"p95 {p95:.1f}с")
        if worst:
            parts.append(f"макс {worst:.1f}с")
        return " · ".join(parts)

    return _memo(path, compute)


def review_summary(path: str) -> str:
    def compute():
        import pandas as pd

        df = pd.read_excel(path)
        if "severity" not in df.columns:
            return f"{len(df)} строк"
        high = int((df["severity"] == "high").sum())
        med = int((df["severity"] == "medium").sum())
        if high or med:
            return f"⚠ {high} критичных, {med} средних"
        return "замечаний нет"

    return _memo(path, compute)


def hms(seconds: Optional[float]) -> str:
    return _hms(seconds) if seconds else ""


def _hms(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}с"
    if seconds < 3600:
        return f"{seconds // 60}м {seconds % 60:02d}с"
    return f"{seconds // 3600}ч {(seconds % 3600) // 60:02d}м"
