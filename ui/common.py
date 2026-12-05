"""Shared UI helpers: pipeline/runner access and small formatting utilities."""

from __future__ import annotations

import os

import streamlit as st

from core.pipeline import (
    BLOCKED,
    DONE,
    ERROR,
    PENDING,
    RUNNING,
    STALE,
    StageRunner,
)

STATUS_LABEL = {
    PENDING: "не запускался",
    RUNNING: "выполняется",
    DONE: "готово",
    ERROR: "ошибка",
    STALE: "устарело",
    BLOCKED: "ждёт предыдущих",
}

STATUS_ICON = {
    PENDING: "⚪",
    RUNNING: "🔄",
    DONE: "✅",
    ERROR: "❌",
    STALE: "🟠",
    BLOCKED: "🔒",
}

GROUP_TITLE = {
    "input": "Источник",
    "text": "Текст: распознавание, перевод, субтитры",
    "dub": "Дубляж",
}


def get_pipeline():
    """Rebuild the pipeline each rerun — it depends on the current input."""
    from core.pipeline.registry import build_pipeline

    return build_pipeline()


def get_runner() -> StageRunner:
    return StageRunner.get(st.session_state)


def start(pipeline, stages) -> None:
    get_runner().start(pipeline, stages)
    st.rerun()


def hms(seconds) -> str:
    if not seconds:
        return ""
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds} с"
    if seconds < 3600:
        return f"{seconds // 60} мин {seconds % 60:02d} с"
    return f"{seconds // 3600} ч {(seconds % 3600) // 60:02d} мин"


def exists(path: str) -> bool:
    return bool(path) and os.path.exists(path)


def download_button(path: str, label: str = None, key: str = None) -> None:
    """Offer an artifact for download, skipping directories and missing files."""
    if not exists(path) or os.path.isdir(path):
        return
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return
    st.download_button(
        label or f"⬇ {os.path.basename(path)}",
        data=data,
        file_name=os.path.basename(path),
        key=key or f"dl_{path}",
        width="stretch",
    )


def notice(message: str, kind: str = "info") -> None:
    {"info": st.info, "warning": st.warning, "error": st.error, "success": st.success}[
        kind
    ](message)
