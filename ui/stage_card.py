"""The stage card: status, artifacts, run and regenerate controls, log."""

from __future__ import annotations

import os

import streamlit as st

from core.pipeline import BLOCKED, DONE, ERROR, PENDING, RUNNING, STALE, read_stage_log
from ui.common import (
    STATUS_ICON,
    STATUS_LABEL,
    download_button,
    exists,
    hms,
    start,
)
from ui.panels import render_panel

# Wording matters here: "Запустить" for work never done, "Перегенерировать" for
# work being deliberately redone. They are different user intentions.
RUN_LABEL = {
    PENDING: "▶ Запустить",
    STALE: "🔄 Перегенерировать",
    DONE: "🔄 Перегенерировать",
    ERROR: "🔄 Повторить",
    BLOCKED: "▶ Запустить",
}


def render_stage(pipeline, runner, stage, number: int, status: str, dirty: bool):
    record = pipeline.state.get(stage.id)
    is_running = runner.is_running_stage(stage.id)

    with st.container(border=True):
        _header(stage, number, status, record, dirty, is_running)
        st.caption(stage.description)

        if is_running:
            st.progress(1.0, text="выполняется...")
        else:
            _controls(pipeline, runner, stage, status)

        if status == ERROR and record.error:
            st.error(record.error)

        if dirty:
            st.warning(
                "Артефакт изменён вручную — следующие этапы помечены как устаревшие."
            )

        _details(pipeline, stage, status, record)


def _header(stage, number, status, record, dirty, is_running):
    icon = "🔄" if is_running else STATUS_ICON.get(status, "⚪")
    label = "выполняется" if is_running else STATUS_LABEL.get(status, status)

    meta = []
    if record.duration:
        meta.append(hms(record.duration))
    summary = stage.summary()
    if summary:
        meta.append(summary)
    if dirty:
        meta.append("изменён вручную")

    left, right = st.columns([5, 3])
    with left:
        st.markdown(f"**{icon} {number:02d}. {stage.label}**")
    with right:
        text = " · ".join([label] + meta)
        st.markdown(
            f"<div style='text-align:right;color:#808495;font-size:0.85rem;"
            f"padding-top:0.35rem'>{text}</div>",
            unsafe_allow_html=True,
        )


def _controls(pipeline, runner, stage, status):
    runnable = pipeline.is_runnable(stage.id)
    disabled = runner.is_active or not runnable

    columns = st.columns([2, 2, 3])
    with columns[0]:
        if st.button(
            RUN_LABEL.get(status, "▶ Запустить"),
            key=f"run_{stage.id}",
            disabled=disabled,
            width="stretch",
            type="primary" if status in (PENDING, ERROR) else "secondary",
        ):
            pipeline.reset(stage.id)
            start(pipeline, [stage])

    with columns[1]:
        if st.button(
            "⏩ И всё дальше",
            key=f"run_from_{stage.id}",
            disabled=disabled,
            width="stretch",
            help="Перегенерировать этот этап и пересобрать всё, что от него зависит.",
        ):
            pipeline.reset(stage.id)
            start(pipeline, pipeline.pending_from(stage.id))

    with columns[2]:
        if not runnable:
            missing = [
                pipeline.get(dep).label
                for dep in stage.depends_on
                if pipeline.statuses().get(dep) not in (DONE, STALE)
                and not pipeline.get(dep).optional
            ]
            if missing:
                st.caption(f"Сначала: {', '.join(missing)}")
        elif status in (DONE, STALE):
            downstream = pipeline.downstream(stage.id)
            if downstream:
                st.caption(f"Затронет этапов дальше: {len(downstream)}")


def _details(pipeline, stage, status, record):
    panel = render_panel(pipeline, stage, status)

    artifacts = [p for p in stage.outputs if exists(p)]
    log = read_stage_log(stage.id)
    if not artifacts and not log and panel is None:
        return

    tabs, names = [], []
    if artifacts:
        names.append("Артефакты")
    if log:
        names.append("Лог")
    if not names:
        return

    with st.expander("Подробнее", expanded=False):
        tabs = st.tabs(names)
        offset = 0
        if artifacts:
            with tabs[offset]:
                for path in artifacts:
                    if os.path.isdir(path):
                        try:
                            count = len(os.listdir(path))
                        except OSError:
                            count = 0
                        st.caption(f"📁 `{path}` — {count} файл(ов)")
                    else:
                        size = os.path.getsize(path) / 1024
                        st.caption(f"📄 `{path}` — {size:.0f} КБ")
                        download_button(path, key=f"dl_{stage.id}_{path}")
            offset += 1
        if log:
            with tabs[offset]:
                st.code(log, language=None)
