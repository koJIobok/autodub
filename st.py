"""autodub — stage-by-stage dubbing pipeline."""

import os
import sys


def _configure_utf8_console():
    """Let Rich and worker threads print Unicode on Windows."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


_configure_utf8_console()

import streamlit as st

current_dir = os.path.dirname(os.path.abspath(__file__))
os.environ["PATH"] += os.pathsep + current_dir
sys.path.append(current_dir)

from core.pipeline import DONE, GROUP_ORDER
from core.st_utils.download_video_section import download_video_section
from core.st_utils.sidebar_setting import page_setting
from ui.common import GROUP_TITLE, get_pipeline, get_runner, hms, start
from ui.stage_card import render_stage

st.set_page_config(page_title="autodub", page_icon="🎙️", layout="wide")

LOGO = "assets/logo.png"


# --------------------------------------------------------------------------
# Run controls
# --------------------------------------------------------------------------


def _run_controls(pipeline, runner):
    """Progress, pause/stop while running; global run buttons when idle."""
    if runner.is_active:
        position = min(runner.current_index + 1, runner.total)
        caption = f"({position}/{runner.total}) {runner.current_label}"
        if runner.state == "paused":
            st.warning(f"⏸️ Пауза · {caption}")
        else:
            st.info(f"⏳ Выполняется · {caption} · {hms(runner.elapsed)}")
        st.progress(runner.progress)

        left, right = st.columns(2)
        with left:
            if runner.state == "paused":
                if st.button("▶️ Продолжить", width="stretch", key="ctl_resume"):
                    runner.resume()
                    st.rerun()
            elif st.button("⏸️ Пауза", width="stretch", key="ctl_pause"):
                runner.pause()
                st.rerun()
        with right:
            if st.button("⏹️ Остановить", width="stretch", type="primary", key="ctl_stop"):
                runner.stop()
                st.rerun()
        return

    if runner.state == "error":
        failed = pipeline.get(runner.failed_id).label if runner.failed_id in pipeline else ""
        st.error(f"❌ Ошибка на этапе «{failed}»: {runner.error_msg}")
        if st.button("Понятно", key="ctl_ack_error"):
            runner.reset()
            st.rerun()
        return

    if runner.state == "stopped":
        st.warning("⏹️ Остановлено пользователем.")
        if st.button("Понятно", key="ctl_ack_stop"):
            runner.reset()
            st.rerun()
        return

    if runner.state == "completed":
        runner.reset()

    remaining = [s for s in pipeline if pipeline.statuses()[s.id] != DONE]
    todo = [s for s in remaining if not (s.optional and pipeline.statuses()[s.id] == "pending")]

    left, right = st.columns([2, 5])
    with left:
        if st.button(
            "▶️ Запустить всё",
            width="stretch",
            type="primary",
            disabled=not todo,
            key="ctl_run_all",
        ):
            start(pipeline, todo)
    with right:
        if todo:
            st.caption(
                f"Осталось этапов: {len(todo)} — начиная с «{todo[0].label}». "
                "Готовые этапы не пересчитываются."
            )
        else:
            st.success("Все этапы выполнены.")


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------


def _render_pipeline():
    pipeline = get_pipeline()
    runner = get_runner()
    statuses, dirty = pipeline.resolve()

    _run_controls(pipeline, runner)

    number = 0
    for group in GROUP_ORDER:
        stages = pipeline.by_group(group)
        if not stages:
            continue
        st.subheader(GROUP_TITLE.get(group, group))
        for stage in stages:
            number += 1
            render_stage(
                pipeline,
                runner,
                stage,
                number,
                statuses[stage.id],
                stage.id in dirty,
            )

    # The run finished while this fragment was polling — redraw the whole page
    # so every card picks up its new status at once.
    if runner.state == "completed":
        runner.reset()
        st.rerun(scope="app")


def _render_pipeline_section():
    if get_runner().is_active:
        st.fragment(run_every=1)(_render_pipeline)()
    else:
        _render_pipeline()


# --------------------------------------------------------------------------
# Housekeeping
# --------------------------------------------------------------------------


def _maintenance(pipeline):
    with st.expander("Обслуживание", expanded=False):
        st.caption(
            "Сброс состояния забывает, какие этапы выполнены, но не удаляет файлы. "
            "Архивирование переносит результаты в `history/` и очищает `output/`."
        )
        left, right = st.columns(2)
        with left:
            if st.button("♻️ Сбросить состояние конвейера", width="stretch"):
                pipeline.state.clear()
                st.rerun()
        with right:
            if st.button("📦 Архивировать в history", width="stretch"):
                from core.utils.onekeycleanup import cleanup

                cleanup()
                st.rerun()


# --------------------------------------------------------------------------


def main():
    if os.path.exists(LOGO):
        header, _ = st.columns([1, 3])
        with header:
            st.image(LOGO, width=220)
    st.title("autodub")
    st.caption(
        "Перевод и дубляж видео по этапам: каждый этап запускается и "
        "перегенерируется отдельно."
    )

    with st.sidebar:
        page_setting()

    if not download_video_section():
        st.info("Загрузите видео или аудио, чтобы начать.")
        return

    st.divider()
    _render_pipeline_section()
    st.divider()
    _maintenance(get_pipeline())


if __name__ == "__main__":
    main()
