"""Per-stage panels — where a stage's result is inspected and corrected."""

from __future__ import annotations

import json
import os

import pandas as pd
import streamlit as st

from core.utils.models import *
from ui.common import exists, notice

SEVERITY_ORDER = ["high", "medium", "low", "none"]
SEVERITY_LABEL = {
    "high": "🔴 критично",
    "medium": "🟡 средне",
    "low": "🔵 мелочь",
    "none": "✅ чисто",
}


def render_panel(pipeline, stage, status):
    """Render the stage-specific panel, if there is one. Returns True if drawn."""
    handler = _PANELS.get(stage.id)
    if handler is None:
        return None
    try:
        return handler(pipeline, stage, status)
    except Exception as exc:  # a broken panel must not take the page down
        st.warning(f"Не удалось отрисовать панель этапа: {exc}")
        return None


# --------------------------------------------------------------------------
# Speakers
# --------------------------------------------------------------------------


def _panel_diarize(pipeline, stage, status):
    from core.diarize import display_name, load_diarization, load_labels, save_labels

    if not exists(_3_SPEAKERS):
        return None

    data = load_diarization()
    speakers = data.get("speakers", [])
    if not speakers:
        return None

    if not data.get("enabled"):
        st.info(
            "Диаризация не выполнялась — весь текст отнесён к одному спикеру. "
            "Чтобы разделить голоса, укажите токен HuggingFace в настройках."
        )

    st.markdown("**Спикеры** — имена подставляются в интерфейс, на пайплайн не влияют.")
    labels = load_labels()
    changed = False

    for speaker in speakers:
        sid = speaker["id"]
        cols = st.columns([3, 2, 3])
        with cols[0]:
            value = st.text_input(
                sid,
                value=display_name(sid),
                key=f"speaker_name_{sid}",
                label_visibility="collapsed",
            )
            if value.strip() and value.strip() != display_name(sid):
                labels[sid] = value.strip()
                changed = True
        with cols[1]:
            st.caption(
                f"{speaker['seconds']:.0f} с · {speaker['words']} слов"
            )
        with cols[2]:
            from core.voices.references import reference_paths

            wav, _ = reference_paths(sid)
            if exists(wav):
                st.audio(wav)
            else:
                st.caption("образец появится после этапа «Голоса»")

    if changed:
        save_labels(labels)
        st.rerun()
    return True


# --------------------------------------------------------------------------
# Segmentation
# --------------------------------------------------------------------------


def _panel_segment(pipeline, stage, status):
    if not exists(_4_SEGMENT_REPORT):
        return None

    with open(_4_SEGMENT_REPORT, "r", encoding="utf-8") as f:
        report = json.load(f)

    limits = report.get("limits", {})
    cols = st.columns(4)
    cols[0].metric("Чанков", report.get("count", 0))
    cols[1].metric(
        "Медиана", f"{report.get('duration_p50', 0):.1f} с"
    )
    cols[2].metric(
        "p95", f"{report.get('duration_p95', 0):.1f} с",
        help=f"лимит {limits.get('max_duration', '?')} с",
    )
    cols[3].metric(
        "Максимум", f"{report.get('max_duration', 0):.1f} с",
        delta=(
            "сверх лимита" if report.get("over_limit") else "в норме"
        ),
        delta_color="inverse" if report.get("over_limit") else "normal",
    )

    if report.get("over_limit"):
        st.error(
            f"{report['over_limit']} чанк(ов) не уложились в лимит: "
            f"{report.get('over_limit_indices', [])[:20]}. "
            "Уменьшите `segment.max_duration` или проверьте качество распознавания."
        )
    if report.get("mechanical_splits"):
        st.warning(
            f"{report['mechanical_splits']} чанк(ов) разрезаны механически "
            "(не нашлось ни паузы, ни пунктуации). Стоит просмотреть их вручную."
        )

    reasons = report.get("reasons", {})
    if reasons:
        st.caption(
            "Причины разрезов: "
            + ", ".join(f"{name} — {count}" for name, count in reasons.items())
        )

    if exists(_4_SEGMENTS):
        with st.expander(f"Сегменты ({report.get('count', 0)})", expanded=False):
            df = pd.read_excel(_4_SEGMENTS)
            st.dataframe(
                df[["index", "start", "duration", "speaker", "reason", "text"]],
                width="stretch",
                hide_index=True,
                height=320,
            )
    return True


# --------------------------------------------------------------------------
# Glossary
# --------------------------------------------------------------------------


def _panel_glossary(pipeline, stage, status):
    if not exists(_4_1_TERMINOLOGY):
        return None

    with open(_4_1_TERMINOLOGY, "r", encoding="utf-8") as f:
        data = json.load(f)

    theme = st.text_area(
        "Тема видео",
        value=data.get("theme", ""),
        key="glossary_theme",
        height=80,
    )
    st.caption("Термины — правки применятся к переводу после перегенерации.")
    edited = st.data_editor(
        pd.DataFrame(data.get("terms", []) or [{"src": "", "tgt": "", "note": ""}]),
        num_rows="dynamic",
        width="stretch",
        key="glossary_terms",
        column_config={
            "src": st.column_config.TextColumn("Оригинал", width="medium"),
            "tgt": st.column_config.TextColumn("Перевод", width="medium"),
            "note": st.column_config.TextColumn("Пояснение", width="large"),
        },
    )

    if st.button("💾 Сохранить глоссарий", key="save_glossary"):
        terms = [
            {
                "src": str(row.get("src", "")).strip(),
                "tgt": str(row.get("tgt", "")).strip(),
                "note": str(row.get("note", "")).strip(),
            }
            for row in edited.to_dict("records")
            if str(row.get("src", "")).strip()
        ]
        with open(_4_1_TERMINOLOGY, "w", encoding="utf-8") as f:
            json.dump({"theme": theme, "terms": terms}, f, ensure_ascii=False, indent=4)
        st.toast("Глоссарий сохранён — перевод помечен как устаревший", icon="💾")
        st.rerun()
    return True


# --------------------------------------------------------------------------
# Translation
# --------------------------------------------------------------------------


def _panel_translate(pipeline, stage, status):
    if not exists(_4_2_TRANSLATION):
        return None

    df = pd.read_excel(_4_2_TRANSLATION)
    with st.expander(f"Перевод ({len(df)} строк)", expanded=False):
        st.dataframe(
            df[["index", "speaker", "duration", "cps", "Source", "Translation"]],
            width="stretch",
            hide_index=True,
            height=320,
        )
    return True


# --------------------------------------------------------------------------
# Review
# --------------------------------------------------------------------------


def _panel_review(pipeline, stage, status):
    if not exists(_7_REVIEW):
        return None

    df = pd.read_excel(_7_REVIEW)
    df["final"] = df["final"].fillna(df["Translation"])

    counts = df["severity"].value_counts().to_dict()
    cols = st.columns(4)
    for column, key in zip(cols, SEVERITY_ORDER):
        column.metric(SEVERITY_LABEL[key], int(counts.get(key, 0)))

    chosen = st.multiselect(
        "Показать",
        options=SEVERITY_ORDER,
        default=[s for s in ("high", "medium") if counts.get(s)],
        format_func=lambda s: SEVERITY_LABEL[s],
        key="review_filter",
    )
    view = df[df["severity"].isin(chosen)] if chosen else df

    if view.empty:
        st.success("По выбранному фильтру замечаний нет.")
        return True

    st.caption(
        "Правьте колонку «Итог». Кнопка «Принять предложенное» переносит "
        "предложение рецензента в итог."
    )
    edited = st.data_editor(
        view[["index", "severity", "Source", "final", "issues", "suggestion"]],
        width="stretch",
        hide_index=True,
        height=380,
        disabled=["index", "severity", "Source", "issues", "suggestion"],
        key="review_editor",
        column_config={
            "index": st.column_config.NumberColumn("№", width="small"),
            "severity": st.column_config.TextColumn("Важность", width="small"),
            "Source": st.column_config.TextColumn("Оригинал", width="medium"),
            "final": st.column_config.TextColumn("Итог", width="large"),
            "issues": st.column_config.TextColumn("Замечания", width="medium"),
            "suggestion": st.column_config.TextColumn("Предложение", width="medium"),
        },
    )

    left, middle, right = st.columns(3)
    with left:
        if st.button("💾 Сохранить правки", key="review_save", type="primary"):
            _apply_review_edits(df, edited)
            st.toast("Правки сохранены", icon="💾")
            st.rerun()
    with middle:
        if st.button("✅ Принять предложенное", key="review_accept_all"):
            mask = df["index"].isin(edited["index"]) & df["suggestion"].astype(str).str.strip().ne("")
            df.loc[mask, "final"] = df.loc[mask, "suggestion"]
            df.to_excel(_7_REVIEW, index=False)
            st.toast(f"Принято предложений: {int(mask.sum())}", icon="✅")
            st.rerun()
    with right:
        _retranslate_control(df, view)

    return True


def _apply_review_edits(df, edited):
    lookup = {int(row["index"]): str(row["final"]) for _, row in edited.iterrows()}
    df["final"] = [
        lookup.get(int(index), final) for index, final in zip(df["index"], df["final"])
    ]
    df.to_excel(_7_REVIEW, index=False)


def _retranslate_control(df, view):
    options = [int(i) for i in view["index"]]
    if not options:
        return
    chosen = st.selectbox(
        "Перевести строку заново",
        options=options,
        key="review_retranslate_pick",
        label_visibility="collapsed",
        placeholder="Перевести строку заново",
    )
    if st.button("🔁 Перевести заново", key="review_retranslate_go"):
        from core.translate import translate_line

        row = df[df["index"] == chosen].iloc[0]
        with st.spinner("Перевожу..."):
            try:
                new_text = translate_line(
                    str(row["Source"]), str(row["final"]), str(row["issues"] or "")
                )
            except Exception as exc:
                st.error(f"Не удалось перевести: {exc}")
                return
        df.loc[df["index"] == chosen, "final"] = new_text
        df.to_excel(_7_REVIEW, index=False)
        st.toast(f"Строка {chosen} переведена заново", icon="🔁")
        st.rerun()


# --------------------------------------------------------------------------
# Voices
# --------------------------------------------------------------------------


def _panel_voices(pipeline, stage, status):
    from core.diarize import display_name
    from core.voices import (
        BACKENDS,
        CLONE,
        PRESET,
        load_registry,
        preview,
        sample_line,
        save_registry,
    )

    registry = load_registry()
    speakers = registry.get("speakers", {})
    if not speakers:
        return None

    st.markdown(
        "**Голоса спикеров.** Послушайте пробу до генерации — она стоит один "
        "запрос вместо целого дубляжа."
    )

    changed = False
    for sid, entry in speakers.items():
        with st.container(border=True):
            st.markdown(f"**{display_name(sid)}** · `{sid}`")
            top = st.columns([3, 3, 2])

            with top[0]:
                if entry.get("ref_audio") and exists(entry["ref_audio"]):
                    st.caption("Оригинальный голос")
                    st.audio(entry["ref_audio"])
                else:
                    st.caption("Референс не собран")

            with top[1]:
                modes = [CLONE, PRESET]
                mode = st.radio(
                    "Режим",
                    options=modes,
                    index=modes.index(entry.get("mode", CLONE)),
                    format_func=lambda m: (
                        "Клонировать голос" if m == CLONE else "Готовый голос"
                    ),
                    key=f"voice_mode_{sid}",
                    horizontal=True,
                )
                usable = [b for b in BACKENDS.values() if b.supports(mode)]
                ids = [b.id for b in usable]
                current = entry.get("backend")
                backend_id = st.selectbox(
                    "Движок",
                    options=ids,
                    index=ids.index(current) if current in ids else 0,
                    format_func=lambda i: BACKENDS[i].label,
                    key=f"voice_backend_{sid}",
                )
                backend = BACKENDS[backend_id]
                ok, reason = backend.available()
                if not ok:
                    st.warning(f"Недоступен: {reason}")
                if backend.notes:
                    st.caption(backend.notes)

                preset = entry.get("preset", "")
                if mode == PRESET:
                    presets = backend.presets()
                    if presets:
                        values = [p["id"] for p in presets]
                        preset = st.selectbox(
                            "Голос",
                            options=values,
                            index=values.index(preset) if preset in values else 0,
                            key=f"voice_preset_{sid}",
                        )

                if (
                    mode != entry.get("mode")
                    or backend_id != entry.get("backend")
                    or preset != entry.get("preset", "")
                ):
                    entry.update(mode=mode, backend=backend_id, preset=preset)
                    changed = True

            with top[2]:
                st.caption("Проба")
                if st.button("🔊 Прослушать", key=f"voice_preview_{sid}", width="stretch"):
                    text = st.session_state.get(
                        f"voice_text_{sid}"
                    ) or sample_line(sid)
                    with st.spinner("Генерирую пробу..."):
                        try:
                            path = preview(sid, text, entry)
                            st.session_state[f"voice_preview_path_{sid}"] = path
                        except Exception as exc:
                            st.error(f"Не удалось: {exc}")

            st.text_area(
                "Текст пробы",
                value=st.session_state.get(f"voice_text_{sid}") or sample_line(sid),
                key=f"voice_text_{sid}",
                height=68,
            )
            path = st.session_state.get(f"voice_preview_path_{sid}")
            if path and exists(path):
                st.caption("Синтезированный голос")
                st.audio(path)

    if changed:
        registry["speakers"] = speakers
        registry["confirmed"] = False
        save_registry(registry)
        st.rerun()

    if registry.get("confirmed"):
        st.success("Голоса подтверждены.")
    else:
        if st.button("✅ Подтвердить голоса", key="voices_confirm", type="primary"):
            registry["confirmed"] = True
            save_registry(registry)
            st.rerun()
    return True


# --------------------------------------------------------------------------
# Dubbing output
# --------------------------------------------------------------------------


def _panel_tts(pipeline, stage, status):
    if not exists(_10_TTS_TASKS):
        return None

    df = pd.read_excel(_10_TTS_TASKS)
    with st.expander(f"Реплики ({len(df)})", expanded=False):
        numbers = [int(n) for n in df["number"]]
        chosen = st.selectbox("Реплика", options=numbers, key="tts_pick")
        row = df[df["number"] == chosen].iloc[0]
        st.caption(f"{row.get('speaker', '')} · {row['start_time']} → {row['end_time']}")
        st.write(row["text"])

        segment = os.path.join(_AUDIO_SEGS_DIR, f"{chosen}_0.wav")
        if exists(segment):
            st.audio(segment)

        if st.button("🔁 Переозвучить реплику", key="tts_regen"):
            _regenerate_line(df, chosen)
    return True


def _regenerate_line(df, number):
    from core.tts_backend.tts_main import tts_main

    row = df[df["number"] == number].iloc[0]
    lines = row["lines"]
    lines = eval(lines) if isinstance(lines, str) else lines
    speaker = str(row.get("speaker") or "SPEAKER_00")

    with st.spinner("Генерирую..."):
        try:
            for i, line in enumerate(lines):
                for template in (
                    os.path.join(_AUDIO_TMP_DIR, f"{number}_{i}_temp.wav"),
                    os.path.join(_AUDIO_SEGS_DIR, f"{number}_{i}.wav"),
                ):
                    if exists(template):
                        os.remove(template)
                tts_main(
                    line, os.path.join(_AUDIO_TMP_DIR, f"{number}_{i}_temp.wav"), speaker
                )
        except Exception as exc:
            st.error(f"Не удалось: {exc}")
            return
    notice(
        "Реплика переозвучена во временный файл. Перегенерируйте этап «Синтез речи», "
        "чтобы пересобрать тайминг и сведение.",
        "warning",
    )


def _media_panel(path, caption=None):
    def panel(pipeline, stage, status):
        if not exists(path):
            return None
        if caption:
            st.caption(caption)
        if path.endswith(".mp4"):
            st.video(path)
        else:
            st.audio(path)
        return True

    return panel


_PANELS = {
    "diarize": _panel_diarize,
    "segment": _panel_segment,
    "glossary": _panel_glossary,
    "translate": _panel_translate,
    "review": _panel_review,
    "voices": _panel_voices,
    "tts": _panel_tts,
    "burn": _media_panel(_SUB_VIDEO, "Видео с субтитрами"),
    "mix": _media_panel(_DUB_AUDIO, "Дублированная дорожка"),
    "mux": _media_panel(_DUB_VIDEO, "Финальное видео"),
}
