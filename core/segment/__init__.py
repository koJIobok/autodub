"""Segmentation stage — turn ASR words into speaker-consistent, timed chunks."""

from __future__ import annotations

import json
import os
import statistics

import pandas as pd

from core.segment.metrics import calc_len, segment_limits
from core.segment.splitter import (
    BY_LLM,
    BY_MECHANICAL,
    Chunk,
    Word,
    joiner,
    merge_short,
    reset_joiner_cache,
    split_by_llm,
    split_hard,
    split_mechanically,
    split_soft,
)
from core.utils import *
from core.utils.models import *

__all__ = ["segment_main", "load_segments", "Chunk", "Word"]


def load_segments() -> pd.DataFrame:
    """The segmentation artifact: one row per chunk."""
    return pd.read_excel(_4_SEGMENTS)


def segment_main() -> None:
    reset_joiner_cache()
    limits = segment_limits()
    words = _load_words()
    if not words:
        raise ValueError("Нет распознанных слов — сначала выполните этап «Распознавание речи».")

    rprint(
        f"[cyan]✂️ Сегментация: {len(words)} слов, лимиты "
        f"{limits['max_duration']}с / {limits['max_chars']} симв.[/cyan]"
    )

    chunks = split_hard(words)
    rprint(f"[blue]1. Жёсткие границы (спикер, пунктуация): {len(chunks)} чанков[/blue]")

    chunks = split_soft(chunks, limits, _load_nlp())
    rprint(f"[blue]2. Паузы и синтаксис: {len(chunks)} чанков[/blue]")

    if limits["llm_split"]:
        oversized = sum(1 for c in chunks if not c.fits(limits))
        if oversized:
            chunks = split_by_llm(chunks, limits)
            rprint(f"[blue]3. LLM-разрез: {len(chunks)} чанков[/blue]")

    if limits["mechanical_fallback"]:
        before = sum(1 for c in chunks if not c.fits(limits))
        if before:
            chunks = split_mechanically(chunks, limits)
            rprint(
                f"[yellow]4. Механический разрез применён к {before} чанк(ам) — "
                f"проверьте их в отчёте[/yellow]"
            )

    chunks = merge_short(chunks, limits)
    chunks = [c for c in chunks if c.text.strip()]

    _save(chunks, limits)


# --------------------------------------------------------------------------
# IO
# --------------------------------------------------------------------------


def _load_words() -> list:
    from core.diarize import SINGLE_SPEAKER, word_speakers

    df = pd.read_excel(_2_CLEANED_CHUNKS)
    df["text"] = df["text"].astype(str).str.strip('"').str.strip()

    speakers = word_speakers()
    if len(speakers) != len(df):
        if speakers:
            rprint(
                "[yellow]⚠️ Разметка спикеров не совпадает с числом слов "
                "— спикеры игнорируются. Перезапустите этап диаризации.[/yellow]"
            )
        speakers = [SINGLE_SPEAKER] * len(df)

    words = []
    previous_end = 0.0
    for (_, row), speaker in zip(df.iterrows(), speakers):
        text = str(row["text"]).strip()
        if not text:
            continue
        try:
            start = float(row["start"])
            end = float(row["end"])
        except (TypeError, ValueError):
            start = end = previous_end
        if end < start:
            end = start
        words.append(Word(text=text, start=start, end=end, speaker=str(speaker)))
        previous_end = end
    return words


def _load_nlp():
    """spaCy model for the source language, or None if unavailable.

    Segmentation must not fail because a language model could not be
    downloaded — spaCy only sharpens the boundary scoring here.
    """
    try:
        from core.spacy_utils.load_nlp_model import init_nlp

        return init_nlp()
    except Exception as exc:
        rprint(f"[yellow]⚠️ spaCy недоступна ({exc}); режем по паузам[/yellow]")
        return None


def _save(chunks: list, limits: dict) -> None:
    os.makedirs(os.path.dirname(_4_SEGMENTS) or ".", exist_ok=True)

    rows = []
    for i, chunk in enumerate(chunks, 1):
        rows.append(
            {
                "index": i,
                "text": chunk.text,
                "start": round(chunk.start, 3),
                "end": round(chunk.end, 3),
                "duration": round(chunk.duration, 3),
                "speaker": chunk.speaker,
                "n_words": len(chunk.words),
                "chars": round(chunk.chars, 1),
                "reason": chunk.reason,
                "over_limit": not chunk.fits(limits),
            }
        )
    df = pd.DataFrame(rows)
    df.to_excel(_4_SEGMENTS, index=False)

    # Plain-text mirror, handy for eyeballing a diff between runs.
    with open(_3_2_SPLIT_BY_MEANING, "w", encoding="utf-8") as f:
        f.write("\n".join(row["text"] for row in rows))

    _write_report(df, limits)
    rprint(f"[green]💾 Сегменты сохранены → {_4_SEGMENTS} ({len(df)} чанков)[/green]")


def _write_report(df: pd.DataFrame, limits: dict) -> None:
    durations = [float(d) for d in df["duration"]] or [0.0]
    over = df[df["over_limit"]]
    mechanical = int((df["reason"] == BY_MECHANICAL).sum())

    report = {
        "count": int(len(df)),
        "limits": limits,
        "duration_mean": round(statistics.fmean(durations), 2),
        "duration_p50": round(_percentile(durations, 50), 2),
        "duration_p95": round(_percentile(durations, 95), 2),
        "max_duration": round(max(durations), 2),
        "chars_max": float(df["chars"].max()) if len(df) else 0.0,
        "over_limit": int(len(over)),
        "over_limit_indices": [int(i) for i in over["index"].head(50)],
        "mechanical_splits": mechanical,
        "llm_splits": int((df["reason"] == BY_LLM).sum()),
        "speakers": sorted({str(s) for s in df["speaker"]}),
        "reasons": {
            str(reason): int(count)
            for reason, count in df["reason"].value_counts().items()
        },
    }

    with open(_4_SEGMENT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    if report["over_limit"]:
        rprint(
            f"[red]⚠️ {report['over_limit']} чанк(ов) остались сверх лимита — "
            f"см. {_4_SEGMENT_REPORT}[/red]"
        )
    else:
        rprint(
            f"[green]✅ Все чанки в пределах лимита "
            f"(p95 {report['duration_p95']}с, макс {report['max_duration']}с)[/green]"
        )


def _percentile(values: list, pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    k = (len(ordered) - 1) * pct / 100.0
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


if __name__ == "__main__":
    segment_main()
