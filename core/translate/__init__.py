"""Translation stage — one LLM pass per block, aimed at the dubbing slot."""

from __future__ import annotations

import concurrent.futures
import json
import os

import pandas as pd

from core.segment.metrics import calc_len, max_cps
from core.translate.prompt import (
    get_retranslate_prompt,
    get_shared_prompt,
    get_translate_prompt,
)
from core.utils import *
from core.utils.models import *

__all__ = ["translate_all", "translate_line", "load_translation"]

MAX_RETRIES = 3
MIN_BUDGET = 12


def load_translation() -> pd.DataFrame:
    return pd.read_excel(_4_2_TRANSLATION)


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------


def translate_all() -> None:
    segments = pd.read_excel(_4_SEGMENTS)
    lines = [str(t) for t in segments["text"]]
    budgets = [_budget(d) for d in segments["duration"]]

    theme, glossary_terms = _load_glossary()
    blocks = _build_blocks(lines, budgets)
    rprint(
        f"[cyan]🌐 Перевод: {len(lines)} строк в {len(blocks)} блоках "
        f"→ {load_key('target_language')}[/cyan]"
    )

    workers = max(1, int(load_key("max_workers")))
    results: dict = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _translate_block, block, blocks, i, theme, glossary_terms
            ): i
            for i, block in enumerate(blocks)
        }
        try:
            for future in concurrent.futures.as_completed(futures):
                check_cancel()
                index = futures[future]
                results[index] = future.result()
                rprint(f"[green]✅ Блок {index + 1}/{len(blocks)}[/green]")
        except BaseException:
            for future in futures:
                future.cancel()
            raise

    translations: list = []
    for i in range(len(blocks)):
        translations.extend(results[i])

    if len(translations) != len(lines):
        raise ValueError(
            f"Перевод вернул {len(translations)} строк вместо {len(lines)}. "
            "Проверьте output/gpt_log/error.json."
        )

    out = pd.DataFrame(
        {
            "index": segments["index"],
            "Source": lines,
            "Translation": translations,
            "start": segments["start"],
            "end": segments["end"],
            "duration": segments["duration"],
            "speaker": segments["speaker"],
        }
    )
    out["cps"] = [
        round(calc_len(t) / d, 1) if d else 0.0
        for t, d in zip(out["Translation"], out["duration"])
    ]

    os.makedirs(os.path.dirname(_4_2_TRANSLATION) or ".", exist_ok=True)
    out.to_excel(_4_2_TRANSLATION, index=False)

    limit = max_cps()
    tight = int((out["cps"] > limit).sum())
    rprint(
        f"[green]💾 Перевод сохранён → {_4_2_TRANSLATION}[/green]"
        + (
            f"\n[yellow]⚠️ {tight} строк(и) плотнее {limit} симв/с — "
            f"их проверит этап сверки[/yellow]"
            if tight
            else ""
        )
    )


def translate_line(source_line: str, current: str, note: str = "") -> str:
    """Re-translate one line. Used by the per-row regenerate button."""

    def valid(response):
        if not str(response.get("translation", "")).strip():
            return {"status": "error", "message": "Empty translation"}
        return {"status": "success", "message": "ok"}

    response = ask_gpt(
        get_retranslate_prompt(source_line, current, note),
        resp_type="json",
        valid_def=valid,
        log_title="retranslate_line",
    )
    return str(response["translation"]).strip()


# --------------------------------------------------------------------------
# Blocks
# --------------------------------------------------------------------------


def _build_blocks(lines: list, budgets: list) -> list:
    """Group lines into translation requests.

    Blocks are capped both by characters and by line count: line-by-line JSON
    alignment gets unreliable well before a model's context does, and a short
    block that has to be retried is cheap.
    """
    cfg = _translate_cfg()
    max_chars = int(cfg["chunk_size"])
    max_lines = int(cfg["max_lines_per_chunk"])

    blocks, current, size = [], [], 0
    for i, line in enumerate(lines):
        length = len(line) + 1
        if current and (size + length > max_chars or len(current) >= max_lines):
            blocks.append(current)
            current, size = [], 0
        current.append((i, line, budgets[i]))
        size += length
    if current:
        blocks.append(current)
    return blocks


def _translate_block(block, blocks, index, theme, glossary_terms) -> list:
    check_cancel()
    cfg = _translate_cfg()

    lines = [line for _, line, _ in block]
    budgets = [budget for _, _, budget in block]

    previous = (
        [line for _, line, _ in blocks[index - 1]][-int(cfg["context_lines_before"]) :]
        if index > 0
        else None
    )
    following = (
        [line for _, line, _ in blocks[index + 1]][: int(cfg["context_lines_after"])]
        if index + 1 < len(blocks)
        else None
    )

    shared = get_shared_prompt(
        previous, following, theme, _relevant_terms(lines, glossary_terms)
    )

    def valid(response):
        missing = [str(i) for i in range(1, len(lines) + 1) if str(i) not in response]
        if missing:
            return {
                "status": "error",
                "message": f"Missing line(s): {', '.join(missing)}",
            }
        for key in list(response)[: len(lines)]:
            if not str(response[key].get("translation", "")).strip():
                return {"status": "error", "message": f"Empty translation for {key}"}
        return {"status": "success", "message": "ok"}

    last_error = None
    for attempt in range(MAX_RETRIES):
        prompt = get_translate_prompt(lines, budgets, shared, index)
        try:
            response = ask_gpt(
                prompt + " " * attempt,
                resp_type="json",
                valid_def=valid,
                log_title="translate",
            )
        except Exception as exc:
            last_error = exc
            continue

        out = [
            str(response[str(i)]["translation"]).replace("\n", " ").strip()
            for i in range(1, len(lines) + 1)
        ]
        if len(out) == len(lines):
            return out
        last_error = ValueError(f"got {len(out)} lines, expected {len(lines)}")
        rprint(f"[yellow]⚠️ Блок {index}: несовпадение числа строк, повтор...[/yellow]")

    raise ValueError(f"Не удалось перевести блок {index}: {last_error}")


# --------------------------------------------------------------------------
# Glossary / config
# --------------------------------------------------------------------------


def _load_glossary() -> tuple:
    try:
        with open(_4_1_TERMINOLOGY, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return "", []
    return data.get("theme", ""), data.get("terms", [])


def _relevant_terms(lines: list, terms: list) -> str:
    """Only the glossary entries that actually occur in this block."""
    haystack = " ".join(lines).lower()
    hits = [t for t in terms if str(t.get("src", "")).lower() in haystack]
    if not hits:
        return ""
    return "\n".join(
        f'- "{t["src"]}" → "{t["tgt"]}" ({t.get("note", "")})' for t in hits
    )


def _translate_cfg() -> dict:
    try:
        cfg = load_key("translate") or {}
    except Exception:
        cfg = {}
    return {
        "chunk_size": cfg.get("chunk_size", 600),
        "max_lines_per_chunk": cfg.get("max_lines_per_chunk", 10),
        "context_lines_before": cfg.get("context_lines_before", 3),
        "context_lines_after": cfg.get("context_lines_after", 2),
        "respect_timing": cfg.get("respect_timing", True),
    }


def _budget(duration) -> int:
    """Characters the target language can deliver in this line's time slot."""
    if not _translate_cfg()["respect_timing"]:
        return 999
    try:
        duration = float(duration)
    except (TypeError, ValueError):
        return 999
    return max(MIN_BUDGET, int(duration * max_cps()))


if __name__ == "__main__":
    translate_all()
