"""Translation review stage — deterministic checks plus an LLM second opinion.

The artifact this stage writes, ``output/log/review.xlsx``, is what the rest of
the pipeline consumes: its ``final`` column is the authoritative translation.
Accepting a suggestion in the UI edits that column, which marks everything
downstream stale without touching the translation stage itself.
"""

from __future__ import annotations

import concurrent.futures
import json
import os

import pandas as pd

from core.review.checks import (
    HIGH,
    LOW,
    MEDIUM,
    NONE,
    SEVERITY_ORDER,
    check_line,
    target_is_cyrillic,
    worst,
)
from core.review.prompt import get_review_prompt
from core.utils import *
from core.utils.models import *

__all__ = ["review_translation", "load_final_translation", "REVIEW_COLUMNS"]

REVIEW_COLUMNS = [
    "index",
    "Source",
    "Translation",
    "final",
    "severity",
    "issues",
    "suggestion",
    "start",
    "end",
    "duration",
    "speaker",
]

LLM_BATCH = 12


def load_final_translation() -> pd.DataFrame:
    """Translations as they stand after review, falling back to the raw pass.

    Downstream stages call this instead of reading the translation artifact
    directly, so that accepted corrections actually reach the subtitles.
    """
    if os.path.exists(_7_REVIEW):
        df = pd.read_excel(_7_REVIEW)
        if "final" in df.columns:
            df = df.copy()
            df["Translation"] = [
                str(final).strip() if str(final).strip() and str(final) != "nan"
                else str(original)
                for final, original in zip(df["final"], df["Translation"])
            ]
            return df
    return pd.read_excel(_4_2_TRANSLATION)


def review_translation() -> None:
    df = pd.read_excel(_4_2_TRANSLATION)
    terms = _load_terms()
    cfg = _review_cfg()
    cyrillic = target_is_cyrillic(load_key("target_language"))

    rprint(f"[cyan]🔎 Сверка перевода: {len(df)} строк[/cyan]")

    severities, issue_lists = [], []
    for source, translation, duration in zip(
        df["Source"], df["Translation"], df["duration"]
    ):
        severity, issues = check_line(
            source,
            translation,
            duration,
            terms,
            cyrillic,
            float(cfg["max_length_ratio"]),
        )
        severities.append(severity)
        issue_lists.append(issues)

    suggestions = [""] * len(df)
    if cfg["llm_review"]:
        llm_findings = _llm_review(df)
        for i, finding in llm_findings.items():
            if not finding:
                continue
            note = str(finding.get("issue", "")).strip()
            verdict = str(finding.get("verdict", "ok")).lower()
            mapped = {"ok": NONE, "minor": LOW, "major": HIGH}.get(verdict, NONE)
            if note and mapped != NONE:
                issue_lists[i].append(note)
            severities[i] = worst(severities[i], mapped)
            suggestions[i] = str(finding.get("suggestion", "")).strip()

    out = pd.DataFrame(
        {
            "index": df["index"] if "index" in df.columns else range(1, len(df) + 1),
            "Source": df["Source"],
            "Translation": df["Translation"],
            "final": df["Translation"],
            "severity": severities,
            "issues": ["; ".join(items) for items in issue_lists],
            "suggestion": suggestions,
            "start": df["start"],
            "end": df["end"],
            "duration": df["duration"],
            "speaker": df["speaker"],
        }
    )

    os.makedirs(os.path.dirname(_7_REVIEW) or ".", exist_ok=True)
    out.to_excel(_7_REVIEW, index=False)

    counts = out["severity"].value_counts().to_dict()
    rprint(
        f"[green]💾 Сверка сохранена → {_7_REVIEW}[/green]\n"
        f"критичных: {counts.get(HIGH, 0)}, "
        f"средних: {counts.get(MEDIUM, 0)}, "
        f"мелких: {counts.get(LOW, 0)}, "
        f"чисто: {counts.get(NONE, 0)}"
    )


# --------------------------------------------------------------------------
# LLM pass
# --------------------------------------------------------------------------


def _llm_review(df: pd.DataFrame) -> dict:
    batches = [
        list(range(i, min(i + LLM_BATCH, len(df))))
        for i in range(0, len(df), LLM_BATCH)
    ]
    theme = _load_theme()
    workers = max(1, int(load_key("max_workers")))
    findings: dict = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_review_batch, df, batch, theme): batch
            for batch in batches
        }
        try:
            for future in concurrent.futures.as_completed(futures):
                check_cancel()
                findings.update(future.result())
        except BaseException:
            for future in futures:
                future.cancel()
            raise

    return findings


def _review_batch(df: pd.DataFrame, rows: list, theme: str) -> dict:
    check_cancel()
    pairs = [
        (str(df["Source"].iloc[i]), str(df["Translation"].iloc[i])) for i in rows
    ]

    def valid(response):
        missing = [str(n) for n in range(1, len(rows) + 1) if str(n) not in response]
        if missing:
            return {"status": "error", "message": f"Missing entries: {missing}"}
        return {"status": "success", "message": "ok"}

    try:
        response = ask_gpt(
            get_review_prompt(pairs, theme),
            resp_type="json",
            valid_def=valid,
            log_title="review",
        )
    except Exception as exc:
        rprint(f"[yellow]⚠️ LLM-сверка блока пропущена: {exc}[/yellow]")
        return {}

    return {row: response.get(str(n + 1), {}) for n, row in enumerate(rows)}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _load_terms() -> list:
    try:
        with open(_4_1_TERMINOLOGY, "r", encoding="utf-8") as f:
            return json.load(f).get("terms", [])
    except (OSError, json.JSONDecodeError):
        return []


def _load_theme() -> str:
    try:
        with open(_4_1_TERMINOLOGY, "r", encoding="utf-8") as f:
            return json.load(f).get("theme", "")
    except (OSError, json.JSONDecodeError):
        return ""


def _review_cfg() -> dict:
    try:
        cfg = load_key("review") or {}
    except Exception:
        cfg = {}
    return {
        "enabled": cfg.get("enabled", True),
        "llm_review": cfg.get("llm_review", True),
        "max_length_ratio": cfg.get("max_length_ratio", 1.6),
    }


def severity_rank(value: str) -> int:
    return SEVERITY_ORDER.get(str(value), 0)


if __name__ == "__main__":
    review_translation()
