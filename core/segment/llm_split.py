"""Binary LLM split for chunks that neither pauses nor syntax could break.

The original project asked the model to place ``ceil(tokens / 20)`` markers in a
single call. On a long unpunctuated blob the model reliably returned far fewer
markers than requested, the fuzzy back-mapping degraded, and the oversized chunk
survived. Here the model is only ever asked for **one** split point, and the
caller recurses — so a chunk needing six cuts costs six cheap, verifiable calls
instead of one call that silently under-delivers.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Optional

from core.utils import ask_gpt, load_key, rprint

MARKER = "[br]"


def get_binary_split_prompt(text: str) -> str:
    language = load_key("whisper.detected_language")
    return f"""
## Role
You are a professional subtitle segmenter working in **{language}**.

## Task
Insert exactly ONE `{MARKER}` marker into the text below, at the single best
place to cut it into two subtitle lines.

Rules:
1. Cut at a natural boundary: sentence end, clause boundary, conjunction, or
   before a new thought.
2. Keep the two halves roughly balanced — neither half shorter than 3 words.
3. Reproduce the text EXACTLY, character for character. Do not fix spelling,
   punctuation, capitalisation or word order. The only change is the inserted
   `{MARKER}`.
4. Insert exactly one marker. Not zero, not two.

## Text
<text>
{text}
</text>

## Output in only JSON format and no other text
```json
{{
    "analysis": "One short sentence on where the natural boundary is",
    "split": "the text with exactly one {MARKER} inserted"
}}
```

Note: Start your answer with ```json and end with ```, do not add any other text.
""".strip()


def _valid(response: dict) -> dict:
    if "split" not in response:
        return {"status": "error", "message": "Missing required key: `split`"}
    if response["split"].count(MARKER) != 1:
        return {
            "status": "error",
            "message": f"Expected exactly one {MARKER}, got "
            f"{response['split'].count(MARKER)}",
        }
    return {"status": "success", "message": "ok"}


def llm_split_point(text: str) -> Optional[int]:
    """Character offset in ``text`` where the model wants to cut, or None.

    The model is asked to echo the text verbatim, but never quite does. The
    returned offset is therefore recovered by aligning the model's left half
    against the original rather than trusting its output literally.
    """
    try:
        response = ask_gpt(
            get_binary_split_prompt(text),
            resp_type="json",
            valid_def=_valid,
            log_title="segment_split",
        )
    except Exception as exc:
        rprint(f"[yellow]⚠️ LLM-разрез не удался: {exc}[/yellow]")
        return None

    left_text = response["split"].split(MARKER)[0].strip()
    if not left_text:
        return None

    offset = _align_offset(text, left_text)
    if offset is None:
        rprint("[yellow]⚠️ Не удалось сопоставить ответ LLM с оригиналом[/yellow]")
    return offset


def _align_offset(original: str, left: str, min_ratio: float = 0.85) -> Optional[int]:
    """Find where ``left`` ends inside ``original``.

    Searches only near the length of ``left`` — the model may reword slightly,
    but it cannot legitimately move the boundary far from where its own left
    half ends.
    """
    target = len(left)
    window = max(20, int(target * 0.35))
    lo = max(1, target - window)
    hi = min(len(original) - 1, target + window)
    if lo >= hi:
        return None

    best_offset, best_ratio = None, 0.0
    for offset in range(lo, hi + 1):
        ratio = SequenceMatcher(None, original[:offset], left).ratio()
        if ratio > best_ratio:
            best_ratio, best_offset = ratio, offset

    if best_ratio < min_ratio:
        rprint(
            f"[yellow]⚠️ Низкое совпадение точки разреза: {best_ratio:.2f}[/yellow]"
        )
        return None
    return best_offset
