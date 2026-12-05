"""Deterministic translation checks — fast, free, and run before any LLM pass.

These catch the failure modes that a language model is bad at noticing in its
own output: a dropped digit, a glossary term rendered three different ways, a
line that simply came back in the source language, or one that cannot physically
be read inside its time slot.
"""

from __future__ import annotations

import re
import unicodedata

from core.segment.metrics import calc_len, max_cps

NONE, LOW, MEDIUM, HIGH = "none", "low", "medium", "high"
SEVERITY_ORDER = {NONE: 0, LOW: 1, MEDIUM: 2, HIGH: 3}

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_LATIN_RUN = re.compile(r"[A-Za-z][A-Za-z'’\-]{2,}")


def worst(*severities: str) -> str:
    return max(severities, key=lambda s: SEVERITY_ORDER.get(s, 0), default=NONE)


def check_line(
    source: str,
    translation: str,
    duration: float,
    terms: list,
    target_is_cyrillic: bool,
    length_ratio_limit: float,
) -> tuple:
    """Return ``(severity, [issue, ...])`` for one translated line."""
    issues: list = []
    severity = NONE
    source, translation = str(source).strip(), str(translation).strip()

    if not translation:
        return HIGH, ["перевод пуст"]

    if _normalize(translation) == _normalize(source) and len(source) > 8:
        issues.append("строка не переведена — совпадает с оригиналом")
        severity = worst(severity, HIGH)

    missing_numbers = _number_diff(source, translation)
    if missing_numbers:
        issues.append(f"потеряны или изменены числа: {', '.join(missing_numbers)}")
        severity = worst(severity, HIGH)

    for term in terms:
        src_term = str(term.get("src", "")).strip()
        tgt_term = str(term.get("tgt", "")).strip()
        if not src_term or not tgt_term:
            continue
        if src_term.lower() in source.lower() and tgt_term.lower() not in translation.lower():
            issues.append(f'термин "{src_term}" переведён не по глоссарию ("{tgt_term}")')
            severity = worst(severity, MEDIUM)

    if target_is_cyrillic:
        leftovers = [
            word
            for word in _LATIN_RUN.findall(translation)
            if not _term_allows(word, terms)
        ]
        if leftovers:
            issues.append(f"латиница в переводе: {', '.join(sorted(set(leftovers))[:5])}")
            severity = worst(severity, LOW)

    speed = _cps(translation, duration)
    limit = max_cps()
    if speed > limit * length_ratio_limit:
        issues.append(f"не укладывается в тайминг: {speed:.0f} симв/с при лимите {limit:.0f}")
        severity = worst(severity, HIGH)
    elif speed > limit:
        issues.append(f"плотная строка: {speed:.0f} симв/с при лимите {limit:.0f}")
        severity = worst(severity, MEDIUM)

    return severity, issues


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return re.sub(r"[^\w]+", "", text)


def _number_diff(source: str, translation: str) -> list:
    """Numbers present in the source but not in the translation.

    Digit grouping and decimal marks differ between locales, so both sides are
    reduced to bare digits before comparison.
    """
    def digits(text):
        return [re.sub(r"[.,]", "", n) for n in _NUMBER.findall(text)]

    target = digits(translation)
    missing = []
    for number in digits(source):
        if number in target:
            target.remove(number)
        else:
            missing.append(number)
    return missing


def _term_allows(word: str, terms: list) -> bool:
    """True when a Latin word is legitimately kept, per the glossary."""
    lowered = word.lower()
    for term in terms:
        if lowered in str(term.get("tgt", "")).lower():
            return True
        if lowered in str(term.get("src", "")).lower():
            return True
    return False


def _cps(text: str, duration) -> float:
    try:
        duration = float(duration)
    except (TypeError, ValueError):
        return 0.0
    if duration <= 0:
        return 0.0
    return calc_len(text) / duration


_CYRILLIC_NAMES = (
    "русск", "украін", "україн", "болгарск", "сербск", "македонск", "белорус",
    "russian", "ukrainian", "bulgarian", "serbian", "macedonian", "belarusian",
)


def target_is_cyrillic(target_language: str) -> bool:
    """Whether the target language is written in Cyrillic.

    ``target_language`` is free-form natural language in config, so accept both
    an endonym written in Cyrillic and an English name.
    """
    name = str(target_language)
    if re.search(r"[Ѐ-ӿ]", name):
        return True
    lowered = name.lower()
    return any(key in lowered for key in _CYRILLIC_NAMES)
