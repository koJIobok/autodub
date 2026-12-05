"""Length and reading-speed metrics shared by segmentation, review and dubbing."""

from __future__ import annotations

from core.utils.config_utils import load_key

# Sentence-final punctuation across the supported scripts.
SENTENCE_END = ".!?…。！？"
CLAUSE_END = ",;:—、，；："


def char_weight(char: str) -> float:
    """Visual/reading weight of a single character.

    CJK glyphs carry far more information per character than Latin ones, so a
    plain ``len()`` would treat a dense Chinese line as short. Weights follow
    the convention inherited from the original project.
    """
    code = ord(char)
    if 0x4E00 <= code <= 0x9FFF or 0x3040 <= code <= 0x30FF:  # Chinese / Japanese
        return 1.75
    if 0xAC00 <= code <= 0xD7A3 or 0x1100 <= code <= 0x11FF:  # Korean
        return 1.5
    if 0x0E00 <= code <= 0x0E7F:  # Thai
        return 1.0
    if 0xFF01 <= code <= 0xFF5E:  # full-width symbols
        return 1.75
    return 1.0


def calc_len(text) -> float:
    """Weighted length of a line."""
    return sum(char_weight(c) for c in str(text))


def max_cps(language: str = None) -> float:
    """Characters per second the target language tolerates on screen.

    Falls back to the ``default`` profile so that an unlisted target language
    still gets a sane limit instead of raising.
    """
    if language is None:
        language = load_key("target_language")
    try:
        profiles = load_key("lang_profiles")
    except Exception:
        return 20.0
    profile = profiles.get(language) or profiles.get("default") or {}
    return float(profile.get("max_cps", 20.0))


def cps(text, duration: float) -> float:
    """Reading speed of a line in weighted characters per second."""
    if not duration or duration <= 0:
        return float("inf")
    return calc_len(text) / duration


def ends_sentence(word: str) -> bool:
    return str(word).rstrip('"\'»)]').endswith(tuple(SENTENCE_END))


def ends_clause(word: str) -> bool:
    return str(word).rstrip('"\'»)]').endswith(tuple(CLAUSE_END))


def segment_limits() -> dict:
    """Chunk limits from config, with defaults for a partially edited config."""
    try:
        cfg = load_key("segment") or {}
    except Exception:
        cfg = {}
    return {
        "max_duration": float(cfg.get("max_duration", 8.0)),
        "min_duration": float(cfg.get("min_duration", 1.0)),
        "max_chars": float(cfg.get("max_chars", 90)),
        "min_pause": float(cfg.get("min_pause", 0.18)),
        "pause_percentile": float(cfg.get("pause_percentile", 60)),
        "llm_split": bool(cfg.get("llm_split", True)),
        "mechanical_fallback": bool(cfg.get("mechanical_fallback", True)),
    }
