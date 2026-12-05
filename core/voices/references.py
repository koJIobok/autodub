"""Per-speaker reference audio for voice cloning.

The original project handed every cloning backend a *different* reference for
every line — ``output/audio/refers/{number}.wav``. That makes the cloned timbre
drift from line to line and fails outright on short or noisy segments. Here each
speaker gets one reference, assembled once from their best clips, and every line
of that speaker is synthesised against it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.utils import *
from core.utils.models import *

SILENCE_BETWEEN_CLIPS = 0.2  # seconds


@dataclass
class Clip:
    number: int
    start: float
    end: float
    text: str
    score: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def reference_paths(speaker: str) -> tuple:
    """(wav, txt) paths of a speaker's reference material."""
    safe = _safe_name(speaker)
    return (
        os.path.join(_AUDIO_SPEAKERS_DIR, f"{safe}.wav"),
        os.path.join(_AUDIO_SPEAKERS_DIR, f"{safe}.txt"),
    )


def reference_for(speaker: str) -> tuple:
    """(wav_path, transcript) for a speaker, or (None, '') if not built yet."""
    wav, txt = reference_paths(speaker)
    if not os.path.exists(wav):
        return None, ""
    transcript = ""
    if os.path.exists(txt):
        with open(txt, "r", encoding="utf-8") as f:
            transcript = f.read().strip()
    return wav, transcript


def build_all_references(tasks: pd.DataFrame) -> dict:
    """Build one reference clip per speaker. Returns {speaker: wav_path}."""
    import soundfile as sf

    os.makedirs(_AUDIO_SPEAKERS_DIR, exist_ok=True)

    source = _VOCAL_AUDIO_FILE if os.path.exists(_VOCAL_AUDIO_FILE) else _RAW_AUDIO_FILE
    if not os.path.exists(source):
        raise FileNotFoundError(
            f"Нет исходного аудио ({source}). Выполните этапы «Распознавание речи» "
            "и «Разделение дорожек»."
        )

    data, sample_rate = sf.read(source)
    if data.ndim > 1:
        data = data.mean(axis=1)

    cfg = reference_cfg()
    built = {}
    for speaker, rows in tasks.groupby("speaker", dropna=False):
        speaker = str(speaker)
        clips = _pick_clips(rows, data, sample_rate, cfg)
        if not clips:
            rprint(f"[yellow]⚠️ {speaker}: не нашлось подходящих фрагментов[/yellow]")
            continue
        path = _write_reference(speaker, clips, data, sample_rate)
        built[speaker] = path
        total = sum(c.duration for c in clips)
        rprint(
            f"[green]🎤 {speaker}: референс из {len(clips)} фрагм. "
            f"({total:.1f}с) → {path}[/green]"
        )
    return built


def reference_cfg() -> dict:
    try:
        cfg = load_key("voices") or {}
    except Exception:
        cfg = {}
    return {
        "reference_seconds": float(cfg.get("reference_seconds", 12)),
        "max_reference_clips": int(cfg.get("max_reference_clips", 4)),
        "min_clip_seconds": float(cfg.get("min_clip_seconds", 1.5)),
    }


# --------------------------------------------------------------------------


def _pick_clips(rows: pd.DataFrame, data, sample_rate: int, cfg: dict) -> list:
    """Choose the cleanest, best-sized clips for a speaker.

    Scored on loudness and on how close the clip is to the sweet spot for
    cloning — long enough to carry prosody, short enough to stay clean.
    """
    candidates = []
    for _, row in rows.iterrows():
        start = _to_seconds(row["start_time"])
        end = _to_seconds(row["end_time"])
        duration = end - start
        if duration < cfg["min_clip_seconds"]:
            continue

        segment = data[int(start * sample_rate) : int(end * sample_rate)]
        if segment.size == 0:
            continue

        rms = float(np.sqrt(np.mean(np.square(segment))))
        if rms < 1e-4:  # effectively silence
            continue
        peak = float(np.max(np.abs(segment)))
        if peak > 0.995:  # clipped
            continue

        # Prefer 2-6s: shorter clips lose prosody, longer ones invite noise.
        length_score = 1.0 - min(abs(duration - 4.0) / 4.0, 1.0)
        candidates.append(
            Clip(
                number=int(row["number"]),
                start=start,
                end=end,
                text=str(row.get("origin", "") or "").strip(),
                score=rms * 4 + length_score,
            )
        )

    candidates.sort(key=lambda c: c.score, reverse=True)

    selected, total = [], 0.0
    for clip in candidates:
        if len(selected) >= cfg["max_reference_clips"]:
            break
        if total >= cfg["reference_seconds"]:
            break
        selected.append(clip)
        total += clip.duration

    # Play the reference back in the order it was spoken — a jumbled reference
    # confuses backends that condition on the transcript.
    selected.sort(key=lambda c: c.start)
    return selected


def _write_reference(speaker: str, clips: list, data, sample_rate: int) -> str:
    import soundfile as sf

    wav_path, txt_path = reference_paths(speaker)
    gap = np.zeros(int(SILENCE_BETWEEN_CLIPS * sample_rate), dtype=data.dtype)

    pieces = []
    for i, clip in enumerate(clips):
        if i:
            pieces.append(gap)
        pieces.append(data[int(clip.start * sample_rate) : int(clip.end * sample_rate)])

    audio = np.concatenate(pieces) if pieces else np.zeros(1, dtype=data.dtype)
    audio = _normalize(audio)

    sf.write(wav_path, audio, sample_rate)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(" ".join(c.text for c in clips if c.text).strip())
    return wav_path


def _normalize(audio, target_peak: float = 0.95):
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak <= 0:
        return audio
    return audio * (target_peak / peak)


def _to_seconds(value) -> float:
    """Parse ``HH:MM:SS.mmm`` (or ``,mmm``) as produced by the dub plan."""
    text = str(value).strip().replace(",", ".")
    parts = text.split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        return float(text)
    except ValueError:
        return 0.0


def _safe_name(speaker: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(speaker))
