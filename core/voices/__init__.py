"""Voices stage — one voice per speaker, cloned or preset, auditioned first."""

from __future__ import annotations

import json
import os

import pandas as pd

from core.voices.backends import (
    BACKENDS,
    CLONE,
    PRESET,
    cloning_backends,
    get_backend,
    preset_backends,
)
from core.voices.references import (
    build_all_references,
    reference_cfg,
    reference_for,
    reference_paths,
)
from core.utils import *
from core.utils.models import *

__all__ = [
    "build_voice_references",
    "synthesize",
    "preview",
    "load_registry",
    "save_registry",
    "voice_for",
    "speakers_in_plan",
    "ensure_ready",
    "confirm_voices",
    "is_confirmed",
    "BACKENDS",
    "CLONE",
    "PRESET",
    "cloning_backends",
    "preset_backends",
    "reference_for",
    "reference_paths",
]

DEFAULT_SPEAKER = "SPEAKER_00"


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------


def load_registry() -> dict:
    try:
        with open(_VOICE_REGISTRY, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        data = {}
    data.setdefault("speakers", {})
    data.setdefault("confirmed", False)
    return data


def save_registry(data: dict) -> None:
    os.makedirs(os.path.dirname(_VOICE_REGISTRY) or ".", exist_ok=True)
    with open(_VOICE_REGISTRY, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def voice_for(speaker: str) -> dict:
    registry = load_registry()
    entry = registry["speakers"].get(str(speaker))
    if entry:
        return entry
    # Unknown speaker (e.g. diarization re-run after the registry was written):
    # fall back to any configured voice rather than failing the whole dub.
    if registry["speakers"]:
        return next(iter(registry["speakers"].values()))
    return default_entry(str(speaker))


def default_entry(speaker: str) -> dict:
    cfg = _voices_cfg()
    mode = cfg["default_mode"]
    backend_id = cfg["clone_backend"] if mode == CLONE else load_key("tts_method")

    backend = BACKENDS.get(backend_id)
    if backend is None or not backend.supports(mode):
        # Configured backend cannot do what the default mode asks — pick the
        # first backend that can, so the entry is always usable.
        candidates = cloning_backends() if mode == CLONE else preset_backends()
        backend = candidates[0] if candidates else BACKENDS["edge_tts"]
        backend_id = backend.id

    return {
        "speaker": speaker,
        "mode": mode,
        "backend": backend_id,
        "preset": "",
        "ref_audio": None,
        "ref_text": "",
        "speed": 1.0,
    }


def confirm_voices(value: bool = True) -> None:
    registry = load_registry()
    registry["confirmed"] = bool(value)
    save_registry(registry)


def is_confirmed() -> bool:
    return bool(load_registry().get("confirmed"))


# --------------------------------------------------------------------------
# Stage
# --------------------------------------------------------------------------


def speakers_in_plan(tasks: pd.DataFrame = None) -> list:
    """Speakers that actually appear in the dubbing plan, most lines first."""
    if tasks is None:
        tasks = _load_tasks()
    counts = tasks["speaker"].astype(str).value_counts()
    return list(counts.index)


def build_voice_references() -> None:
    tasks = _load_tasks()
    speakers = speakers_in_plan(tasks)
    rprint(f"[cyan]🎚️ Голоса: {len(speakers)} спикер(ов) в плане озвучки[/cyan]")

    built = build_all_references(tasks)

    registry = load_registry()
    previous_cast = set(registry["speakers"])
    kept = {}
    for speaker in speakers:
        entry = registry["speakers"].get(speaker) or default_entry(speaker)
        entry["speaker"] = speaker
        wav, text = reference_for(speaker)
        entry["ref_audio"] = wav
        entry["ref_text"] = text

        if entry["mode"] == CLONE and not wav:
            rprint(
                f"[yellow]⚠️ {speaker}: нет референса, переключаю на готовый голос[/yellow]"
            )
            fallback = default_entry(speaker)
            fallback["mode"] = PRESET
            fallback["backend"] = load_key("tts_method")
            if not BACKENDS.get(fallback["backend"], BACKENDS["edge_tts"]).supports(PRESET):
                fallback["backend"] = "edge_tts"
            entry = fallback

        kept[speaker] = entry

    # A changed cast means the previous audition no longer covers everyone.
    if set(kept) != previous_cast:
        registry["confirmed"] = False
    registry["speakers"] = kept
    save_registry(registry)

    rprint(f"[green]💾 Реестр голосов сохранён → {_VOICE_REGISTRY}[/green]")
    for speaker, entry in kept.items():
        backend = BACKENDS.get(entry["backend"])
        rprint(
            f"  {speaker}: {entry['mode']} · "
            f"{backend.label if backend else entry['backend']}"
            + (f" · {os.path.basename(entry['ref_audio'])}" if entry.get("ref_audio") else "")
        )
    if not built:
        rprint("[yellow]⚠️ Референсы не собраны — клонирование будет недоступно[/yellow]")


def ensure_ready() -> None:
    """Fail before synthesising anything if a speaker has no usable voice."""
    registry = load_registry()
    if not registry["speakers"]:
        raise ValueError(
            "Не настроены голоса. Выполните этап «Голоса и предпрослушка»."
        )

    problems = []
    for speaker, entry in registry["speakers"].items():
        backend = BACKENDS.get(entry.get("backend"))
        if backend is None:
            problems.append(f"{speaker}: неизвестный бэкенд {entry.get('backend')}")
            continue
        ok, reason = backend.available()
        if not ok:
            problems.append(f"{speaker}: {backend.label} — {reason}")
        if entry.get("mode") == CLONE and not entry.get("ref_audio"):
            problems.append(f"{speaker}: нет референса для клонирования")

    if problems:
        raise ValueError("Голоса не готовы:\n- " + "\n- ".join(problems))


# --------------------------------------------------------------------------
# Synthesis
# --------------------------------------------------------------------------


def synthesize(text: str, save_as: str, speaker: str = DEFAULT_SPEAKER) -> None:
    """Render one line in the voice assigned to ``speaker``."""
    entry = voice_for(speaker)
    backend = get_backend(entry["backend"])
    os.makedirs(os.path.dirname(save_as) or ".", exist_ok=True)
    backend.synth(text, save_as, entry)


def preview(speaker: str, text: str, entry: dict = None) -> str:
    """Synthesise a single audition line and return its path.

    ``entry`` lets the UI try a voice that has not been saved to the registry
    yet, so listening does not commit the choice.
    """
    entry = entry or voice_for(speaker)
    os.makedirs(_AUDIO_PREVIEW_DIR, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(speaker))
    path = os.path.join(_AUDIO_PREVIEW_DIR, f"{safe}.wav")
    if os.path.exists(path):
        os.remove(path)
    get_backend(entry["backend"]).synth(text, path, entry)
    return path


def sample_line(speaker: str) -> str:
    """A real line of this speaker, to make the audition representative."""
    try:
        tasks = _load_tasks()
    except Exception:
        return "Проверка голоса перед озвучкой."
    rows = tasks[tasks["speaker"].astype(str) == str(speaker)]
    for _, row in rows.iterrows():
        text = str(row.get("text", "")).strip()
        if 20 <= len(text) <= 140:
            return text
    if len(rows):
        return str(rows.iloc[0].get("text", "")).strip() or "Проверка голоса."
    return "Проверка голоса перед озвучкой."


# --------------------------------------------------------------------------


def _load_tasks() -> pd.DataFrame:
    tasks = pd.read_excel(_8_1_AUDIO_TASK)
    if "speaker" not in tasks.columns:
        tasks["speaker"] = DEFAULT_SPEAKER
    tasks["speaker"] = tasks["speaker"].fillna(DEFAULT_SPEAKER).astype(str)
    return tasks


def _voices_cfg() -> dict:
    try:
        cfg = load_key("voices") or {}
    except Exception:
        cfg = {}
    return {
        "default_mode": cfg.get("default_mode", CLONE),
        "clone_backend": cfg.get("clone_backend", "f5tts_local"),
    }


if __name__ == "__main__":
    build_voice_references()
