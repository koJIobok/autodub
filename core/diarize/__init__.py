"""Speaker diarization — who speaks when, and which words belong to whom.

Produces ``output/log/speakers.json``:

```
{
  "enabled": true,
  "source": "pyannote/speaker-diarization-3.1",
  "speakers": [{"id": "SPEAKER_00", "seconds": 123.4, "turns": 42, "words": 810}],
  "turns": [[start, end, "SPEAKER_00"], ...],
  "word_speakers": ["SPEAKER_00", ...]   # aligned with cleaned_chunks row order
}
```

The stage always produces a valid artifact: when diarization is switched off or
unavailable, everything is attributed to a single speaker so that downstream
stages never need to special-case its absence.
"""

from __future__ import annotations

import json
import os

import pandas as pd

from core.utils import *
from core.utils.models import *

SINGLE_SPEAKER = "SPEAKER_00"

# Editable display names live outside the stage artifact so that renaming a
# speaker in the UI does not invalidate the diarization result.
SPEAKER_LABELS = "output/speaker_labels.json"


# ---------------------------------------------------------------- reading


def load_diarization() -> dict:
    """Read the diarization artifact, or a single-speaker stand-in."""
    try:
        with open(_3_SPEAKERS, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {"enabled": False, "speakers": [], "turns": [], "word_speakers": []}


def word_speakers() -> list:
    """Speaker id per word, aligned with the ASR word table."""
    return load_diarization().get("word_speakers", [])


def speaker_ids() -> list:
    return [s["id"] for s in load_diarization().get("speakers", [])]


def load_labels() -> dict:
    try:
        with open(SPEAKER_LABELS, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_labels(labels: dict) -> None:
    os.makedirs(os.path.dirname(SPEAKER_LABELS) or ".", exist_ok=True)
    with open(SPEAKER_LABELS, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)


def display_name(speaker_id: str) -> str:
    """Human name for a speaker, falling back to a numbered default."""
    labels = load_labels()
    if speaker_id in labels and str(labels[speaker_id]).strip():
        return str(labels[speaker_id]).strip()
    try:
        return f"Спикер {int(str(speaker_id).rsplit('_', 1)[-1]) + 1}"
    except (ValueError, IndexError):
        return str(speaker_id)


# ---------------------------------------------------------------- running


def diarize_main() -> None:
    df = pd.read_excel(_2_CLEANED_CHUNKS)
    n_words = len(df)

    if not load_key("diarize.enabled"):
        rprint("[yellow]Диаризация отключена в настройках — один спикер.[/yellow]")
        _write_single_speaker(df, reason="disabled")
        return

    token = str(load_key("huggingface.token") or "").strip()
    if not token:
        rprint(
            "[yellow]⚠️ Не задан huggingface.token — диаризация пропущена, "
            "весь текст отнесён к одному спикеру.[/yellow]"
        )
        _write_single_speaker(df, reason="no_token")
        return

    audio_path = (
        _VOCAL_AUDIO_FILE if os.path.exists(_VOCAL_AUDIO_FILE) else _RAW_AUDIO_FILE
    )
    turns = _run_pyannote(audio_path, token)
    if not turns:
        rprint("[yellow]⚠️ Диаризация не нашла реплик — один спикер.[/yellow]")
        _write_single_speaker(df, reason="empty")
        return

    assigned = _assign_words(df, turns)
    _write(df, turns, assigned, source=str(load_key("diarize.model")))


def _run_pyannote(audio_path: str, token: str) -> list:
    """Return [(start, end, speaker_id), ...] sorted by start time."""
    import torch
    from pyannote.audio import Pipeline

    model_id = str(load_key("diarize.model"))
    rprint(f"[cyan]🗣️ Диаризация: {model_id} на {audio_path}[/cyan]")

    # pyannote 4.x renamed `use_auth_token` to `token`; support both.
    try:
        pipeline = Pipeline.from_pretrained(model_id, token=token)
    except TypeError:
        pipeline = Pipeline.from_pretrained(model_id, use_auth_token=token)

    if pipeline is None:
        raise RuntimeError(
            f"Не удалось загрузить {model_id}. Примите условия модели на "
            "huggingface.co и проверьте токен в настройках."
        )

    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
        rprint("[green]▶️ Диаризация на GPU[/green]")

    kwargs = {}
    for cfg_key, arg in (
        ("diarize.num_speakers", "num_speakers"),
        ("diarize.min_speakers", "min_speakers"),
        ("diarize.max_speakers", "max_speakers"),
    ):
        value = load_key(cfg_key)
        if value:
            kwargs[arg] = int(value)

    check_cancel()
    annotation = pipeline(audio_path, **kwargs)

    turns = [
        (float(turn.start), float(turn.end), str(speaker))
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]
    turns.sort(key=lambda t: t[0])
    rprint(f"[green]✅ Найдено реплик: {len(turns)}[/green]")
    return turns


def _assign_words(df: pd.DataFrame, turns: list) -> list:
    """Attribute each word to the speaker whose turn overlaps it the most.

    Words that fall into a gap between turns (breaths, ASR padding) inherit the
    previous word's speaker, which keeps runs of speech contiguous.
    """
    assigned = []
    previous = turns[0][2]
    cursor = 0

    for start, end in zip(df["start"], df["end"]):
        start, end = float(start), float(end)

        # Turns are sorted, so the search window only ever moves forward.
        while cursor + 1 < len(turns) and turns[cursor][1] < start:
            cursor += 1

        best_speaker, best_overlap = None, 0.0
        for t_start, t_end, speaker in turns[cursor:]:
            if t_start > end:
                break
            overlap = min(end, t_end) - max(start, t_start)
            if overlap > best_overlap:
                best_speaker, best_overlap = speaker, overlap

        previous = best_speaker or previous
        assigned.append(previous)

    return assigned


def _write(df: pd.DataFrame, turns: list, assigned: list, source: str) -> None:
    ids = sorted({speaker for _, _, speaker in turns} | set(assigned))
    speakers = []
    for sid in ids:
        speakers.append(
            {
                "id": sid,
                "seconds": round(
                    sum(e - s for s, e, spk in turns if spk == sid), 2
                ),
                "turns": sum(1 for _, _, spk in turns if spk == sid),
                "words": sum(1 for spk in assigned if spk == sid),
            }
        )
    speakers.sort(key=lambda s: s["seconds"], reverse=True)

    payload = {
        "enabled": True,
        "source": source,
        "speakers": speakers,
        "turns": [[round(s, 3), round(e, 3), spk] for s, e, spk in turns],
        "word_speakers": assigned,
    }
    _save(payload)

    for s in speakers:
        rprint(
            f"[cyan]{display_name(s['id'])}[/cyan] ({s['id']}): "
            f"{s['seconds']:.0f}с, реплик {s['turns']}, слов {s['words']}"
        )


def _write_single_speaker(df: pd.DataFrame, reason: str) -> None:
    duration = 0.0
    if len(df):
        try:
            duration = float(df["end"].max()) - float(df["start"].min())
        except (KeyError, ValueError):
            duration = 0.0

    _save(
        {
            "enabled": False,
            "source": reason,
            "speakers": [
                {
                    "id": SINGLE_SPEAKER,
                    "seconds": round(duration, 2),
                    "turns": 1,
                    "words": len(df),
                }
            ],
            "turns": [[0.0, round(duration, 3), SINGLE_SPEAKER]],
            "word_speakers": [SINGLE_SPEAKER] * len(df),
        }
    )


def _save(payload: dict) -> None:
    os.makedirs(os.path.dirname(_3_SPEAKERS) or ".", exist_ok=True)
    with open(_3_SPEAKERS, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    rprint(f"[green]💾 Спикеры сохранены → {_3_SPEAKERS}[/green]")


if __name__ == "__main__":
    diarize_main()
