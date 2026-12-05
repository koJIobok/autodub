"""The autodub pipeline: every stage, what it produces, what it depends on.

This module is the single place that describes the graph. Adding a step means
adding one :class:`Stage` here — the UI, the runner and the invalidation logic
all derive from this list. Stages must be declared in topological order.
"""

from __future__ import annotations

import json
import os

from core.pipeline import summaries as sm
from core.pipeline.graph import Pipeline
from core.pipeline.stage import GROUP_DUB, GROUP_INPUT, GROUP_TEXT, Stage
from core.utils.models import *


# --------------------------------------------------------------------------
# Stage bodies that are more than a plain call into an existing module
# --------------------------------------------------------------------------


def _run_input() -> None:
    """Resolve the media file placed in ``output/`` and record it."""
    from core._1_ytdlp import find_media_file, write_input_manifest

    media_file, media_type = find_media_file()
    write_input_manifest(media_file, media_type)
    print(f"Источник: {media_file} ({media_type})")


def _run_asr() -> None:
    from core import _2_asr

    _2_asr.transcribe()


def _run_segment() -> None:
    from core.segment import segment_main

    segment_main()


def _run_glossary() -> None:
    from core import _4_1_summarize

    _4_1_summarize.get_summary()


def _run_translate() -> None:
    from core.translate import translate_all

    translate_all()


def _run_review() -> None:
    from core.review import review_translation

    review_translation()


def _run_split_sub() -> None:
    from core import _5_split_sub

    _5_split_sub.split_for_sub_main()


def _run_gen_sub() -> None:
    from core import _6_gen_sub

    _6_gen_sub.align_timestamp_main()


def _run_burn() -> None:
    from core import _7_sub_into_vid

    _7_sub_into_vid.merge_subtitles_to_video()


def _run_separate() -> None:
    from core.asr_backend.demucs_vl import demucs_audio

    demucs_audio()


def _run_dub_plan() -> None:
    from core import _8_1_audio_task, _8_2_dub_chunks

    _8_1_audio_task.gen_audio_task_main()
    _8_2_dub_chunks.gen_dub_chunks()


def _run_voices() -> None:
    from core.voices import build_voice_references

    build_voice_references()


def _run_tts() -> None:
    from core import _10_gen_audio

    _10_gen_audio.gen_audio()


def _run_mix() -> None:
    from core import _11_merge_audio

    _11_merge_audio.merge_full_audio()


def _run_mux() -> None:
    from core import _12_dub_to_vid

    _12_dub_to_vid.merge_video_audio()


# --------------------------------------------------------------------------
# Stage definitions
# --------------------------------------------------------------------------


def build_stages() -> list[Stage]:
    return [
        # ---------------------------------------------------------- input
        Stage(
            id="input",
            label="Источник",
            group=GROUP_INPUT,
            description="Определяет загруженное видео или аудио и фиксирует его в манифесте.",
            run=_run_input,
            outputs=(_INPUT_MANIFEST,),
            summarize=lambda: sm.input_summary(_INPUT_MANIFEST),
        ),
        # ----------------------------------------------------------- text
        Stage(
            id="asr",
            label="Распознавание речи",
            group=GROUP_TEXT,
            description="WhisperX: транскрипция с таймингом на уровне слов.",
            run=_run_asr,
            outputs=(_2_CLEANED_CHUNKS,),
            depends_on=("input",),
            config_keys=("whisper.model", "whisper.language", "whisper.runtime", "demucs"),
            summarize=lambda: sm.rows(_2_CLEANED_CHUNKS, "слов"),
        ),
        Stage(
            id="diarize",
            label="Разметка спикеров",
            group=GROUP_TEXT,
            description="Определяет, кто говорит, и приписывает спикера каждому слову.",
            run=lambda: __import__(
                "core.diarize", fromlist=["diarize_main"]
            ).diarize_main(),
            outputs=(_3_SPEAKERS,),
            depends_on=("asr",),
            config_keys=("diarize.enabled", "diarize.model", "diarize.num_speakers"),
            optional=True,
            summarize=lambda: sm.speakers_summary(_3_SPEAKERS),
        ),
        Stage(
            id="segment",
            label="Сегментация",
            group=GROUP_TEXT,
            description="Режет поток слов на реплики по паузам, спикерам, пунктуации и смыслу.",
            run=_run_segment,
            outputs=(_4_SEGMENTS, _4_SEGMENT_REPORT),
            depends_on=("asr", "diarize"),
            config_keys=("segment", "max_split_length", "whisper.detected_language"),
            summarize=lambda: sm.segment_summary(_4_SEGMENT_REPORT),
        ),
        Stage(
            id="glossary",
            label="Тема и глоссарий",
            group=GROUP_TEXT,
            description="Краткое содержание видео и список терминов с переводом.",
            run=_run_glossary,
            outputs=(_4_1_TERMINOLOGY,),
            depends_on=("segment",),
            config_keys=("target_language", "summary_length", "api.model"),
            summarize=lambda: sm.json_count(_4_1_TERMINOLOGY, "terms", "терминов"),
        ),
        Stage(
            id="translate",
            label="Перевод",
            group=GROUP_TEXT,
            description="Один проход перевода с учётом темы, глоссария и тайминга реплики.",
            run=_run_translate,
            outputs=(_4_2_TRANSLATION,),
            depends_on=("segment", "glossary"),
            config_keys=("target_language", "api.model", "translate"),
            summarize=lambda: sm.rows(_4_2_TRANSLATION),
        ),
        Stage(
            id="review",
            label="Сверка перевода",
            group=GROUP_TEXT,
            description="Проверяет перевод на пропуски, числа, термины и укладку в тайминг.",
            run=_run_review,
            outputs=(_7_REVIEW,),
            depends_on=("translate",),
            config_keys=("review", "target_language", "api.model"),
            optional=True,
            summarize=lambda: sm.review_summary(_7_REVIEW),
        ),
        Stage(
            id="split_sub",
            label="Нарезка субтитров",
            group=GROUP_TEXT,
            description="Делит длинные реплики на экранные строки с выравниванием пары языков.",
            run=_run_split_sub,
            outputs=(_5_SPLIT_SUB, _5_REMERGED),
            depends_on=("translate", "review"),
            config_keys=("subtitle.max_length", "subtitle.target_multiplier"),
            summarize=lambda: sm.rows(_5_SPLIT_SUB),
        ),
        Stage(
            id="gen_sub",
            label="Тайминг и SRT",
            group=GROUP_TEXT,
            description="Привязывает строки к таймкодам и пишет файлы субтитров.",
            run=_run_gen_sub,
            outputs=(
                _SRC_SRT,
                _TRANS_SRT,
                _SRC_TRANS_SRT,
                _TRANS_SRC_SRT,
                _SRC_SUBS_FOR_AUDIO,
                _TRANS_SUBS_FOR_AUDIO,
            ),
            depends_on=("split_sub", "asr"),
            summarize=lambda: sm.srt_blocks(_TRANS_SRT),
        ),
        Stage(
            id="burn",
            label="Субтитры в видео",
            group=GROUP_TEXT,
            description="Вшивает переведённые субтитры в видеодорожку.",
            run=_run_burn,
            outputs=(_SUB_VIDEO,),
            depends_on=("gen_sub",),
            config_keys=("burn_subtitles", "ffmpeg_gpu"),
            optional=True,
            summarize=lambda: sm.media_info(_SUB_VIDEO),
        ),
        # ------------------------------------------------------------ dub
        Stage(
            id="separate",
            label="Разделение дорожек",
            group=GROUP_DUB,
            description="Demucs: отделяет голос от фоновой музыки для референсов и сведения.",
            run=_run_separate,
            outputs=(_VOCAL_AUDIO_FILE, _BACKGROUND_AUDIO_FILE),
            depends_on=("asr",),
            summarize=lambda: sm.media_info(_VOCAL_AUDIO_FILE),
        ),
        Stage(
            id="dub_plan",
            label="План озвучки",
            group=GROUP_DUB,
            description="Собирает реплики в чанки под тайминг и допустимую скорость речи.",
            run=_run_dub_plan,
            outputs=(_8_1_AUDIO_TASK,),
            depends_on=("gen_sub",),
            config_keys=(
                "speed_factor",
                "min_subtitle_duration",
                "min_trim_duration",
                "tolerance",
            ),
            summarize=lambda: sm.rows(_8_1_AUDIO_TASK, "чанков"),
        ),
        Stage(
            id="voices",
            label="Голоса и предпрослушка",
            group=GROUP_DUB,
            description="Референс на каждого спикера, выбор голоса и проба перед генерацией.",
            run=_run_voices,
            outputs=(_VOICE_REGISTRY, _AUDIO_SPEAKERS_DIR),
            depends_on=("dub_plan", "separate"),
            config_keys=("tts_method", "voices"),
            summarize=lambda: sm.dir_files(_AUDIO_SPEAKERS_DIR, "референсов"),
        ),
        Stage(
            id="tts",
            label="Синтез речи",
            group=GROUP_DUB,
            description="Генерирует речь по репликам и подгоняет темп под тайминг.",
            run=_run_tts,
            outputs=(_AUDIO_SEGS_DIR, _10_TTS_TASKS),
            depends_on=("dub_plan", "voices"),
            config_keys=("tts_method", "speed_factor"),
            summarize=lambda: sm.dir_files(_AUDIO_SEGS_DIR, "сегментов"),
        ),
        Stage(
            id="mix",
            label="Сведение аудио",
            group=GROUP_DUB,
            description="Склеивает сегменты в одну дорожку и пишет субтитры дубляжа.",
            run=_run_mix,
            outputs=(_DUB_AUDIO, _DUB_SRT),
            depends_on=("tts",),
            summarize=lambda: sm.media_info(_DUB_AUDIO),
        ),
        Stage(
            id="mux",
            label="Сборка видео",
            group=GROUP_DUB,
            description="Микширует дубляж с фоном и собирает финальное видео.",
            run=_run_mux,
            outputs=(_DUB_VIDEO,),
            depends_on=("mix", "separate"),
            config_keys=("burn_subtitles", "ffmpeg_gpu"),
            optional=True,
            summarize=lambda: sm.media_info(_DUB_VIDEO),
        ),
    ]


def build_pipeline() -> Pipeline:
    """Construct the pipeline, trimming stages that do not apply to the input.

    Audio-only inputs have no video to burn subtitles into or mux a dub back
    onto, so those stages are dropped rather than left permanently pending.
    """
    stages = build_stages()

    if _is_audio_only():
        drop = {"burn", "mux"}
        stages = [s for s in stages if s.id not in drop]
        stages = [
            Stage(
                **{
                    **{f: getattr(s, f) for f in Stage.__dataclass_fields__},
                    "depends_on": tuple(d for d in s.depends_on if d not in drop),
                }
            )
            for s in stages
        ]

    return Pipeline(stages)


def _is_audio_only() -> bool:
    """Read the input manifest directly — cheap and safe before any stage runs."""
    try:
        with open(_INPUT_MANIFEST, "r", encoding="utf-8") as f:
            return json.load(f).get("type") == "audio"
    except (OSError, json.JSONDecodeError):
        return False


def has_media_input() -> bool:
    """True when a media file is present, i.e. the pipeline can start at all."""
    from core._1_ytdlp import find_media_file

    try:
        find_media_file()
        return True
    except Exception:
        return False


def artifact_exists(path: str) -> bool:
    return os.path.exists(path)
