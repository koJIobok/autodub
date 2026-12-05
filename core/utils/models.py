# ------------------------------------------
# Intermediate artifacts produced by the pipeline.
# Every path here is an artifact of exactly one stage (see core/pipeline/registry.py).
# ------------------------------------------

_INPUT_MANIFEST = "output/input_manifest.json"

_2_CLEANED_CHUNKS = "output/log/cleaned_chunks.xlsx"
_3_SPEAKERS = "output/log/speakers.json"
_4_SEGMENTS = "output/log/segments.xlsx"
_4_SEGMENT_REPORT = "output/log/segment_report.json"
_4_1_TERMINOLOGY = "output/log/terminology.json"
_4_2_TRANSLATION = "output/log/translation_results.xlsx"
_5_SPLIT_SUB = "output/log/translation_results_for_subtitles.xlsx"
_5_REMERGED = "output/log/translation_results_remerged.xlsx"
_7_REVIEW = "output/log/review.xlsx"

_8_1_AUDIO_TASK = "output/audio/tts_tasks.xlsx"
# Written by the TTS stage rather than mutating the dub-plan artifact in place,
# so that regenerating speech does not mark the dub plan as changed.
_10_TTS_TASKS = "output/audio/tts_tasks_done.xlsx"

# Legacy text artifacts from the spaCy/LLM split chain. Superseded by
# _4_SEGMENTS but still written for debugging and inspection.
_3_1_SPLIT_BY_NLP = "output/log/split_by_nlp.txt"
_3_2_SPLIT_BY_MEANING = "output/log/split_by_meaning.txt"

# ------------------------------------------
# Subtitles
# ------------------------------------------
_SRC_SRT = "output/src.srt"
_TRANS_SRT = "output/trans.srt"
_SRC_TRANS_SRT = "output/src_trans.srt"
_TRANS_SRC_SRT = "output/trans_src.srt"
_SRC_SUBS_FOR_AUDIO = "output/audio/src_subs_for_audio.srt"
_TRANS_SUBS_FOR_AUDIO = "output/audio/trans_subs_for_audio.srt"
# SRT carries no speaker column, so it travels alongside the audio subtitles.
_AUDIO_LINE_SPEAKERS = "output/log/audio_line_speakers.json"

# ------------------------------------------
# Audio & video
# ------------------------------------------
_OUTPUT_DIR = "output"
_AUDIO_DIR = "output/audio"
_RAW_AUDIO_FILE = "output/audio/raw.mp3"
_VOCAL_AUDIO_FILE = "output/audio/vocal.mp3"
_BACKGROUND_AUDIO_FILE = "output/audio/background.mp3"
_AUDIO_REFERS_DIR = "output/audio/refers"
_AUDIO_SPEAKERS_DIR = "output/audio/speakers"
_AUDIO_PREVIEW_DIR = "output/audio/preview"
_AUDIO_SEGS_DIR = "output/audio/segs"
_AUDIO_TMP_DIR = "output/audio/tmp"
_VOICE_REGISTRY = "output/voices.json"

_DUB_AUDIO = "output/dub.mp3"
_DUB_SRT = "output/dub.srt"
_SUB_VIDEO = "output/output_sub.mp4"
_DUB_VIDEO = "output/output_dub.mp4"

# ------------------------------------------
# Pipeline bookkeeping
# ------------------------------------------
_PIPELINE_STATE = "output/pipeline_state.json"
_STAGE_LOG_DIR = "output/log/stages"

# ------------------------------------------
# Exports
# ------------------------------------------

__all__ = [
    "_INPUT_MANIFEST",
    "_2_CLEANED_CHUNKS",
    "_3_SPEAKERS",
    "_3_1_SPLIT_BY_NLP",
    "_3_2_SPLIT_BY_MEANING",
    "_4_SEGMENTS",
    "_4_SEGMENT_REPORT",
    "_4_1_TERMINOLOGY",
    "_4_2_TRANSLATION",
    "_5_SPLIT_SUB",
    "_5_REMERGED",
    "_7_REVIEW",
    "_8_1_AUDIO_TASK",
    "_10_TTS_TASKS",
    "_SRC_SRT",
    "_TRANS_SRT",
    "_SRC_TRANS_SRT",
    "_TRANS_SRC_SRT",
    "_SRC_SUBS_FOR_AUDIO",
    "_TRANS_SUBS_FOR_AUDIO",
    "_AUDIO_LINE_SPEAKERS",
    "_OUTPUT_DIR",
    "_AUDIO_DIR",
    "_RAW_AUDIO_FILE",
    "_VOCAL_AUDIO_FILE",
    "_BACKGROUND_AUDIO_FILE",
    "_AUDIO_REFERS_DIR",
    "_AUDIO_SPEAKERS_DIR",
    "_AUDIO_PREVIEW_DIR",
    "_AUDIO_SEGS_DIR",
    "_AUDIO_TMP_DIR",
    "_VOICE_REGISTRY",
    "_DUB_AUDIO",
    "_DUB_SRT",
    "_SUB_VIDEO",
    "_DUB_VIDEO",
    "_PIPELINE_STATE",
    "_STAGE_LOG_DIR",
]
