"""Single entry point for speech synthesis — routes a line to its speaker's voice."""

import os
import re

from pydub import AudioSegment

from core.asr_backend.audio_preprocess import get_audio_duration
from core.prompts import get_correct_text_prompt
from core.utils import *

MAX_RETRIES = 3
DEFAULT_SPEAKER = "SPEAKER_00"


def clean_text_for_tts(text):
    """Remove characters that make TTS engines misbehave."""
    for char in ("&", "®", "™", "©"):
        text = text.replace(char, "")
    return text.strip()


def tts_main(text, save_as, speaker=DEFAULT_SPEAKER):
    """Synthesise one line in ``speaker``'s voice.

    Voice selection lives in the voice registry (``output/voices.json``), so the
    backend, the cloning mode and the reference audio are all resolved per
    speaker rather than being global settings.
    """
    from core.voices import synthesize

    text = clean_text_for_tts(text)

    # Single characters make several engines emit garbage or nothing at all.
    stripped = re.sub(r"[^\w\s]", "", text).strip()
    if not stripped or len(stripped) <= 1:
        AudioSegment.silent(duration=100).export(save_as, format="wav")
        rprint(f"Created silent audio for empty/single-char text: {save_as}")
        return

    if os.path.exists(save_as):
        return

    print(f"Generating <{text}...> [{speaker}]")

    for attempt in range(MAX_RETRIES):
        check_cancel()
        try:
            if attempt == MAX_RETRIES - 1:
                # Last try: some engines choke on unusual punctuation or markup.
                print("Asking GPT to correct text...")
                text = ask_gpt(
                    get_correct_text_prompt(text),
                    resp_type="json",
                    log_title="tts_correct_text",
                )["text"]

            synthesize(text, save_as, speaker)

            if get_audio_duration(save_as) > 0:
                return

            if os.path.exists(save_as):
                os.remove(save_as)
            if attempt == MAX_RETRIES - 1:
                print(f"Warning: Generated audio duration is 0 for text: {text}")
                AudioSegment.silent(duration=100).export(save_as, format="wav")
                return
            print(f"Attempt {attempt + 1} failed (empty audio), retrying...")
        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                raise Exception(
                    f"Failed to generate audio after {MAX_RETRIES} attempts: {e}"
                )
            print(f"Attempt {attempt + 1} failed: {e}, retrying...")
