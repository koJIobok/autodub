"""Segmentation — the guarantees that the original character-only split lacked."""

import pytest

from core.segment.metrics import segment_limits
from core.segment.splitter import (
    BY_SPEAKER,
    Chunk,
    Word,
    merge_short,
    reset_joiner_cache,
    split_hard,
    split_mechanically,
    split_soft,
)

LIMITS = {
    "max_duration": 8.0,
    "min_duration": 1.0,
    "max_chars": 90,
    "min_pause": 0.18,
    "pause_percentile": 60,
    "llm_split": False,
    "mechanical_fallback": True,
}


@pytest.fixture(autouse=True)
def _clean_joiner():
    reset_joiner_cache()
    yield
    reset_joiner_cache()


def make_words(specs, speaker="SPEAKER_00", word_dur=0.15, gap=0.0):
    """Build a word stream. ``specs`` is a list of tokens or (token, gap_before)."""
    words, clock = [], 0.0
    for i, spec in enumerate(specs):
        token, gap_before = spec if isinstance(spec, tuple) else (spec, gap)
        if i:
            clock += gap_before
        words.append(
            Word(text=token, start=clock, end=clock + word_dur, speaker=speaker)
        )
        clock += word_dur
    return words


def rapid_fire(n_words, word_dur=0.15):
    """A speaker talking flat out: no punctuation, no pauses at all."""
    return make_words([f"word{i}" for i in range(n_words)], word_dur=word_dur, gap=0.0)


def run_pipeline(words, limits=None):
    limits = limits or LIMITS
    chunks = split_hard(words)
    chunks = split_soft(chunks, limits, nlp=None)
    chunks = split_mechanically(chunks, limits)
    return merge_short(chunks, limits)


# --------------------------------------------------------------------------


def test_rapid_speech_never_yields_a_chunk_the_size_of_the_whole_recording():
    """The original failure: fast speech produced one enormous chunk.

    200 words at 0.15s each with no pauses and no punctuation is 30 seconds of
    continuous speech. Nothing in the character-based chain would have cut it.
    """
    words = rapid_fire(200)
    assert words[-1].end - words[0].start == pytest.approx(30.0, abs=0.01)

    chunks = run_pipeline(words)

    assert len(chunks) > 1
    assert all(c.duration <= LIMITS["max_duration"] for c in chunks)
    assert all(c.chars <= LIMITS["max_chars"] for c in chunks)


def test_every_word_survives_segmentation():
    words = rapid_fire(97)

    chunks = run_pipeline(words)

    assert [w.text for c in chunks for w in c.words] == [w.text for w in words]


def test_chunks_split_at_the_pause_when_there_is_one():
    # Two bursts of speech separated by a clear second of silence.
    words = make_words([f"a{i}" for i in range(20)], gap=0.02)
    tail = make_words([f"b{i}" for i in range(20)], gap=0.02)
    offset = words[-1].end + 1.0
    for word in tail:
        word.start += offset
        word.end += offset
    words += tail

    chunks = run_pipeline(words)

    boundary = next(
        i for i, c in enumerate(chunks) if c.words[0].text.startswith("b")
    )
    assert chunks[boundary - 1].words[-1].text == "a19", "cut should land in the silence"


def test_a_chunk_never_spans_two_speakers():
    first = make_words(["one", "two", "three"], speaker="SPEAKER_00", gap=0.05)
    second = make_words(["four", "five", "six"], speaker="SPEAKER_01", gap=0.05)
    offset = first[-1].end + 0.05
    for word in second:
        word.start += offset
        word.end += offset

    chunks = run_pipeline(first + second)

    for chunk in chunks:
        assert len({w.speaker for w in chunk.words}) == 1
    assert any(c.reason == BY_SPEAKER for c in chunks)


def test_sentence_punctuation_is_a_hard_boundary():
    words = make_words(["Hello", "there.", "How", "are", "you?"], gap=0.05)

    chunks = split_hard(words)

    assert [c.text for c in chunks] == ["Hello there.", "How are you?"]


def test_slivers_are_folded_into_a_neighbour():
    words = make_words(["one", "two", "three", "four"], word_dur=0.2, gap=0.0)
    chunks = [Chunk(words[:3]), Chunk(words[3:])]

    merged = merge_short(chunks, LIMITS)

    assert len(merged) == 1
    assert merged[0].text == "one two three four"


def test_slivers_are_not_merged_across_a_speaker_change():
    a = make_words(["one"], speaker="SPEAKER_00", word_dur=0.3)
    b = make_words(["two"], speaker="SPEAKER_01", word_dur=0.3)

    merged = merge_short([Chunk(a), Chunk(b)], LIMITS)

    assert len(merged) == 2


def test_character_limit_is_enforced_even_when_the_clip_is_short():
    # 12 very long words spoken quickly: well inside the duration limit, far
    # past the character limit.
    words = make_words(["x" * 20 for _ in range(12)], word_dur=0.2, gap=0.0)
    assert words[-1].end - words[0].start < LIMITS["max_duration"]

    chunks = run_pipeline(words)

    assert all(c.chars <= LIMITS["max_chars"] for c in chunks)


def test_limits_come_from_config_with_usable_defaults():
    limits = segment_limits()

    assert limits["max_duration"] > 0
    assert limits["min_duration"] < limits["max_duration"]
    assert limits["max_chars"] > 0
