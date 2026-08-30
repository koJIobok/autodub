"""Timestamp-aware segmentation of the ASR word stream into dubbing chunks.

Three layers, applied in order:

1. **Hard boundaries** — speaker changes and sentence-final punctuation.
2. **Pause and syntax** — recursive best-boundary splitting scored on the pause
   between words, punctuation, spaCy sentence starts and how balanced the two
   halves are. This is where fast speech is actually handled: the split signal
   is the *silence*, which exists even when the recogniser emits no punctuation.
3. **LLM** — only for chunks that layers 1-2 could not break (a genuine
   machine-gun run with no pauses at all), always binary and recursive.

Every layer is bounded by the same invariant: no chunk may exceed
``segment.max_duration`` seconds or ``segment.max_chars`` weighted characters,
and no chunk may span two speakers. A chunk that survives all three layers is
split mechanically at its widest internal pause rather than being let through.
"""

from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass
from typing import Optional

from core.segment.llm_split import llm_split_point
from core.segment.metrics import calc_len, ends_clause, ends_sentence, segment_limits
from core.utils import check_cancel, get_joiner, load_key, rprint

MAX_LLM_ROUNDS = 6
MAX_RECURSION = 40

# Reason recorded per chunk, surfaced in the segmentation report.
BY_SPEAKER = "speaker"
BY_SENTENCE = "sentence"
BY_PAUSE = "pause"
BY_SYNTAX = "syntax"
BY_LLM = "llm"
BY_MECHANICAL = "mechanical"
WHOLE = "whole"


@dataclass
class Word:
    text: str
    start: float
    end: float
    speaker: str


@dataclass
class Chunk:
    words: list
    reason: str = WHOLE

    @property
    def text(self) -> str:
        return joiner().join(w.text for w in self.words).strip()

    @property
    def start(self) -> float:
        return self.words[0].start

    @property
    def end(self) -> float:
        return self.words[-1].end

    @property
    def duration(self) -> float:
        return max(self.end - self.start, 0.0)

    @property
    def speaker(self) -> str:
        return self.words[0].speaker

    @property
    def chars(self) -> float:
        return calc_len(self.text)

    def fits(self, limits: dict) -> bool:
        return (
            self.duration <= limits["max_duration"]
            and self.chars <= limits["max_chars"]
        )


_joiner_cache = None


def joiner() -> str:
    """Word separator for the source language (space, or none for CJK)."""
    global _joiner_cache
    if _joiner_cache is None:
        language = load_key("whisper.language")
        if language == "auto":
            language = load_key("whisper.detected_language")
        try:
            _joiner_cache = get_joiner(language)
        except Exception:
            _joiner_cache = " "
    return _joiner_cache


def reset_joiner_cache() -> None:
    global _joiner_cache
    _joiner_cache = None


# --------------------------------------------------------------------------
# Layer 1 — hard boundaries
# --------------------------------------------------------------------------


def split_hard(words: list) -> list:
    """Cut at speaker changes and sentence-final punctuation."""
    chunks: list = []
    current: list = []
    reason = WHOLE

    for i, word in enumerate(words):
        if current and word.speaker != current[-1].speaker:
            chunks.append(Chunk(current, BY_SPEAKER))
            current, reason = [], BY_SPEAKER
        current.append(word)
        if ends_sentence(word.text) and i + 1 < len(words):
            chunks.append(Chunk(current, BY_SENTENCE))
            current, reason = [], BY_SENTENCE

    if current:
        chunks.append(Chunk(current, reason))
    return chunks


# --------------------------------------------------------------------------
# Layer 2 — pause and syntax
# --------------------------------------------------------------------------


def boundary_scores(chunk: Chunk, limits: dict, syntax: set = frozenset()) -> list:
    """Score every internal word boundary of ``chunk``.

    Returns ``[(score, index, kind), ...]`` where ``index`` means "cut before
    word *index*". Boundaries that would produce a side shorter than
    ``min_duration`` are penalised but not forbidden — forbidding them outright
    makes some legitimately dense chunks unsplittable.
    """
    words = chunk.words
    total = chunk.duration or 1e-6
    pause_scale = max(limits["min_pause"], 0.5)
    scores = []

    for i in range(1, len(words)):
        gap = max(words[i].start - words[i - 1].end, 0.0)
        prev_text = words[i - 1].text

        kind = None
        bonus = 0.0
        if ends_sentence(prev_text):
            bonus, kind = 1.0, BY_SENTENCE
        elif ends_clause(prev_text):
            bonus, kind = 0.4, BY_SYNTAX
        if i in syntax:
            bonus += 0.35
            kind = kind or BY_SYNTAX

        if gap >= limits["min_pause"]:
            kind = kind or BY_PAUSE

        gap_score = min(gap / pause_scale, 2.0)

        left_dur = words[i - 1].end - words[0].start
        right_dur = words[-1].end - words[i].start
        balance = abs(left_dur - right_dur) / total

        score = gap_score + bonus - 0.6 * balance
        if min(left_dur, right_dur) < limits["min_duration"]:
            score -= 1.5

        scores.append((score, i, kind))

    scores.sort(reverse=True)
    return scores


def best_boundary(chunk: Chunk, limits: dict, syntax: set = frozenset()):
    """Highest-scoring boundary that has an actual reason to exist."""
    for score, index, kind in boundary_scores(chunk, limits, syntax):
        if kind is not None and score > 0:
            return index, kind
    return None, None


def split_soft(chunks: list, limits: dict, nlp=None) -> list:
    """Recursively split on pauses and syntax until nothing more can be cut."""
    result: list = []
    stack = [(chunk, 0) for chunk in reversed(chunks)]

    while stack:
        chunk, depth = stack.pop()
        if chunk.fits(limits) or len(chunk.words) < 2 or depth >= MAX_RECURSION:
            result.append(chunk)
            continue

        index, kind = best_boundary(chunk, limits, syntax_boundaries(chunk, nlp))
        if index is None:
            result.append(chunk)  # layer 3 will deal with it
            continue

        left = Chunk(chunk.words[:index], chunk.reason)
        right = Chunk(chunk.words[index:], kind)
        stack.append((right, depth + 1))
        stack.append((left, depth + 1))

    return result


# --------------------------------------------------------------------------
# Layer 3 — LLM, then mechanical fallback
# --------------------------------------------------------------------------


def _word_index_at_offset(chunk: Chunk, offset: int) -> Optional[int]:
    """Map a character offset in ``chunk.text`` to a word boundary index."""
    sep = len(joiner())
    position = 0
    best_index, best_distance = None, None
    for i, word in enumerate(chunk.words):
        if i > 0:
            distance = abs(position - offset)
            if best_distance is None or distance < best_distance:
                best_index, best_distance = i, distance
        position += len(word.text) + sep
    if best_index is None:
        return None
    if best_index in (0, len(chunk.words)):
        return None
    return best_index


def split_by_llm(chunks: list, limits: dict) -> list:
    """Binary-split the chunks that layers 1-2 left oversized, in parallel rounds.

    Each round asks for one cut per oversized chunk, so a chunk needing several
    cuts converges geometrically instead of relying on one over-ambitious call.
    """
    workers = max(1, int(load_key("max_workers")))

    for round_no in range(MAX_LLM_ROUNDS):
        oversized = [i for i, c in enumerate(chunks) if not c.fits(limits) and len(c.words) > 1]
        if not oversized:
            break

        rprint(
            f"[cyan]✂️ LLM-разрез, проход {round_no + 1}: "
            f"{len(oversized)} чанк(ов) сверх лимита[/cyan]"
        )

        results: dict = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(llm_split_point, chunks[i].text): i for i in oversized
            }
            try:
                for future in concurrent.futures.as_completed(futures):
                    check_cancel()
                    results[futures[future]] = future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise

        replacement: list = []
        progressed = False
        for i, chunk in enumerate(chunks):
            offset = results.get(i)
            index = _word_index_at_offset(chunk, offset) if offset is not None else None
            if index is None:
                replacement.append(chunk)
                continue
            replacement.append(Chunk(chunk.words[:index], chunk.reason))
            replacement.append(Chunk(chunk.words[index:], BY_LLM))
            progressed = True

        chunks = replacement
        if not progressed:
            rprint("[yellow]⚠️ LLM не смог разрезать оставшиеся чанки[/yellow]")
            break

    return chunks


def split_mechanically(chunks: list, limits: dict) -> list:
    """Last resort: cut oversized chunks at their widest internal pause.

    This is what guarantees the invariant. It is deliberately dumb, and every
    chunk it touches is counted in the report so the result is never silently
    wrong — only visibly imperfect.
    """
    result: list = []
    stack = [(chunk, 0) for chunk in reversed(chunks)]

    while stack:
        chunk, depth = stack.pop()
        if chunk.fits(limits) or len(chunk.words) < 2 or depth >= MAX_RECURSION:
            result.append(chunk)
            continue

        scores = boundary_scores(chunk, limits)
        index = scores[0][1] if scores else len(chunk.words) // 2
        index = max(1, min(index, len(chunk.words) - 1))

        stack.append((Chunk(chunk.words[index:], BY_MECHANICAL), depth + 1))
        stack.append((Chunk(chunk.words[:index], chunk.reason), depth + 1))

    return result


# --------------------------------------------------------------------------
# Cleanup
# --------------------------------------------------------------------------


def merge_short(chunks: list, limits: dict) -> list:
    """Fold sub-minimum chunks into a neighbour of the same speaker.

    A one-word sliver is worse than a slightly long line: it produces a subtitle
    that flashes and a dub segment too short for any TTS to voice naturally.
    """
    if not chunks:
        return chunks

    merged = [chunks[0]]
    for chunk in chunks[1:]:
        previous = merged[-1]
        candidate = Chunk(previous.words + chunk.words, previous.reason)
        too_short = (
            chunk.duration < limits["min_duration"]
            or previous.duration < limits["min_duration"]
        )
        if (
            too_short
            and chunk.speaker == previous.speaker
            and candidate.fits(limits)
        ):
            merged[-1] = candidate
        else:
            merged.append(chunk)
    return merged


def syntax_boundaries(chunk: Chunk, nlp) -> set:
    """Word indices that start a new spaCy sentence inside ``chunk``.

    Purely advisory: it sharpens the boundary scoring when the recogniser did
    emit punctuation, and contributes nothing when it did not.
    """
    if nlp is None or len(chunk.words) < 4:
        return frozenset()
    try:
        doc = nlp(chunk.text)
    except Exception:
        return frozenset()

    starts = {sent.start_char for sent in doc.sents} - {0}
    if not starts:
        return frozenset()

    sep = len(joiner())
    result, position = set(), 0
    for i, word in enumerate(chunk.words):
        if i > 0 and position in starts:
            result.add(i)
        position += len(word.text) + sep
    return result
