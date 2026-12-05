"""Single-pass translation prompt.

Replaces the original faithfulness + expressiveness pair. That design made two
calls per block and emitted three versions of every line (``direct``,
``reflect``, ``free``) of which only one was ever used, while the "free" pass
routinely drifted away from the source — the worst trade for dubbing, where the
line has to carry the same information in a fixed time slot.
"""

from __future__ import annotations

import json

from core.utils import load_key


def get_translate_prompt(
    lines: list,
    budgets: list,
    shared_prompt: str,
    index: int = 0,
) -> str:
    """Build the translation request for one block of subtitle lines.

    ``budgets`` is the per-line character allowance derived from the line's own
    duration, so the model aims at the dubbing slot from the start instead of
    being trimmed afterwards.
    """
    target = load_key("target_language")
    source = load_key("whisper.detected_language")

    numbered = "\n".join(
        f"{i}. [макс. {budget} симв.] {line}"
        for i, (line, budget) in enumerate(zip(lines, budgets), 1)
    )

    schema = json.dumps(
        {
            str(i): {"origin": line, "translation": f"{target} перевод строки {i}"}
            for i, line in enumerate(lines, 1)
        },
        indent=2,
        ensure_ascii=False,
    )

    return f"""
## Role
You are a professional subtitle translator working from {source} into {target},
fluent in both languages and their cultures. These subtitles will be dubbed, so
each line must carry the same information as the original **within the same
amount of speaking time**.

## Task
Translate every numbered line below into {target}.

<translation_principles>
1. Convey exactly what the original says — never add, drop or invent content.
2. Write natural, idiomatic {target}. A literal word-for-word rendering is wrong;
   so is a loose retelling.
3. Keep the register and tone of the original: casual stays casual, technical
   stays technical, formal stays formal.
4. Names, numbers, dates and units must survive unchanged and correct.
5. Use the glossary terms exactly as given, consistently across all lines.
6. Each line is a separate subtitle shown on its own. Never merge lines, split
   lines, reorder them or leave one empty.
7. Stay within the character budget shown for each line. If the faithful
   translation does not fit, tighten the wording — drop filler and redundant
   modifiers, never the meaning.
8. Output subtitle text only: no notes, no explanations, no bracketed comments.
</translation_principles>

{shared_prompt}

## INPUT
<subtitles>
{numbered}
</subtitles>

## Output in only JSON format and no other text
```json
{schema}
```

Note: Start your answer with ```json and end with ```, do not add any other text.
""".strip()


def get_shared_prompt(
    previous_lines,
    next_lines,
    theme: str,
    glossary: str,
) -> str:
    def block(value, empty="—"):
        if not value:
            return empty
        if isinstance(value, (list, tuple)):
            return "\n".join(str(v) for v in value)
        return str(value)

    return f"""### Preceding lines (already translated, for continuity only)
{block(previous_lines)}

### Following lines (upcoming, for continuity only)
{block(next_lines)}

### What this video is about
{block(theme)}

### Glossary — use these renderings exactly
{block(glossary, "—")}"""


def get_retranslate_prompt(source_line: str, current: str, note: str) -> str:
    """Re-translate a single line, optionally guided by a review note."""
    target = load_key("target_language")
    src_lang = load_key("whisper.detected_language")
    guidance = f"\n## Problem to fix\n{note}" if note else ""

    return f"""
## Role
You are a professional {src_lang}→{target} subtitle translator.

## Task
Produce a better {target} translation of the single line below.
Keep the meaning exact, the register identical, and the length close to the
original. Output subtitle text only — no notes or explanations.
{guidance}

## INPUT
<line>
Original ({src_lang}): {source_line}
Current translation ({target}): {current}
</line>

## Output in only JSON format and no other text
```json
{{
    "translation": "improved {target} translation"
}}
```

Note: Start your answer with ```json and end with ```, do not add any other text.
""".strip()
