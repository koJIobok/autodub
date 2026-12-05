"""Prompt for the LLM half of the translation review."""

from __future__ import annotations

import json

from core.utils import load_key


def get_review_prompt(pairs: list, theme: str) -> str:
    """Ask for a per-line verdict on an existing translation.

    The model is reviewing, not translating: it must judge what is in front of
    it and only propose a replacement when something is actually wrong. Asking
    for a rewrite of every line would just produce a second translation pass at
    review prices.
    """
    source_lang = load_key("whisper.detected_language")
    target = load_key("target_language")

    body = "\n\n".join(
        f"{i}.\n  {source_lang}: {source}\n  {target}: {translation}"
        for i, (source, translation) in enumerate(pairs, 1)
    )

    schema = json.dumps(
        {
            str(i): {
                "verdict": "ok | minor | major",
                "issue": "what is wrong, in Russian, one short phrase — empty if ok",
                "suggestion": "corrected translation — empty if ok",
            }
            for i in range(1, len(pairs) + 1)
        },
        indent=2,
        ensure_ascii=False,
    )

    return f"""
## Role
You are a senior {source_lang}→{target} subtitle editor reviewing someone else's
work before it goes to dubbing.

## Task
Judge each numbered pair. Report only real problems:

- **major** — meaning changed, information dropped or invented, wrong term,
  wrong named entity, output is not {target}, or the line is unusable.
- **minor** — understandable but clumsy: unnatural phrasing, wrong register,
  needlessly wordy, inconsistent terminology.
- **ok** — faithful and natural. Do not invent problems. Stylistic preference is
  not a problem.

Rules:
1. Write the `issue` in Russian, one short phrase. Leave it empty when verdict is ok.
2. Give a `suggestion` only for minor/major, and only a full replacement line.
3. Never lengthen a line more than necessary — these become dubbing lines.
4. Judge each line on its own, in the context of the video described below.

### What this video is about
{theme or "—"}

## INPUT
<pairs>
{body}
</pairs>

## Output in only JSON format and no other text
```json
{schema}
```

Note: Start your answer with ```json and end with ```, do not add any other text.
""".strip()
