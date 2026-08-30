"""The page renders end to end against a fully populated output tree.

Streamlit swallows nothing: a typo in a panel only shows up when that panel is
actually reached, which needs artifacts for every stage. This builds a synthetic
run in a temp directory and asserts the whole page draws without raising.
"""

import json
import os
import shutil

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(REPO, "st.py")


def _write_artifacts():
    os.makedirs("output/log", exist_ok=True)
    os.makedirs("output/audio", exist_ok=True)

    with open("output/sample.mp4", "wb") as f:
        f.write(b"\x00" * 16)

    def dump(path, payload):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    dump("output/input_manifest.json", {"path": "output/sample.mp4", "type": "video"})

    pd.DataFrame(
        {"text": ['"hello"', '"world"'], "start": [0.0, 0.5], "end": [0.4, 0.9]}
    ).to_excel("output/log/cleaned_chunks.xlsx", index=False)

    dump(
        "output/log/speakers.json",
        {
            "enabled": True,
            "source": "test",
            "speakers": [
                {"id": "SPEAKER_00", "seconds": 12.0, "turns": 3, "words": 2}
            ],
            "turns": [[0.0, 12.0, "SPEAKER_00"]],
            "word_speakers": ["SPEAKER_00", "SPEAKER_00"],
        },
    )

    pd.DataFrame(
        {
            "index": [1, 2],
            "text": ["hello there", "world now"],
            "start": [0.0, 0.5],
            "end": [0.4, 0.9],
            "duration": [0.4, 0.4],
            "speaker": ["SPEAKER_00"] * 2,
            "n_words": [2, 2],
            "chars": [11, 9],
            "reason": ["sentence", "mechanical"],
            "over_limit": [False, False],
        }
    ).to_excel("output/log/segments.xlsx", index=False)

    dump(
        "output/log/segment_report.json",
        {
            "count": 2,
            "limits": {"max_duration": 8.0},
            "duration_p50": 0.4,
            "duration_p95": 0.4,
            "max_duration": 0.4,
            "over_limit": 0,
            "over_limit_indices": [],
            "mechanical_splits": 1,
            "llm_splits": 0,
            "speakers": ["SPEAKER_00"],
            "reasons": {"sentence": 1, "mechanical": 1},
        },
    )

    dump(
        "output/log/terminology.json",
        {
            "theme": "Тестовое видео.",
            "terms": [{"src": "neural network", "tgt": "нейросеть", "note": "ИИ"}],
        },
    )

    translation = {
        "index": [1, 2],
        "Source": ["hello there", "world now"],
        "Translation": ["привет", "мир"],
        "start": [0.0, 0.5],
        "end": [0.4, 0.9],
        "duration": [0.4, 0.4],
        "speaker": ["SPEAKER_00"] * 2,
        "cps": [17.5, 7.5],
    }
    pd.DataFrame(translation).to_excel(
        "output/log/translation_results.xlsx", index=False
    )

    review = dict(translation)
    review["final"] = review["Translation"]
    review["severity"] = ["high", "none"]
    review["issues"] = ["плотная строка", ""]
    review["suggestion"] = ["привет всем", ""]
    review.pop("cps")
    pd.DataFrame(review).to_excel("output/log/review.xlsx", index=False)

    dump(
        "output/voices.json",
        {
            "speakers": {
                "SPEAKER_00": {
                    "speaker": "SPEAKER_00",
                    "mode": "clone",
                    "backend": "f5tts_local",
                    "preset": "",
                    "ref_audio": None,
                    "ref_text": "",
                    "speed": 1.0,
                }
            },
            "confirmed": False,
        },
    )

    pd.DataFrame(
        {
            "number": [1],
            "start_time": ["00:00:00.000"],
            "end_time": ["00:00:02.500"],
            "duration": [2.5],
            "text": ["привет"],
            "origin": ["hello there"],
            "speaker": ["SPEAKER_00"],
            "lines": ["['привет']"],
        }
    ).to_excel("output/audio/tts_tasks_done.xlsx", index=False)


def _mark_done(stage_ids):
    from core.pipeline.graph import config_hash
    from core.pipeline.registry import build_pipeline

    pipeline = build_pipeline()
    for stage_id in stage_ids:
        stage = pipeline.get(stage_id)
        pipeline.state.mark_running(stage_id)
        pipeline.state.mark_done(stage_id, config_hash(stage.config_keys), stage.outputs)
    return pipeline


@pytest.fixture
def populated_run(tmp_path, monkeypatch):
    shutil.copy(os.path.join(REPO, "config.yaml"), tmp_path / "config.yaml")
    monkeypatch.chdir(tmp_path)
    _write_artifacts()
    _mark_done(
        ["input", "asr", "diarize", "segment", "glossary", "translate", "review"]
    )
    return tmp_path


def test_page_renders_with_no_input():
    app = AppTest.from_file(APP, default_timeout=60).run()

    assert not app.exception
    assert "autodub" in [t.value for t in app.title]


def test_every_stage_panel_renders(populated_run):
    app = AppTest.from_file(APP, default_timeout=90).run()

    assert not app.exception, [e.value for e in app.exception]

    subheaders = [s.value for s in app.subheader]
    assert "Источник" in subheaders
    assert "Дубляж" in subheaders

    labels = [m.label for m in app.metric]
    assert "Чанков" in labels, "segmentation report panel did not render"
    assert "🔴 критично" in labels, "review panel did not render"


def test_a_stage_that_has_not_run_offers_run_not_regenerate(populated_run):
    app = AppTest.from_file(APP, default_timeout=90).run()

    buttons = {b.key: b.label for b in app.button}

    assert buttons["run_translate"].startswith("🔄"), "completed stage regenerates"
    assert buttons["run_dub_plan"].startswith("▶"), "unrun stage runs"


def test_downstream_stages_are_blocked_until_their_input_exists(populated_run):
    app = AppTest.from_file(APP, default_timeout=90).run()

    disabled = {b.key: b.disabled for b in app.button}

    assert not disabled["run_split_sub"], "its inputs are ready"
    assert disabled["run_mix"], "speech has not been generated yet"
