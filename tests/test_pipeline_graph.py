"""Dependency resolution, status derivation and cascading invalidation."""

import os

import pytest

from core.pipeline.graph import BLOCKED, Pipeline, config_hash
from core.pipeline.stage import GROUP_TEXT, Stage
from core.pipeline.state import DONE, PENDING, STALE, PipelineState


def make_pipeline(tmp_path, state_name="state.json"):
    """a -> b -> c, plus an optional d hanging off b."""

    def artifact(name):
        return str(tmp_path / name)

    stages = [
        Stage(id="a", label="A", group=GROUP_TEXT, run=lambda: None,
              outputs=(artifact("a.txt"),)),
        Stage(id="b", label="B", group=GROUP_TEXT, run=lambda: None,
              outputs=(artifact("b.txt"),), depends_on=("a",)),
        Stage(id="d", label="D", group=GROUP_TEXT, run=lambda: None,
              outputs=(artifact("d.txt"),), depends_on=("b",), optional=True),
        Stage(id="c", label="C", group=GROUP_TEXT, run=lambda: None,
              outputs=(artifact("c.txt"),), depends_on=("b", "d")),
    ]
    return Pipeline(stages, PipelineState(str(tmp_path / state_name)))


def complete(pipeline, stage_id, body="x"):
    """Run a stage for real enough that the engine believes it."""
    stage = pipeline.get(stage_id)
    for path in stage.outputs:
        with open(path, "w", encoding="utf-8") as f:
            f.write(body)
    pipeline.state.mark_running(stage_id)
    pipeline.state.mark_done(stage_id, config_hash(stage.config_keys), stage.outputs)


def test_unrun_stages_are_blocked_until_their_dependency_completes(tmp_path):
    pipeline = make_pipeline(tmp_path)

    statuses = pipeline.statuses()
    assert statuses["a"] == PENDING
    assert statuses["b"] == BLOCKED
    assert pipeline.next_stage().id == "a"

    complete(pipeline, "a")
    statuses = pipeline.statuses()
    assert statuses["a"] == DONE
    assert statuses["b"] == PENDING
    assert pipeline.next_stage().id == "b"


def test_missing_artifact_reverts_a_done_stage_to_pending(tmp_path):
    pipeline = make_pipeline(tmp_path)
    complete(pipeline, "a")
    assert pipeline.status("a") == DONE

    os.remove(pipeline.get("a").outputs[0])
    assert pipeline.status("a") == PENDING


def test_hand_editing_an_artifact_keeps_the_stage_done_but_stales_dependents(tmp_path):
    pipeline = make_pipeline(tmp_path)
    complete(pipeline, "a")
    complete(pipeline, "b")
    assert pipeline.statuses()["b"] == DONE

    # Simulate the user correcting a glossary or a translation by hand.
    path = pipeline.get("a").outputs[0]
    with open(path, "w", encoding="utf-8") as f:
        f.write("edited by hand")
    os.utime(path, (0, 0))

    statuses, dirty = pipeline.resolve()
    assert statuses["a"] == DONE, "the user's edit is the result, not a failure"
    assert "a" in dirty
    assert statuses["b"] == STALE
    assert statuses["c"] == BLOCKED


def test_config_change_stales_only_the_stages_that_read_it(tmp_path):
    pipeline = make_pipeline(tmp_path)
    complete(pipeline, "a")
    pipeline.state.update("a", config_hash="something-else")

    statuses = pipeline.statuses()
    assert statuses["a"] == STALE
    assert statuses["b"] == BLOCKED


def test_rerunning_a_stage_stales_everything_downstream(tmp_path):
    pipeline = make_pipeline(tmp_path)
    for stage_id in ("a", "b", "d", "c"):
        complete(pipeline, stage_id)
    assert set(pipeline.statuses().values()) == {DONE}

    affected = pipeline.reset("a")

    assert affected == ["b", "d", "c"]
    statuses = pipeline.statuses()
    assert statuses["a"] == PENDING
    assert statuses["b"] == STALE
    assert statuses["c"] == STALE
    # Downstream artifacts survive so the previous result stays inspectable.
    assert os.path.exists(pipeline.get("b").outputs[0])


def test_reset_from_wipes_downstream_artifacts_too(tmp_path):
    pipeline = make_pipeline(tmp_path)
    for stage_id in ("a", "b", "d", "c"):
        complete(pipeline, stage_id)

    pipeline.reset_from("b")

    assert os.path.exists(pipeline.get("a").outputs[0])
    assert not os.path.exists(pipeline.get("b").outputs[0])
    assert not os.path.exists(pipeline.get("c").outputs[0])
    assert pipeline.statuses()["a"] == DONE


def test_a_skipped_optional_stage_does_not_block_its_dependents(tmp_path):
    pipeline = make_pipeline(tmp_path)
    complete(pipeline, "a")
    complete(pipeline, "b")

    # `d` is optional and was never run.
    statuses = pipeline.statuses()
    assert statuses["d"] == PENDING
    assert statuses["c"] == PENDING
    assert pipeline.is_runnable("c")


def test_pending_from_skips_work_that_is_already_done(tmp_path):
    pipeline = make_pipeline(tmp_path)
    complete(pipeline, "a")
    complete(pipeline, "b")

    queued = [s.id for s in pipeline.pending_from("b")]

    assert queued[0] == "b", "the requested stage always re-runs"
    assert "d" not in queued, "an untouched optional stage is not pulled in"
    assert "c" in queued


def test_unknown_dependency_is_rejected_at_construction():
    with pytest.raises(ValueError, match="Unknown dependencies"):
        Pipeline(
            [
                Stage(id="a", label="A", group=GROUP_TEXT, run=lambda: None,
                      depends_on=("nope",))
            ]
        )
