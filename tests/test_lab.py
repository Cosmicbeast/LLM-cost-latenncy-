"""The parts of the lab scripts that could quietly make a result look better than it is."""

import judge
import numpy as np
import pytest
import real_world
from routerbench import BEST
from runs import until_first_change

CALL = {"function": {"name": "cancel_reservation", "arguments": '{"id": "A1"}'}}
RUN = [{"role": "user", "content": "Cancel A1"}, {"role": "assistant", "content": "", "tool_calls": [CALL], "cost": 0.5},
       {"role": "tool", "content": "cancelled, SECRET"}, {"role": "user", "content": "thanks, LATER"}]


def test_the_judge_never_sees_what_happened_after_the_change():
    text = judge.as_text(until_first_change(RUN))
    assert "Cancel A1" in text and 'cancel_reservation({"id": "A1"})' in text
    assert "SECRET" not in text and "LATER" not in text and "0.5" not in text


def test_scoring_stops_when_verdicts_are_missing(tmp_path, monkeypatch):
    class OneTask:
        tasks = [("airline", "0"), ("airline", "1")]

        def runs(self, model):
            return [], []

    monkeypatch.setattr(judge, "RAW", tmp_path / "judge.jsonl")
    judge.RAW.write_text('{"domain": "airline", "task": "0", "percent": 90, "usd": 0.001}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="1 of 2"):
        judge.score(OneTask())


def test_real_world_comparison_adds_up():
    class Two:
        cost, score = np.full((2, 13), 0.1), np.zeros((2, 13))

    Two.cost[:, 0], Two.score[0, 0], Two.score[1, BEST] = 0.05, 1, 1
    found = real_world.compare(Two, np.array([0, 1]), np.array([0, BEST]))
    assert found["saved"] == pytest.approx(0.25) and found["points"] == 50
    assert (found["before_right"], found["after_right"]) == (0.5, 1.0)
