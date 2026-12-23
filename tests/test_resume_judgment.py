import json
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from utils.completion import load_model_answers, registered_api_completion
from utils.judge_utils import JUDGE_SETTINGS


@pytest.mark.parametrize("failure", [None, {"answer": "no verdict"}])
def test_resume_retries_incomplete_pairs_only(tmp_path, monkeypatch, failure):
    script = Path(__file__).resolve().parents[1] / "gen_judgment.py"
    monkeypatch.chdir(tmp_path)
    bench = Path("data/local")
    answers = bench / "model_answer"
    answers.mkdir(parents=True)
    question = {"uid": "q1", "category": "math", "prompt": "1 + 1?"}
    (bench / "question.jsonl").write_text(json.dumps(question))
    for model in ("candidate", JUDGE_SETTINGS["math"]["baseline"]):
        row = {"uid": "q1", "model": model, "messages": [{"content": {"answer": "2"}}]}
        (answers / f"{model}.jsonl").write_text(json.dumps(row))

    settings = {
        "bench_name": "local", "model_list": ["candidate"], "judge_model": "judge",
        "reference": None, "temperature": 0, "max_tokens": 10,
        "prompt_template": "{QUESTION} {ANSWER_A} {ANSWER_B}", "regex_patterns": ["A=B"],
    }
    endpoints = {"judge": {"api_type": "local", "parallel": 1, "endpoints": [dict()]}}
    Path("settings.yaml").write_text(json.dumps(settings))
    Path("endpoints.yaml").write_text(json.dumps(endpoints))
    monkeypatch.setattr(sys, "argv", [str(script), "--setting-file", "settings.yaml",
                                     "--endpoint-file", "endpoints.yaml"])
    tie = {"answer": "A=B"}
    complete = Mock(side_effect=[tie, failure, tie, tie])
    monkeypatch.setitem(registered_api_completion, "local", complete)

    # First run saves an incomplete pair. The next run should repair it once.
    for calls in (2, 4, 4):
        runpy.run_path(str(script), run_name="__main__")
        assert complete.call_count == calls

    saved = load_model_answers(bench / "model_judgment" / "judge")
    assert [game["score"] for game in saved["candidate"]["q1"]["games"]] == ["A=B", "A=B"]
