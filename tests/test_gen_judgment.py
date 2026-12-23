"""Regression tests for the judgment-generation entry point."""

import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
import types
import unittest
from unittest.mock import Mock, mock_open, patch


SCRIPT = Path(__file__).resolve().parents[1] / "gen_judgment.py"


class GenJudgmentTest(unittest.TestCase):
    def test_skips_entirely_missing_models_without_losing_valid_judgments(self):
        questions = [
            {"uid": uid, "category": "test", "prompt": uid}
            for uid in ("valid", "cached", "partial")
        ]
        configs = {
            "judge_model": "judge",
            "reference": None,
            "temperature": 0.0,
            "max_tokens": 128,
            "bench_name": "fixture",
            "model_list": ["missing", "present"],
            "prompt_template": "{QUESTION}: {ANSWER_A}, {ANSWER_B}",
            "regex_patterns": ["A>B"],
        }
        endpoints = {
            "judge": {"parallel": 1, "api_type": "stub", "endpoints": None}
        }

        def answer(model):
            return {
                "model": model,
                "messages": [{"content": {"answer": model}}],
            }

        model_answers = {
            "present": {uid: answer("present") for uid in ("valid", "cached")},
            "baseline": {q["uid"]: answer("baseline") for q in questions},
        }
        existing_judgments = {"present": {"cached": {"games": []}}}

        # Isolate I/O and external judge dependencies; run the actual CLI and
        # its thread pool with a deterministic, local fake judge.
        completion = types.ModuleType("utils.completion")
        completion.load_questions = lambda _: questions
        completion.load_model_answers = (
            lambda path: model_answers
            if Path(path).name == "model_answer"
            else existing_judgments
        )
        completion.make_config = (
            lambda path: configs
            if Path(path).name == "arena-hard-v2.0.yaml"
            else endpoints
        )
        completion.get_endpoint = lambda _: None
        fake_judge = Mock(return_value={"answer": "A>B"})
        completion.registered_api_completion = {"stub": fake_judge}

        judge_utils = types.ModuleType("utils.judge_utils")
        judge_utils.JUDGE_SETTINGS = {
            "test": {"baseline": "baseline", "system_prompt": "judge"}
        }

        tqdm_module = types.ModuleType("tqdm")
        tqdm_module.tqdm = lambda iterable, **kwargs: iterable
        modules = {
            "yaml": types.ModuleType("yaml"),
            "tqdm": tqdm_module,
            "utils": types.ModuleType("utils"),
            "utils.completion": completion,
            "utils.judge_utils": judge_utils,
        }

        stdout = io.StringIO()
        output = mock_open()
        with (
            patch.dict(sys.modules, modules),
            patch.object(sys, "argv", ["gen_judgment.py"]),
            patch("os.makedirs"),
            patch("builtins.open", output),
            contextlib.redirect_stdout(stdout),
        ):
            runpy.run_path(str(SCRIPT), run_name="__main__")

        # Only the unanswered, valid question is evaluated in both directions.
        # The cached question, missing model, and partial answer are skipped.
        self.assertEqual(fake_judge.call_count, 2)
        output.assert_called_once_with(
            "data/fixture/model_judgment/judge/present.jsonl",
            "a",
            encoding="utf-8",
        )
        output.return_value.write.assert_called_once()
        result = json.loads(output.return_value.write.call_args.args[0])
        self.assertEqual(result["uid"], "valid")
        self.assertEqual(result["model"], "present")
        self.assertEqual(len(result["games"]), 2)
        self.assertEqual([game["score"] for game in result["games"]], ["A>B", "A>B"])

        warnings = stdout.getvalue()
        self.assertIn("Warning: missing answer to valid cannot be found.", warnings)
        self.assertIn("Warning: present answer to partial cannot be found.", warnings)
        self.assertIn("1 number of existing judgments", warnings)


if __name__ == "__main__":
    unittest.main()
