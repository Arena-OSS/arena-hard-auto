import json
import runpy
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _write_judgments(root, rows):
    judge_dir = root / "data" / "bench" / "model_judgment" / "judge"
    judge_dir.mkdir(parents=True)
    lines = [
        json.dumps({
            "uid": str(i),
            "model": "model-a",
            "category": category,
            "games": [{"score": "A>B"}, {"score": "B>A"}],
        })
        for i, category in enumerate(rows)
    ]
    (judge_dir / "model-a.jsonl").write_text("\n".join(lines) + "\n")


def test_multiple_categories_each_get_a_leaderboard(tmp_path, monkeypatch, capsys):
    _write_judgments(tmp_path, ["math", "math", "coding", "coding"])

    # show_result.py imports torch at module level; the default path never uses it.
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    math_utils = types.ModuleType("utils.math_utils")
    math_utils.one_hot_encode = math_utils.to_winrate_probabilities = math_utils.bootstrap_pairwise_model = None
    monkeypatch.setitem(sys.modules, "utils.math_utils", math_utils)
    monkeypatch.syspath_prepend(str(REPO))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "show_result.py", "-b", "bench", "-j", "judge", "-c", "math", "coding",
    ])

    runpy.run_path(str(REPO / "show_result.py"), run_name="__main__")

    out = capsys.readouterr().out
    assert "##### Category: math #####" in out
    assert "##### Category: coding #####" in out
