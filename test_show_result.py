import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from show_result import load_judgments


class LoadJudgmentsTest(unittest.TestCase):
    def test_skips_pairs_with_an_unknown_verdict_in_either_game(self):
        pairs = [
            ("bad-first", "A>=B", "A>B"),
            ("valid", "B=A", "A>>B"),
            ("bad-second", "B>A", "AB"),
            ("missing", None, "A=B"),
        ]
        with tempfile.TemporaryDirectory() as benchmark:
            directory = Path(benchmark, "model_judgment", "judge")
            directory.mkdir(parents=True)
            with (directory / "model.jsonl").open("w", encoding="utf-8") as file:
                for uid, first, second in pairs:
                    row = {
                        "uid": uid,
                        "model": "model",
                        "category": "hard_prompt",
                        "games": [{"score": first}, {"score": second}],
                    }
                    print(json.dumps(row), file=file)

            output = StringIO()
            with redirect_stdout(output):
                battles = load_judgments(["judge"], benchmark)

        self.assertEqual(battles.uid.tolist(), ["valid"] * 4)
        self.assertEqual(battles.scores.tolist(), [1, 1, 1, 0.5])
        self.assertIn("Number of null judgments found: 1", output.getvalue())
        self.assertIn("Skipping 2 judgments with unknown verdicts", output.getvalue())
