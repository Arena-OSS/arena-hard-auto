import unittest
from pathlib import Path

import yaml

from gen_judgment import get_score
from utils.judge_utils import OG_ARENA_HARD_PROMPT


class TestJudgeVerdict(unittest.TestCase):
    def test_verdict_and_copied_choices(self):
        choices = "[[A>>B]], [[A>B]], [[A=B]], [[B>A]], [[B>>A]]"
        cases = [
            (OG_ARENA_HARD_PROMPT, None),
            (OG_ARENA_HARD_PROMPT.replace("\n", "\r\n") + "\r\n", None),
            (f"Final verdict: [[B>A]]\n{OG_ARENA_HARD_PROMPT}", "B>A"),
            ('Example output: "My final verdict is tie: [[A=B]]".', None),
            (f"Available choices: {choices}", None),
            (f"My verdict is [[A>>B]].\nOptions: {choices}", "A>>B"),
            (f"Verdict: [A>B]\nOptions: {choices}", "A>B"),
            (f"{choices}\nMy final verdict is [[B>A]].", "B>A"),
            (f"{choices}\nMy final verdict is tie: [[A=B]]", "A=B"),
            ("Initially [[A>>B]]. On review, my final verdict is [[B>A]].", "B>A"),
            ("My final verdict is tie: [[A=B]]", "A=B"),
            ("Final verdict: [b>>a]", "B>>A"),
        ]
        for version in ("v0.1", "v2.0"):
            config = Path(__file__).resolve().parents[1] / "config" / f"arena-hard-{version}.yaml"
            patterns = yaml.safe_load(config.read_text(encoding="utf-8"))["regex_patterns"]
            for reply, expected in cases:
                with self.subTest(version=version, reply=reply[-60:]):
                    self.assertEqual(get_score(reply, patterns), expected)
