import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import pandas as pd
import torch

import show_result


class StyleFeaturesTest(unittest.TestCase):
    def style_features(self, pairs):
        category = "hard_prompt"
        baseline = show_result.JUDGE_SETTINGS[category]["baseline"]
        metadata = {"model": {}, baseline: {}}
        rows = []
        for uid, (answer, reference) in enumerate(pairs):
            for model, (length, count) in (("model", answer), (baseline, reference)):
                metadata[model][uid] = {
                    "token_len": length,
                    "header_count": {"h1": count},
                    "list_count": {"ordered": count},
                    "bold_count": {"**": count},
                }
            rows.append(
                {"uid": uid, "model": "model", "category": category, "scores": 0.5}
            )

        with (
            patch.object(
                show_result, "get_model_style_metadata", return_value=metadata
            ),
            patch.object(show_result, "bootstrap_pairwise_model") as fit,
            redirect_stdout(StringIO()),
        ):
            fit.return_value = (torch.zeros(1, 6), None)
            show_result.print_leaderboard_with_style_features(
                pd.DataFrame(rows), "benchmark", category, ["length", "markdown"]
            )

        return fit.call_args.args[0][:, 2:]

    def test_constant_markdown_preserves_varying_length(self):
        features = self.style_features([((3, 0), (9, 0)), ((9, 0), (3, 0))])
        torch.testing.assert_close(features[:, 1:], torch.zeros(2, 3))
        torch.testing.assert_close(features[:, 0], torch.tensor([-1.0, 1.0]) / 2**0.5)

    def test_two_empty_answers_have_zero_length_contrast(self):
        features = self.style_features(
            [((0, 0), (0, 0)), ((9, 1), (0, 0)), ((0, 0), (9, 1))]
        )
        expected = torch.tensor([0.0, 1.0, -1.0])
        torch.testing.assert_close(features, expected[:, None].expand(-1, 4))

    def test_constant_nonzero_contrasts_are_neutral(self):
        features = self.style_features([((10, 1), (5, 0))] * 10)
        torch.testing.assert_close(features, torch.zeros(10, 4), rtol=0, atol=0)
