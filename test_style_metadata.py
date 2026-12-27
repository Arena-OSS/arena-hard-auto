import unittest
from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations
from unittest.mock import patch

import pandas as pd
import torch

import show_result


class StyleMetadataTest(unittest.TestCase):
    def test_style_columns_are_independent_of_json_key_order(self):
        category = "hard_prompt"
        baseline = show_result.JUDGE_SETTINGS[category]["baseline"]
        answer = {
            "token_len": 120,
            "header_count": {"h1": 1, "h2": 2},
            "list_count": {"ordered": 4},
            "bold_count": {"**": 5},
        }
        reference = {
            "token_len": 70,
            "header_count": {"h1": 2},
            "list_count": {"ordered": 1},
            "bold_count": {"**": 3},
        }

        # Reorder each side independently. Swap the last pair to give every
        # feature nonzero variance when the scorer standardizes the columns.
        pairs = [(dict(p), reference) for p in permutations(answer.items())]
        pairs += [(answer, dict(p)) for p in permutations(reference.items())]
        pairs.append((reference, answer))
        metadata = {
            "candidate": {i: a for i, (a, _) in enumerate(pairs)},
            baseline: {i: b for i, (_, b) in enumerate(pairs)},
        }
        battles = pd.DataFrame({
            "uid": range(len(pairs)), "category": category,
            "model": "candidate", "scores": 0.5,
        })

        with (
            patch.object(show_result, "get_model_style_metadata", return_value=metadata),
            patch.object(show_result, "bootstrap_pairwise_model") as fit,
            redirect_stdout(StringIO()),
        ):
            fit.return_value = torch.zeros(1, 6), None
            show_result.print_leaderboard_with_style_features(
                battles, "benchmark", category, ["markdown", "length"]
            )

        features = fit.call_args.args[0][:, 2:]
        torch.testing.assert_close(
            features[:-1], features[0].expand_as(features[:-1]), rtol=0, atol=0
        )
        self.assertTrue((features[0] != features[-1]).all())
        self.assertEqual(
            show_result._style_feature_tensor([answer]).tolist(), [[120, 3, 4, 5]]
        )
