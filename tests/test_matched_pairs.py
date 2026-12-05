"""Difference-in-differences helpers of analysis.matched_pairs."""
import numpy as np

from analysis.matched_pairs import did_draws, point_did


def test_did_draws_algebra():
    hard = {"adversarial": np.array([0.8, 0.7]), "token_logprobs": np.array([0.6, 0.6])}
    easy = {"adversarial": np.array([0.7, 0.9]), "token_logprobs": np.array([0.9, 0.8])}
    # hard gap: +0.2, +0.1 ; easy gap: -0.2, +0.1
    assert np.allclose(did_draws(hard, easy, "adversarial"), [0.4, 0.0])


def test_point_did_and_undefined():
    h = {"adversarial": 0.75, "token_logprobs": 0.6}
    e = {"adversarial": 0.7, "token_logprobs": 0.8}
    assert np.isclose(point_did(h, e, "adversarial"), 0.15 - (-0.1))
    assert point_did({"adversarial": None, "token_logprobs": 0.6}, e, "adversarial") is None
    assert point_did({"adversarial": float("nan"), "token_logprobs": 0.6}, e, "adversarial") is None
