"""AURC: stepwise (tie groups) vs item-order version."""
import numpy as np

from analysis.binary_qwen235 import aurc_itemorder, aurc_step


def test_aurc_step_differs_with_ties():
    conf = [1.0, 1.0, 1.0, 1.0]
    # all tied: stepwise risk = overall error rate for every item
    assert aurc_step(conf, [1, 1, 0, 0]) == 0.5
    assert aurc_step(conf, [0, 0, 1, 1]) == 0.5
    # item-order version depends on where the errors sit
    assert aurc_itemorder(conf, [1, 1, 0, 0]) != aurc_itemorder(conf, [0, 0, 1, 1])


def test_aurc_step_no_ties_matches_itemorder_and_missing_last():
    conf = [0.9, 0.8, 0.7, 0.6]
    y = [1, 0, 1, 1]
    assert np.isclose(aurc_step(conf, y), aurc_itemorder(conf, y))
    # missing confidence forms the last group
    assert np.isclose(aurc_step([0.9, None, 0.5], [1, 0, 1]), np.mean([0.0, 0.0, 1/3]))
