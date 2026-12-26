"""Boundary checks for the paired reference, using synthetic predictions only."""

import unittest
from unittest.mock import patch

import numpy as np

from paired_reference import FRESH, PREVIOUS, check_splits, load, validation_ids
from paired_reference_report import GROUPS, TAGS, breakdown, decision, retrieval_hits


class PairedReference(unittest.TestCase):
    def test_strict_retrieval_and_inclusive_retention(self):
        rules = load(PREVIOUS / "preflight.json")["rules"]
        self.assertFalse(decision(3068, 4096, 4096, rules)["joint_pass"])
        self.assertTrue(decision(3069, 4096, 3687, rules)["joint_pass"])
        self.assertFalse(decision(3069, 4096, 3686, rules)["joint_pass"])
        self.assertTrue(decision(3069, 3000, 4000, rules)["joint_pass"])

    def test_all_four_answers_and_display_order(self):
        labels = np.tile([65, 66, 65, 66], GROUPS)
        outputs = np.tile([65, 66, 66, 65], GROUPS)
        correct, groups = retrieval_hits(outputs, labels)
        self.assertEqual(groups.shape, (TAGS, 12))
        self.assertEqual(groups.sum(), 0)
        ab, ba = breakdown({}, outputs, labels, correct)
        self.assertEqual((ab["pair_correct"], ba["pair_correct"]), (GROUPS, 0))
        self.assertEqual((ab["first_value_answers"], ba["first_value_answers"]), (GROUPS, GROUPS))
        outputs[:4] = labels[:4]
        self.assertEqual(retrieval_hits(outputs, labels)[1].sum(), 1)
        for i in range(4):
            damaged = outputs.copy()
            damaged[i] = 0
            self.assertEqual(retrieval_hits(damaged, labels)[1].sum(), 0)

    def test_reject_reused_bank(self):
        previous = validation_ids(74201)
        for seed in (74201, FRESH["character"]):
            with patch.dict(FRESH, retrieval=seed), self.assertRaises(AssertionError):
                check_splits(set(), previous)


if __name__ == "__main__":
    unittest.main()
