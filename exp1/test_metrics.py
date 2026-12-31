#!/usr/bin/env python3
"""Checks on the sample-level metrics of Experiment 1. Runs in a few seconds; needs no data.

    python exp1/test_metrics.py
"""
import os
import sys
import unittest

import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import average_precision_row_order, average_precision_weighted, best_f1_threshold  # noqa: E402


def sklearn_ap(y, score, w_neg):
    return float(average_precision_score(y, score, sample_weight=np.where(y == 1, 1.0, w_neg)))


class AveragePrecision(unittest.TestCase):
    def test_matches_sklearn_without_ties(self):
        rng = np.random.default_rng(0)
        for w_neg in (1.0, 50.0):
            y = (rng.random(5000) < 0.03).astype(int)
            score = rng.random(5000) + 0.4 * y
            self.assertAlmostEqual(average_precision_weighted(y, score, w_neg), sklearn_ap(y, score, w_neg),
                                   places=12)

    def test_matches_sklearn_with_heavy_ties(self):
        rng = np.random.default_rng(1)
        for w_neg in (1.0, 50.0):
            for levels in (2, 5, 20):                      # scores take only a few distinct values
                y = (rng.random(5000) < 0.05).astype(int)
                score = np.round((rng.random(5000) + 0.5 * y) * levels) / levels
                self.assertAlmostEqual(average_precision_weighted(y, score, w_neg),
                                       sklearn_ap(y, score, w_neg), places=12)

    def test_does_not_depend_on_the_order_of_tied_rows(self):
        rng = np.random.default_rng(2)
        y = (rng.random(4000) < 0.05).astype(int)
        score = np.round((rng.random(4000) + 0.5 * y) * 4) / 4
        base = average_precision_weighted(y, score, 50.0)
        old = set()
        for seed in range(5):
            p = np.random.default_rng(seed).permutation(len(y))
            self.assertAlmostEqual(average_precision_weighted(y[p], score[p], 50.0), base, places=12)
            old.add(round(average_precision_row_order(y[p], score[p], 50.0), 6))
        # the submitted version does depend on it, which is what the reviewer pointed out
        self.assertGreater(len(old), 1)

    def test_all_scores_equal_gives_the_weighted_base_rate(self):
        y = np.array([1, 0, 0, 1, 0, 0, 0, 0])
        score = np.full(8, 0.5)
        self.assertAlmostEqual(average_precision_weighted(y, score, 50.0), 2 / (2 + 6 * 50.0), places=12)

    def test_positives_first_within_a_tie_no_longer_scores_as_perfect(self):
        y = np.array([1, 1, 0, 0])
        score = np.array([0.9, 0.9, 0.9, 0.9])
        self.assertEqual(average_precision_row_order(y, score, 1.0), 1.0)      # an artefact of row order
        self.assertAlmostEqual(average_precision_weighted(y, score, 1.0), 0.5, places=12)

    def test_no_positive_rows(self):
        self.assertEqual(average_precision_weighted(np.zeros(5, dtype=int), np.arange(5.0), 50.0), 0.0)


class Threshold(unittest.TestCase):
    def test_threshold_does_not_depend_on_the_order_of_tied_rows(self):
        rng = np.random.default_rng(3)
        y = (rng.random(4000) < 0.05).astype(int)
        score = np.round((rng.random(4000) + 0.5 * y) * 10) / 10
        base = best_f1_threshold(y, score, 50.0)
        for seed in range(5):
            p = np.random.default_rng(seed).permutation(len(y))
            self.assertEqual(best_f1_threshold(y[p], score[p], 50.0), base)


if __name__ == "__main__":
    unittest.main(verbosity=2)
