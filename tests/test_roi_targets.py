import unittest

import numpy as np

from algorithms.dc_pnsga_ii import build_dc_pnsga2_fixed
from algorithms.dc_pnsga_ii import _weighted_asf_assign
from algorithms.truncation import hit_and_run, truncate_rectangles, weighted_asf_assign


class ROITargetTests(unittest.TestCase):
    def test_boundary_chains_return_feasible_distinct_points(self):
        for position in (0.0, 0.85, 0.99, 1.0):
            center = np.full(10, (1.0 - position) / 10)
            center[0] += position
            spread = np.linspace(0.1, 0.25, 10)
            with self.subTest(position=position):
                points = hit_and_run(center, spread, 200, seed=5)
                self.assertEqual(len(np.unique(points, axis=0)), 200)
                self.assertTrue(np.all(points >= 0))
                np.testing.assert_allclose(points.sum(axis=1), 1, atol=1e-14)
                self.assertLessEqual(np.max(np.sum(((points - center) / spread) ** 2, axis=1)), 1 + 1e-10)

    def test_near_vertex_does_not_keep_chains_near_the_initial_center(self):
        center = np.full(10, 0.001)
        center[0] += 0.99
        spread = np.full(10, 0.2)
        small_sample = hit_and_run(center, spread, 500, steps=100, seed=0)
        long_sample = hit_and_run(center, spread, 500, steps=1500, seed=17)
        self.assertLess(abs(small_sample[:, 0].mean() - long_sample[:, 0].mean()), 0.02)

    def test_target_prefixes_reuse_storage_and_refresh_for_new_preference(self):
        bundle = build_dc_pnsga2_fixed([[0.7, 0.1, 0.1, 0.1]], [[0.2] * 4], pop_size=100)
        survival = bundle.algorithm.survival
        full = survival._roi_targets(50)
        short = survival._roi_targets(13)
        self.assertTrue(np.shares_memory(full, short))
        np.testing.assert_array_equal(short, full[:13])
        bundle.preference.update([[0.1, 0.7, 0.1, 0.1]], [[0.2] * 4])
        changed = survival._roi_targets(13)
        self.assertFalse(np.shares_memory(changed, full))

    def test_vectorized_assignment_matches_legacy_with_ties_and_fallback(self):
        normalized = np.array([[0, 1, 2], [0, 1, 2], [1, 2, 0], [1, 1, 1]], dtype=float)
        targets = np.array([[0, 0.5, 0.5], [0, 0.5, 0.5]], dtype=float)
        for need in range(5):
            np.testing.assert_array_equal(weighted_asf_assign(normalized, targets, need),
                                          _weighted_asf_assign(normalized, targets, need))

    def test_rectangle_updates_keep_legacy_order_when_contributions_tie(self):
        F = np.column_stack((np.arange(6), np.arange(5, -1, -1)))
        order = np.arange(len(F))
        np.testing.assert_array_equal(truncate_rectangles(F, order, 3), [0, 2, 5])
        np.testing.assert_array_equal(truncate_rectangles(F, order, 1), [5])


if __name__ == "__main__":
    unittest.main()
