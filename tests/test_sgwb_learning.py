# SPDX-License-Identifier: GPL-3.0-only
import os
import unittest
import numpy as np

from lisa_ml_dl.sgwb_learning import evaluate, simulation, LeafDistributionForest, PARAMETERS


class SGWBLearningTests(unittest.TestCase):
    def test_seed_and_distinct_realizations(self):
        a,b = np.random.SeedSequence(13).spawn(2)
        first = simulation(16,a)
        repeat = simulation(16,a)
        other = simulation(16,b)
        np.testing.assert_array_equal(first.inputs,repeat.inputs)
        np.testing.assert_array_equal(first.targets,repeat.targets)
        self.assertEqual(first.inputs.shape,(16,64))
        self.assertEqual(first.targets.shape,(16,4))
        self.assertFalse(set(first.identifiers)&set(other.identifiers))

    def test_leaf_draw_support_and_joint_membership(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(40,3))
        y = np.column_stack((np.arange(40),-np.arange(40)))
        model = LeafDistributionForest(2,trees=8).fit(x,y)
        draws = model.draw(x[:2],24,rng)
        np.testing.assert_array_equal(draws[:,:,0],-draws[:,:,1])
        self.assertEqual(draws.shape,(2,24,2))
        self.assertTrue(np.all((draws[:,:,0]>=0)&(draws[:,:,0]<=39)))

    @unittest.skipUnless(os.environ.get("GW_RUN_SYNTHETIC_TRAINING") == "1",
                         "synthetic training fixture is opt-in; not scientifically qualified")
    def test_train_and_evaluate(self):
        result = evaluate(2026,(96,24,24),draws=32, synthetic_fixture=True)
        for case in ("validation","test","foreground_shift"):
            for name in PARAMETERS:
                row = result["cases"][case][name]
                self.assertEqual(row["forest"]["count"],24)
                self.assertTrue(np.isfinite(row["mlp"]["rmse"]))
                self.assertTrue(0<=row["forest_90_coverage"]<=1)
                self.assertEqual(row["density"]["count"],24)
                self.assertTrue(np.isfinite(row["density"]["rmse"]))
                self.assertTrue(0<=row["density_90_coverage"]<=1)
