# SPDX-License-Identifier: GPL-3.0-only
import unittest
import numpy as np

from lisa_ml_dl.conditional_density import SGWBConditionalDensity


class DensityTests(unittest.TestCase):
    def test_joint_draws_reproducibility_and_bounds(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(100,3))
        y = rng.uniform(-1,1,(100,4))
        model = SGWBConditionalDensity([-1]*4,[1]*4,17,bins=5).fit(x,y)
        a = model.draw(x[:3],32,np.random.default_rng(21))
        b = model.draw(x[:3],32,np.random.default_rng(21))
        np.testing.assert_array_equal(a,b)
        self.assertEqual(a.shape,(3,32,4))
        self.assertTrue(np.all((a>=-1)&(a<=1)))

    def test_prior_validation(self):
        with self.assertRaises(ValueError):
            SGWBConditionalDensity([0]*4,[0]*4,1)
        model = SGWBConditionalDensity([-1]*4,[1]*4,17)
        with self.assertRaises(ValueError):
            model.fit(np.ones((4,2)),np.full((4,4),2))
