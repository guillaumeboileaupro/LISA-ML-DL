# SPDX-License-Identifier: GPL-3.0-only
import os
import unittest

import numpy as np

from lisa_ml_dl.correlated_background import COMPONENTS, SIGNALS, evaluate, mixture


class CorrelatedBackgroundTests(unittest.TestCase):
    def test_components_and_shift(self):
        nominal, shifted = mixture(), mixture(shifted=True)
        self.assertEqual(nominal.names, COMPONENTS)
        self.assertEqual(shifted.names, COMPONENTS)
        basis = nominal.normalized_basis(nominal)
        transfer = shifted.normalized_basis(nominal)
        self.assertGreater(np.max(np.abs(basis[1].imag)), 0.)
        self.assertFalse(np.allclose(basis[1], transfer[1]))
        np.testing.assert_array_equal(basis[-2:], transfer[-2:])
        np.testing.assert_array_equal(basis[-2:, :, -1, :], 0.)
        self.assertGreater(np.min(np.linalg.eigvalsh(basis)), -1e-12)

    @unittest.skipUnless(os.environ.get("GW_RUN_SYNTHETIC_TRAINING") == "1",
                         "synthetic training fixture is opt-in; not scientifically qualified")
    def test_independent_benchmark(self):
        result = evaluate(seed=12, counts=(64, 24, 24, 24), averages=24, synthetic_fixture=True)
        self.assertEqual(set(result["features"]), {"full", "diagonal"})
        for feature in result["features"].values():
            self.assertEqual(set(feature["cases"]), {"test", "transfer_shift"})
            for case in feature["cases"].values():
                for model in case.values():
                    self.assertEqual(set(model["components"]), set(COMPONENTS))
                    self.assertTrue(np.isfinite(model["noise_csd_rmse"]))
                    for signal in SIGNALS:
                        self.assertTrue(0 <= model["components"][signal]["coverage_90"] <= 1)
