# SPDX-License-Identifier: GPL-3.0-only
import os
import unittest

import numpy as np

from lisa_ml_dl.masked_spectra import (
    TRAIN_DELAYS_S, SHIFT_DELAYS_S, Observations, decode_psd, evaluate, masked_features,
    noise_components, observe, simulate, symmetry_baseline,
)


class MaskedSpectraTests(unittest.TestCase):
    def setUp(self):
        self.data = simulate(8, np.random.SeedSequence(8), TRAIN_DELAYS_S, 64)
        self.rng = np.random.default_rng(42)

    def test_components_and_positive_decoder(self):
        components = noise_components(8.3)
        self.assertEqual(components.shape, (24, 3, 2))
        np.testing.assert_array_equal(components[:, 0], components[:, 1])
        np.testing.assert_allclose(decode_psd(self.data.components, self.data.parameters),
                                   self.data.latent_psd, rtol=1e-14)
        self.assertTrue(np.all(self.data.latent_psd > 0))

    def test_masks_and_symmetry(self):
        obs = observe(self.data, "missing_A", self.rng)
        self.assertTrue(np.isnan(obs.psd[:, :, 0]).all())
        self.assertFalse(obs.available[:, :, 0].any())
        ref = self.data.components.sum(axis=-1)
        features = masked_features(obs, ref, self.data.light_times_s, self.data.averages)
        self.assertTrue(np.isfinite(features).all())
        sym = symmetry_baseline(obs, ref)
        np.testing.assert_array_equal(sym[:, :, 0], obs.psd[:, :, 1])
        np.testing.assert_array_equal(sym[:, :, 1], obs.psd[:, :, 1])
        # Supplying hidden values is rejected, not imputed from inaccessible truth.
        leaked = Observations(self.data.measured_psd, obs.available)
        with self.assertRaises(ValueError):
            masked_features(leaked, ref, self.data.light_times_s, self.data.averages)

    def test_distinct_shift_and_repeatability(self):
        repeat = simulate(8, np.random.SeedSequence(8), TRAIN_DELAYS_S, 64)
        np.testing.assert_array_equal(repeat.measured_psd, self.data.measured_psd)
        shifted = simulate(8, np.random.SeedSequence(9), SHIFT_DELAYS_S, 16)
        self.assertTrue(set(self.data.identifiers).isdisjoint(shifted.identifiers))
        self.assertTrue(set(self.data.light_times_s).isdisjoint(shifted.light_times_s))

    def test_invalid_fully_missing(self):
        ref = self.data.components.sum(axis=-1)
        with self.assertRaises(ValueError):
            masked_features(Observations(np.full_like(ref, np.nan), np.zeros_like(ref, bool)),
                            ref, self.data.light_times_s, self.data.averages)

    @unittest.skipUnless(os.environ.get("GW_RUN_SYNTHETIC_TRAINING") == "1",
                         "synthetic training fixture is opt-in; not scientifically qualified")
    def test_actual_fit_and_reconstruction(self):
        result = evaluate(2026, (96, 16, 16), synthetic_fixture=True)
        for model in ("ridge", "mlp"):
            case = result["cases"]["missing_T"][model]
            self.assertEqual(case["psd"]["T"]["unavailable"]["count"], 16*24)
            self.assertIsNone(case["psd"]["A"]["unavailable"])
            self.assertTrue(np.isfinite(case["psd"]["T"]["all"]["rmse"]))
        self.assertEqual(result["cases"]["complete"]["symmetry"]["psd"]["A"]["all"]["count"],
                         16*24)
