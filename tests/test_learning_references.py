# SPDX-License-Identifier: GPL-3.0-only
"""Simulators and classical references of the learning experiments; nothing is trained."""
import unittest

import numpy as np

from lisa_ml_dl import emri_learning as emri
from lisa_ml_dl import noise_calibration, source_detection, tdi_representation
from lisa_ml_dl.fixture_tools import detection, threshold
from lisa_ml_dl.masked_spectra import simulate


def stream(seed):
    return np.random.SeedSequence(seed)


class ToolTests(unittest.TestCase):
    def test_threshold_and_efficiency(self):
        limit = threshold(np.arange(199.), .01)
        self.assertEqual(limit, 197.)
        report = detection(limit, [0., 198.], [200., 0., 300.], [1., 1., 2.], (0., 1.5, 3., 4.))
        self.assertEqual(report, {"false_alarm_fraction": .5, "efficiency": [.5, 1., None]})
        for bad in (([1.], .01), ([np.nan]*200, .01), (np.arange(200.), 1.)):
            with self.assertRaises(ValueError):
                threshold(*bad)


class NoiseReferenceTests(unittest.TestCase):
    def test_exact_spectra_are_recovered(self):
        d = simulate(20, stream(1), (8., 8.6), 64, (.5, 1.))
        self.assertTrue(np.all((d.parameters >= .5) & (d.parameters < 1.)))
        estimate, error, _ = noise_calibration.maximum_likelihood(d.latent_psd, d.components, d.averages)
        np.testing.assert_allclose(estimate, d.parameters, atol=1e-9)
        # Errors scale as the inverse square root of the number of averages.
        again = noise_calibration.maximum_likelihood(d.latent_psd, d.components, 4*d.averages)[1]
        np.testing.assert_allclose(again, error/2, rtol=1e-9)

    def test_estimate_is_the_likelihood_maximum(self):
        d = simulate(4, stream(2), (8.3,), 16)
        estimate, _, best = noise_calibration.maximum_likelihood(d.measured_psd, d.components, d.averages)
        for shift in (1e-3, -1e-3):
            for k in range(2):
                total = np.einsum("nfck,nk->nfc", d.components, 10**(estimate+shift*np.eye(2)[k]))
                value = -16*np.sum(np.log(total)+d.measured_psd/total, axis=(1, 2))
                self.assertTrue(np.all(value < best))

    def test_invalid_bounds(self):
        for bounds in ((1., 0.), (0., np.nan)):
            with self.assertRaises(ValueError):
                simulate(2, stream(1), (8.3,), 16, bounds)


class RepresentationReferenceTests(unittest.TestCase):
    def test_likelihood_ratio(self):
        channels = tdi_representation.CHANNELS["AET"]
        d, latent, measured, level, shape = tdi_representation.draw(50, stream(3), (8.3,), True)
        np.testing.assert_allclose(latent[:, :, 2], d.latent_psd[:, :, 2])
        self.assertTrue(np.all(latent[:, :, :2] > d.latent_psd[:, :, :2]))
        ratio = tdi_representation.likelihood_ratio(d, measured, shape, channels)
        self.assertGreater(ratio[level > 2].min(), 20)
        null = tdi_representation.draw(50, stream(4), (8.3,), False)
        ratio = tdi_representation.likelihood_ratio(null[0], null[2], null[4], channels)
        self.assertGreater(ratio.min(), -1e-3)
        self.assertLess(np.median(ratio), 2)


class SourceReferenceTests(unittest.TestCase):
    def test_line_matches_a_sampled_sinusoid(self):
        samples = 4096
        t = (np.arange(samples)+.5)/samples-.5
        for f in (4.3, 17., 26.9):
            direct = [np.mean(np.exp(2j*np.pi*(f*t-k*t))) for k in range(source_detection.BINS)]
            np.testing.assert_allclose(source_detection.line(f)*(-1.)**np.arange(source_detection.BINS),
                                       direct, atol=1e-5)

    def test_noiseless_signal(self):
        d = source_detection.draw(40, stream(5), with_signal=True)
        peak, frequency = source_detection.maximize(d.signal)
        np.testing.assert_allclose(frequency, d.frequency, atol=1e-3)
        # Both complex amplitudes are free, so 2F reaches the optimal SNR squared.
        np.testing.assert_allclose(peak, d.snr**2, rtol=1e-4)
        self.assertEqual(source_detection.draw(3, stream(5), with_signal=False).snr.tolist(), [0.]*3)
        with self.assertRaises(ValueError):
            source_detection.draw(0, stream(5), with_signal=True)


class EmriReferenceTests(unittest.TestCase):
    def test_harmonic_power(self):
        # Leading terms at small eccentricity: 29/192 e^2, 1 and 729/64 e^2.
        np.testing.assert_allclose(emri.harmonic_power([1, 2, 3], 1e-4),
                                   [29/192*1e-8, 1, 729/64*1e-8], rtol=1e-6)
        e = np.array([.1, .3, .6])
        total = emri.harmonic_power(np.arange(1, 200), e[:, None]).sum(axis=1)
        np.testing.assert_allclose(total, (1+73/24*e**2+37/96*e**4)/(1-e**2)**3.5, rtol=1e-9)
        for n, e in ((0, .1), (1, 0.), (1, 1.)):
            with self.assertRaises(ValueError):
                emri.harmonic_power(n, e)

    def test_universes_are_isolated(self):
        sets = [emri.draw(2, s, "confusion", with_signal=True) for s in stream(6).spawn(3)]
        split = emri.manifest({"train": sets[:1], "validation": sets[1:2], "test": sets[2:]})
        self.assertEqual(len(split.samples), 6*emri.PER_UNIVERSE)
        self.assertEqual(len({s.universe for s in split.samples}), 6)
        with self.assertRaises(ValueError):
            emri.manifest({"train": sets[:1], "validation": sets[:1], "test": sets[2:]})
        with self.assertRaises(ValueError):
            emri.draw(1, stream(6), "unknown", with_signal=True)

    def test_noiseless_search_pattern_and_subtraction(self):
        d = emri.draw(2, stream(7), "high_eccentricity", with_signal=True)
        d = emri.Draws(100*d.signal, 100*d.signal, d.parameters, d.snr, d.universe, d.identifiers)
        _, nu, p, powers = emri.comb_search(d.data)
        self.assertLess(np.max(np.abs(nu-d.parameters[:, 0])), .1)
        self.assertLess(np.max(np.abs(emri.eccentricity_from_powers(powers)-d.parameters[:, 2])), .1)
        # At the true frequencies the fitted harmonics remove the whole signal.
        exact = emri.subtraction_residual(d, d.parameters[:, 0], d.parameters[:, 1])
        self.assertLess(exact.max(), 1e-18)
        self.assertLess(emri.subtraction_residual(d, nu, p).max(), .15)

    def test_whitening_measures_the_noise_level(self):
        x = np.random.default_rng(8).standard_normal((40, emri.BINS, 2))@[1, 1j]/np.sqrt(2)
        np.testing.assert_allclose(emri.whiten(3*x), emri.whiten(x))
        self.assertAlmostEqual(np.mean(np.abs(emri.whiten(x))**2), 1., delta=.06)


if __name__ == "__main__":
    unittest.main()
