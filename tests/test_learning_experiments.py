# SPDX-License-Identifier: GPL-3.0-only
import json
import os
import unittest

from lisa_ml_dl import emri_learning, noise_calibration, source_detection, tdi_representation


@unittest.skipUnless(os.environ.get("GW_RUN_SYNTHETIC_TRAINING") == "1",
                     "synthetic training fixture is opt-in; not scientifically qualified")
class LearningExperimentTests(unittest.TestCase):
    def run_small(self, module, size):
        result = module.evaluate(3, size, synthetic_fixture=True)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["qualification"], "numerical fixture")
        self.assertEqual([k for k, c in result["reference_checks"].items() if not c["passed"]], [])
        return result

    def test_noise_calibration(self):
        result = self.run_small(noise_calibration, (256, 128, 128))
        self.assertEqual(set(result["methods"]), {"maximum_likelihood", "ridge", "mlp"})

    def test_tdi_representation(self):
        channels = self.run_small(tdi_representation, (256, 400, 200))["channels"]
        self.assertNotIn("likelihood_ratio", channels["T"])

    def test_source_detection(self):
        self.run_small(source_detection, (500, 1000, 400))

    def test_emri_learning(self):
        self.run_small(emri_learning, (60, 50, 40))


if __name__ == "__main__":
    unittest.main()
