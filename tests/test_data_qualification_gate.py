# SPDX-License-Identifier: GPL-3.0-only
import unittest
from importlib import import_module


class ScientificTrainingGateTests(unittest.TestCase):
    def test_existing_experiments_require_explicit_fixture_mode(self):
        for name in ('masked_spectra', 'noise_learning', 'sgwb_learning', 'correlated_background'):
            with self.subTest(module=name):
                module = import_module("lisa_ml_dl."+name)
                with self.assertRaisesRegex(ValueError, "unqualified numerical fixture"):
                    module.evaluate()
