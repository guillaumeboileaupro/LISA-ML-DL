# SPDX-License-Identifier: GPL-3.0-only
import contextlib
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from gw_ml_dl.splits import SplitManifest
from lisa_ml_dl import separation_evidence


class EvidenceTests(unittest.TestCase):
    def test_command_writes_baseline_without_training(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.object(
                separation_evidence, "evaluate", side_effect=AssertionError("training")):
            out = Path(root)/"evidence"
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(separation_evidence.main([str(out), "--seed", "3"]), 0)
            evidence = json.loads((out/"evidence.json").read_text())
            self.assertEqual(json.loads(stdout.getvalue()), evidence)
            self.assertEqual(evidence["qualification"], "numerical fixture")
            self.assertEqual(evidence["scientific_training"]["status"], "BLOCKED")
            self.assertEqual({p.name for p in out.iterdir()},
                             {"evidence.json", "separation.npz", "split.json"})
            for name, digest in evidence["files_sha256"].items():
                self.assertEqual(hashlib.sha256((out/name).read_bytes()).hexdigest(), digest)
            manifest = SplitManifest.from_json((out/"split.json").read_text())
            self.assertEqual(manifest.sha256, evidence["split_manifest_sha256"])
            self.assertEqual([len(manifest.sample_ids(p)) for p in ("train", "validation", "test")],
                             [128, 64, 256])
            # The reported bias can be recomputed from the published arrays.
            with np.load(out/"separation.npz", allow_pickle=False) as x:
                bias = (x["estimate_full_test"]-x["test_coefficients"]).mean(axis=0)
            reported = evidence["measurements"]["full"]["cases"]["test"]["components"]
            np.testing.assert_allclose(
                bias, [reported[c]["bias"] for c in separation_evidence.COMPONENTS], rtol=1e-9)
            first = {p.name: p.read_bytes() for p in out.iterdir()}
            separation_evidence.write(Path(root)/"again", 3)
            self.assertEqual(first, {p.name: p.read_bytes()
                                     for p in (Path(root)/"again").iterdir()})
            with self.assertRaises(FileExistsError):
                separation_evidence.write(out, 3)

    def test_seeds_and_misspecified_shift(self):
        for seed in range(5):
            evidence = separation_evidence.build(seed)[2]
            self.assertTrue(evidence["passed"], seed)
            self.assertGreater(evidence["measurements"]["full"]["cases"][
                "shift_misspecified"]["bias_max_standard_errors"], 5)
        for seed in (-1, 1.5, True, 2**32):
            with self.assertRaises(ValueError):
                separation_evidence.build(seed)

    def test_wrong_power_is_reported(self):
        real = separation_evidence.simulate_mixtures

        def louder(*args):
            draws = real(*args)
            return replace(draws, measured=1.05*draws.measured)

        with mock.patch.object(separation_evidence, "simulate_mixtures", louder):
            evidence = separation_evidence.build(1)[2]
        self.assertFalse(evidence["passed"])
        self.assertFalse(evidence["checks"]["measured_csd_max_standard_errors"]["passed"])

    @unittest.skipUnless(os.environ.get("GW_RUN_SYNTHETIC_TRAINING") == "1",
                         "synthetic training fixture is opt-in; not scientifically qualified")
    def test_opt_in_training_is_labelled(self):
        with tempfile.TemporaryDirectory() as root:
            evidence = separation_evidence.write(Path(root)/"out", 3, synthetic_fixture=True)
            trained = json.loads((Path(root)/"out"/"trained_fixture.json").read_text())
        self.assertIn("trained_fixture.json", evidence["files_sha256"])
        self.assertEqual(trained["qualification"], "numerical fixture")
        self.assertEqual(set(trained["result"]["features"]), {"full", "diagonal"})


if __name__ == "__main__":
    unittest.main()
