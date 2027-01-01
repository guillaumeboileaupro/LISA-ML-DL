# SPDX-License-Identifier: GPL-3.0-only
"""Deterministic LISA separation fixture with machine-readable evidence.

    python -m lisa_ml_dl.separation_evidence OUTPUT_DIRECTORY [--seed SEED] [--synthetic-fixture]

A synthetic numerical fixture for notebooks. Component shapes, couplings and
amplitudes are assumed. Scientific training is blocked, see
docs/DATA_QUALIFICATION.md. By default only a linear baseline is evaluated;
--synthetic-fixture also trains the existing models on the same fixture.
"""
import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from math import sqrt
from pathlib import Path
import platform

import numpy as np

from gw_ml_dl.covariance import calibration_radius, hermitian_features, simulate_mixtures
from gw_ml_dl.metrics import interval_coverage
from gw_ml_dl.splits import SplitManifest, SplitSample

from .correlated_background import AXIS, COMPONENTS, evaluate, mixture

SCHEMA = "lisa-ml-dl/separation-evidence/1"
CASES = ("train", "calibration", "test", "shift")
PARTITIONS = ("train", "validation", "test", "test")
COUNTS, AVERAGES, BOUNDS, COVERAGE = (128, 64, 128, 128), 48, (.25, 2.5), .9
# Acceptance limits, chosen before evaluation: numerical recovery from exact
# covariances, and five standard errors for sampled statistics.
RECOVERY, STANDARD_ERRORS = 1e-9, 5.


def _truth(draws):
    return np.einsum("nk,kfij->nfij", draws.coefficients, draws.basis)


def _whitened_errors(draws):
    """Mean measured CSD, whitened by its own truth, in standard errors."""
    truth = _truth(draws)
    scale = np.sqrt(np.einsum("nfii->nfi", truth).real)
    norm = scale[..., :, None]*scale[..., None, :]
    lower = np.linalg.cholesky(truth/norm)
    half = np.linalg.solve(lower, draws.measured/norm)
    white = np.linalg.solve(lower, half.conj().swapaxes(-1, -2)).mean(axis=(0, 1))
    return float(np.max(np.abs(white-np.eye(len(white))))
                 * sqrt(truth.shape[0]*truth.shape[1]*AVERAGES))


def _bias_errors(error):
    return float(np.max(np.abs(error.mean(axis=0))/(error.std(axis=0, ddof=1)/sqrt(len(error)))))


def _version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def build(seed: int):
    """Return (split manifest, arrays, evidence dictionary); nothing is trained."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("nonnegative integer seed below 2^32 required")
    nominal, shifted = mixture(), mixture(shifted=True)
    # Same streams and order as the training fixture, so one manifest serves both.
    draws = {case: simulate_mixtures(shifted if case == "shift" else nominal, nominal,
                                     count, stream, AVERAGES, BOUNDS)
             for case, count, stream in zip(
                 CASES, COUNTS, np.random.SeedSequence(seed).spawn(len(CASES)), strict=True)}
    manifest = SplitManifest(tuple(
        SplitSample(f"{case}-{i:04d}", None, None, identifier, partition)
        for case, partition in zip(CASES, PARTITIONS, strict=True)
        for i, identifier in enumerate(draws[case].identifiers)))

    checks = {"measured_csd_max_standard_errors": (
        max(_whitened_errors(d) for d in draws.values()), STANDARD_ERRORS)}
    measurements, estimates = {}, {}
    test, shift, calibration = draws["test"], draws["shift"], draws["calibration"]
    for name, diagonal in (("full", False), ("diagonal", True)):
        def features(csd):
            return hermitian_features(csd, diagonal_only=diagonal)

        def solve(basis, csd):
            return np.linalg.lstsq(features(basis).T, features(csd).T, rcond=None)[0].T

        singular = np.linalg.svd(features(test.basis), compute_uv=False)
        checks[f"{name}_exact_recovery_error"] = (max(
            float(np.max(np.abs(solve(d.basis, _truth(d))-d.coefficients)))
            for d in (test, shift)), RECOVERY)
        radius = calibration_radius(calibration.coefficients,
                                    solve(calibration.basis, calibration.measured), COVERAGE)
        cases = {"test": (test, test.basis), "shift_matched": (shift, shift.basis),
                 "shift_misspecified": (shift, test.basis)}
        report = {}
        for case, (data, basis) in cases.items():
            value = solve(basis, data.measured)
            estimates[f"{name}_{case}"] = value
            error = value-data.coefficients
            report[case] = {
                "bias_max_standard_errors": _bias_errors(error),
                "components": {component: {
                    "bias": float(error[:, j].mean()),
                    "rmse": float(np.sqrt(np.mean(error[:, j]**2))),
                    "coverage_90": float(interval_coverage(
                        data.coefficients[:, j], value[:, j]-radius[j],
                        value[:, j]+radius[j]).fraction)}
                    for j, component in enumerate(COMPONENTS)}}
        for case in ("test", "shift_matched"):
            checks[f"{name}_{case}_bias_max_standard_errors"] = (
                report[case]["bias_max_standard_errors"], STANDARD_ERRORS)
        # Binomial test error plus the finite calibration set.
        spread = sqrt(COVERAGE*(1-COVERAGE)*(1/COUNTS[2]+1/COUNTS[1]))
        checks[f"{name}_coverage_max_standard_errors"] = (max(
            abs(c["coverage_90"]-COVERAGE)/spread
            for c in report["test"]["components"].values()), STANDARD_ERRORS)
        measurements[name] = {"condition_number": float(singular[0]/singular[-1]),
                              "interval_half_width": dict(zip(COMPONENTS, radius.tolist())),
                              "cases": report}

    config = {"seed": seed, "rng": "PCG64/SeedSequence.spawn", "cases": list(CASES),
              "partitions": list(PARTITIONS), "counts": list(COUNTS), "averages": AVERAGES,
              "coefficient_bounds": list(BOUNDS), "components": list(COMPONENTS),
              "channels": list(nominal.components[0].channels),
              "frequency_hz": [float(x) for x in AXIS.frequencies_hz],
              "baseline": "unweighted linear least squares on Hermitian CSD features",
              "interval": "split conformal, 90%, calibrated on the calibration case"}
    evidence = {
        "schema": SCHEMA, "qualification": "numerical fixture",
        "scientific_training": {"status": "BLOCKED", "reason": "docs/DATA_QUALIFICATION.md"},
        "configuration": config, "configuration_sha256": hashlib.sha256(
            json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "split_manifest_sha256": manifest.sha256,
        "environment": {**{name: _version(name) for name in (
            "lisa-ml-dl", "gw-ml-dl", "gw-core", "gw-cosmology", "gw-sources", "dwds",
            "lisa-noise", "lisa-tdi", "lisa-cosmology", "gw-constants")},
                        "numpy": np.__version__, "python": platform.python_version(),
                        "machine": platform.machine()},
        "checks": {name: {"value": value, "limit": limit, "passed": bool(value <= limit)}
                   for name, (value, limit) in checks.items()},
        "measurements": measurements,
    }
    evidence["passed"] = all(c["passed"] for c in evidence["checks"].values())
    arrays = {"frequency_hz": np.array(AXIS.frequencies_hz),
              "nominal_basis": test.basis, "shifted_basis": shift.basis,
              **{f"{case}_coefficients": d.coefficients for case, d in draws.items()},
              "test_measured": test.measured, "shift_measured": shift.measured,
              **{f"estimate_{name}": value for name, value in estimates.items()}}
    return manifest, arrays, evidence


def write(directory: Path, seed: int, *, synthetic_fixture: bool = False) -> dict:
    """Write into a new directory; an existing one is never modified."""
    manifest, arrays, evidence = build(seed)
    trained = (evaluate(seed, COUNTS, AVERAGES, synthetic_fixture=True)
               if synthetic_fixture is True else None)
    directory = Path(directory)
    directory.mkdir(parents=True)
    np.savez(directory/"separation.npz", **arrays)
    (directory/"split.json").write_text(manifest.to_json(), encoding="ascii")
    if trained is not None:
        (directory/"trained_fixture.json").write_text(json.dumps(
            {"qualification": "numerical fixture", "split_manifest_sha256": manifest.sha256,
             "result": trained}, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="ascii")
    evidence["files_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted(directory.iterdir())}
    (directory/"evidence.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="ascii")
    return evidence


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Write a synthetic separation fixture.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--synthetic-fixture", action="store_true",
                        help="also train the unqualified numerical fixture models")
    args = parser.parse_args(argv)
    evidence = write(args.directory, args.seed, synthetic_fixture=args.synthetic_fixture)
    print(json.dumps(evidence, indent=2, sort_keys=True))
    return 0 if evidence["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
