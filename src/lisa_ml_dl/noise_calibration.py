# SPDX-License-Identifier: GPL-3.0-only
"""Learned noise levels and intervals against maximum likelihood (LML-02.1).

Averaged A/E/T periodograms of two known noise shapes. The reference knows the
likelihood, the light time and the number of averages; the learned models only
see periodograms. Two shifts use noise levels and averages absent from training.
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gw_ml_dl.contracts import DatasetSplit
from gw_ml_dl.covariance import calibration_radius

from .fixture_tools import STANDARD_ERRORS, checks, command, fit, network, require_opt_in, rms
from .masked_spectra import decode_psd, noise_components, simulate

PARAMETERS = ("optical_log10_power", "acceleration_log10_power")
COVERAGE, NORMAL_90 = .9, 1.6448536269514722
# Light time [s], averages, bounds of both log10 power multipliers.
CASES = {"test": (8.3, 64, (-.5, .5)), "unseen_levels": (8.3, 64, (.5, 1.)),
         "unseen_averages": (8.3, 16, (-.5, .5)), "unseen_light_time": (9.1, 64, (-.5, .5))}


def maximum_likelihood(measured, components, averages, steps: int = 60):
    """Fisher scoring of log10 powers for independent Gamma periodograms.

    measured (n, frequency, channel); components (n, frequency, channel, k);
    averages (n,). Returns the estimates, Fisher standard errors and
    log-likelihoods, without terms that depend on the data only.
    """
    n, k = len(measured), components.shape[-1]
    flat = components.reshape(n, -1, k)
    data, weight = measured.reshape(n, -1), np.broadcast_to(averages, n).astype(float)
    keep = flat.max(axis=-1) > 0
    if not keep.all():
        raise ValueError("every channel needs a positive component")
    theta = np.zeros((n, k))
    for _ in range(steps):
        part = flat*10.**theta[:, None]
        total = part.sum(axis=-1)
        slope = np.log(10)*part/total[..., None]
        fisher = weight[:, None, None]*np.einsum("nbi,nbj->nij", slope, slope)
        score = weight[:, None]*np.einsum("nb,nbi->ni", data/total-1, slope)
        # A vanishing component has no information: keep the matrix invertible.
        step = np.linalg.solve(fisher+1e-9*np.eye(k), score[..., None])[..., 0]
        theta = np.clip(theta+np.clip(step, -.5, .5), -6, 6)
        if np.max(np.abs(step)) < 1e-10:
            break
    total = (flat*10.**theta[:, None]).sum(axis=-1)
    error = np.sqrt(np.diagonal(np.linalg.inv(fisher+1e-9*np.eye(k)), axis1=1, axis2=2))
    return theta, error, -weight*np.sum(np.log(total)+data/total, axis=1)


def _score(draws, estimate, half_width):
    error = estimate-draws.parameters
    spectrum = np.log10(decode_psd(draws.components, estimate)/draws.latent_psd)
    return {"bias": dict(zip(PARAMETERS, error.mean(axis=0).tolist())),
            "rmse": dict(zip(PARAMETERS, np.sqrt(np.mean(error**2, axis=0)).tolist())),
            "coverage_90": dict(zip(PARAMETERS, np.mean(np.abs(error) <= half_width, axis=0).tolist())),
            "psd_rmse_dex": rms(spectrum)}


def evaluate(seed: int = 2026, counts=(1024, 512, 512), *, synthetic_fixture: bool = False) -> dict:
    require_opt_in(synthetic_fixture)
    streams = np.random.SeedSequence(seed).spawn(2+len(CASES))

    def draw(count, stream, case):
        light_time, averages, bounds = CASES[case]
        return simulate(count, stream, (light_time,), averages, bounds)

    train, calibration = (draw(n, s, "test") for n, s in zip(counts[:2], streams))
    cases = {c: draw(counts[2], s, c) for c, s in zip(CASES, streams[2:], strict=True)}
    DatasetSplit(train.identifiers, calibration.identifiers,
                 sum((d.identifiers for d in cases.values()), ()))
    nominal = noise_components(CASES["test"][0]).sum(axis=-1)

    def features(d):
        return np.log10(d.measured_psd/nominal).reshape(len(d.parameters), -1)

    methods, limits = {"maximum_likelihood": {"cases": {}}}, {}
    for name, d in cases.items():
        estimate, error, _ = maximum_likelihood(d.measured_psd, d.components, d.averages)
        methods["maximum_likelihood"]["cases"][name] = _score(d, estimate, NORMAL_90*error)
        pull, n = (estimate-d.parameters)/error, len(estimate)
        limits[f"{name}_mean_pull_standard_errors"] = (
            np.max(np.abs(pull.mean(axis=0)))*np.sqrt(n), STANDARD_ERRORS)
        limits[f"{name}_pull_scatter_standard_errors"] = (
            np.max(np.abs(pull.std(axis=0, ddof=1)-1))*np.sqrt(2*n), STANDARD_ERRORS)
    for name, model in {
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.)),
            "mlp": network(seed)}.items():
        model, warned = fit(model, features(train), train.parameters)
        radius = calibration_radius(calibration.parameters, model.predict(features(calibration)), COVERAGE)
        methods[name] = {"convergence_warning": warned,
                         "interval_half_width": dict(zip(PARAMETERS, radius.tolist())),
                         "cases": {c: _score(d, model.predict(features(d)), radius)
                                   for c, d in cases.items()}}
    return {"qualification": "numerical fixture", "seed": seed, "counts": list(counts),
            "cases": {c: {"light_time_s": t, "averages": a, "log10_power_bounds": list(b)}
                      for c, (t, a, b) in CASES.items()},
            "reference_checks": checks(limits), "methods": methods}


if __name__ == "__main__":
    raise SystemExit(command(evaluate, __doc__))
