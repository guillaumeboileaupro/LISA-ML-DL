# SPDX-License-Identifier: GPL-3.0-only
"""Detection and frequency of one Galactic binary in two channels (LML-04.1).

One narrow band of A and E, divided by the noise level: complex Fourier bins
with independent unit-variance noise, and one signal of constant frequency with
random inclination, polarization and phase. Orbital modulation, overlapping
binaries and frequency drift are absent. The reference is the F-statistic.
SNR is the optimal one, rho^2 = 2 sum |h|^2.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gw_ml_dl.contracts import DatasetSplit
from gw_ml_dl.covariance import calibration_radius

from .fixture_tools import (FALSE_ALARM, STANDARD_ERRORS, checks, command, detection, fit,
                            log_odds, network, per_bin, require_opt_in, rms, threshold)

BINS, SNR, EDGES = 32, (3., 15.), (3., 5., 7., 9., 12., 15.)
BAND, GRID_STEP = (4., 27.), 1/8
COVERAGE, NORMAL_90 = .9, 1.6448536269514722


@dataclass(frozen=True)
class Band:
    data: np.ndarray       # (realization, channel, bin), noise E|n|^2 = 1
    frequency: np.ndarray  # in bins of 1/T from the edge of the band
    snr: np.ndarray
    signal: np.ndarray
    identifiers: tuple[str, ...]


def line(frequency) -> np.ndarray:
    """Fourier bins of a unit sinusoid, phase at the middle of the observation."""
    x = np.asarray(frequency)[..., None]-np.arange(BINS)
    return np.sinc(x)*(-1.)**np.arange(BINS)


def draw(count: int, stream: np.random.SeedSequence, *, with_signal: bool, snr=SNR) -> Band:
    if type(count) is not int or count < 1 or not 0 <= snr[0] < snr[1]:
        raise ValueError("invalid count or SNR interval")
    rng = np.random.default_rng(stream)
    frequency, rho = rng.uniform(*BAND, count), rng.uniform(*snr, count)
    cosine, polarization = rng.uniform(-1, 1, count), rng.uniform(0, np.pi, count)
    plus, cross = (1+cosine**2)/2, cosine
    amplitude = np.stack([plus*np.cos(2*polarization)-1j*cross*np.sin(2*polarization),
                          plus*np.sin(2*polarization)+1j*cross*np.cos(2*polarization)], axis=1)
    amplitude *= np.exp(1j*rng.uniform(0, 2*np.pi, count))[:, None]
    signal = amplitude[..., None]*line(frequency)[:, None]
    signal *= (rho/np.sqrt(2*np.sum(np.abs(signal)**2, axis=(1, 2))))[:, None, None]
    if not with_signal:
        signal, rho = np.zeros_like(signal), np.zeros(count)
    noise = (rng.standard_normal(signal.shape)+1j*rng.standard_normal(signal.shape))/np.sqrt(2)
    group = f"{stream.entropy}:{stream.spawn_key}"
    return Band(signal+noise, frequency, rho, signal, tuple(f"{group}:{i}" for i in range(count)))


def f_statistic(data, frequency):
    """2F at the given frequencies: chi-squared with 4 degrees of freedom in noise."""
    template = line(frequency)
    template = template/np.linalg.norm(template, axis=-1, keepdims=True)
    return 2*np.sum(np.abs(np.einsum("ncb,n...b->nc...", data, template))**2, axis=1)


def maximize(data):
    """Largest 2F over the band and its frequency, grid search then refinement."""
    grid = np.arange(BAND[0], BAND[1]+GRID_STEP/2, GRID_STEP)
    template = line(grid)/np.linalg.norm(line(grid), axis=-1, keepdims=True)
    values = 2*np.sum(np.abs(data@template.T)**2, axis=1)
    best = grid[values.argmax(axis=1)]
    step = GRID_STEP
    for _ in range(12):
        around = best[:, None]+step*np.array([-1., -.5, 0., .5, 1.])
        values = f_statistic(data, around)
        best = np.take_along_axis(around, values.argmax(axis=1)[:, None], axis=1)[:, 0]
        step /= 2
    return values.max(axis=1), best


def frequency_error(snr):
    """Cramer-Rao error in bins for a constant-frequency signal of unknown phase."""
    return np.sqrt(3)/(np.pi*np.asarray(snr))


def evaluate(seed: int = 2026, counts=(4000, 4000, 2000), *, synthetic_fixture: bool = False) -> dict:
    require_opt_in(synthetic_fixture)
    n_train, n_noise, n_signal = counts
    s = np.random.SeedSequence(seed).spawn(7)
    data = {"train_noise": draw(n_train, s[0], with_signal=False),
            "train_signal": draw(n_train, s[1], with_signal=True),
            "calibration_noise": draw(n_noise, s[2], with_signal=False),
            "calibration_signal": draw(n_signal, s[3], with_signal=True),
            "test_noise": draw(n_noise, s[4], with_signal=False),
            "test_signal": draw(n_signal, s[5], with_signal=True)}
    DatasetSplit(*(data[f"{p}_noise"].identifiers+data[f"{p}_signal"].identifiers
                   for p in ("train", "calibration", "test")))
    truth = data["test_signal"]

    def features(d):
        return np.log1p(np.sum(np.abs(d.data)**2, axis=1))

    def parameters(name, estimate, calibration):
        """Errors in bins; the interval is calibrated over all SNRs together."""
        cal = data["calibration_signal"].frequency
        radius = calibration_radius(cal[:, None], calibration[:, None], COVERAGE)[0]
        error = estimate-truth.frequency
        return {"rmse_bins": per_bin(truth.snr, EDGES, lambda b: rms(error[b])),
                "median_error_bins": per_bin(truth.snr, EDGES, lambda b: np.median(np.abs(error[b]))),
                "interval_half_width_bins": float(radius),
                "coverage_90": per_bin(truth.snr, EDGES, lambda b: np.mean(np.abs(error[b]) <= radius)),
                "coverage_90_all": float(np.mean(np.abs(error) <= radius))}

    detectors, estimators = {}, {}
    peak = {case: maximize(d.data) for case, d in data.items() if not case.startswith("train")}
    limit = threshold(peak["calibration_noise"][0])
    detectors["f_statistic"] = detection(limit, peak["test_noise"][0], peak["test_signal"][0], truth.snr, EDGES)
    estimators["f_statistic"] = parameters("f_statistic", peak["test_signal"][1], peak["calibration_signal"][1])
    both = np.concatenate([features(data["train_noise"]), features(data["train_signal"])])
    labels = np.repeat([0, 1], n_train)
    for name, model in {
            "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "mlp": network(seed, classifier=True)}.items():
        model, warned = fit(model, both, labels)
        score = {case: log_odds(model, features(data[case])) for case in
                 ("calibration_noise", "test_noise", "test_signal")}
        detectors[name] = {"convergence_warning": warned, **detection(
            threshold(score["calibration_noise"]), score["test_noise"], score["test_signal"], truth.snr, EDGES)}
    model, warned = fit(network(seed), features(data["train_signal"]), data["train_signal"].frequency)
    estimators["mlp"] = {"convergence_warning": warned, **parameters(
        "mlp", model.predict(features(truth)), model.predict(features(data["calibration_signal"])))}

    noise = f_statistic(data["test_noise"].data, np.full((n_noise, 1), 10.3))[:, 0]
    strong = truth.snr >= 9
    pull = ((peak["test_signal"][1]-truth.frequency)/frequency_error(truth.snr))[strong]
    limits = {"noise_2f_mean_standard_errors": (abs(noise.mean()-4)*np.sqrt(n_noise/8), STANDARD_ERRORS),
              "frequency_mean_pull_standard_errors": (abs(pull.mean())*np.sqrt(len(pull)), STANDARD_ERRORS),
              "frequency_pull_scatter_standard_errors": (
                  abs(pull.std(ddof=1)-1)*np.sqrt(2*len(pull)), STANDARD_ERRORS),
              "f_statistic_false_alarm_standard_errors": (
                  abs(detectors["f_statistic"]["false_alarm_fraction"]-FALSE_ALARM)
                  / np.sqrt(2*FALSE_ALARM*(1-FALSE_ALARM)/n_noise), STANDARD_ERRORS)}
    return {"qualification": "numerical fixture", "seed": seed, "counts": list(counts), "bins": BINS,
            "snr_edges": list(EDGES), "false_alarm_fraction": FALSE_ALARM,
            "reference_checks": checks(limits), "detection": detectors, "frequency": estimators}


if __name__ == "__main__":
    raise SystemExit(command(evaluate, __doc__))
