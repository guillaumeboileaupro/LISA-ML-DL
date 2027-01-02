# SPDX-License-Identifier: GPL-3.0-only
"""Learned representations of A/E/T spectra and signal discrimination (LML-03.1).

A linear (PCA) and a neural autoencoder are trained on noise only. Their
reconstruction error is an anomaly score, compared with supervised classifiers
and with a likelihood ratio that knows every spectral shape. The signal is a
Galactic plus extragalactic binary foreground with the approximate response of
the 2021 foreground study, where T carries no signal. Light times and averages
change between realizations and, in the shifted case, leave the training range.
"""
from functools import lru_cache

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dwds.foreground import broken_power_omega
from gw_cosmology.spectra import omega_to_strain_psd
from gw_ml_dl.contracts import DatasetSplit
from gw_sources.background import power_law_omega
from lisa_cosmology.observations import project_strain_psd
from lisa_tdi.response_reference import foreground_study_2021_response

from .correlated_background import HUBBLE_S_INV
from .fixture_tools import (FALSE_ALARM, STANDARD_ERRORS, checks, command, detection, fit,
                            log_odds, network, require_opt_in, rms, threshold)
from .masked_spectra import FREQUENCIES_HZ, SHIFT_DELAYS_S, TRAIN_DELAYS_S, noise_components, simulate
from .noise_calibration import maximum_likelihood

CHANNELS = {"AET": (0, 1, 2), "AE": (0, 1), "T": (2,)}
AVERAGES, LATENT = 32, 4
# log10 of the foreground power, relative to the 2021 study. That study gives at
# most 1 % of the noise power: with 32 averages it cannot be detected (SNR 0.2),
# so the injections are amplified.
LEVELS = (1., 2.5)
EDGES = (1., 1.25, 1.5, 1.75, 2., 2.5)


@lru_cache(maxsize=None)
def _signal(light_time_s):
    rows = []
    for f in FREQUENCIES_HZ:
        omega = (broken_power_omega(f, 1e-3, 2e-12, -2, 1, -3) + power_law_omega(f, 25, 2e-9, 2/3))
        power = project_strain_psd(omega_to_strain_psd(f, omega, HUBBLE_S_INV),
                                   foreground_study_2021_response(f, light_time_s)/2)
        rows.append((power, power, 0.))
    return np.array(rows)


def draw(count, stream, delays_s, with_signal):
    """Noise draws of masked_spectra, optionally with an independent foreground.

    Gamma factors multiply the total spectrum, so the signal shares the noise
    realization statistics: measured = (noise+signal)*Gamma.
    """
    noise_stream, level_stream = stream.spawn(2)
    d = simulate(count, noise_stream, delays_s, AVERAGES)
    level = np.random.default_rng(level_stream).uniform(*LEVELS, count)
    shape = np.stack([_signal(t) for t in d.light_times_s])
    latent = d.latent_psd+(10.**level[:, None, None]*shape if with_signal else 0)
    return d, latent, latent*d.measured_psd/d.latent_psd, level, shape


def likelihood_ratio(d, measured, shape, channels):
    """Twice the log-likelihood gained by adding the known foreground shape."""
    c = list(channels)
    full = np.concatenate([d.components, shape[..., None]], axis=-1)[:, :, c]
    with_signal = maximum_likelihood(measured[:, :, c], full, d.averages)[2]
    return 2*(with_signal-maximum_likelihood(measured[:, :, c], d.components[:, :, c], d.averages)[2])


def evaluate(seed: int = 2026, counts=(1024, 2000, 1000), *, synthetic_fixture: bool = False) -> dict:
    require_opt_in(synthetic_fixture)
    streams = iter(np.random.SeedSequence(seed).spawn(8))
    n_train, n_noise, n_signal = counts
    data = {"train_noise": draw(n_train, next(streams), TRAIN_DELAYS_S, False),
            "train_signal": draw(n_train, next(streams), TRAIN_DELAYS_S, True),
            "calibration": draw(n_noise, next(streams), TRAIN_DELAYS_S, False),
            "test_noise": draw(n_noise, next(streams), TRAIN_DELAYS_S, False),
            "test_signal": draw(n_signal, next(streams), TRAIN_DELAYS_S, True),
            "shift_noise": draw(n_noise, next(streams), SHIFT_DELAYS_S, False),
            "shift_signal": draw(n_signal, next(streams), SHIFT_DELAYS_S, True)}
    DatasetSplit(data["train_noise"][0].identifiers+data["train_signal"][0].identifiers,
                 data["calibration"][0].identifiers,
                 sum((data[c][0].identifiers for c in data if c.startswith(("test", "shift"))), ()))
    reference = np.mean([noise_components(t).sum(axis=-1) for t in TRAIN_DELAYS_S], axis=0)
    result = {}
    for name, channels in CHANNELS.items():
        c = list(channels)

        def log_power(x):
            return np.log10(x[:, :, c]/reference[:, c]).reshape(len(x), -1)

        seen = {case: log_power(v[2]) for case, v in data.items()}
        latent = {case: log_power(v[1]) for case, v in data.items()}
        labels = np.repeat([0, 1], n_train)
        both = np.concatenate([seen["train_noise"], seen["train_signal"]])
        report = {"measured": {"reconstruction_rmse_dex": {
            case: rms(seen[case]-latent[case]) for case in ("test_noise", "shift_noise")}}}
        scores = {}
        for method, model in {
                "pca": PCA(LATENT, random_state=seed % 2**32),
                "autoencoder": MLPRegressor(hidden_layer_sizes=(32, LATENT, 32), activation="tanh", solver="lbfgs", alpha=1e-2,
                                            max_iter=1500, random_state=seed % 2**32)}.items():
            scale = StandardScaler().fit(seen["train_noise"])
            inputs = {case: scale.transform(x) for case, x in seen.items()}
            model, warned = fit(model, inputs["train_noise"], inputs["train_noise"])
            output = {case: (model.inverse_transform(model.transform(x)) if method == "pca"
                             else model.predict(x)) for case, x in inputs.items()}
            scores[method] = {case: np.sum(((seen[case]-scale.inverse_transform(y)))**2, axis=1)
                              for case, y in output.items()}
            report[method] = {"convergence_warning": warned, "reconstruction_rmse_dex": {
                case: rms(scale.inverse_transform(output[case])-latent[case])
                for case in ("test_noise", "shift_noise")}}
        for method, model in {
                "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                "mlp": network(seed, classifier=True)}.items():
            model, warned = fit(model, both, labels)
            report[method] = {"convergence_warning": warned}
            scores[method] = {case: log_odds(model, x) for case, x in seen.items()}
        if name != "T":
            report["likelihood_ratio"] = {}
            scores["likelihood_ratio"] = {case: likelihood_ratio(v[0], v[2], v[4], channels)
                                          for case, v in data.items() if not case.startswith("train")}
        for method, s in scores.items():
            limit = threshold(s["calibration"])
            for case in ("test", "shift"):
                report[method][case] = detection(limit, s[f"{case}_noise"], s[f"{case}_signal"],
                                                 data[f"{case}_signal"][3], EDGES)
        result[name] = report
    spread = np.sqrt(2*FALSE_ALARM*(1-FALSE_ALARM)/n_noise)
    limits = {f"{name}_{case}_likelihood_ratio_false_alarm_standard_errors": (
        abs(result[name]["likelihood_ratio"][case]["false_alarm_fraction"]-FALSE_ALARM)/spread,
        STANDARD_ERRORS) for name in ("AET", "AE") for case in ("test", "shift")}
    # T has no signal here, so nothing can detect it: a control against leakage.
    limits["t_only_supervised_gain_standard_errors"] = (max(
        abs(np.mean(result["T"][m]["test"]["efficiency"])-FALSE_ALARM) for m in ("logistic", "mlp"))
        / np.sqrt(FALSE_ALARM*(1-FALSE_ALARM)*(1/n_signal+1/n_noise)), STANDARD_ERRORS)
    return {"qualification": "numerical fixture", "seed": seed, "counts": list(counts),
            "averages": AVERAGES, "latent_dimension": LATENT, "false_alarm_fraction": FALSE_ALARM,
            "log10_foreground_level_edges": list(EDGES),
            "training_light_times_s": list(TRAIN_DELAYS_S), "shifted_light_times_s": list(SHIFT_DELAYS_S),
            "reference_checks": checks(limits), "channels": result}


if __name__ == "__main__":
    raise SystemExit(command(evaluate, __doc__))
