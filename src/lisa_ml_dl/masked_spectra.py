# SPDX-License-Identifier: GPL-3.0-only
"""Masked LISA spectral reconstruction in a stationary equal-arm reference."""
from dataclasses import dataclass
import argparse
import json
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gw_ml_dl.contracts import DatasetSplit
from gw_ml_dl.metrics import psd_log10_metrics, regression_metrics
from lisa_noise.spectral import NormalizedNoiseLevels
from lisa_tdi.equal_arm_noise import symmetric_noise_psd

FREQUENCIES_HZ = tuple(np.geomspace(1e-4, 1.8e-2, 24))
TRAIN_DELAYS_S = (8.0, 8.3, 8.6)
SHIFT_DELAYS_S = (7.5, 9.1)
TRAIN_AVERAGES = (32, 64, 128)


@dataclass(frozen=True)
class SpectrumDraws:
    """Independent latent spectra and noisy averaged periodograms in A/E/T order."""

    components: np.ndarray  # (realization, frequency, channel, component)
    parameters: np.ndarray  # log10 optical and acceleration power multipliers
    latent_psd: np.ndarray
    measured_psd: np.ndarray
    light_times_s: np.ndarray
    averages: np.ndarray
    identifiers: tuple[str, ...]


@dataclass(frozen=True)
class Observations:
    """Periodograms with unavailable entries represented by NaN and a mask."""

    psd: np.ndarray
    available: np.ndarray


def noise_components(light_time_s: float) -> np.ndarray:
    """Return frequency x A/E/T x (optical, acceleration) PSD templates."""
    nominal = NormalizedNoiseLevels()
    basis = []
    for levels in (NormalizedNoiseLevels(nominal.position_psd, 0.),
                   NormalizedNoiseLevels(0., nominal.acceleration_psd)):
        rows = []
        for f in FREQUENCIES_HZ:
            p = symmetric_noise_psd(float(f), light_time_s, *levels.link_psds(float(f)))
            rows.append((p.ae, p.ae, p.t))
        basis.append(rows)
    return np.moveaxis(np.asarray(basis), 0, -1)


def decode_psd(components: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Positive latent PSD from learned log10 power coefficients, not a time series."""
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.einsum("nfcp,np->nfc", components, 10.**parameters)
    if not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError("decoded PSD must be positive and finite")
    return result


def simulate(count: int, stream: np.random.SeedSequence, delays_s: tuple[float, ...],
             averages: int | tuple[int, ...], bounds: tuple[float, float] = (-0.5, 0.5)) -> SpectrumDraws:
    """Known constant light travel time per realization; independent Gamma PSD draws.

    Bounds are the limits of both uniform log10 power multipliers.
    """
    average_options = (averages,) if type(averages) is int else averages
    if (type(count) is not int or count < 1 or not isinstance(average_options, tuple)
            or not average_options or any(type(a) is not int or a < 1 for a in average_options)
            or not np.isfinite(bounds).all() or not bounds[0] < bounds[1]
            or not delays_s or any(not np.isfinite(t) or t <= 0 for t in delays_s)):
        raise ValueError("invalid count, average count or light time")
    rng = np.random.default_rng(stream)
    templates = np.stack([noise_components(t) for t in delays_s])
    indices = rng.integers(len(delays_s), size=count)
    components = templates[indices]
    parameters = rng.uniform(*bounds, (count, 2))
    latent = decode_psd(components, parameters)
    counts = rng.choice(average_options, size=count)
    shape = counts[:, None, None]
    measured = latent*rng.gamma(shape, 1./shape, latent.shape)
    light_times = np.asarray(delays_s)[indices]
    ident = f"{stream.entropy}:{stream.spawn_key}"
    return SpectrumDraws(components, parameters, latent, measured, light_times,
                         counts, tuple(f"{ident}:{i}" for i in range(count)))


def observe(data: SpectrumDraws, case: str, rng: np.random.Generator) -> Observations:
    """Apply a specified mask or unknown corruption without exposing hidden values."""
    psd = data.measured_psd.copy()
    available = np.ones(psd.shape, dtype=bool)
    if case == "training":
        # Mix complete, single-channel dropout and independently flagged bins.
        choices = rng.integers(6, size=len(psd))
        for row, choice in enumerate(choices):
            if choice < 3:
                available[row, :, choice] = False
            elif choice == 3:
                available[row, 8:16, :] = False
            elif choice == 5:
                available[row] = rng.random(psd.shape[1:]) >= 0.10
                # Preserve one entry even in the improbable fully masked draw.
                available[row, 0, 0] = True
    elif case in ("missing_A", "missing_T"):
        available[:, :, 0 if case == "missing_A" else 2] = False
    elif case == "flagged_band":
        available[:, 8:16, :] = False
    elif case == "unflagged_outliers":
        # No mask is supplied to the estimator: this deliberately tests mismatch.
        outliers = rng.random(psd.shape) < 0.08
        psd[outliers] *= 10.**rng.uniform(1., 2., np.count_nonzero(outliers))
    elif case != "complete":
        raise ValueError("unknown observation scenario")
    psd[~available] = np.nan
    return Observations(psd, available)


def masked_features(observations: Observations, reference: np.ndarray,
                    light_times_s: np.ndarray, averages: np.ndarray) -> np.ndarray:
    """Nominal log-PSD ratio, explicit availability, known delay and averaging count."""
    p, mask = observations.psd, observations.available
    if (p.shape != reference.shape or mask.shape != p.shape or mask.dtype != bool
            or p.ndim != 3 or p.shape[1:] != (len(FREQUENCIES_HZ), 3)
            or not np.isfinite(reference).all() or np.any(reference <= 0)
            or not np.isfinite(p[mask]).all() or np.any(p[mask] <= 0)
            or not np.all(np.isnan(p[~mask]))
            or np.any(~mask.reshape(len(p), -1).any(axis=1))):
        raise ValueError("invalid or fully unavailable spectral observation")
    time = np.asarray(light_times_s)
    count = np.asarray(averages)
    if (time.shape != (len(p),) or count.shape != time.shape
            or not np.isfinite(time).all() or not np.isfinite(count).all()
            or np.any(time <= 0) or np.any(count <= 0)):
        raise ValueError("invalid delay or averaging metadata")
    features = np.zeros_like(p)
    features[mask] = np.log10(p[mask])-np.log10(reference[mask])
    return np.column_stack((features.reshape(len(p), -1), mask.reshape(len(p), -1),
                            time, np.log10(count)))


def symmetry_baseline(observations: Observations, reference: np.ndarray) -> np.ndarray:
    """Average available A/E periodograms; retain T or use nominal PSD if absent."""
    p, available = observations.psd, observations.available
    values = np.where(available, p, 0.)
    count = available[:, :, :2].sum(axis=2)
    ae = np.divide(values[:, :, :2].sum(axis=2), count,
                   out=reference[:, :, 0].copy(), where=count > 0)
    return np.stack((ae, ae, np.where(available[:, :, 2], p[:, :, 2],
                                      reference[:, :, 2])), axis=2)


def _score(data: SpectrumDraws, obs: Observations, prediction: np.ndarray) -> dict:
    by_channel = {}
    for i, channel in enumerate(("A", "E", "T")):
        sel = ~obs.available[:, :, i]
        by_channel[channel] = {
            "all": vars(psd_log10_metrics(data.latent_psd[:, :, i].ravel(),
                                          prediction[:, :, i].ravel())),
            "unavailable": vars(psd_log10_metrics(data.latent_psd[:, :, i][sel],
                                                  prediction[:, :, i][sel])) if sel.any() else None,
        }
    return by_channel


def evaluate(seed: int = 2026, counts: tuple[int, int, int] = (768, 128, 128), *, synthetic_fixture: bool = False) -> dict:
    """Paired stress cases on an independent test set; a separate delay/average shift."""
    if synthetic_fixture is not True:
        raise ValueError("unqualified numerical fixture; explicit synthetic_fixture=True required")
    if len(counts) != 3:
        raise ValueError("expected train, validation and test counts")
    streams = np.random.SeedSequence(seed).spawn(5)
    train, validation, test = [simulate(n, s, TRAIN_DELAYS_S, TRAIN_AVERAGES)
                               for n, s in zip(counts, streams[:3], strict=True)]
    shift = simulate(counts[2], streams[3], SHIFT_DELAYS_S, 16)
    DatasetSplit(train.identifiers, validation.identifiers, test.identifiers+shift.identifiers)
    rng = np.random.default_rng(streams[4])

    def features(data, obs):
        return masked_features(obs, data.components.sum(axis=-1), data.light_times_s,
                               data.averages)

    training = features(train, observe(train, "training", rng))
    models = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=2.)),
        "mlp": make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(48, 24), solver="lbfgs", alpha=0.1, max_iter=500,
            tol=1e-4, random_state=seed)),
    }
    warning_flags = {}
    for name, model in models.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(training, train.parameters)
        warning_flags[name] = any(issubclass(w.category, ConvergenceWarning) for w in caught)
        for w in caught:
            if not issubclass(w.category, ConvergenceWarning):
                warnings.warn(str(w.message), w.category, stacklevel=2)

    cases = {"validation": (validation, "training"),
             **{name: (test, name) for name in ("complete", "missing_A", "missing_T",
                                               "flagged_band", "unflagged_outliers")},
             "delay_average_shift": (shift, "missing_T")}
    results = {}
    for name, (data, condition) in cases.items():
        obs = observe(data, condition, rng)
        reference = data.components.sum(axis=-1)
        result = {"symmetry": {"psd": _score(data, obs, symmetry_baseline(obs, reference))}}
        for model_name, model in models.items():
            theta = model.predict(features(data, obs))
            result[model_name] = {
                "psd": _score(data, obs, decode_psd(data.components, theta)),
                "parameters": {p: vars(regression_metrics(data.parameters[:, j], theta[:, j]))
                               for j, p in enumerate(("optical", "acceleration"))},
            }
        results[name] = result
    return {"convergence_warning": warning_flags, "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--synthetic-fixture", action="store_true",
                        help="run an unqualified numerical training fixture")
    args = parser.parse_args()
    if not args.synthetic_fixture:
        parser.error("scientific training is blocked pending DATA_QUALIFICATION.md; use --synthetic-fixture only for numerical development")
    print(json.dumps(evaluate(args.seed, synthetic_fixture=True), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
