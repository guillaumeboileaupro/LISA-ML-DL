# SPDX-License-Identifier: GPL-3.0-only
"""Detection, resolution and parameters of one EMRI-like signal (LML-06, LML-06.1).

The signal is a comb of harmonics f_n = n nu + p, with orbital frequency nu and
periapsis precession p, and the harmonic powers of an eccentric Newtonian orbit
(Peters and Mathews 1963). It is not an EMRI waveform: no inspiral, spin, sideband
or detector response. Frequencies are in bins of 1/T; noise has unit variance per bin.

Each universe has its own eccentricities and its own confusion noise, made of
many weak combs. Partitions never share a universe. Every method sees the data
divided by a running median of their own power, so a raised noise floor is measured,
not assumed. Detection (a score above a
threshold) and resolution (the right nu) are counted separately.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.special import jv
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gw_ml_dl.covariance import calibration_radius
from gw_ml_dl.splits import SplitManifest, SplitSample

from .fixture_tools import (FALSE_ALARM, STANDARD_ERRORS, checks, command, detection, fit,
                            log_odds, network, per_bin, require_opt_in, rms, threshold)

BINS, HARMONICS, PADDING = 512, np.arange(1, 9), 32
ORBITAL, PRECESSION = (20., 55.), (.5, 3.)
SNR, EDGES = (4., 20.), (4., 6., 8., 11., 15., 20.)
GRID = tuple(np.arange(a, b+1e-9, step) for (a, b), step in ((ORBITAL, 1/16), (PRECESSION, 1/4)))
FINE = tuple(np.arange(-k, k+1)/d for k, d in ((4, 64), (4, 16)))
LEVEL_BINS = 65
WEIGHT_ECCENTRICITIES = (.1, .25, .45, .65)
IDENTIFIABLE_ECCENTRICITY = .1
RESOLVED_BINS, COVERAGE, PER_UNIVERSE = .1, .9, 10
# Mean eccentricity of a universe, number of weak sources, their largest SNR.
POPULATIONS = {"nominal": ((.1, .4), 0, 0.), "high_eccentricity": ((.5, .7), 0, 0.),
               "confusion": ((.1, .4), 60, 2.5)}


def harmonic_power(n, e):
    """g(n, e) of Peters and Mathews: power in harmonic n over the circular total."""
    n, e = np.broadcast_arrays(np.asarray(n, float), np.asarray(e, float))
    if np.any(n < 1) or np.any(e <= 0) or np.any(e >= 1):
        raise ValueError("harmonic >= 1 and eccentricity in (0, 1) required")
    j = {k: jv(n+k, n*e) for k in range(-2, 3)}
    first = j[-2]-2*e*j[-1]+2/n*j[0]+2*e*j[1]-j[2]
    return n**4/32*(first**2+(1-e**2)*(j[-2]-2*j[0]+j[2])**2+4/(3*n**2)*j[0]**2)


def strain_weights(e):
    """Squared strain of each harmonic, h_n^2 ~ g/n^2, normalized to sum 1."""
    w = harmonic_power(HARMONICS, np.asarray(e)[..., None])/HARMONICS**2
    return w/w.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class Draws:
    data: np.ndarray        # (realization, bin), noise E|n|^2 = 1
    signal: np.ndarray
    parameters: np.ndarray  # nu, p, e
    snr: np.ndarray
    universe: tuple[str, ...]
    identifiers: tuple[str, ...]


def _lines(frequency):
    k = np.arange(BINS)
    return np.sinc(frequency[..., None]-k)*(-1.)**k


def combs(parameters, snr, rng):
    """Signals of given (nu, p, e) and optimal SNR, with one random phase per harmonic."""
    nu, p, e = parameters.T
    amplitude = np.sqrt(strain_weights(e))*np.exp(2j*np.pi*rng.random((len(nu), len(HARMONICS))))
    signal = np.einsum("nh,nhb->nb", amplitude, _lines(nu[:, None]*HARMONICS+p[:, None]))
    return signal*(snr/np.sqrt(2*np.sum(np.abs(signal)**2, axis=1)))[:, None]


def draw(universes: int, stream: np.random.SeedSequence, population: str = "nominal", *,
         with_signal: bool) -> Draws:
    """PER_UNIVERSE realizations of each independent universe."""
    if type(universes) is not int or universes < 1 or population not in POPULATIONS:
        raise ValueError("positive number of universes and a known population required")
    eccentricity, weak, largest = POPULATIONS[population]
    rng, count = np.random.default_rng(stream), universes*PER_UNIVERSE
    mean = np.repeat(rng.uniform(*eccentricity, universes), PER_UNIVERSE)
    parameters = np.column_stack([rng.uniform(*ORBITAL, count), rng.uniform(*PRECESSION, count),
                                  np.clip(rng.normal(mean, .05), .02, .8)])
    snr = rng.uniform(*SNR, count)
    signal = combs(parameters, snr, rng) if with_signal else np.zeros((count, BINS), complex)
    data = signal+(rng.standard_normal(signal.shape)+1j*rng.standard_normal(signal.shape))/np.sqrt(2)
    if weak:
        for u in range(universes):
            # The same weak sources in every realization of a universe, new phases.
            sources = np.column_stack([rng.uniform(*ORBITAL, weak), rng.uniform(*PRECESSION, weak),
                                       rng.uniform(*eccentricity, weak)])
            level = rng.uniform(0, largest, weak)
            for i in range(u*PER_UNIVERSE, (u+1)*PER_UNIVERSE):
                data[i] += combs(sources, level, rng).sum(axis=0)
    group = f"{stream.entropy}:{stream.spawn_key}"
    return Draws(data, signal, parameters, snr if with_signal else np.zeros(count),
                 tuple(f"{group}:u{i//PER_UNIVERSE}" for i in range(count)),
                 tuple(f"{group}:{i}" for i in range(count)))


def whiten(data):
    """Divide by a running-median noise level; unit noise keeps unit variance."""
    level = median_filter(np.abs(data)**2, size=(1, LEVEL_BINS), mode="reflect")/np.log(2)
    return data/np.sqrt(level)


def line_power(data):
    """2|amplitude|^2 on a grid of 1/PADDING bin: chi-squared, 2 degrees of freedom in noise."""
    series = np.fft.ifft(data*(-1.)**np.arange(BINS), axis=-1, norm="ortho")
    # Time runs from -T/2 to T/2, which matches the phase reference of _lines.
    series = np.roll(series, BINS//2, axis=-1)
    fine = np.fft.fft(series, BINS*PADDING, axis=-1)/np.sqrt(BINS)
    return 2*np.abs(fine)**2


def comb_search(data):
    """Best weighted sum of harmonic powers over nu, p and four weight patterns.

    Each sum is standardized by its noise mean and variance. A finer grid is
    searched around the coarse maximum. Returns the score, nu, p and the eight
    harmonic powers at the maximum.
    """
    weights = strain_weights(np.array(WEIGHT_ECCENTRICITIES))
    scale = 2*np.sqrt(np.sum(weights**2, axis=1))

    def grid(axes):
        nu, p = (g.ravel() for g in np.meshgrid(*axes, indexing="ij"))
        return nu, p, np.rint((nu[:, None]*HARMONICS+p[:, None])*PADDING).astype(int)

    def best(row, index):
        value = np.max((row[index]@weights.T-2)/scale, axis=1)
        return value.argmax(), value.max()

    coarse, fine = grid(GRID), grid(FINE)
    score, where, powers = np.empty(len(data)), np.empty((len(data), 2)), np.empty((len(data), len(HARMONICS)))
    for i, x in enumerate(data):
        row = line_power(x[None])[0]
        k = best(row, coarse[2])[0]
        index = coarse[2][k]+fine[2]
        j, score[i] = best(row, index)
        where[i] = coarse[0][k]+fine[0][j], coarse[1][k]+fine[1][j]
        powers[i] = row[index[j]]
    return score, where[:, 0], where[:, 1], powers


def eccentricity_from_powers(powers):
    """Least-squares fit of the harmonic pattern, after removing the noise mean."""
    grid = np.linspace(.02, .8, 157)
    w = strain_weights(grid)
    excess = powers-2
    amplitude = np.maximum(excess@w.T/np.sum(w**2, axis=1), 0)
    cost = np.sum((excess[:, None]-amplitude[..., None]*w)**2, axis=-1)
    return grid[cost.argmin(axis=1)]


def subtraction_residual(d: Draws, nu, p):
    """Remaining fraction of signal power after removing the fitted harmonics."""
    lines = _lines(nu[:, None]*HARMONICS+p[:, None])
    gram = np.einsum("nhb,nkb->nhk", lines, lines)
    fitted = np.linalg.solve(gram, np.einsum("nhb,nb->nh", lines, d.data)[..., None])[..., 0]
    rest = d.signal-np.einsum("nh,nhb->nb", fitted, lines)
    return np.sum(np.abs(rest)**2, axis=1)/np.sum(np.abs(d.signal)**2, axis=1)


def manifest(partitions: dict) -> SplitManifest:
    return SplitManifest(tuple(SplitSample(i, u, None, i, part) for part, sets in partitions.items()
                               for d in sets for u, i in zip(d.universe, d.identifiers, strict=True)))


def evaluate(seed: int = 2026, universes=(300, 200, 100), *, synthetic_fixture: bool = False) -> dict:
    require_opt_in(synthetic_fixture)
    n_train, n_noise, n_signal = universes
    s = iter(np.random.SeedSequence(seed).spawn(4+2*len(POPULATIONS)))
    train = [draw(n_train, next(s), with_signal=w) for w in (False, True)]
    calibration = [draw(n, next(s), with_signal=w) for n, w in ((n_noise, False), (n_signal, True))]
    test = {name: [draw(n, next(s), name, with_signal=w) for n, w in ((n_noise, False), (n_signal, True))]
            for name in POPULATIONS}
    split = manifest({"train": train, "validation": calibration, "test": sum(test.values(), [])})

    def spectrum(d):
        return np.log1p(np.abs(white[id(d)])**2)

    def comb_features(found):
        return np.column_stack([found[0], np.log1p(np.sort(found[3], axis=1))])

    def shape(found):
        return found[3]/found[3].sum(axis=1, keepdims=True)

    white = {id(d): whiten(d.data) for d in train+calibration+sum(test.values(), [])}
    search = {key: comb_search(x) for key, x in white.items()}
    labels = np.repeat([0, 1], n_train*PER_UNIVERSE)
    views = {"logistic_spectrum": spectrum, "mlp_spectrum": spectrum,
             "mlp_comb_features": lambda d: comb_features(search[id(d)])}
    models = {"logistic_spectrum": make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=2000)),
              "mlp_spectrum": network(seed, classifier=True), "mlp_comb_features": network(seed, classifier=True)}
    scores, detectors = {"comb_search": lambda d: search[id(d)][0]}, {"comb_search": {}}
    for name, model in models.items():
        model, warned = fit(model, np.concatenate([views[name](d) for d in train]), labels)
        detectors[name] = {"convergence_warning": warned}
        scores[name] = lambda d, m=model, v=views[name]: log_odds(m, v(d))
    for name, score in scores.items():
        limit = threshold(score(calibration[0]))
        for case, (noise, signal) in test.items():
            detectors[name][case] = detection(limit, score(noise), score(signal), signal.snr, EDGES)

    # Parameters use resolved signals only: with a wrong nu they have no meaning.
    def resolved(d):
        return np.abs(search[id(d)][1]-d.parameters[:, 0]) < RESOLVED_BINS

    keep = [resolved(train[1]), resolved(calibration[1])]
    forest = RandomForestRegressor(300, min_samples_leaf=10, random_state=seed % 2**32, n_jobs=1)
    forest.fit(shape(search[id(train[1])])[keep[0]], train[1].parameters[keep[0], 2])
    estimators = {"least_squares": lambda d: eccentricity_from_powers(search[id(d)][3]),
                  "forest": lambda d: forest.predict(shape(search[id(d)]))}
    eccentricity, resolution = {}, {}
    for name, estimate in estimators.items():
        radius = calibration_radius(calibration[1].parameters[keep[1], 2:],
                                    estimate(calibration[1])[keep[1], None], COVERAGE)[0]
        eccentricity[name] = {"interval_half_width": float(radius)}
        for case, (_, signal) in test.items():
            good = resolved(signal)
            error = (estimate(signal)-signal.parameters[:, 2])[good]
            eccentricity[name][case] = {"rmse": per_bin(signal.snr[good], EDGES, lambda b: rms(error[b])),
                                        "bias": float(error.mean()),
                                        "coverage_90": float(np.mean(np.abs(error) <= radius))}
    limit = threshold(scores["comb_search"](calibration[0]))
    for case, (_, signal) in test.items():
        found, good = search[id(signal)][0] > limit, resolved(signal)
        rest = subtraction_residual(signal, *search[id(signal)][1:3])
        resolution[case] = {
            "resolved": per_bin(signal.snr, EDGES, lambda b: np.mean(good[b])),
            "detected_not_resolved": per_bin(signal.snr, EDGES, lambda b: np.mean(found[b] & ~good[b])),
            "median_residual_power_fraction": per_bin(
                signal.snr, EDGES, lambda b: np.median(rest[b & good]) if np.any(b & good) else np.nan)}
        if not np.isfinite(resolution[case]["median_residual_power_fraction"]).all():
            raise ValueError("no resolved signal in an SNR interval; use more universes")

    e = np.array([.1, .3, .6])
    total = harmonic_power(np.arange(1, 200), e[:, None]).sum(axis=1)
    closed = (1+73/24*e**2+37/96*e**4)/(1-e**2)**3.5
    noise = line_power(test["nominal"][0].data)[:, 8*PADDING::16*PADDING]
    clean = combs(test["nominal"][1].parameters, np.full(len(test["nominal"][1].snr), 100.),
                  np.random.default_rng(0))
    # Near e = 0 one harmonic remains and only 2 nu + p can be measured.
    eccentric = test["nominal"][1].parameters[:, 2] >= IDENTIFIABLE_ECCENTRICITY
    clean_error = np.abs(comb_search(clean)[1]-test["nominal"][1].parameters[:, 0])[eccentric]
    limits = {"harmonic_power_sum_relative_error": (np.max(np.abs(total/closed-1)), 1e-9),
              "noise_line_power_mean_standard_errors": (
                  abs(noise.mean()-2)/2*np.sqrt(noise.size), STANDARD_ERRORS),
              "noiseless_orbital_frequency_error_bins": (clean_error.max(), RESOLVED_BINS),
              "comb_search_false_alarm_standard_errors": (
                  abs(detectors["comb_search"]["nominal"]["false_alarm_fraction"]-FALSE_ALARM)
                  / np.sqrt(2*FALSE_ALARM*(1-FALSE_ALARM)/(n_noise*PER_UNIVERSE)), STANDARD_ERRORS)}
    return {"qualification": "numerical fixture", "seed": seed, "universes": list(universes),
            "realizations_per_universe": PER_UNIVERSE, "split_manifest_sha256": split.sha256,
            "snr_edges": list(EDGES), "false_alarm_fraction": FALSE_ALARM,
            "populations": {k: {"mean_eccentricity": list(a), "weak_sources": b, "largest_weak_snr": c}
                            for k, (a, b, c) in POPULATIONS.items()},
            "reference_checks": checks(limits), "detection": detectors,
            "resolution": resolution, "eccentricity": eccentricity}


if __name__ == "__main__":
    raise SystemExit(command(evaluate, __doc__))
