# SPDX-License-Identifier: GPL-3.0-only
"""Shared steps of the numerical learning fixtures: opt-in, fitting, scoring, command line."""
import argparse
import json
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FALSE_ALARM = 0.01
STANDARD_ERRORS = 5.
PENALTIES = (.1, 1., 10., 100.)


def require_opt_in(synthetic_fixture) -> None:
    if synthetic_fixture is not True:
        raise ValueError("unqualified numerical fixture; explicit synthetic_fixture=True required")


def fit(model, inputs, targets):
    """Fit and return (model, whether the optimizer stopped before converging)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(inputs, targets)
    for w in caught:
        if not issubclass(w.category, ConvergenceWarning):
            warnings.warn(str(w.message), w.category, stacklevel=2)
    return model, any(issubclass(w.category, ConvergenceWarning) for w in caught)


def network(seed: int, *, classifier: bool = False):
    """Two-hidden-layer network; its penalty is chosen by 3-fold cross-validation
    inside the training data, never on calibration or test data."""
    kind = MLPClassifier if classifier else MLPRegressor
    model = kind(hidden_layer_sizes=(32, 16), solver="lbfgs", max_iter=600, random_state=seed % 2**32)
    name = type(model).__name__.lower()
    return GridSearchCV(make_pipeline(StandardScaler(), model), {f"{name}__alpha": list(PENALTIES)},
                        cv=3, scoring="neg_log_loss" if classifier else "neg_mean_squared_error")


def log_odds(model, inputs) -> np.ndarray:
    """Ranking score of a two-class model; saturated probabilities stay finite."""
    p = np.clip(model.predict_proba(inputs), 1e-300, 1.)
    return np.log(p[:, 1])-np.log(p[:, 0])


def threshold(noise_scores, false_alarm: float = FALSE_ALARM) -> float:
    """Score exceeded by at most the given fraction of independent noise-only scores."""
    scores = np.sort(np.asarray(noise_scores, float))
    if scores.ndim != 1 or not np.isfinite(scores).all() or not 0 < false_alarm < 1:
        raise ValueError("finite scores and a fraction between 0 and 1 required")
    above = int(np.floor((len(scores)+1)*false_alarm))
    if above < 1:
        raise ValueError("too few noise scores for this false alarm fraction")
    return float(scores[-above])


def detection(limit: float, noise_scores, signal_scores, snr, edges) -> dict:
    """Measured false alarm fraction, and efficiency per SNR interval."""
    found, snr = np.asarray(signal_scores) > limit, np.asarray(snr)
    bins = [(snr >= a) & (snr < b) for a, b in zip(edges[:-1], edges[1:])]
    return {"false_alarm_fraction": float(np.mean(np.asarray(noise_scores) > limit)),
            "efficiency": [float(found[b].mean()) if b.any() else None for b in bins]}


def per_bin(snr, edges, function) -> list:
    snr = np.asarray(snr)
    return [float(function((snr >= a) & (snr < b))) if np.any((snr >= a) & (snr < b)) else None
            for a, b in zip(edges[:-1], edges[1:])]


def rms(values) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def checks(values: dict) -> dict:
    """Name -> (value, limit); limits are chosen before evaluation."""
    return {name: {"value": float(v), "limit": limit, "passed": bool(v <= limit)}
            for name, (v, limit) in values.items()}


def command(evaluate, description) -> int:
    """Run an opt-in experiment and print it; status 1 if a reference check fails."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--synthetic-fixture", action="store_true",
                        help="run an unqualified numerical training fixture")
    args = parser.parse_args()
    if not args.synthetic_fixture:
        parser.error("scientific training is blocked pending DATA_QUALIFICATION.md; "
                     "use --synthetic-fixture only for numerical development")
    result = evaluate(args.seed, synthetic_fixture=True)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if all(c["passed"] for c in result["reference_checks"].values()) else 1
