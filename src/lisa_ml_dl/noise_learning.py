# SPDX-License-Identifier: GPL-3.0-only
"""Controlled LISA A/E/T noise-parameter learning on independent realizations."""
from dataclasses import dataclass
import argparse
import json
import warnings

import numpy as np
from gw_constants import C_M_S, LISA_NOMINAL_ARM_M
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gw_ml_dl.contracts import DatasetSplit
from gw_ml_dl.metrics import regression_metrics
from lisa_noise.spectral import NormalizedNoiseLevels
from lisa_tdi.equal_arm_noise import symmetric_noise_psd


@dataclass(frozen=True)
class NoiseDataset:
    features: np.ndarray
    targets: np.ndarray
    identifiers: tuple[str, ...]


def simulate_noise_dataset(count: int, stream: np.random.SeedSequence,
                           averages: int = 64) -> NoiseDataset:
    """Independent averaged periodograms in fixed bins, no astrophysical signal.

    Targets are log10 multipliers of the reference optical and acceleration
    POWER levels. Features are log10 PSD ratios relative to reference A/E/T.
    Each realization has independent parameters and Gamma-distributed PSD
    estimates (mean PSD, variance PSD^2/averages). No time-series FFT claim.
    """
    if count < 1 or averages < 1:
        raise ValueError("positive count and averages required")
    frequencies = np.geomspace(1e-4, 1.8e-2, 24)
    nominal = NormalizedNoiseLevels()
    # The model accepts normalized link-level terms; the transfer is owned
    # by lisa_tdi, not reimplemented in the learning package.
    components = []
    for levels in (NormalizedNoiseLevels(nominal.position_psd,0),
                   NormalizedNoiseLevels(0,nominal.acceleration_psd)):
        rows = []
        for f in frequencies:
            p = symmetric_noise_psd(float(f),LISA_NOMINAL_ARM_M/C_M_S,*levels.link_psds(float(f)))
            rows.append((p.ae,p.ae,p.t))
        components.append(rows)
    basis = np.array(components)
    reference = basis.sum(axis=0)
    rng = np.random.default_rng(stream)
    targets = rng.uniform(-0.5, 0.5, (count,2))
    exact = np.einsum("ni,ifc->nfc",10**targets,basis)
    measured = exact*rng.gamma(averages,1/averages,exact.shape)
    features = np.log10(measured/reference).reshape(count,-1)
    stream_id = f"{stream.entropy}:{stream.spawn_key}"
    return NoiseDataset(features,targets,tuple(f"{stream_id}:{i}" for i in range(count)))


def evaluate(seed: int = 2026, counts: tuple[int,int,int] = (512,128,128), *, synthetic_fixture: bool = False) -> dict:
    """Train ML and two-hidden-layer neural baselines; evaluate held-out data."""
    if synthetic_fixture is not True:
        raise ValueError("unqualified numerical fixture; explicit synthetic_fixture=True required")
    streams = np.random.SeedSequence(seed).spawn(3)
    train, validation, test = [simulate_noise_dataset(n,s) for n,s in zip(counts,streams)]
    DatasetSplit(train.identifiers,validation.identifiers,test.identifiers)
    models = {
        "ridge": make_pipeline(StandardScaler(),Ridge(alpha=1.0)),
        "mlp": make_pipeline(StandardScaler(),MLPRegressor(
            hidden_layer_sizes=(32,16),solver="lbfgs",alpha=0.1,
            max_iter=400,tol=1e-4,random_state=seed)),
    }
    result = {}
    for name,model in models.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(train.features,train.targets)
        scores = {"convergence_warning": any(
            issubclass(w.category, ConvergenceWarning) for w in caught)}
        for w in caught:
            if not issubclass(w.category, ConvergenceWarning):
                warnings.warn(str(w.message), w.category, stacklevel=2)
        for split,data in (("validation",validation),("test",test)):
            predictions = model.predict(data.features)
            scores[split] = {
                parameter: vars(regression_metrics(data.targets[:,i],predictions[:,i]))
                for i,parameter in enumerate(("position_log10_power","acceleration_log10_power"))
            }
        result[name] = scores
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=2026)
    parser.add_argument("--synthetic-fixture", action="store_true",
                        help="run an unqualified numerical training fixture")
    args = parser.parse_args()
    if not args.synthetic_fixture:
        parser.error("scientific training is blocked pending DATA_QUALIFICATION.md; use --synthetic-fixture only for numerical development")
    print(json.dumps(evaluate(args.seed, synthetic_fixture=True),indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
