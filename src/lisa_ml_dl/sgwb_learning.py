# SPDX-License-Identifier: GPL-3.0-only
"""Controlled phase-transition / foreground spectral separation experiment.

The public model returns learning predictions only. Classical likelihoods
and sampling are not dependencies. All configurations here are synthetic
benchmark choices, not a reconstruction of a published sensitivity result.
"""
import argparse
from dataclasses import dataclass
import json
import warnings

import numpy as np
from gw_constants import C_M_S, LISA_NOMINAL_ARM_M
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dwds.foreground import broken_power_omega
from gw_cosmology.spectra import omega_to_strain_psd, phase_transition_omega
from gw_ml_dl.contracts import DatasetSplit
from gw_ml_dl.metrics import regression_metrics, interval_coverage
from gw_ml_dl.posterior_metrics import draw_rank
from gw_sources.background import power_law_omega
from lisa_cosmology.observations import project_strain_psd
from lisa_noise.spectral import NormalizedNoiseLevels
from lisa_tdi.equal_arm_noise import symmetric_noise_psd
from lisa_tdi.response_reference import foreground_study_2021_response

from lisa_ml_dl.conditional_density import SGWBConditionalDensity

LOWER = (-0.4,-0.4,-11.,-3.5)
UPPER = (0.4,0.4,-8.,-2.5)
PARAMETERS = ("position_log10_multiplier", "acceleration_log10_multiplier",
              "log10_omega_peak", "log10_peak_hz")


@dataclass(frozen=True)
class SpectrumDataset:
    inputs: np.ndarray
    targets: np.ndarray
    identifiers: tuple[str,...]


def simulation(count: int, stream: np.random.SeedSequence, averages: int = 128,
               foreground_scale: float = 1.0) -> SpectrumDataset:
    """Independent A/E and T averaged periodograms in a fixed study approximation.

    A and E are averaged together (twice the independent count), T is
    noise-only by assumption. Signal, noise and foreground power terms
    are independent; time correlations and full moving-arm TDI are absent.
    """
    if count < 1 or averages < 1 or not np.isfinite(foreground_scale) or foreground_scale < 0:
        raise ValueError("invalid simulation counts or foreground multiplier")
    f = np.geomspace(1e-4,1.8e-2,32)
    light_time, hubble = LISA_NOMINAL_ARM_M/C_M_S, 2.2e-18
    nominal = NormalizedNoiseLevels()
    basis = []
    for levels in (NormalizedNoiseLevels(nominal.position_psd,0),
                   NormalizedNoiseLevels(0,nominal.acceleration_psd)):
        rows = []
        for freq in f:
            p = symmetric_noise_psd(float(freq),light_time,*levels.link_psds(float(freq)))
            rows.append((p.ae,p.t))
        basis.append(rows)
    basis = np.array(basis)
    reference = basis.sum(axis=0)
    # The published R(f) convention has half of the total-strain PSD factor.
    conversion = np.array([
        project_strain_psd(omega_to_strain_psd(float(freq),1,hubble),
                           foreground_study_2021_response(float(freq),light_time)/2)
        for freq in f
    ])
    foreground = np.array([
        broken_power_omega(float(freq),1e-3,2e-12,-2,1,-3)
        +power_law_omega(float(freq),25,2e-9,2/3) for freq in f
    ])
    rng = np.random.default_rng(stream)
    targets = rng.uniform(LOWER,UPPER,(count,4))
    exact = np.einsum("ni,ifc->nfc",10**targets[:,:2],basis)
    omega_pt = np.array([[phase_transition_omega(float(freq),10**theta[3],
                         10**theta[2],0.4,1.0) for freq in f] for theta in targets])
    exact[:,:,0] += conversion*(foreground_scale*foreground+omega_pt)
    weights = np.array([2*averages,averages])
    measured = exact*rng.gamma(weights,1/weights,exact.shape)
    inputs = np.log10(measured/reference).reshape(count,-1)
    group = f"{stream.entropy}:{stream.spawn_key}"
    return SpectrumDataset(inputs,targets,tuple(f"{group}:{i}" for i in range(count)))


class LeafDistributionForest:
    """Joint empirical leaf distribution with all training samples in each tree.

    No bootstrap is used so leaf membership and sampling weights coincide.
    Draws select a tree uniformly, then an original training target uniformly
    in the matched leaf. The empirical distribution is not an exact Bayesian
    posterior, and nominal interval coverage must be measured independently.
    """
    def __init__(self, seed: int, trees: int = 48):
        self.model = RandomForestRegressor(n_estimators=trees,min_samples_leaf=6,
                   max_features=0.6,bootstrap=False,random_state=seed,n_jobs=1)

    def fit(self, inputs, targets):
        self.model.fit(inputs,targets)
        self.targets = np.asarray(targets)
        self.members = []
        for leaves in self.model.apply(inputs).T:
            groups = {}
            for row,leaf in enumerate(leaves):
                groups.setdefault(int(leaf),[]).append(row)
            self.members.append(groups)
        return self

    def draw(self, inputs, count: int, rng: np.random.Generator) -> np.ndarray:
        if count < 1:
            raise ValueError("positive draw count required")
        leaves = self.model.apply(inputs)
        result = np.empty((len(leaves),count,self.targets.shape[1]))
        for i,leaf_row in enumerate(leaves):
            # Independent uniformly chosen tree for each predictive draw.
            choices = rng.integers(len(self.members),size=count)
            for tree in range(len(self.members)):
                selected = np.flatnonzero(choices==tree)
                if len(selected):
                    rows = rng.choice(self.members[tree][int(leaf_row[tree])],len(selected))
                    result[i,selected] = self.targets[rows]
        return result


def evaluate(seed: int = 2026, counts: tuple[int,int,int] = (768,128,128),
             draws: int = 128, *, synthetic_fixture: bool = False) -> dict:
    if synthetic_fixture is not True:
        raise ValueError("unqualified numerical fixture; explicit synthetic_fixture=True required")
    streams = np.random.SeedSequence(seed).spawn(5)
    train,validation,test = [simulation(n,s) for n,s in zip(counts,streams[:3])]
    shifted = simulation(counts[2],streams[3],foreground_scale=1.2)
    DatasetSplit(train.identifiers,validation.identifiers,test.identifiers)
    if set(shifted.identifiers).intersection(train.identifiers+validation.identifiers+test.identifiers):
        raise ValueError("shifted draw group overlaps another split")
    forest = LeafDistributionForest(seed).fit(train.inputs,train.targets)
    mlp = TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(32,16),
                   solver="lbfgs",alpha=0.2,max_iter=400,tol=1e-4,random_state=seed)),
        transformer=StandardScaler())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always",ConvergenceWarning)
        mlp.fit(train.inputs,train.targets)
    converged = not any(issubclass(w.category,ConvergenceWarning) for w in caught)
    for warning in caught:
        if not issubclass(warning.category,ConvergenceWarning):
            warnings.warn(str(warning.message),warning.category,stacklevel=2)
    density = SGWBConditionalDensity(LOWER,UPPER,seed).fit(train.inputs,train.targets)
    rng = np.random.default_rng(streams[4])
    result = {"mlp_converged":converged,"density_converged":density.converged,"cases":{}}
    for name,data in (("validation",validation),("test",test),("foreground_shift",shifted)):
        empirical = forest.draw(data.inputs,draws,rng)
        neural = mlp.predict(data.inputs)
        density_samples = density.draw(data.inputs,draws,rng)
        case = {}
        for j,key in enumerate(PARAMETERS):
            target = data.targets[:,j]
            samples = empirical[:,:,j]
            low,high = np.quantile(samples,[0.05,0.95],axis=1)
            ranks = [draw_rank(float(truth),row) for truth,row in zip(target,samples)]
            discrete = [r.randomized_rank(int(rng.integers(r.equal+1))) for r in ranks]
            ds = density_samples[:,:,j]
            dlo,dhi = np.quantile(ds,[0.05,0.95],axis=1)
            dranks = [draw_rank(float(truth),row) for truth,row in zip(target,ds)]
            discrete_density = [r.randomized_rank(int(rng.integers(r.equal+1))) for r in dranks]
            case[key] = {"density":vars(regression_metrics(target,ds.mean(axis=1))),
                         "density_90_coverage":interval_coverage(target,dlo,dhi).fraction,
                         "density_rank_mean":float(np.mean(discrete_density)),
                         "forest":vars(regression_metrics(target,samples.mean(axis=1))),
                         "forest_90_coverage":interval_coverage(target,low,high).fraction,
                         "forest_rank_mean":float(np.mean(discrete)),
                         "mlp":vars(regression_metrics(target,neural[:,j]))}
        result["cases"][name] = case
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
