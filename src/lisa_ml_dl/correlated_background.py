# SPDX-License-Identifier: GPL-3.0-only
"""Controlled LISA background separation with correlated optical link noise."""

import argparse
import json

import numpy as np
from gw_constants import C_M_S, LISA_NOMINAL_ARM_M

from dwds.foreground import broken_power_omega
from gw_core.contracts import FrequencyAxis
from gw_core.spectral_matrix import SpectralMatrix
from gw_cosmology.spectra import omega_to_strain_psd, phase_transition_omega
from gw_ml_dl.covariance import Mixture
from gw_ml_dl.sklearn_covariance import evaluate_mixtures
from gw_sources.background import power_law_omega
from lisa_cosmology.observations import project_strain_psd
from lisa_noise.link_covariance import SharedDriver, link_noise_covariances
from lisa_noise.spectral import NormalizedNoiseLevels
from lisa_tdi.channel_basis import xyz_to_aet
from lisa_tdi.equal_arm_noise import symmetric_noise_psd
from lisa_tdi.optical_links import optical_xyz_covariance
from lisa_tdi.response_reference import foreground_study_2021_response


COMPONENTS = ("independent_optical", "correlated_optical", "acceleration",
              "astrophysical", "phase_transition")
SIGNALS = COMPONENTS[-2:]
AXIS = FrequencyAxis(tuple(np.geomspace(2e-4, 1.8e-2, 24)))
LIGHT_TIME_S = LISA_NOMINAL_ARM_M / C_M_S
HUBBLE_S_INV = 2.2e-18


def _diagonal_spectrum(auto: np.ndarray) -> SpectralMatrix:
    values = np.asarray([np.diag(row) for row in auto])
    return SpectralMatrix(AXIS, ("A", "E", "T"), "normalized_path_length", values)


def mixture(*, shifted: bool = False) -> Mixture:
    """Fixed component shapes, with an unseen optical coupling configuration.

    Optical terms are propagated from explicit six-link CSDs. Acceleration
    uses the separate equal-arm symmetric reference, not the optical transfer.
    The foreground and phase transition use the 2021 sky-averaged response
    approximation with T assumed signal-free. No physical Pathfinder estimate,
    moving-arm TDI, or observed mission sensitivity is asserted.
    """
    nominal = NormalizedNoiseLevels()
    optical = (NormalizedNoiseLevels(nominal.position_psd, 0.),) * 6
    correlated = tuple(NormalizedNoiseLevels(nominal.position_psd * p, 0.)
                       for p in (1., 1.2, 0.8, 1.1, 0.9, 1.3))
    if shifted:
        driver = SharedDriver(np.array([0.75, 0.2, 0.65, 0.1, 0.8, 0.4]),
                              (0., -3., 12., 1., 7., -4.))
    else:
        driver = SharedDriver(np.array([0.2, 0.7, 0.4, 0.9, 0.35, 0.6]),
                              (0., 8., 1., -2., 4., 5.))
    c0 = link_noise_covariances(AXIS, optical).optical
    c1 = link_noise_covariances(AXIS, correlated, optical_driver=driver).optical
    noise0 = xyz_to_aet(optical_xyz_covariance(c0, LIGHT_TIME_S))
    noise1 = xyz_to_aet(optical_xyz_covariance(c1, LIGHT_TIME_S))

    pa, fg, pt = [], [], []
    for f in AXIS.frequencies_hz:
        p = symmetric_noise_psd(f, LIGHT_TIME_S, 0., nominal.link_psds(f)[1])
        pa.append((p.ae, p.ae, p.t))
        response = foreground_study_2021_response(f, LIGHT_TIME_S) / 2
        omega_fg = (broken_power_omega(f, 1e-3, 2e-12, -2, 1, -3)
                    + power_law_omega(f, 25, 2e-9, 2/3))
        omega_pt = phase_transition_omega(f, 2e-3, 3e-10, 0.4, 1.)
        sfg = project_strain_psd(omega_to_strain_psd(f, omega_fg, HUBBLE_S_INV), response)
        spt = project_strain_psd(omega_to_strain_psd(f, omega_pt, HUBBLE_S_INV), response)
        fg.append((sfg, sfg, 0.))
        pt.append((spt, spt, 0.))
    return Mixture(COMPONENTS, (noise0, noise1, _diagonal_spectrum(pa),
                                _diagonal_spectrum(fg), _diagonal_spectrum(pt)))


def evaluate(seed: int = 2026, counts: tuple[int, ...] = (512, 128, 128, 128),
             averages: int = 48, *, synthetic_fixture: bool = False) -> dict:
    if synthetic_fixture is not True:
        raise ValueError("unqualified numerical fixture; explicit synthetic_fixture=True required")
    return evaluate_mixtures(mixture(), mixture(shifted=True), SIGNALS,
                             seed=seed, counts=counts, averages=averages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--synthetic-fixture", action="store_true",
                        help="run an unqualified numerical training fixture")
    args = parser.parse_args()
    if not args.synthetic_fixture:
        parser.error("scientific training is blocked pending DATA_QUALIFICATION.md; use --synthetic-fixture only for numerical development")
    print(json.dumps(evaluate(seed=args.seed, synthetic_fixture=True), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
