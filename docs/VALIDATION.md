# Validation

**Data qualification:** previous experiments are numerical synthetic fixtures, not scientific validation or calibrated detector data. Scientific training is blocked until [data qualification](DATA_QUALIFICATION.md) is satisfied. Synthetic training commands require explicit opt-in.

The scientific requirements and interface design are defined. Model implementations and physical validation are planned.

| Qualification | Evidence |
| --- | --- |
| Contract tests | Valid and invalid inputs, units, dimensions and schema compatibility. |
| Numerical checks | Explicit reference equations or calculations, independent fixtures and tolerances. |
| Integration | Versioned dependencies and reproducible end-to-end examples. |
| Performance | Input size, CPU/GPU model, wall time, peak memory, precision and scaling. |
| Release | Linux installation, artifact integrity and documented limitations. |

## Domain-specific checks

- LML-01: Build versioned data manifests for noise, TDI, source and background simulations. Separate independent realizations and source groups across training, validation and test subsets.
- LML-02: Investigate regression, neural estimators and uncertainty calibration from simulated noise and TDI data.
- LML-03: Study time-series and frequency-domain representations, channel combinations, reconstruction and robustness to changing delays and noise.
- LML-04: Evaluate detection and probabilistic parameter inference on documented injection scenarios, including source populations where qualified.
- LML-05: Investigate learned separation of instrument noise, astrophysical foregrounds and cosmological backgrounds; evaluate spectral recovery and identifiability.
- LML-06: Investigate detection, parameter inference and unresolved-signal robustness on independently generated waveform and population scenarios.
- LML-07: Explore data-driven recovery of directional response and background structure using compatible documented sky and spectrum contracts.
- LML-08: Develop framework-specific models and compare common metrics without assuming interchangeable architectures or identical optimization behavior.
- LML-09: Measure peak memory, data movement, training/inference throughput and numerical agreement on CPU, CUDA, ROCm and available HPC resources.
- LML-10: Provide data provenance, documented configurations, model cards, validation results, CLI and notebooks.

Scientific results and performance targets are not established by documentation or contract tests alone.

## Executed scikit-learn experiment

An executable noise-only experiment compares Ridge and a two-hidden-layer (32, 16) MLP on independent A/E/T averaged periodograms. The targets are log10 multipliers of the normalized optical and acceleration power levels.

Seed 2026; 512 training, 128 validation and 128 held-out test realizations, generated with separate spawned random streams. Scaling is fitted on training inputs only. NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, Linux CPU, one BLAS/OpenMP thread. Test RMSE from the reference run:

| Model | Optical log10 power RMSE | Acceleration log10 power RMSE |
| --- | ---: | ---: |
| Ridge | 0.010798 | 0.010511 |
| MLP | 0.010162 | 0.009888 |

The optimizer reached its iteration limit in the MLP run; output reports the convergence warning. The measurements are specific to this generated dataset and seed, not proof of neural-model superiority. Automated tests train both models on smaller independent realizations and check finite errors.

No astrophysical foreground, moving-arm instrument, nonstationarity or full detector simulation; not a reproduction of the Fisher/MCMC results or sensitivity claims in the cited paper. No uncertainty calibration, distribution-shift validation, GPU benchmark, real-data qualification or independent PyTorch/JAX/TensorFlow models yet.

## Executed mixed-background learning experiment

The phase-transition benchmark uses the published phenomenological shape, a named sky-averaged response approximation, stationary equal-arm noise, an independent smooth Galactic DWD foreground and a compact-binary power-law foreground. Explicit synthetic parameter ranges and coefficients are declared in the simulator. The one-sided total strain spectrum is mapped using the response normalization specified in the cited 2021 study. A/E averages and a noise-only T channel use independent Gamma draws, not a time series or an instrument sensitivity forecast.

Seed 2026, 768 independent training realizations, 128 validation realizations and 128 held-out test realizations. A separate 128-realization foreground-shift set scales the foreground by 1.2. NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, Linux CPU, one BLAS/OpenMP thread. Test RMSE and empirical 90% interval coverage:

| Parameter | Forest RMSE (dex) | MLP point RMSE (dex) | Neural density RMSE (dex) | Forest 90% coverage | Neural density 90% coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Optical power multiplier | 0.1000 | 0.0119 | 0.0186 | 0.938 | 0.977 |
| Acceleration power multiplier | 0.0585 | 0.0158 | 0.0247 | 1.000 | 0.930 |
| Phase-transition peak Omega | 0.3312 | 0.3078 | 0.2945 | 0.922 | 0.898 |
| Phase-transition peak frequency | 0.2309 | 0.2212 | 0.2029 | 0.883 | 0.844 |

The bounded autoregressive histogram density uses four two-hidden-layer categorical models trained in parameter order, conditioning on previous parameter bins; it samples uniformly within predicted bins. Feature normalization and all learned parameters are fitted on training realizations only. Its joint distribution is a finite-resolution approximation, not a continuous likelihood or an exact Bayesian posterior. The four density classifiers and the MLP point regressor reached their iteration limits in this run. The neural density undercovers peak frequency (84.4% at nominal 90%); the forest overcovers acceleration (100%). None of these estimates establishes calibration. The command separately reports a foreground-shift scenario, with peak-frequency neural-density coverage of 88.3% and peak-amplitude coverage of 85.9%. No validated reference posterior comparison, joint calibration, or detector qualification is claimed.

References: [phase transitions](https://doi.org/10.1088/1475-7516/2023/02/056), [modulated Galactic foreground](https://doi.org/10.1093/mnras/stab2575), [cosmic strings](https://doi.org/10.1103/PhysRevD.105.023510) for a future model extension. The benchmark is a new controlled simulation, not a reproduction of these papers' numerical conclusions.

## Masked latent PSD reconstruction (LML-03.1 / LML-02.1, partial)

The experiment uses the existing stationary equal-arm optical and
acceleration noise templates at 24 logarithmically spaced frequencies
from 0.1 to 18 mHz. The latent A/E/T PSD is a positive linear
combination of these templates, with independent log10 power multipliers
uniform on [-0.5, 0.5]. Independent Gamma periodograms with mean equal to
the latent PSD and shape equal to the independent averaging count are the
observations. Constant light time is known per realization; it is not
a varying-arm TDI simulation.

Seed 2026: 768 independent training, 128 validation and 128 test
realizations, with known constant light times 8.0, 8.3, 8.6 seconds and
averaging counts 32, 64, 128. Training samples contain complete, single
channel dropout, flagged-band or random-bin masks. The paired test
cases reuse the same held-out realizations with different masks or
unflagged outliers. A separate set of 128 independent realizations uses
previously unseen constant light times 7.5 and 9.1 seconds and 16 averages.
These configurations are controlled numerical variations, not mission
design estimates. The unavailable values are NaN with explicit masks;
only observed periodograms enter the learned features. Ridge and the
two-hidden-layer MLP (48, 24) predict log-power coefficients, then a
fixed physical template decoder enforces positive PSD and A/E symmetry.

The reference averages available A/E periodograms and uses the nominal
PSD when neither is available. For T the available periodogram is used,
or the nominal PSD when absent. Results are evaluated against the
latent expected PSD, not the inaccessible realization of random noise.

CPU run, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, one BLAS/OpenMP
thread:

| Test case and evaluated bins | Symmetry RMSE (dex) | Ridge RMSE (dex) | MLP RMSE (dex) |
| --- | ---: | ---: | ---: |
| Complete, A all bins | 0.04001 | 0.06280 | 0.01174 |
| Missing A, A unavailable bins | 0.05880 | 0.04952 | 0.01361 |
| Missing T, T unavailable bins | 0.26631 | 0.05408 | 0.01593 |
| Flagged band, T unavailable bins | 0.26915 | 0.01889 | 0.01525 |
| Unflagged outliers, T all bins | 0.44577 | 0.21183 | 0.13766 |
| Shifted delay/averages, missing T | 0.25235 | 0.05918 | 0.03047 |

No convergence warnings in this run. The outlier case multiplies
independently selected 8% of observed PSD bins by 10 to 100 without
informing the estimators. Performance degrades. It does not show
outlier detection or calibration. The MLP's advantage relies on the
two-component model and supplied nominal templates; no general
reconstruction of TDI noise, signals, missing random time series,
nonstationary delays or physical correlated spectra is established.

Reproduce with
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m lisa_ml_dl.masked_spectra --synthetic-fixture --seed 2026`.

## Complex covariance mixed-background experiment

LML-02.1 / LML-05.1 / LML-05.3: 24 positive frequencies span 0.0002-0.018 Hz. Independent and correlated optical link covariance are projected with the explicit equal-arm Michelson transfer and AET transformation. Acceleration uses the symmetric analytic reference, separately from optical noise. The astrophysical template is a fixed Galactic broken power plus extragalactic power law, and the cosmological template is the fixed double-break phase-transition model. Both use the cited sky-averaged power response R/2 in the total-strain convention, with T assumed signal-free. The foreground and transition scales are controlled injections, not measured sky spectra. The shift changes optical fractions and relative delays; no moving-arm or precursor transfer is included.

Common protocol: 512 training, 128 independent calibration, 128 test and 128 transfer-shift realizations, 48 independent proper complex draws per frequency, seed 2026, component multipliers independently uniform on [0.25, 2.5]. Calibrated 90% intervals are marginal split-conformal residual intervals; transfer coverage is not presumed. Fixed nominal whitening preserves relative complex cross powers. Full features include both quadratures; auto-only features discard them. Candidate models produce nonnegative combinations of PSD basis matrices; the baseline is bounded least squares in whitened feature space, not maximum Wishart likelihood.

| Features | Evaluation | Method | Noise CSD RMSE | Signal CSD RMSE | Last-channel noise PSD RMSE |
| --- | --- | --- | ---: | ---: | ---: |
| full | test | bounded_ls | 0.0247 | 0.0152 | 0.0365 |
| full | test | ridge | 0.0336 | 0.0190 | 0.0524 |
| full | test | mlp | 0.0803 | 0.0327 | 0.1145 |
| full | transfer_shift | bounded_ls | 0.1064 | 0.0158 | 0.0482 |
| full | transfer_shift | ridge | 0.1450 | 0.0238 | 0.2279 |
| full | transfer_shift | mlp | 0.1653 | 0.0327 | 0.2239 |
| diagonal | test | bounded_ls | 0.0281 | 0.0152 | 0.0389 |
| diagonal | test | ridge | 0.0292 | 0.0164 | 0.0452 |
| diagonal | test | mlp | 0.0559 | 0.0201 | 0.0942 |
| diagonal | transfer_shift | bounded_ls | 0.1259 | 0.0157 | 0.0684 |
| diagonal | transfer_shift | ridge | 0.1227 | 0.0174 | 0.0698 |
| diagonal | transfer_shift | mlp | 0.1306 | 0.0201 | 0.0939 |

All RMSE columns are dimensionless powers normalized by the fixed nominal reference auto scales; last channel is T or N and is not assumed noise-free. Full details (all coefficient biases, RMSEs, marginal coverages, interval widths, clipping rates and convergence flags): [machine-readable results](results/correlated_background_seed2026.json).

Full-feature condition number is 620.84 (rank 5), indicating poor separation of some components despite a formally full-rank design. In the nominal test the full-feature bounded LS correlated-optical RMSE is 0.354 versus 0.540 with autos alone. Under shift the full-feature optical RMSE rises to 1.048 and nominal 90% interval coverage falls from 0.977 to 0.508. The full-feature MLP did not meet its optimization tolerance within 500 iterations; neither nominal spectral error nor shift robustness establishes superiority over bounded LS. The astrophysical coefficient is poorly identified at these injection powers (full-feature bounded LS RMSE 1.218 for a support of 0.25-2.5), despite much smaller total signal CSD error.

Reproduction: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m lisa_ml_dl.correlated_background --synthetic-fixture --seed 2026`. Observed end-to-end subprocess wall time 6.643 s and peak RSS 158300 KiB on Linux x86_64, AMD EPYC 9V74, nine visible logical CPUs, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, single-thread numerical libraries. Includes imports, simulation, model training and scoring; no isolated training speed or GPU claim.

The fixed-shape comparison is numerical evidence only; the scientific checkpoint remains open. Broader SGWB component populations, nuisance parameters, independently calibrated reference posteriors, Pathfinder data, moving-arm delays and time-domain models remain open.

## Learned estimators against classical references

Four opt-in experiments compare trained models with a classical method whose behaviour is known. Each one trains, calibrates and tests on independent realizations. Detection thresholds are set on separate noise, for 1 % of false alarms. Network penalties are chosen by cross-validation inside the training data. The `reference_checks` of each result have limits set in advance (5 standard errors, or the tolerance shown); the scores of trained models have none.

All reference checks pass with seeds 2026, 1 and 2. Values below are for seed 2026; statements in the text hold for the three seeds. Full results: [noise](results/noise_calibration_seed2026.json), [TDI](results/tdi_representation_seed2026.json), [binary](results/source_detection_seed2026.json), [EMRI](results/emri_learning_seed2026.json).

### Noise levels and their intervals (LML-02.1)

`lisa_ml_dl.noise_calibration`, 10 s. Two noise levels from averaged A/E/T periodograms. The reference is maximum likelihood with Fisher errors. RMSE of log10 PSD, and the lower coverage of the two 90 % intervals:

| Case | Maximum likelihood | Ridge | Network |
| --- | --- | --- | --- |
| Same conditions as training | 0.009, 89 % | 0.010, 89 % | 0.010, 89 % |
| Noise levels above the training range | 0.009, 86 % | 0.011, 84 % | 0.069, 31 % |
| 16 averages instead of 64 | 0.018, 88 % | 0.022, 52 % | 0.021, 53 % |
| Light time 9.1 s instead of 8.3 s | 0.009, 91 % | 0.103, 0 % | 0.111, 0 % |

Learned intervals are right only in the training conditions. The likelihood is told the light time and the number of averages; the trained models are not.

### TDI spectra and signal discrimination (LML-03.1)

`lisa_ml_dl.tdi_representation`, 60 s. PCA and an autoencoder, each with 4 latent values, are trained on noise only. The signal is the foreground of the 2021 study with the T channel assumed signal-free. At its published level it is at most 1 % of the noise power and cannot be seen with 32 averages, so it is amplified 10 to 300 times.

| A, E and T together | Detected, by log10 amplification 1–1.25, 1.25–1.5, 1.5–1.75, 1.75–2, 2–2.5 | False alarms with unseen light times |
| --- | --- | --- |
| Likelihood ratio, known shapes | 40, 63, 91, 100, 100 % | 0.5 % |
| Supervised network | 23, 48, 78, 99, 100 % | 2.6 % |
| Logistic regression | 10, 42, 78, 99, 100 % | 4.5 % |
| Autoencoder residual | 3, 17, 34, 82, 97 % | 3.6 % |
| PCA residual | 0, 5, 11, 49, 88 % | 1.4 % |

- Both representations reduce the error of the noise spectrum from 0.078 to 0.020 dex. With unseen light times the autoencoder is worse (0.026) than PCA (0.023).
- T alone detects nothing, as it must here. Its use is to fix the noise.
- Only spectra are used. Time-domain models and moving arms remain open.

### One Galactic binary (LML-04.1)

`lisa_ml_dl.source_detection`, 70 s. One signal of constant frequency in 32 Fourier bins of A and E. The reference is the F-statistic; its frequency errors agree with the Cramér-Rao limit above SNR 9. Frequencies are in units of 1/T.

| SNR | 3–5 | 5–7 | 7–9 | 9–12 | 12–15 |
| --- | --- | --- | --- | --- | --- |
| Detected, F-statistic | 44 % | 92 % | 100 % | 100 % | 100 % |
| Detected, network on bin powers | 17 % | 50 % | 82 % | 96 % | 100 % |
| Detected, logistic regression | 8 % | 19 % | 33 % | 50 % | 67 % |
| Median frequency error, F-statistic | 0.13 | 0.072 | 0.047 | 0.036 | 0.028 |
| Median frequency error, network | 2.9 | 1.6 | 0.92 | 0.74 | 0.72 |
| Coverage of one 90 % interval, F-statistic | 56 % | 87 % | 97 % | 100 % | 100 % |

An interval calibrated over all SNRs has 89 % coverage on average but only 56 % for the weakest signals. Intervals must depend on SNR.

### One EMRI-like signal (LML-06, LML-06.1)

`lisa_ml_dl.emri_learning`, 3 min and 1.4 GB. The signal is a comb of 8 harmonics with the powers of an eccentric Newtonian orbit (Peters and Mathews 1963) and periapsis precession. **It is not an EMRI waveform**: no inspiral, spin or detector response. The reference searches orbital frequency, precession and four harmonic patterns. Splits are by universe, each with its own eccentricities and confusion sources.

| SNR | 4–6 | 6–8 | 8–11 | 11–15 | 15–20 |
| --- | --- | --- | --- | --- | --- |
| Detected, comb search | 41 % | 82 % | 100 % | 100 % | 100 % |
| Detected, network on comb outputs | 40 % | 87 % | 100 % | 100 % | 100 % |
| Detected, network on the spectrum | 4 % | 9 % | 17 % | 44 % | 66 % |
| Resolved (orbital frequency within 0.1/T) | 21 % | 45 % | 52 % | 72 % | 82 % |
| Signal power left after subtraction, resolved signals | 73 % | 33 % | 20 % | 10 % | 6 % |

- **Detected is not resolved.** At low eccentricity one harmonic dominates, and only a combination of orbital frequency and precession can be measured.
- **Unresolved sources raise false alarms.** With 60 weak combs, 7 to 13 % of the observations without a target exceed the 1 % threshold, for every method, although the noise level is measured in each of them.
- **Eccentricity does not transfer.** A forest trained at 0.1–0.4 has 91 % coverage there and below 10 % at 0.5–0.7. The least-squares pattern fit keeps 89 to 92 %.

Limits of the four experiments: invented amplitudes, stationary Gaussian noise, one signal at a time and no qualified LISA data. They support no statement about the performance of LISA.
