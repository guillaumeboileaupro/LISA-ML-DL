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
