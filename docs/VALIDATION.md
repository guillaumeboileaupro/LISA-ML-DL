# Validation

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

| Parameter | Forest RMSE (dex) | MLP RMSE (dex) | Forest 90% coverage |
| --- | ---: | ---: | ---: |
| Optical power multiplier | 0.1015 | 0.0119 | 0.938 |
| Acceleration power multiplier | 0.0578 | 0.0158 | 1.000 |
| Phase-transition peak Omega | 0.3307 | 0.3078 | 0.914 |
| Phase-transition peak frequency | 0.2292 | 0.2212 | 0.898 |

The MLP reached its iteration limit. The forest intervals are empirical predictions; 100% observed coverage for acceleration at the nominal 90% level is evidence of overcoverage on this sample, not successful calibration. The synthetic model has limited identifiability for peak amplitude/frequency. No joint neural density estimator, calibrated reference posterior comparison, or physical detector qualification is claimed. The command also reports separate foreground-shift metrics.

References: [phase transitions](https://doi.org/10.1088/1475-7516/2023/02/056), [modulated Galactic foreground](https://doi.org/10.1093/mnras/stab2575), [cosmic strings](https://doi.org/10.1103/PhysRevD.105.023510) for a future model extension. The benchmark is a new controlled simulation, not a reproduction of these papers' numerical conclusions.
