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
