# LISA-ML-DL - Backlog

- [ ] **LML-01 - Define LISA simulation and dataset interfaces**: Build versioned data manifests for noise, TDI, source and background simulations. Separate independent realizations and source groups across training, validation and test subsets.
- [ ] **LML-02 - Learn instrumental noise parameters and spectra**: Investigate regression, neural estimators and uncertainty calibration from simulated noise and TDI data.
- [ ] **LML-03 - Learn TDI channel representations**: Study time-series and frequency-domain representations, channel combinations, reconstruction and robustness to changing delays and noise.
- [ ] **LML-04 - Detect and characterize astrophysical sources**: Evaluate detection and probabilistic parameter inference on documented injection scenarios, including source populations where qualified.
- [ ] **LML-05 - Separate stochastic-background components**: Investigate learned separation of instrument noise, astrophysical foregrounds and cosmological backgrounds; evaluate spectral recovery and identifiability.
- [ ] **LML-06 - Develop EMRI learning experiments**: Investigate detection, parameter inference and unresolved-signal robustness on independently generated waveform and population scenarios.
- [ ] **LML-07 - Investigate directional and anisotropic observations**: Explore data-driven recovery of directional response and background structure using compatible documented sky and spectrum contracts.
- [ ] **LML-08 - Evaluate ML/DL framework implementations**: Develop framework-specific models and compare common metrics without assuming interchangeable architectures or identical optimization behavior.
- [ ] **LML-09 - Qualify computational performance**: Measure peak memory, data movement, training/inference throughput and numerical agreement on CPU, CUDA, ROCm and available HPC resources.
- [ ] **LML-10 - Release reproducible scientific experiments**: Provide data provenance, documented configurations, model cards, validation results, CLI and notebooks.

## Implementation checkpoints

Complete these checkpoints within their parent tasks; keep the parent open until its acceptance checks are satisfied.

- [ ] **LML-02.1 - Estimate instrumental noise and correlations**: Compare regression and learned spectral/covariance models on controlled independent realizations. Measure spectral error, parameter recovery, calibration and covariance validity.
- [ ] **LML-03.1 - Learn TDI representations**: Compare time-series, spectral and multi-channel architectures under variable delay and sampling. Measure reconstruction error and robustness to missing/corrupted channels.
- [ ] **LML-04.1 - Detect and characterize DWD and compact-binary signals**: Define matched train/test injections on independently generated populations. Evaluate false alarms, detection efficiency, parameter bias and calibrated uncertainty.
- [ ] **LML-05.1 - Compare astrophysical and cosmological SGWB separation models**: Evaluate ML and DL estimators on joint component injections with varying foreground/noise assumptions; compare common likelihood-compatible inputs and calibrated reference artifacts.
- [ ] **LML-06.1 - Study EMRI resolution and subtraction**: Evaluate overlapping-source detection, estimated waveform residuals, PSD/CSD closure and uncertainty. Keep detection and resolution distinct in labels.
- [ ] **LML-07.1 - Develop directional and map-learning experiments**: Test harmonic or pixel-domain recovery for known anisotropy, masks and resolution changes; report leakage and transfer across simulated conditions.
- [ ] **LML-08.1 - Benchmark inference across model families**: Train independently implemented PyTorch, JAX, TensorFlow and scikit-learn models where scientifically appropriate, using identical split manifests and metrics; report negative results and resource cost.

## Current implementation evidence

- LML-02.1: An executable noise-only experiment compares Ridge and a two-hidden-layer (32, 16) MLP on independent A/E/T averaged periodograms. The targets are log10 multipliers of the normalized optical and acceleration power levels. See [validation](docs/VALIDATION.md). Physical qualification, predictive calibration and independent framework comparisons remain open.

## Spectral separation and predictive distributions

- [ ] **LML-05.2 - Compare conditional distributions on common SGWB datasets**: Compare empirical tree-based predictive distributions and joint neural conditional density estimation on identical, independently partitioned simulations, with explicit priors, bounds and nuisance assumptions. Evaluate marginal and joint coverage, discrete simulation-based calibration ranks, posterior predictive spectra and shifted foregrounds. Do not equate empirical leaf distributions or point predictions with exact posteriors. Use externally generated calibrated reference posterior artifacts without importing the reference estimator.
- [ ] **LML-05.3 - Extend mixed-background experiments**: Add explicitly verified cosmic-string and phase-transition models, Galactic and extragalactic DWDs, BBH/BNS and EMRI components, independent noise/foreground shifts, correlated-channel models and parameter identifiability experiments. Track simulation cost, training cost, amortized inference time, memory and uncertainty.

Current LML-05.1 / LML-05.2 evidence: the controlled phase-transition experiment trains a joint empirical forest, a neural point regressor and a bounded joint autoregressive neural histogram density using shared physical model packages and common metrics. See [validation](docs/VALIDATION.md). Continuous density models, convergence, joint calibration and calibrated comparative inference remain open.

- LML-03.1 / LML-02.1 (partial): Trained masked Ridge/MLP regressors for
  latent A/E/T instrumental PSD reconstruction. Independent tests cover
  wholly missing A or T, a flagged frequency band, unflagged outliers and
  shifted constant light times and averaging counts. Moving-arm delays,
  correlated observations, time-domain architectures and predictive
  calibration remain open. See [validation](docs/VALIDATION.md).

- LML-02.1: Optical cross-link propagation and separate acceleration powers now support controlled correlated AET noise plus astrophysical and phase-transition injections. The benchmark measures noise CSD and parameter errors, PSD-valid reconstructions, marginal calibration and coupling transfer failure. LML-05.1 / LML-05.3 remain open for broader sources, calibrated reference artifacts and realistic detector physics.

- Numerical fixtures with classical references, see [validation](docs/VALIDATION.md#learned-estimators-against-classical-references):
  - LML-02.1: `noise_calibration`, learned noise intervals against maximum likelihood, with three shifts. Open: correlated noise with moving arms, qualified data.
  - LML-03.1: `tdi_representation`, PCA, autoencoder and classifiers on A/E/T spectra against a likelihood ratio. Open: time-domain models, moving arms.
  - LML-04.1: `source_detection`, one Galactic binary against the F-statistic. Open: compact binaries, overlapping sources, populations, full parameter inference.
  - LML-06 / LML-06.1: `emri_learning`, an EMRI-like comb against a comb search, with isolated universes, unresolved sources and subtraction. Open: qualified waveforms and populations, overlapping signals.

- Scientific qualification reopened: the existing synthetic experiments establish numerical behavior only. See [data qualification](docs/DATA_QUALIFICATION.md). No scientific training until independently qualified data are available.

## Observation and spectral qualification checkpoints

- [ ] Ingest only qualified, calibrated fractional-frequency XYZ/AET or explicitly calibrated strain, with TDI generation, response version, sampling, band and independent realization groups; compare input periodograms to the detector model before training.
- [ ] Establish one short noise-only baseline against a conventional estimator, then add a single source, foreground and cosmological component stepwise. Existing analytic covariance/spectral fixtures remain numerical only; preserve separate framework implementations and held-out physical configurations.

## Next integrated scientific milestones (2026-12-29)

- [ ] **LML-03.2**: Ingest the moving-arm harmonic observation only as a numerical integration fixture using generation, geometry, phase/frame and validity metadata; check the nonzero T response and explicit complex CSD before enabling scientific training.
- [ ] **LML-05.4 / LML-06.2**: Wait for independently qualified broadband LISA response and DWD/EMRI populations before training joint background separation. Compare classical full covariance on identical independently grouped realizations; include covariance degeneracy, orbital distribution shift and residual cross terms as negative controls.

## Native-first architecture correction

- [ ] **Native production gate**: Retain framework-specific training and scientific notebooks in Python; consume native Rust/C++ LISA observation, covariance and feature kernels for production. Do not treat historical T=0 approximations as moving-arm truth. Record owned native API, shared data schema, independent scientific parity, Linux build, parallel CPU and bounded-memory measurements. Qualify CUDA/ROCm and distributed execution by workload; do not close this gate on documentation or Python-only tests.
- [ ] **Constants and configuration gate**: Audit all physical literals and consume versioned GW-Constants where applicable; retain explicit configuration, reference fixtures and historical parameter sets; test unit and binary64 parity.

- [x] Replace audited production physical literals with GW-Constants 9fe32be; unchanged nominal model choices and independent test values. Verify remaining literals as model inputs or dedicated reference cases.
