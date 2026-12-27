# LISA-ML-DL - Requirements

## Purpose

Public machine learning and deep learning experiments for LISA gravitational-wave science.

## Deliverables

Reproducible datasets, framework-specific models, evaluation metrics, trained-model artifacts with provenance, uncertainty diagnostics and comparative experiments.

## Functional requirements

### LML-01 - Define LISA simulation and dataset interfaces

Build versioned data manifests for noise, TDI, source and background simulations. Separate independent realizations and source groups across training, validation and test subsets.

### LML-02 - Learn instrumental noise parameters and spectra

Investigate regression, neural estimators and uncertainty calibration from simulated noise and TDI data.

### LML-03 - Learn TDI channel representations

Study time-series and frequency-domain representations, channel combinations, reconstruction and robustness to changing delays and noise.

### LML-04 - Detect and characterize astrophysical sources

Evaluate detection and probabilistic parameter inference on documented injection scenarios, including source populations where qualified.

### LML-05 - Separate stochastic-background components

Investigate learned separation of instrument noise, astrophysical foregrounds and cosmological backgrounds; evaluate spectral recovery and identifiability.

### LML-06 - Develop EMRI learning experiments

Investigate detection, parameter inference and unresolved-signal robustness on independently generated waveform and population scenarios.

### LML-07 - Investigate directional and anisotropic observations

Explore data-driven recovery of directional response and background structure using compatible documented sky and spectrum contracts.

### LML-08 - Evaluate ML/DL framework implementations

Develop framework-specific models and compare common metrics without assuming interchangeable architectures or identical optimization behavior.

### LML-09 - Qualify computational performance

Measure peak memory, data movement, training/inference throughput and numerical agreement on CPU, CUDA, ROCm and available HPC resources.

### LML-10 - Release reproducible scientific experiments

Provide data provenance, documented configurations, model cards, validation results, CLI and notebooks.

## Quality requirements

- Inputs, units, conventions and supported parameter domains are documented.
- Invalid inputs fail explicitly rather than producing ambiguous results.
- Public interfaces, configuration schemas and release compatibility are tested.
- Numerical claims require reproducible reference calculations and documented tolerances.
- Performance evidence includes elapsed time, memory use, data size and numerical agreement.
- Linux releases include installation and direct-use examples.

## Operational acceptance

The [implementation sequence](DEV_PLAN.md#implementation-sequence-and-acceptance) defines concrete, independently testable checkpoints for the functional requirements. The [backlog](TODO.md#implementation-checkpoints) tracks the corresponding implementation status.
