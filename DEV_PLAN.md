# LISA-ML-DL - Development plan

## 1. LML-01 - Define LISA simulation and dataset interfaces

Build versioned data manifests for noise, TDI, source and background simulations. Separate independent realizations and source groups across training, validation and test subsets.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 2. LML-02 - Learn instrumental noise parameters and spectra

Investigate regression, neural estimators and uncertainty calibration from simulated noise and TDI data.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 3. LML-03 - Learn TDI channel representations

Study time-series and frequency-domain representations, channel combinations, reconstruction and robustness to changing delays and noise.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 4. LML-04 - Detect and characterize astrophysical sources

Evaluate detection and probabilistic parameter inference on documented injection scenarios, including source populations where qualified.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 5. LML-05 - Separate stochastic-background components

Investigate learned separation of instrument noise, astrophysical foregrounds and cosmological backgrounds; evaluate spectral recovery and identifiability.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 6. LML-06 - Develop EMRI learning experiments

Investigate detection, parameter inference and unresolved-signal robustness on independently generated waveform and population scenarios.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 7. LML-07 - Investigate directional and anisotropic observations

Explore data-driven recovery of directional response and background structure using compatible documented sky and spectrum contracts.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 8. LML-08 - Evaluate ML/DL framework implementations

Develop framework-specific models and compare common metrics without assuming interchangeable architectures or identical optimization behavior.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 9. LML-09 - Qualify computational performance

Measure peak memory, data movement, training/inference throughput and numerical agreement on CPU, CUDA, ROCm and available HPC resources.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 10. LML-10 - Release reproducible scientific experiments

Provide data provenance, documented configurations, model cards, validation results, CLI and notebooks.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## Release sequence

1. Qualify the initial interface and independent synthetic fixtures.
2. Implement the domain-specific functionality and compare against documented references.
3. Integrate compatible dependency releases with contract tests.
4. Qualify Linux distribution artifacts and document limitations.
