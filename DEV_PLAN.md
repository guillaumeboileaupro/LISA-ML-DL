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

## Implementation sequence and acceptance

Own LISA-specific learning experiments, with shared data contracts and evaluation metrics in GW-ML-DL. Keep physical simulations independently usable and framework implementations separate.

Start with contracts and independently runnable synthetic fixtures. Implement model families in isolation; integrate only compatible interfaces. Run scientific reference comparisons separately from software checks.

| Checkpoint | Parent | Work | Acceptance evidence |
| --- | --- | --- | --- |
| LML-02.1 | LML-02 | Estimate instrumental noise and correlations | Compare regression and learned spectral/covariance models on controlled independent realizations. Measure spectral error, parameter recovery, calibration and covariance validity. |
| LML-03.1 | LML-03 | Learn TDI representations | Compare time-series, spectral and multi-channel architectures under variable delay and sampling. Measure reconstruction error and robustness to missing/corrupted channels. |
| LML-04.1 | LML-04 | Detect and characterize DWD and compact-binary signals | Define matched train/test injections on independently generated populations. Evaluate false alarms, detection efficiency, parameter bias and calibrated uncertainty. |
| LML-05.1 | LML-05 | Compare astrophysical and cosmological SGWB separation models | Evaluate ML and DL estimators on joint component injections with varying foreground/noise assumptions; compare common likelihood-compatible inputs and calibrated reference artifacts. |
| LML-05.2 | LML-05 | Compare conditional distributions on common SGWB datasets | Use common simulated truths and independently supplied validated reference draws. Test joint/marginal calibration, coverage, discrete ranks, cost and transfer; compare empirical forests and joint conditional density models. |
| LML-05.3 | LML-05 | Extend mixed-background experiments | Compose independently qualified component spectra and detector configurations; test correlated-channel scenarios, independent foreground shifts and identifiability. |
| LML-06.1 | LML-06 | Study EMRI resolution and subtraction | Evaluate overlapping-source detection, estimated waveform residuals, PSD/CSD closure and uncertainty. Keep detection and resolution distinct in labels. |
| LML-07.1 | LML-07 | Develop directional and map-learning experiments | Test harmonic or pixel-domain recovery for known anisotropy, masks and resolution changes; report leakage and transfer across simulated conditions. |
| LML-08.1 | LML-08 | Benchmark inference across model families | Train independently implemented PyTorch, JAX, TensorFlow and scikit-learn models where scientifically appropriate, using identical split manifests and metrics; report negative results and resource cost. |

Record the exact test command, input/model versions, expected quantities and tolerance rationale in the validation documentation. Mark a checkpoint complete only when its required evidence exists.

## Native production gate

Rust-first production on Linux; independent C++20 scientific and CUDA/ROCm backends where justified. Python is a reference, notebook/CLI interface or framework-specific adapter, not the sole production engine. PyO3 binds Rust and pybind11 binds C++; common versioned data contracts, parallel CPU and distributed Slurm/HTCondor task design are required from the start. No unconditional CUDA dependency or silent backend fallback.

Retain framework-specific training and scientific notebooks in Python; consume native Rust/C++ LISA observation, covariance and feature kernels for production. Do not treat historical T=0 approximations as moving-arm truth.

1. Inventory validated reference kernels and boundary contracts.
2. Implement independent Rust production libraries and C++ scientific/GPU kernels by demonstrated need; expose safe PyO3/pybind11 adapters.
3. Compare against Python/reference physics using versioned constants, data, seeds and tolerances.
4. Measure parallel scaling, memory, deterministic CPU behavior and supported GPU/HPC execution through GW-Compute; preserve Linux-only qualification.

Python-only implementation is not production completion.
