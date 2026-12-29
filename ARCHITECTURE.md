# LISA-ML-DL - Architecture

## Responsibilities

Public machine learning and deep learning experiments for LISA gravitational-wave science.

Reproducible datasets, framework-specific models, evaluation metrics, trained-model artifacts with provenance, uncertainty diagnostics and comparative experiments.

## Component boundary

Own LISA-specific learning experiments, with shared data contracts and evaluation metrics in GW-ML-DL. Keep physical simulations independently usable and framework implementations separate.

The implementation owns domain interfaces and scientific validation. Data formats may vary by workload but shared schema versions, units, axes and provenance remain explicit. Native implementations use stable data interfaces and are independently validated. Release dependencies are versioned only when compatible artifacts exist; the initial integration contracts do not imply that dependencies have already been released.

## Dependencies

| Repository | Integration role |
| --- | --- |
| [GW-Core](https://github.com/guillaumeboileaupro/GW-Core) | Planned required integration dependency |
| [GW-ML-DL](https://github.com/guillaumeboileaupro/GW-ML-DL) | Planned required integration dependency |
| [LISA-Noise](https://github.com/guillaumeboileaupro/LISA-Noise) | Planned required integration dependency |
| [LISA-TDI](https://github.com/guillaumeboileaupro/LISA-TDI) | Planned required integration dependency |
| [LISA-Source](https://github.com/guillaumeboileaupro/LISA-Source) | Planned required integration dependency |
| [LISA-Cosmology](https://github.com/guillaumeboileaupro/LISA-Cosmology) | Planned required integration dependency |
| [DWDs](https://github.com/guillaumeboileaupro/DWDs) | Optional adapter or integration |
| [EMRIs](https://github.com/guillaumeboileaupro/EMRIs) | Optional adapter or integration |
| [CATpyLISA](https://github.com/guillaumeboileaupro/CATpyLISA) | Optional adapter or integration |
| [GW-Compute](https://github.com/guillaumeboileaupro/GW-Compute) | Optional adapter or integration |
| [GW-Rust](https://github.com/guillaumeboileaupro/GW-Rust) | Optional adapter or integration |
| [GW-CPP](https://github.com/guillaumeboileaupro/GW-CPP) | Optional adapter or integration |

```mermaid
flowchart TD
  USER[User workflow] --> API[Public interface]
  API --> IMPL[LISA-ML-DL implementation]
  IMPL --> OUT[LISA-ML-DL results and diagnostics]
  IMPL --> DEP0[GW-Core]
  IMPL --> DEP1[GW-ML-DL]
  IMPL --> DEP2[LISA-Noise]
  IMPL --> DEP3[LISA-TDI]
  IMPL --> DEP4[LISA-Source]
  IMPL --> DEP5[LISA-Cosmology]
  IMPL -. optional .-> OPT0[DWDs]
  IMPL -. optional .-> OPT1[EMRIs]
  IMPL -. optional .-> OPT2[CATpyLISA]
  IMPL -. optional .-> OPT3[GW-Compute]
  IMPL -. optional .-> OPT4[GW-Rust]
  IMPL -. optional .-> OPT5[GW-CPP]
```

## Execution

Rust-first production on Linux; independent C++20 scientific and CUDA/ROCm backends where justified. Python is a reference, notebook/CLI interface or framework-specific adapter, not the sole production engine. PyO3 binds Rust and pybind11 binds C++; common versioned data contracts, parallel CPU and distributed Slurm/HTCondor task design are required from the start. No unconditional CUDA dependency or silent backend fallback.

Retain framework-specific training and scientific notebooks in Python; consume native Rust/C++ LISA observation, covariance and feature kernels for production. Do not treat historical T=0 approximations as moving-arm truth.

## Versioning

- Independent semantic-versioned releases.
- Version constraints and schema compatibility tests before adding runtime dependencies.
- Native bindings are optional until their platform builds and numerical checks pass.
- No circular dependency between implementation packages.

## Mixed-background experiment dependencies

The scikit-learn experiment consumes detector-independent GW-Cosmology, GW-Sources and optional DWDs physical models, LISA-Noise and LISA-TDI response references, LISA-Cosmology projection interfaces, and GW-ML-DL evaluation contracts. Dependency revisions are pinned in requirements-experiment.txt. Reference predictive draws can be loaded as externally supplied artifacts using common parameter and data conventions; the learning package does not depend on a classical estimator.


## Shared physical constants

Consume [GW-Constants](https://github.com/guillaumeboileaupro/GW-Constants) at a pinned compatible catalog version when physical or detector reference values are needed. Do not introduce local duplicates. Keep explicit model parameters, actual orbits, and historical reproduction fixtures distinct from the universal catalog.
