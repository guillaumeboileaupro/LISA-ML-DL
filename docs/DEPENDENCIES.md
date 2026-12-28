# Dependency contracts

| Repository | Integration role |
| --- | --- |
| [GW-Core](https://github.com/guillaumeboileaupro/GW-Core) | Spectral integration (schema 1) |
| [GW-ML-DL](https://github.com/guillaumeboileaupro/GW-ML-DL) | Shared covariance experiment and calibration |
| [LISA-Noise](https://github.com/guillaumeboileaupro/LISA-Noise) | Complex optical link CSD and noise references |
| [LISA-TDI](https://github.com/guillaumeboileaupro/LISA-TDI) | Static optical Michelson and AET covariance |
| [LISA-Source](https://github.com/guillaumeboileaupro/LISA-Source) | Planned required integration dependency |
| [LISA-Cosmology](https://github.com/guillaumeboileaupro/LISA-Cosmology) | Planned required integration dependency |
| [DWDs](https://github.com/guillaumeboileaupro/DWDs) | Optional adapter or integration |
| [EMRIs](https://github.com/guillaumeboileaupro/EMRIs) | Optional adapter or integration |
| [CATpyLISA](https://github.com/guillaumeboileaupro/CATpyLISA) | Optional adapter or integration |
| [GW-Compute](https://github.com/guillaumeboileaupro/GW-Compute) | Optional adapter or integration |
| [GW-Rust](https://github.com/guillaumeboileaupro/GW-Rust) | Optional adapter or integration |
| [GW-CPP](https://github.com/guillaumeboileaupro/GW-CPP) | Optional adapter or integration |

Each integration records the compatible release and shared schema version in its manifest. Package dependency constraints are added only after the referenced artifacts and their interfaces are available. Optional GPU, scheduler, model and framework adapters do not prevent basic independent installation.

The experiment dependency revisions and tested numerical backend versions are pinned in [requirements-experiment.txt](../requirements-experiment.txt). Install only for the scikit-learn experiment; future framework adapters are separate.

The mixed-background benchmark also consumes the pinned GW-Cosmology, GW-Sources, DWDs and LISA-Cosmology revisions. It shares the public simulator inputs and metrics, not statistical inference implementations.
