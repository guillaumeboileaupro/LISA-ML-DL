# LISA-ML-DL

**Data qualification:** previous experiments are numerical synthetic fixtures, not scientific validation or calibrated detector data. Scientific training is blocked until [data qualification](docs/DATA_QUALIFICATION.md) is satisfied. Synthetic training commands require explicit opt-in.

Public machine learning and deep learning experiments for LISA gravitational-wave science.

## Scope

Reproducible datasets, framework-specific models, evaluation metrics, trained-model artifacts with provenance, uncertainty diagnostics and comparative experiments.

## Development status

An executable noise-only experiment compares Ridge and a two-hidden-layer (32, 16) MLP on independent A/E/T averaged periodograms. The targets are log10 multipliers of the normalized optical and acceleration power levels.

A second executable experiment learns four noise and phase-transition parameters from synthetic mixed A/E/T spectra. It compares a joint empirical leaf-distribution forest, a two-hidden-layer point regressor and a bounded autoregressive neural histogram density, including an independently generated foreground-shift scenario.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m lisa_ml_dl.sgwb_learning --synthetic-fixture --seed 2026
```

## Technology

Rust-first production on Linux; independent C++20 scientific and CUDA/ROCm backends where justified. Python is a reference, notebook/CLI interface or framework-specific adapter, not the sole production engine. PyO3 binds Rust and pybind11 binds C++; common versioned data contracts, parallel CPU and distributed Slurm/HTCondor task design are required from the start. No unconditional CUDA dependency or silent backend fallback.

Retain framework-specific training and scientific notebooks in Python; consume native Rust/C++ LISA observation, covariance and feature kernels for production. Do not treat historical T=0 approximations as moving-arm truth.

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

## Development

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-experiment.txt -e .
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m lisa_ml_dl.noise_learning --synthetic-fixture --seed 2026
```

- [Requirements](SPECIFICATIONS.md)
- [Architecture](ARCHITECTURE.md)
- [Development plan](DEV_PLAN.md)
- [Tasks](TODO.md)
- [Validation](docs/VALIDATION.md)
- [User workflows](docs/USER_EXPERIENCE.md)
- [Notebook interface](docs/NOTEBOOK_INTERFACE.md)

## Licence

GPL-3.0-only. See [LICENSE](LICENSE).

### Masked A/E/T spectral reconstruction

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m lisa_ml_dl.masked_spectra --synthetic-fixture --seed 2026
```

The experiment estimates the latent noise PSD, not the missing random
realization. It compares a symmetry-based reference with masked Ridge and
MLP regressors decoded through the stationary equal-arm noise templates.
The output includes per-channel log-PSD errors, missing-bin errors,
noise-power parameter errors and optimizer warnings. See [validation](docs/VALIDATION.md).

### Correlated background benchmark

Run `python -m lisa_ml_dl.correlated_background --synthetic-fixture --seed 2026` after installing the pinned experiment requirements. The benchmark compares five-component covariance mixtures in A/E/T, bounded least squares, Ridge and MLP, with full complex CSD versus auto-only ablations. The independent calibration and transfer-shift tests report component recovery, noise and signal covariance errors, null-channel residuals and marginal coverage. See [validation](docs/VALIDATION.md) and [full metrics](docs/results/correlated_background_seed2026.json).

### Learned estimators against classical references

Four opt-in experiments on noise levels, TDI spectra, one Galactic binary and one EMRI-like signal:

```bash
for name in noise_calibration tdi_representation source_detection emri_learning; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m lisa_ml_dl.$name --synthetic-fixture --seed 2026
done
```

Each one prints its results and exits with status 1 if its classical reference fails a check. In short, the references stay ahead of the trained models or equal them, and learned intervals fail outside the training conditions. See [validation](docs/VALIDATION.md#learned-estimators-against-classical-references).
