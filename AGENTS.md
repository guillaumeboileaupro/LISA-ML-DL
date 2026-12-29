# LISA-ML-DL - Development guide

## Scope

Public machine learning and deep learning experiments for LISA gravitational-wave science.

## Ownership and interface boundaries

Own LISA-specific learning experiments, with shared data contracts and evaluation metrics in GW-ML-DL. Keep physical simulations independently usable and framework implementations separate.

## Working on this repository

- Keep domain responsibilities and interface contracts explicit.
- Maintain documented units, parameter conventions, error handling and validation fixtures.
- Add tests for changed behavior and boundary conditions.
- For numerical changes, record reference comparisons and tolerances.
- For optimization changes, compare elapsed time, peak memory and numerical agreement.
- Keep dependency releases and contracts compatible with their documented versions.

## Development sequence

1. Select a task and checkpoint in [TODO.md](TODO.md); read its acceptance criteria in [DEV_PLAN.md](DEV_PLAN.md).
2. Define input/output contracts, units, supported domain, failure states and the smallest independent fixture before implementing behavior.
3. Keep optional backends independently installable. Compare scientifically meaningful outputs using an independently justified tolerance; record runtime and peak memory for performance changes.
4. Extend tests for normal, boundary and invalid cases. Distinguish contract fixtures from physical reference results. Update the matching task only when evidence exists.

## Domain priorities

- LML-02.1: Estimate instrumental noise and correlations.
- LML-03.1: Learn TDI representations.
- LML-04.1: Detect and characterize DWD and compact-binary signals.
- LML-05.1: Compare astrophysical and cosmological SGWB separation models.
- LML-05.2: Compare conditional distributions on common SGWB datasets.
- LML-05.3: Extend mixed-background experiments.
- LML-06.1: Study EMRI resolution and subtraction.
- LML-07.1: Develop directional and map-learning experiments.
- LML-08.1: Benchmark inference across model families.

## Scientific input acceptance

Use the [data qualification requirements](docs/DATA_QUALIFICATION.md) before scientific model training. Numerical fixtures must remain explicitly identified and opt-in; verified file identity and finite samples do not imply physical calibration or independent realizations. Keep scientific checkpoints open until the reference comparisons pass.

## Checks

```bash
python3 scripts/check_specification.py
.venv/bin/python -m unittest discover -s tests -v
```

See [requirements](SPECIFICATIONS.md), [architecture](ARCHITECTURE.md) and [validation](docs/VALIDATION.md).

## Native production and shared constants (architecture decision 2026-12-27)

Rust-first production on Linux; independent C++20 scientific and CUDA/ROCm backends where justified. Python is a reference, notebook/CLI interface or framework-specific adapter, not the sole production engine. PyO3 binds Rust and pybind11 binds C++; common versioned data contracts, parallel CPU and distributed Slurm/HTCondor task design are required from the start. No unconditional CUDA dependency or silent backend fallback.

Retain framework-specific training and scientific notebooks in Python; consume native Rust/C++ LISA observation, covariance and feature kernels for production. Do not treat historical T=0 approximations as moving-arm truth.

Use a pinned GW-Constants catalog for production physical literals; do not replace independent reference tests, versioned historical inputs or adjustable model parameters. New numerical production work must include a native path and independent equivalence, resource and deployment checks. Existing Python implementations remain references until corresponding native gates pass.
