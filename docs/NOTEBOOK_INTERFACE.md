# Notebook interface

This page lists the LISA-ML-DL interfaces that scientific notebooks can use, the evidence available for them and what remains unqualified. Notebooks call these functions; they do not reimplement them.

**Scientific training is blocked.** No data set has passed [data qualification](DATA_QUALIFICATION.md). Everything below is a numerical fixture with assumed component shapes, couplings and amplitudes.

## Installation

LISA-ML-DL has no published release. Pin a full commit SHA and record it with the notebook output:

```bash
git clone https://github.com/guillaumeboileaupro/LISA-ML-DL.git && cd LISA-ML-DL
git checkout <commit>
python -m pip install -r requirements-experiment.txt .
```

Python 3.11 or later is required. `requirements-experiment.txt` pins every detector and source package to a commit.

## Reproducible evidence

```bash
python -m lisa_ml_dl.separation_evidence results/lisa-ml-dl --seed 20270101
```

The command creates a new directory, prints the evidence and exits with status 1 if a check fails. It needs no network and about one second. **It trains no model.** It evaluates a linear least-squares baseline on averaged complex CSDs of five components in the channels A, E, T.

| File | Content |
| --- | --- |
| `evidence.json` | Configuration, seed, software versions, training status, check values with limits, baseline metrics, file digests; schema `lisa-ml-dl/separation-evidence/1` |
| `split.json` | GW-ML-DL split manifest: 128 training, 64 validation (calibration) and 256 test samples, one independent realization each |
| `separation.npz` | `nominal_basis`, `shifted_basis` (component, frequency, channel, channel); true coefficients of each case; `test_measured`, `shift_measured` CSDs; `estimate_<features>_<case>` |

CSDs are dimensionless: they are divided by the nominal total ASD of each channel. Coefficients multiply the nominal component powers and are uniform in [0.25, 2.5].

| Case | Data | Model used by the baseline |
| --- | --- | --- |
| `test` | Nominal couplings | Nominal |
| `shift_matched` | Changed shared optical fractions and delays | The same changed couplings |
| `shift_misspecified` | Changed shared optical fractions and delays | Nominal, therefore wrong |

Each case is evaluated with `full` features (auto and complex cross spectra) and `diagonal` features (auto spectra only).

| Check | Limit | Meaning |
| --- | --- | --- |
| Measured CSD | 5 standard errors | Simulated CSDs, whitened by their own truth, average to the identity |
| Exact recovery | 1e-9 | The baseline recovers the coefficients from exact CSDs |
| Bias, `test` and `shift_matched` | 5 standard errors | The baseline is unbiased when its model is right |
| Coverage | 5 standard errors | 90% split-conformal intervals have the stated coverage on independent nominal data |

`measurements` reports bias, RMSE and coverage for every component and case. The misspecified case is a measurement, not a check: its bias is large by design.

Repeated runs in the same environment give identical files. Other NumPy or CPU versions can change the last digits, so compare values with tolerances and digests only within one environment.

### How to read the baseline

The five LISA component shapes are nearly degenerate: the condition number of the full design is about 620. With 48 averages the astrophysical coefficient has an RMSE near 26, while its allowed range is 2.25 wide. **It is not measurable in this fixture**, and a calibrated interval is then only a very wide interval. A bounded or trained model can show a small error there by returning values near the prior mean; compare it with a constant prediction before reading it as recovery.

Cross spectra help with the optical noise: with the right model, the RMSE of the correlated optical term is about half of the auto-only value. With a wrong coupling the full estimate is strongly biased, and its 90% intervals for the two optical terms cover only about 10%.

### Optional training fixture

```bash
python -m lisa_ml_dl.separation_evidence results/lisa-ml-dl-trained --synthetic-fixture
```

This also trains the existing ridge and neural-network models on the same split and writes `trained_fixture.json`. It is off by default and in CI. Its scores have no acceptance limit and must be presented as numerical development, never as detector performance.

## Supported interfaces

| Interface | Result |
| --- | --- |
| `correlated_background.mixture(shifted=)` | Nominal or shifted component CSDs |
| `correlated_background.evaluate(seed, counts, averages, synthetic_fixture=True)` | Bounded least squares, ridge and neural network on full and diagonal features, with calibration and shift metrics |
| `noise_learning.evaluate`, `sgwb_learning.evaluate`, `masked_spectra.evaluate` | Noise-level, background and masked-spectrum fixtures; same opt-in |
| `noise_calibration.evaluate`, `tdi_representation.evaluate`, `source_detection.evaluate`, `emri_learning.evaluate` | Trained models against a classical reference, with reference checks ([validation](VALIDATION.md#learned-estimators-against-classical-references)); same opt-in |
| `noise_calibration.maximum_likelihood`, `source_detection.maximize`, `emri_learning.comb_search` | The references alone; they train nothing and need no opt-in |
| `gw_ml_dl.splits.SplitManifest` | Group-aware split; rejects a realization, catalogue or universe shared between partitions |

Every `evaluate` function raises `ValueError` unless `synthetic_fixture=True` is given, and every command line requires `--synthetic-fixture`. There is no automatic fallback to synthetic data.

## Qualification status and blockers

The evidence level is **numerical fixture**. All content is generated under GPL-3.0-only; no external or private data are used.

| Open item | Consequence for notebooks |
| --- | --- |
| Data qualification gate | No LISA data challenge, Pathfinder or reference archive is qualified for training |
| LML-06, LML-06.1, EMRI recovery | `emri_learning` uses a comb of harmonics, not an EMRI waveform. The EMRIs repository has no qualified waveform or population, so EMRI recovery cannot start |
| LML-05.4, physical background separation | Needs a broadband response and qualified binary and EMRI populations |
| LML-02.1, LML-03.2, moving arms | The mixture uses equal static arms and an approximate response with a signal-free T channel |
| LML-10, release | No model card or trained model is published; pin commits |
