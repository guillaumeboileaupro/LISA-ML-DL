# Scientific data qualification before training

The previous experiments deliberately use invented low-dimensional covariance mixtures and amplitude ranges; they are retained only as numerical estimator stress fixtures. Neither their error metrics nor their random splits qualify detectors, sources or physical population transfer.

## Data sources by scientific task

- Correlated noise: [LISA-Noise reference acquisition and model](https://github.com/guillaumeboileaupro/LISA-Noise/blob/main/docs/DATA_QUALIFICATION.md), measured LPF witnesses, distinct from extrapolated LISA acceleration noise. External noise-only reference: [noise-4a](https://doi.org/10.5281/zenodo.15698080), TDI-2 constant arms.
- DWD foreground and MBHB separation: [LDC Sangria](https://doi.org/10.5281/zenodo.7132178), with labelled training data and a blind challenge. It contains Galactic binaries, verification binaries and MBHBs, not a primordial SGWB label. [Spritz](https://doi.org/10.5281/zenodo.7436568) adds instrumental artifacts; do not assume independence from Sangria source populations.
- EMRI/SOBHB: [LDC Yorsh](https://lisa-ldc.in2p3.fr/challenge1b); qualify the actual challenge version and waveform conventions, not a smooth surrogate.
- SGWB reference inference: [BOSS P-spline paper inputs](https://doi.org/10.5281/zenodo.21995299), with independently published simulation inputs and analysis. Inspect provenance and observable, no automatic equivalence to LDC datasets. The historical LPF study uses Omega_astro(3 mHz)=4.4e-12, spectral index 2/3, and flat cosmological Omega from 1e-14 to 1e-8 over four years. This is a separate historical experiment, not a universal prior.

## Acceptance gate

Pin archive/version and checksum; establish licence and physical provenance. Verify units and calibration, cadence and gaps, detector observable and TDI generation, coordinate/time conventions, one-sided PSD/CSD, signal response, component populations and spectral support. Reproduce independent reference spectra and report residuals with justified tolerances. Assess identifiability and realistic signal-to-noise before selecting architectures. Split by independent detector/noise realization, astrophysical universe and campaign; overlapping windows and shared source catalogues cannot be treated as independent. Keep blind labels isolated. No training on unqualified input, no automatic synthetic fallback. Explicit numerical fixture mode is not scientific training.

**Status: BLOCKED.** The source metadata and reference operators exist; actual input files, reference comparisons and independence checks have not been qualified.

The historical Python evaluation entry points now require the explicit keyword `synthetic_fixture=True` as well as the CLI opt-in. Default scientific evaluation does not run unqualified numerical mixtures.

LISA official noise-4a data have been fully checked for finite samples, uniform timestamps and one-sided empirical CSD. The [reference record](https://github.com/guillaumeboileaupro/LISA-Noise/blob/main/docs/results/noise-4a_reference.json) is a single TDI-2 noise-only realization in carrier frequency Hz; independent physical model residuals and signal datasets remain open.
