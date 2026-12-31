# Physeter

Open preprints, verification scripts, and a standalone six-channel Rust audio processor for sperm whale (*Physeter macrocephalus*) bioacoustics.

Author: Antoni Sacewicz (`a.sacewicz@solitontech.io`)

## Preprints

This repository holds the manuscripts, figures, and reproduction code for two separate Zenodo preprints.

### 1. Hydrostatic depth and Dominica coda formants (`paper1-hydrostatic-depth/`)

- Paper: [`paper1-hydrostatic-depth/hydrostatic_depth_sperm_whale_codas.pdf`](paper1-hydrostatic-depth/hydrostatic_depth_sperm_whale_codas.pdf)
- Code: [`paper1-hydrostatic-depth/code/`](paper1-hydrostatic-depth/code/) (`reproduce.py`, `reproduced_metrics.json`)

Aligning 27 Dominica 10 Hz DTAG deployments with 1,097 focal coda formants shows that first-formant peak frequency tracks nonlinear Boyle's-law hydrostatic pressure `log(1 + z/10)` in REML mixed-effects models (`z = +24.62`, `p = 8.7e-134`; inside `a`-codas alone `z = +15.26`, `p = 1.5e-52`), while pitch is non-significant (`p = 0.20`). Direct-pulse 2.7 ms `p0` crops across 5,483 on-body clicks rule out surface-echo comb filtering (`rho = +0.794`). In deployment-clustered logistic models (`n = 1,074`, 21 tags), adding `log(1 + z/10)` (`p = 0.0023`) moves both `5R1` (`p = 0.0031` to `0.658`) and vessel noise (`p = 0.203` to `0.492`) to null. At constant shallow depth (`0 to 10 m`, `|Delta z| < 2 m`), whales still switch `a <-> i` across longer pauses (`8.89 s` vs. `4.28 s`, `z = +4.29`, `p = 1.75e-5`).

### 2. Three-ocean coda dynamics and 800 GB six-channel unmixing (`paper2-three-ocean-unmixing/`)

- Paper: [`paper2-three-ocean-unmixing/equilibrium_coordination_sperm_whale_oceans.pdf`](paper2-three-ocean-unmixing/equilibrium_coordination_sperm_whale_oceans.pdf)
- Code: [`paper2-three-ocean-unmixing/code/`](paper2-three-ocean-unmixing/code/) (`rust-diarizer/`, `reproduce_7a.py`, `reproduce_7b_stream.py`, `reproduce_7b_hardened.py`, `verified_metrics/`)

Across 47,451 order-preserved codas from nine cultural groups in three oceans plus 19,398 timestamped codas, no group breaks detailed balance (`0/9`, `q = 0.54 to 0.96`; forward-minus-backward switch AUC `= -0.004`), excess mutual information above encounter drift drops to `0.00 bits` by lag 20 to 100, and blind Gromov-Wasserstein alignment finds no cross-ocean discrete dictionary (`0/15` pairs, `p = 0.307`). Continuous rhythm-dynamics models still transfer zero-shot across oceans for all nine groups (Pacific to Caribbean switch AUC `= 0.709`, `+0.288 R^2` over AR(1)) on a shared 3 to 4 s burst clock. Streaming 800.2 GB of six-channel 500 kHz NOAA DCLDE 2022 audio (4,541 files, 74.2 hours, 0 errors at 515 MB/s) in Rust locks dual-subarray bearings at `r = 0.9923`, tracks visual pod size at `rho = +0.9057`, separates hunting sonar (`-4.57 dB`) and prey buzzes (`-3.89 dB`) from omnidirectional codas (`-14.02 dB`), and eliminates five wild-ocean artifacts.

## Reproduction

All raw audio and public tables come directly from their upstream archives (listed in each paper).

```bash
# Paper 1 (runs locally in ~10 s once public CSV/MAT inputs are downloaded)
cd paper1-hydrostatic-depth/code
pip install -r requirements.txt
python reproduce.py --help

# Paper 2: build and test the standalone 6-channel Rust acoustic processor
cd paper2-three-ocean-unmixing/code/rust-diarizer
cargo test --release
cargo build --release

# Paper 2: three-ocean analysis (downloads public archives automatically)
cd ..
pip install -r requirements.txt
python reproduce_7a.py
```

## License

MIT ([`LICENSE`](LICENSE)).
