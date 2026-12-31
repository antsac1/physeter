# Paper 2 reproduction code

Author: Antoni Sacewicz (`a.sacewicz@solitontech.io`)

## Contents

- `rust-diarizer/`: Standalone Rust crate (`physeter-dsp`) that streams six-channel 500 kHz towed-array FLAC files (decimated 5x to 100 kHz) and extracts dual-subarray TDOA bearings, 24 to 38 m long-baseline lags, interior local-maximum IPIs, ambient-subtracted spectral beam tilt, and a 1 Hz soundscape ribbon.
- `reproduce_7a.py`: Downloads all five public global coda archives (Hersh 2022 Pacific, Hersh 2026 Mediterranean, Vachon 2022 Caribbean-Atlantic, Bermant 2019 `ETP.xlsx`, Assayag 2026 Dominica) and reproduces Experiment 7A (`v7a_metrics.json`). Runs on a standard CPU in ~10 to 20 min.
- `reproduce_7b_stream.py`: Streams and discards all 4,541 six-channel 500 kHz FLAC files (800.22 GB) from NOAA DCLDE 2022 (`gs://noaa-passive-bioacoustic/dclde/2022/`), joins 2017 NOAA MarineCadastre AIS tracks, and writes compact click and 1 Hz ribbon Parquets. Requires ~8 GB temporary disk and fast bandwidth (~26 min on 32 vCPUs at 515 MB/s).
- `reproduce_7b_hardened.py`: Runs the Pure-SW off-axis audit (bearing >= 22 deg, f1 <= 14.5 kHz, centroid <= 19.0 kHz), Unix-second AIS join (446 vessels, 8,340 bins), +/-3 min core cycles, and encounter-interior world-model checks (`v7b_hardened_metrics.json`).
- `verified_metrics/`: Exact JSON outputs reported in the manuscript.

## Quick start

```bash
# Build and test the standalone Rust six-channel processor
cd rust-diarizer
cargo test --release
cargo build --release
cd ..

# Run Experiment 7A on CPU
pip install -r requirements.txt
python reproduce_7a.py
```
