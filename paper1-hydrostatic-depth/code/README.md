# Reproduction code

This directory contains the standalone Python script (`reproduce.py`) for:

**Hydrostatic depth accounts for coda-type and vessel-noise shifts in sperm whale formant patterns**  
Antoni Sacewicz (`a.sacewicz@solitontech.io`)

## Required public datasets

No new animal data are included in this archive. Download the open files directly from their original repositories:

1. **DTAG PRH .mat files (27 deployments, 10 Hz):** Jacobs et al. (2024), Mendeley Data (`https://doi.org/10.17632/msvscjgtfp.2`). Extract the 27 `.mat` files into one directory (`--prh-dir`).
2. **Dominica coda table with click IPIs:** Assayag et al. (2026), `dswp-2014-2016-retagged-maor-2025.csv` from `https://github.com/MaorAssayag/coda-sequences-relations-and-prediction` (`--maor-csv`).
3. **Vessel-noise and vowel coda table:** Diamant et al. (2026), `codasp_w_urn.csv` (`--urn-csv`).
4. **Focal formant metadata:** Beguš et al. (2025, 2026), `focal-coarticulation-metadata.csv` (`--f1-csv`).
5. **Dominica Photo-ID catalog (optional, for adult age-class check):** Konrad et al. (2018, 2019), `Konrad_Sperm_Whale_PhotoID_Dominica_2005_2016.xlsx` (`--konrad-xlsx`).
6. **Dominica dialogues table (optional, for encounter-level rubato check):** Sharma et al. (2024), `sperm-whale-dialogues.csv` (`--dialogues-csv`).

## Quick run

Install dependencies in a clean Python 3.11+ environment:

```bash
pip install -r requirements.txt
```

Run the full reproduction:

```bash
python reproduce.py \
  --prh-dir /path/to/mendeley_dtag_prh \
  --maor-csv /path/to/dswp-2014-2016-retagged-maor-2025.csv \
  --urn-csv /path/to/codasp_w_urn.csv \
  --f1-csv /path/to/focal-coarticulation-metadata.csv \
  --konrad-xlsx /path/to/Konrad_Sperm_Whale_PhotoID_Dominica_2005_2016.xlsx \
  --dialogues-csv /path/to/sperm-whale-dialogues.csv \
  --out-json reproduced_metrics.json
```

The script finishes in roughly 5 to 10 seconds on a standard desktop CPU and writes all model coefficients, cluster-robust standard errors, p-values, and depth-bin summaries to `reproduced_metrics.json`. The archived `reproduced_metrics.json` in this directory contains the exact reference output reported in the paper.
