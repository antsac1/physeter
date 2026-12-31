"""Standalone reproduction script for:
  "Hydrostatic depth accounts for coda-type and vessel-noise shifts in sperm whale formant patterns"
  Antoni Sacewicz (a.sacewicz@solitontech.io)

Reads ONLY the original public open datasets (zero internal repo dependencies, zero Rust build):
  1. Jacobs et al. (2024) Mendeley PRH .mat files (27 Dominica DTAG deployments, 10 Hz)
  2. Assayag et al. (2026) Dominica coda table (dswp-2014-2016-retagged-maor-2025.csv)
  3. Diamant et al. (2026) vessel-noise + vowel table (codasp_w_urn.csv)
  4. Beguš et al. (2025, 2026) focal formant table (focal-coarticulation-metadata.csv)
  5. Konrad et al. (2018, 2019) Dominica Photo-ID catalog (.xlsx)
  6. Sharma et al. (2024) Dominica dialogues (sperm-whale-dialogues.csv, optional)

Usage:
  python reproduce.py \
    --prh-dir /path/to/mendeley_dtag_prh \
    --maor-csv /path/to/dswp-2014-2016-retagged-maor-2025.csv \
    --urn-csv /path/to/codasp_w_urn.csv \
    --f1-csv /path/to/focal-coarticulation-metadata.csv \
    --konrad-xlsx /path/to/Konrad_Sperm_Whale_PhotoID_Dominica_2005_2016.xlsx \
    --dialogues-csv /path/to/sperm-whale-dialogues.csv \
    --out-json reproduced_metrics.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
import warnings
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import openpyxl
import pandas as pd
import polars as pl
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import io as sio
from scipy import stats

warnings.filterwarnings("ignore")


def load_prh_mat(path: Path) -> dict[str, Any]:
    """Load a 10 Hz DTAG PRH .mat file (MATLAB v5 or HDF5 v7.3)."""
    try:
        raw = sio.loadmat(str(path), squeeze_me=True, struct_as_record=False)
        mat = {k: v for k, v in raw.items() if not k.startswith("__")}
    except NotImplementedError:
        mat = {}
        with h5py.File(str(path), "r") as f:
            for k in f:
                if not k.startswith("#") and isinstance(f[k], h5py.Dataset):
                    mat[k] = np.squeeze(f[k][()])

    fs = float(np.asarray(mat.get("fs", 10.0)).ravel()[0])
    if fs <= 0:
        fs = 10.0
    depth = np.asarray(mat["p"], dtype=np.float64).ravel()
    n = len(depth)

    pitch = np.full(n, np.nan)
    if "pitch" in mat:
        arr = np.asarray(mat["pitch"], dtype=np.float64).ravel()
        if len(arr) == n:
            fin = arr[np.isfinite(arr)]
            if len(fin) > 10 and np.max(np.abs(fin)) <= 6.5:
                arr = arr * (180.0 / np.pi)
            pitch = arr

    return {"fs": fs, "depth": depth, "pitch": pitch, "n": n, "dur_s": n / fs}


def sample_prh(prh: dict[str, Any], t_sec: float) -> tuple[float, float, float] | None:
    """Return centered 2 s median depth (m), median pitch (deg), and +-5 s vertical speed dz/dt (m/s)."""
    fs = prh["fs"]
    n = prh["n"]
    idx = round(t_sec * fs)
    if idx < 0 or idx >= n:
        return None
    w1, w2 = max(0, idx - round(fs)), min(n, idx + round(fs) + 1)
    depth_m = float(np.nanmedian(prh["depth"][w1:w2]))
    pitch_deg = float(np.nanmedian(prh["pitch"][w1:w2]))
    v1, v2 = max(0, idx - round(5 * fs)), min(n - 1, idx + round(5 * fs))
    dz_dt = float((prh["depth"][v2] - prh["depth"][v1]) / max((v2 - v1) / fs, 1.0))
    return depth_m, pitch_deg, dz_dt


def build_joined_coda_table(prh_dir: Path, maor_csv: Path, urn_csv: Path, f1_csv: Path) -> pl.DataFrame:
    """Align all 27 Dominica DTAG PRH files onto Assayag (2026), Diamant (2026), and Beguš (2025, 2026)."""
    pat = re.compile(r"sw(\d{2})_(\d{3}[a-z])", re.IGNORECASE)
    by_full: dict[str, dict[str, Any]] = {}
    by_short: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for mp in sorted(prh_dir.glob("*.mat")):
        m = pat.search(mp.name)
        if not m:
            continue
        fk = f"sw{m.group(1)}_{m.group(2).lower()}"
        sk = f"sw{m.group(2).lower()}"
        prh = load_prh_mat(mp)
        by_full[fk] = prh
        by_short.setdefault(sk, []).append((fk, prh))

    if not by_full:
        raise FileNotFoundError(f"No PRH .mat files found in {prh_dir}")
    print(f"[Load] {len(by_full)} DTAG PRH files ({sum(x['dur_s'] for x in by_full.values()) / 3600:.1f} sensor-hours)")

    maor = pl.read_csv(maor_csv, infer_schema_length=10000)
    ipi_cols = [f"IPI{k}" for k in range(1, 41) if f"IPI{k}" in maor.columns]
    mat_ipi = maor.select([pl.col(c).cast(pl.Float64, strict=False) for c in ipi_cols]).to_numpy()
    ipi_mean = np.array(
        [
            float(np.mean(r[np.isfinite(r) & (r > 0.5) & (r < 15.0)]))
            if np.any(np.isfinite(r) & (r > 0.5) & (r < 15.0))
            else np.nan
            for r in mat_ipi
        ]
    )
    maor = maor.with_columns(
        pl.col("codaNUM2018").cast(pl.Int64, strict=False).alias("codanum"),
        pl.Series("ipi_mean_ms", ipi_mean),
    )

    urn_df = pl.read_csv(urn_csv, infer_schema_length=10000)
    urn_map = {int(r["codanum"]): r for r in urn_df.iter_rows(named=True) if r.get("codanum") is not None}

    f1_df = pl.read_csv(f1_csv, infer_schema_length=10000).select(["codanum", "f1pk", "f2pk"]).unique(subset=["codanum"])
    f1_map = {int(r["codanum"]): (r["f1pk"], r["f2pk"]) for r in f1_df.iter_rows(named=True) if r.get("codanum") is not None}

    rows: list[dict[str, Any]] = []
    for r in maor.iter_rows(named=True):
        tag_s = str(r["Tag"]).strip().lower()
        tsto = r["TsTo"]
        if tsto is None or not np.isfinite(float(tsto)):
            continue
        t_rel = float(tsto)
        ym = re.search(r"(201[456])", str(r["Date"]).strip())
        yr2 = ym.group(1)[-2:] if ym else None

        chosen_k, chosen_prh = None, None
        if yr2 and tag_s.startswith("sw") and len(tag_s) == 6:
            cand = f"sw{yr2}_{tag_s[2:]}"
            if cand in by_full:
                chosen_k, chosen_prh = cand, by_full[cand]
        if chosen_prh is None and tag_s in by_short:
            for fk, prh in by_short[tag_s]:
                if t_rel <= prh["dur_s"]:
                    chosen_k, chosen_prh = fk, prh
                    break
        if chosen_prh is None:
            continue

        sampled = sample_prh(chosen_prh, t_rel)
        if sampled is None:
            continue
        depth_m, pitch_deg, dz_dt = sampled

        cnum = r["codanum"]
        vs = urn_map.get(int(cnum)) if cnum is not None else None
        f1_val, f2_val = f1_map.get(int(cnum), (None, None)) if cnum is not None else (None, None)
        whale_nm = str(r["Name"] or (vs["whale"] if vs else "") or "").strip().upper()

        rows.append(
            {
                "codanum": int(cnum) if cnum is not None else None,
                "deploy_id": chosen_k,
                "t_rel_sec": t_rel,
                "whale": whale_nm,
                "idn": str(r.get("IDN") or "").strip().split(".")[0],
                "focal": bool(r["Focal"] == 1),
                "coda_type": str((vs["codatype"] if (vs and vs.get("codatype")) else None) or r.get("guy_coda_type") or "").strip(),
                "vowel_auto": str(vs["autovbycoda"]).strip().lower() if (vs and vs.get("autovbycoda")) else None,
                "vowel_hand": str(vs["handv"]).strip().lower() if (vs and vs.get("handv")) else None,
                "urn_ship_noise": int(vs["URN"]) if (vs and vs.get("URN") is not None) else None,
                "f1pk": float(f1_val) if (f1_val is not None and np.isfinite(float(f1_val))) else None,
                "f2pk": float(f2_val) if (f2_val is not None and np.isfinite(float(f2_val))) else None,
                "ipi_mean_ms": float(r["ipi_mean_ms"]) if np.isfinite(r["ipi_mean_ms"]) else None,
                "depth_m": depth_m,
                "pitch_deg": pitch_deg,
                "abs_pitch_deg": abs(pitch_deg),
                "dz_dt_m_s": dz_dt,
            }
        )

    jdf = pl.DataFrame(rows, infer_schema_length=None).with_columns(
        (pl.col("depth_m").clip(0.0, 2000.0) / 10.0 + 1.0).log().alias("log_pressure"),
        (pl.col("vowel_auto") == "i").cast(pl.Float64).alias("y_i"),
        (pl.col("coda_type") == "5R1").cast(pl.Float64).alias("is_5r1"),
        (pl.col("urn_ship_noise") == 1).cast(pl.Float64).alias("is_ship"),
    )
    print(f"[Join] Matched {len(jdf):,} codas across {jdf['deploy_id'].n_unique()} tags | Focal a/i: {jdf.filter(pl.col('focal') & pl.col('vowel_auto').is_in(['a', 'i'])).height:,} | Focal f1pk: {jdf.filter(pl.col('focal') & pl.col('f1pk').is_not_null() & (pl.col('f1pk') > 0)).height:,}")
    return jdf


def run_core_analyses(jdf: pl.DataFrame, konrad_xlsx: Path | None, dialogues_csv: Path | None) -> dict[str, Any]:
    """Reproduce all core statistical tables (Figure 1, Table 1, REML MixedLM, 5R1, switches, adult IPI, rubato)."""
    foc = jdf.filter(pl.col("focal"))
    rng = np.random.default_rng(42)

    # 1. Fine-depth Boyle curve (Figure 1A)
    ai = foc.filter(pl.col("vowel_auto").is_in(["a", "i"]))
    bins = [(0, 3), (3, 6), (6, 10), (10, 15), (15, 20), (20, 30), (30, 50), (50, 100), (100, 200), (200, 600)]
    depth_curve = []
    for lo, hi in bins:
        sub = ai.filter((pl.col("depth_m") >= lo) & (pl.col("depth_m") < hi))
        mz = float(sub["depth_m"].median())
        depth_curve.append(
            {
                "bin_m": f"{lo}-{hi}",
                "n": len(sub),
                "med_depth_m": round(mz, 1),
                "obs_i_pct": round(100.0 * float((sub["vowel_auto"] == "i").mean()), 1),
                "boyle_pred_pct": round(100.0 / (1.0 + mz / 10.0), 1),
            }
        )

    # 2. REML Mixed-Effects Models: log(f1pk) ~ log(1 + z/10) + abs_pitch + (1 | group)
    reml_results = {}
    for label, flt in [
        ("all_focal_f1pk", pl.col("f1pk").is_not_null() & (pl.col("f1pk") > 0)),
        ("strictly_a_only", pl.col("f1pk").is_not_null() & (pl.col("f1pk") > 0) & (pl.col("vowel_auto") == "a")),
        ("strictly_i_only", pl.col("f1pk").is_not_null() & (pl.col("f1pk") > 0) & (pl.col("vowel_auto") == "i")),
    ]:
        sub = foc.filter(flt & pl.col("abs_pitch_deg").is_not_null()).with_columns(pl.col("f1pk").log().alias("log_f1"))
        pdf = sub.select(["log_f1", "log_pressure", "abs_pitch_deg", "deploy_id", "whale", "depth_m", "f1pk"]).to_pandas()
        m_dep = smf.mixedlm("log_f1 ~ log_pressure + abs_pitch_deg", pdf, groups=pdf["deploy_id"]).fit(reml=True)
        pdf_w = pdf[pdf["whale"].astype(str).str.len() > 0].copy()
        m_wh = smf.mixedlm("log_f1 ~ log_pressure + abs_pitch_deg", pdf_w, groups=pdf_w["whale"]).fit(reml=True)

        u_wh = sorted(pdf_w["whale"].unique().tolist())
        b_rhos = []
        for _ in range(1000):
            ch = rng.choice(u_wh, size=len(u_wh), replace=True)
            bp = pd.concat([pdf_w[pdf_w["whale"] == w] for w in ch], ignore_index=True)
            if len(bp) > 10 and bp["depth_m"].std() > 0:
                b_rhos.append(float(stats.spearmanr(bp["depth_m"], bp["f1pk"])[0]))
        ci_w = np.quantile(b_rhos, [0.025, 0.975])

        reml_results[label] = {
            "n": len(pdf),
            "n_tags": int(pdf["deploy_id"].nunique()),
            "n_whales": len(u_wh),
            "deploy_alpha": round(float(m_dep.params["log_pressure"]), 4),
            "deploy_se": round(float(m_dep.bse["log_pressure"]), 4),
            "deploy_z": round(float(m_dep.tvalues["log_pressure"]), 2),
            "deploy_p": float(f"{m_dep.pvalues['log_pressure']:.3e}"),
            "deploy_pitch_p": round(float(m_dep.pvalues["abs_pitch_deg"]), 4),
            "whale_alpha": round(float(m_wh.params["log_pressure"]), 4),
            "whale_z": round(float(m_wh.tvalues["log_pressure"]), 2),
            "whale_p": float(f"{m_wh.pvalues['log_pressure']:.3e}"),
            "whale_bootstrap_spearman_ci95": [round(float(ci_w[0]), 3), round(float(ci_w[1]), 3)],
        }

    # Pitch-matched flat check (|pitch| <= 20 deg: 0-6 m vs 14-30 m)
    flat_f1 = foc.filter(pl.col("f1pk").is_not_null() & (pl.col("f1pk") > 0) & (pl.col("abs_pitch_deg") <= 20.0))
    f_lo = flat_f1.filter(pl.col("depth_m") <= 6.0)
    f_hi = flat_f1.filter((pl.col("depth_m") >= 14.0) & (pl.col("depth_m") <= 30.0))
    pitch_matched = {
        "flat_0_6m_n": len(f_lo),
        "flat_0_6m_med_f1_hz": round(float(f_lo["f1pk"].median()), 0),
        "flat_0_6m_i_pct": round(100.0 * float((f_lo["vowel_auto"] == "i").mean()), 1),
        "flat_14_30m_n": len(f_hi),
        "flat_14_30m_med_f1_hz": round(float(f_hi["f1pk"].median()), 0),
        "flat_14_30m_i_pct": round(100.0 * float((f_hi["vowel_auto"] == "i").mean()), 1),
        "mw_p": float(f"{stats.mannwhitneyu(f_lo['f1pk'].to_numpy(), f_hi['f1pk'].to_numpy())[1]:.3e}"),
    }

    # 3. Table 1: Cluster-Robust Binomial GLM predicting P(i-coda) before and after depth
    ai_pdf = (
        ai.filter(pl.col("urn_ship_noise").is_not_null() & pl.col("abs_pitch_deg").is_not_null())
        .select(["y_i", "is_5r1", "is_ship", "log_pressure", "abs_pitch_deg", "deploy_id", "whale"])
        .to_pandas()
    )
    table1: dict[str, Any] = {"n": len(ai_pdf), "n_tags": int(ai_pdf["deploy_id"].nunique()), "n_whales": int(ai_pdf["whale"].nunique())}
    for m_name, cols, grp_col in [
        ("without_depth_by_tag", ["is_5r1", "is_ship"], "deploy_id"),
        ("with_depth_by_tag", ["log_pressure", "is_5r1", "is_ship", "abs_pitch_deg"], "deploy_id"),
        ("with_depth_by_whale", ["log_pressure", "is_5r1", "is_ship", "abs_pitch_deg"], "whale"),
    ]:
        g = sm.GLM(ai_pdf["y_i"].astype(float), sm.add_constant(ai_pdf[cols].astype(float)), family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": ai_pdf[grp_col]}
        )
        table1[m_name] = {
            c: {"beta": round(float(g.params[c]), 3), "se": round(float(g.bse[c]), 3), "z": round(float(g.tvalues[c]), 2), "p": float(f"{g.pvalues[c]:.4g}")}
            for c in cols
        }

    # 4. 5R1 Steep-Descent Exclusivity + Within-Tag Paired Wilcoxon + Deep Ship Check
    nf_surf = jdf.filter((~pl.col("focal")) & (pl.col("depth_m") <= 10.0))
    f_surf = foc.filter(pl.col("depth_m") <= 10.0)
    f_lvl_asc = foc.filter((pl.col("depth_m") >= 50.0) & (pl.col("dz_dt_m_s") <= 0.3))
    f_desc_mid = foc.filter((pl.col("depth_m") >= 50.0) & (pl.col("depth_m") < 100.0) & (pl.col("dz_dt_m_s") > 0.3))
    f_desc_deep = foc.filter((pl.col("depth_m") >= 100.0) & (pl.col("dz_dt_m_s") > 0.3))

    excl_diffs = []
    for (_dep,), sub in foc.group_by(["deploy_id"]):
        d_sub = sub.filter((pl.col("depth_m") >= 40.0) & (pl.col("dz_dt_m_s") > 0.3))
        o_sub = sub.filter(~((pl.col("depth_m") >= 40.0) & (pl.col("dz_dt_m_s") > 0.3)))
        if len(d_sub) >= 3 and len(o_sub) >= 3:
            excl_diffs.append(float((d_sub["coda_type"] == "5R1").mean()) - float((o_sub["coda_type"] == "5R1").mean()))

    dd_ship = foc.filter((pl.col("depth_m") >= 40.0) & (pl.col("dz_dt_m_s") > 0.3) & pl.col("urn_ship_noise").is_not_null()).with_columns(pl.col("depth_m").log().alias("log_z")).to_pandas()
    g_5r1_ship = sm.GLM(dd_ship["is_5r1"], sm.add_constant(dd_ship[["is_ship", "log_z", "abs_pitch_deg", "dz_dt_m_s"]]), family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": dd_ship["deploy_id"]}
    )
    flat_sh = ai.filter((pl.col("depth_m") <= 25.0) & (pl.col("abs_pitch_deg") <= 30.0) & pl.col("urn_ship_noise").is_not_null())
    q_fl = flat_sh.filter(pl.col("urn_ship_noise") == 0)
    s_fl = flat_sh.filter(pl.col("urn_ship_noise") == 1)
    p_flat_ship = float(stats.fisher_exact([[int((s_fl["vowel_auto"] == "i").sum()), len(s_fl) - int((s_fl["vowel_auto"] == "i").sum())], [int((q_fl["vowel_auto"] == "i").sum()), len(q_fl) - int((q_fl["vowel_auto"] == "i").sum())]])[1])

    dive_5r1 = {
        "surface_0_10m_focal_pct": round(100.0 * float((f_surf["coda_type"] == "5R1").mean()), 2),
        "surface_0_10m_focal_n": len(f_surf),
        "surface_0_10m_nonfocal_pct": round(100.0 * float((nf_surf["coda_type"] == "5R1").mean()), 2),
        "surface_0_10m_nonfocal_n": len(nf_surf),
        "deep_ge50m_level_ascent_pct": round(100.0 * float((f_lvl_asc["coda_type"] == "5R1").mean()), 2),
        "deep_ge50m_level_ascent_n": len(f_lvl_asc),
        "desc_50_100m_pct": round(100.0 * float((f_desc_mid["coda_type"] == "5R1").mean()), 1),
        "desc_50_100m_n": len(f_desc_mid),
        "desc_ge100m_pct": round(100.0 * float((f_desc_deep["coda_type"] == "5R1").mean()), 1),
        "desc_ge100m_n": len(f_desc_deep),
        "within_tag_n": len(excl_diffs),
        "within_tag_up": sum(d > 0 for d in excl_diffs),
        "within_tag_med_delta_pp": round(100.0 * float(np.median(excl_diffs)), 1),
        "within_tag_wilcoxon_p": round(float(stats.wilcoxon(excl_diffs)[1]), 5),
        "flat_shallow_0_25m_quiet_i_pct": round(100.0 * float((q_fl["vowel_auto"] == "i").mean()), 1),
        "flat_shallow_0_25m_ship_i_pct": round(100.0 * float((s_fl["vowel_auto"] == "i").mean()), 1),
        "flat_shallow_0_25m_ship_p": round(p_flat_ship, 4),
        "deep_desc_5r1_ship_cluster_p": round(float(g_5r1_ship.pvalues["is_ship"]), 4),
    }

    # 5. Constant-depth (0 to 10 m, |dz| < 2 m) voluntary a/i switching
    sh_ai = ai.filter(pl.col("depth_m") <= 10.0).sort(["deploy_id", "t_rel_sec"])
    sw_rows = []
    for (dep,), sub in sh_ai.group_by(["deploy_id"], maintain_order=True):
        ts, zs, vs = sub["t_rel_sec"].to_numpy(), sub["depth_m"].to_numpy(), sub["vowel_auto"].to_numpy()
        for k in range(1, len(sub)):
            dt_s = ts[k] - ts[k - 1]
            if 0.3 <= dt_s <= 60.0 and abs(zs[k] - zs[k - 1]) < 2.0:
                sw_rows.append({"deploy_id": str(dep), "log_dt": float(np.log1p(dt_s)), "dt_s": float(dt_s), "is_switch": 1.0 if vs[k] != vs[k - 1] else 0.0})
    sw_pdf = pd.DataFrame(sw_rows)
    g_sw = sm.GLM(sw_pdf["is_switch"], sm.add_constant(sw_pdf[["log_dt"]]), family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": sw_pdf["deploy_id"]}
    )
    const_depth_switch = {
        "n_pairs": len(sw_pdf),
        "n_switches": int(sw_pdf["is_switch"].sum()),
        "n_tags": int(sw_pdf["deploy_id"].nunique()),
        "med_switch_pause_s": round(float(sw_pdf[sw_pdf["is_switch"] == 1]["dt_s"].median()), 2),
        "med_repeat_pause_s": round(float(sw_pdf[sw_pdf["is_switch"] == 0]["dt_s"].median()), 2),
        "cluster_beta": round(float(g_sw.params["log_dt"]), 3),
        "cluster_z": round(float(g_sw.tvalues["log_dt"]), 2),
        "cluster_p": float(f"{g_sw.pvalues['log_dt']:.3e}"),
    }

    # 6. Adult surface IPI vs 1+1+3 adherence (with Konrad Photo-ID verification)
    adult_ipi: dict[str, Any] = {}
    if konrad_xlsx is not None and konrad_xlsx.exists():
        w_ipi = foc.filter(pl.col("whale").is_not_null() & (~pl.col("whale").is_in(["", "UNID"]))).group_by("whale").agg([pl.col("ipi_mean_ms").drop_nulls().median().alias("ipi"), pl.col("idn").drop_nulls().mode().first().alias("idn")])
        g_s = foc.filter((pl.col("depth_m") <= 25.0) & pl.col("whale").is_not_null() & (~pl.col("whale").is_in(["", "UNID"]))).group_by("whale").agg([pl.len().alias("n_surf"), (pl.col("coda_type") == "1+1+3").mean().alias("r113")]).join(w_ipi, on="whale").filter((pl.col("n_surf") >= 10) & pl.col("ipi").is_not_null()).sort("ipi")
        target_idns = {str(x) for x in g_s["idn"].to_list()}
        wb = openpyxl.load_workbook(str(konrad_xlsx), read_only=True)
        ws = wb["Pix"]
        idn_cls: dict[str, list[str]] = {}
        hdr = None
        for row in ws.iter_rows(values_only=True):
            if hdr is None:
                hdr = [str(c) for c in row]
                i_idn, i_cls, i_yr = hdr.index("IDN"), hdr.index("Class"), hdr.index("Year")
                continue
            sid = str(row[i_idn]).strip().split(".")[0]
            if sid in target_idns and row[i_yr] is not None and 2014 <= int(row[i_yr]) <= 2016:
                idn_cls.setdefault(sid, []).append(str(row[i_cls] or "").strip().upper())
        r_ipi, p_ipi = stats.spearmanr(g_s["ipi"].to_numpy(), g_s["r113"].to_numpy())
        wh_list = [
            {
                "whale": row["whale"],
                "ipi_ms": round(float(row["ipi"]), 3),
                "n_surf": int(row["n_surf"]),
                "rate_113_pct": round(100.0 * float(row["r113"]), 1),
                "class_2014_2016": max(set(idn_cls.get(row["idn"], ["?"])), key=idn_cls.get(row["idn"], ["?"]).count),
            }
            for row in g_s.iter_rows(named=True)
        ]
        adult_ipi = {"n_whales": len(wh_list), "spearman_rho": round(float(r_ipi), 3), "p": round(float(p_ipi), 4), "whales": wh_list}

    # 7. Encounter-level rubato check (Sharma et al. 2024 dialogues CSV, optional)
    rubato_res: dict[str, Any] = {}
    if dialogues_csv is not None and dialogues_csv.exists():
        dlg = pl.read_csv(dialogues_csv, infer_schema_length=10000)
        enc_slp_r, enc_slp_n = [], []
        for (_rid,), sub in dlg.group_by(["REC"], maintain_order=True):
            if sub["Whale"].n_unique() < 2 or len(sub) < 20:
                continue
            s = sub.sort("TsTo")

            def _delta_rho(df_in: pl.DataFrame) -> float | None:
                ts = df_in["TsTo"].to_numpy().astype(float)
                wh = df_in["Whale"].to_numpy()
                dur = df_in["Duration"].to_numpy().astype(float)
                own_d = np.full(len(df_in), np.nan)
                last_w: dict[Any, float] = {}
                for i in range(len(df_in)):
                    if wh[i] in last_w:
                        own_d[i] = dur[i] - last_w[wh[i]]
                    last_w[wh[i]] = dur[i]
                a, b = [], []
                for i in range(1, len(df_in)):
                    if wh[i] != wh[i - 1] and 0.0 <= ts[i] - ts[i - 1] <= 10.0 and np.isfinite(own_d[i - 1]) and np.isfinite(own_d[i]):
                        a.append(own_d[i - 1])
                        b.append(own_d[i])
                return float(stats.spearmanr(a, b)[0]) if len(a) >= 8 else None

            rr = _delta_rho(s)
            if rr is None or not np.isfinite(rr):
                continue
            whs = sorted(s["Whale"].unique().to_list())
            ns = []
            for _ in range(20):
                sh = {whs[0]: 0.0}
                for w in whs[1:]:
                    mag = float(rng.uniform(7.13, 34.87))
                    sh[w] = mag if rng.random() > 0.5 else -mag
                sn = s.with_columns((pl.col("TsTo") + pl.Series([sh[w] for w in s["Whale"].to_list()])).alias("TsTo")).sort("TsTo")
                nr = _delta_rho(sn)
                if nr is not None and np.isfinite(nr):
                    ns.append(nr)
            if ns:
                enc_slp_r.append(rr)
                enc_slp_n.append(float(np.mean(ns)))
        if len(enc_slp_r) >= 10:
            diff = np.array(enc_slp_r) - np.array(enc_slp_n)
            rubato_res = {
                "n_encounters": len(diff),
                "real_mean_rho": round(float(np.mean(enc_slp_r)), 4),
                "null20x_mean_rho": round(float(np.mean(enc_slp_n)), 4),
                "wilcoxon_p": round(float(stats.wilcoxon(diff)[1]), 4),
            }

    return {
        "fine_depth_boyle_curve": depth_curve,
        "reml_mixedlm_f1pk": reml_results,
        "pitch_matched_flat_check": pitch_matched,
        "table1_cluster_glm_pi": table1,
        "dive_phase_5r1_and_ship": dive_5r1,
        "constant_depth_voluntary_switch": const_depth_switch,
        "adult_surface_ipi_vs_113": adult_ipi,
        "encounter_level_sharma_rubato": rubato_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone reproduction of Dominica sperm whale hydrostatic depth results.")
    default_raw = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
    parser.add_argument("--prh-dir", type=Path, default=default_raw / "v2" / "mendeley_dtag_prh", help="Directory with 27 Jacobs et al. (2024) DTAG PRH .mat files.")
    parser.add_argument("--maor-csv", type=Path, default=default_raw / "v2" / "maor2025" / "dswp-2014-2016-retagged-maor-2025.csv", help="Assayag et al. (2026) Dominica coda CSV.")
    parser.add_argument("--urn-csv", type=Path, default=default_raw / "ceti_ship_noise" / "codasp_w_urn.csv", help="Diamant et al. (2026) codasp_w_urn.csv.")
    parser.add_argument("--f1-csv", type=Path, default=default_raw / "ceti_vowels" / "focal-coarticulation-metadata.csv", help="Beguš et al. (2025, 2026) focal-coarticulation-metadata.csv.")
    parser.add_argument("--konrad-xlsx", type=Path, default=default_raw / "v2" / "konrad_photoid_2005_2016" / "Konrad_Sperm_Whale_PhotoID_Dominica_2005_2016.xlsx", help="Konrad Photo-ID Excel catalog.")
    parser.add_argument("--dialogues-csv", type=Path, default=default_raw / "sharma2024" / "sperm-whale-dialogues.csv", help="Sharma et al. (2024) sperm-whale-dialogues.csv.")
    parser.add_argument("--out-json", type=Path, default=Path(__file__).resolve().parent / "reproduced_metrics.json", help="Output JSON path.")
    args = parser.parse_args()

    t0 = time.time()
    jdf = build_joined_coda_table(args.prh_dir, args.maor_csv, args.urn_csv, args.f1_csv)
    res = run_core_analyses(jdf, args.konrad_xlsx, args.dialogues_csv)
    res["elapsed_sec"] = round(time.time() - t0, 2)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")

    # Crisp verification summary
    r_all = res["reml_mixedlm_f1pk"]["all_focal_f1pk"]
    r_a = res["reml_mixedlm_f1pk"]["strictly_a_only"]
    t1_nv = res["table1_cluster_glm_pi"]["without_depth_by_tag"]
    t1_wd = res["table1_cluster_glm_pi"]["with_depth_by_tag"]
    d5 = res["dive_phase_5r1_and_ship"]
    sw = res["constant_depth_voluntary_switch"]
    print("\n=== REPRODUCTION SUMMARY ===")
    print(f"  REML MixedLM all focal (n={r_all['n']}):   alpha={r_all['deploy_alpha']:+.4f}, z={r_all['deploy_z']:+.2f}, p={r_all['deploy_p']:.2e}")
    print(f"  REML MixedLM strictly a (n={r_a['n']}):   alpha={r_a['deploy_alpha']:+.4f}, z={r_a['deploy_z']:+.2f}, p={r_a['deploy_p']:.2e}")
    print(f"  Table 1 without depth:              is_5R1 p={t1_nv['is_5r1']['p']} | is_ship p={t1_nv['is_ship']['p']}")
    print(f"  Table 1 with log(1+z/10) + pitch:   log_p beta={t1_wd['log_pressure']['beta']}, p={t1_wd['log_pressure']['p']} | is_5R1 p={t1_wd['is_5r1']['p']} | is_ship p={t1_wd['is_ship']['p']}")
    print(f"  5R1 dive exclusivity:               0-10m focal={d5['surface_0_10m_focal_pct']}% | >=100m desc={d5['desc_ge100m_pct']}% | within-tag Wilcoxon p={d5['within_tag_wilcoxon_p']}")
    print(f"  Constant-depth 0-10m |dz|<2m switch: {sw['med_switch_pause_s']}s vs {sw['med_repeat_pause_s']}s | Cluster-GLM z={sw['cluster_z']:+.2f}, p={sw['cluster_p']:.2e}")
    if res["adult_surface_ipi_vs_113"]:
        ip = res["adult_surface_ipi_vs_113"]
        print(f"  Adult surface IPI vs 1+1+3 (n={ip['n_whales']}):   rho={ip['spearman_rho']:+.3f}, p={ip['p']}")
    if res["encounter_level_sharma_rubato"]:
        rb = res["encounter_level_sharma_rubato"]
        print(f"  Encounter-level Sharma rubato (n={rb['n_encounters']}): real={rb['real_mean_rho']:+.4f} vs null={rb['null20x_mean_rho']:+.4f}, p={rb['wilcoxon_p']}")
    print(f"\nSaved verified metrics to {args.out_json} in {res['elapsed_sec']:.1f}s.")


if __name__ == "__main__":
    main()
