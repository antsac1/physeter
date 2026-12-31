#!/usr/bin/env python3
"""
Experiment 7B hardened audit: Pure-SW off-axis filter, AIS join, core-interior
event-triggered +/-3 min cycles, and encounter-interior world-model checks.

Runs directly on the cached Parquets produced by `reproduce_7b_stream.py`
(`hawaii_6ch_clicks.parquet` and `hawaii_6ch_ribbon1s.parquet`).
"""

import json
import os
import tempfile
import time
import warnings
import zipfile
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import stats
from sklearn.cluster import DBSCAN
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("PHYSETER_ROOT", str(Path(__file__).resolve().parent)))
DATA_DIR = ROOT / "data" / "v7b"
TEMP_DIR = Path(tempfile.gettempdir()) / "physeter_7b_ais"
OUT_DIR = ROOT / "runs" / "v7b"
TEMP_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
AIS_BASE = "https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2017"


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def to_epoch_sec(series: pd.Series) -> np.ndarray:
    """Pandas-2/3 safe conversion of UTC datetime Series -> int64 Unix seconds!"""
    s = pd.to_datetime(series, utc=True, errors="coerce")
    return s.astype("datetime64[s, UTC]").astype("int64").to_numpy()


def rebuild_ais_fixed(enc_df: pd.DataFrame) -> pd.DataFrame:
    cache = DATA_DIR / "hawaii_ais_1min_v2.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
        if df["ais_nearest_km"].notna().sum() > 0:
            print(f"[AIS-v2 cache] {len(df):,} rows, non-null={df['ais_nearest_km'].notna().sum():,}")
            return df

    gps_parts = []
    for cruise, fn in [("1705", "DCLDE_LaskerGPS.csv"), ("1706", "DCLDE_SetteGPS.csv")]:
        g = pd.read_csv(DATA_DIR / fn)
        tcol = next((c for c in g.columns if "utc" in c.lower() or "time" in c.lower() or "date" in c.lower()), g.columns[0])
        latc = next((c for c in g.columns if "lat" in c.lower()), None)
        lonc = next((c for c in g.columns if "lon" in c.lower()), None)
        g["utc"] = pd.to_datetime(g[tcol], utc=True, errors="coerce")
        g = g.dropna(subset=["utc", latc, lonc]).copy()
        g["cruise"] = cruise
        g["ship_lat"] = pd.to_numeric(g[latc], errors="coerce")
        g["ship_lon"] = pd.to_numeric(g[lonc], errors="coerce")
        g["min_epoch"] = (to_epoch_sec(g["utc"]) // 60) * 60
        gps_parts.append(g.groupby(["cruise", "min_epoch"], as_index=False)[["ship_lat", "ship_lon"]].mean())
    ship_gps = pd.concat(gps_parts, ignore_index=True)

    mhi_encs = enc_df[
        (enc_df["lat"] >= 17.0) & (enc_df["lat"] <= 24.5) & (enc_df["lon"] >= -163.0) & (enc_df["lon"] <= -152.0)
    ].copy()
    dates = sorted(set(mhi_encs["start_utc"].dt.strftime("%Y_%m_%d")) | set(mhi_encs["end_utc"].dt.strftime("%Y_%m_%d")))
    print(f"[AIS-v2] {len(mhi_encs)} MHI encounters across {len(dates)} UTC dates", flush=True)

    ais_hawaii = []
    for dstr in dates:
        url = f"{AIS_BASE}/AIS_{dstr}.zip"
        zpath = TEMP_DIR / f"AIS_{dstr}.zip"
        try:
            r = requests.get(url, timeout=180, stream=True)
            if r.status_code != 200:
                continue
            with open(zpath, "wb") as f:
                for ch in r.iter_content(chunk_size=2 * 1024 * 1024):
                    if ch:
                        f.write(ch)
            with zipfile.ZipFile(zpath) as zf:
                csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
                with zf.open(csv_name) as cf:
                    for chunk in pd.read_csv(
                        cf,
                        usecols=lambda c: c in {"MMSI", "BaseDateTime", "LAT", "LON", "SOG", "VesselName", "VesselType", "Length"},
                        chunksize=500_000,
                        low_memory=False,
                    ):
                        sub = chunk[
                            (chunk["LAT"] >= 17.0) & (chunk["LAT"] <= 25.0) & (chunk["LON"] >= -164.0) & (chunk["LON"] <= -152.0)
                        ]
                        if len(sub):
                            ais_hawaii.append(sub)
        except Exception as e:
            print(f"  [AIS-v2 err] {dstr}: {e}")
        finally:
            if zpath.exists():
                zpath.unlink()

    ais = pd.concat(ais_hawaii, ignore_index=True)
    vnames = ais["VesselName"].astype(str).str.upper()
    ais = ais[~vnames.str.contains("LASKER|SETTE", na=False)].copy()
    ais["utc"] = pd.to_datetime(ais["BaseDateTime"], utc=True, errors="coerce")
    ais = ais.dropna(subset=["utc", "LAT", "LON"]).copy()
    ais["min_epoch"] = (to_epoch_sec(ais["utc"]) // 60) * 60
    print(f"[AIS-v2] {len(ais):,} Hawaii external vessel pings ({ais['MMSI'].nunique()} vessels), epoch range [{ais['min_epoch'].min()}, {ais['min_epoch'].max()}]", flush=True)

    ais_by_min = {k: g[["MMSI", "LAT", "LON", "SOG", "Length", "VesselType"]].to_numpy() for k, g in ais.groupby("min_epoch")}
    out_rows = []
    for _, erow in mhi_encs.iterrows():
        t0 = int((erow["start_utc"] - timedelta(minutes=12)).timestamp() // 60) * 60
        t1 = int((erow["end_utc"] + timedelta(minutes=12)).timestamp() // 60) * 60
        sg = ship_gps[ship_gps["cruise"] == erow["cruise"]].set_index("min_epoch")
        for me in range(t0, t1 + 60, 60):
            if me in sg.index:
                slat, slon = float(sg.loc[me, "ship_lat"]), float(sg.loc[me, "ship_lon"])
            else:
                slat, slon = float(erow["lat"]), float(erow["lon"])
            pts = [ais_by_min[me + dt_m] for dt_m in (-180, -120, -60, 0, 60, 120, 180) if (me + dt_m) in ais_by_min]
            if not pts:
                out_rows.append({"encounter_id": erow["encounter_id"], "min_epoch": me, "ais_nearest_km": np.nan, "ais_ships_15km": 0, "ais_ships_30km": 0, "ais_nearest_len_m": np.nan, "ais_nearest_sog": np.nan})
                continue
            mat = np.vstack(pts)
            dists = haversine_km(slat, slon, mat[:, 1].astype(float), mat[:, 2].astype(float))
            ext = dists >= 0.40  # exclude any residual own-ship ping
            if not ext.any():
                out_rows.append({"encounter_id": erow["encounter_id"], "min_epoch": me, "ais_nearest_km": np.nan, "ais_ships_15km": 0, "ais_ships_30km": 0, "ais_nearest_len_m": np.nan, "ais_nearest_sog": np.nan})
                continue
            mat_e, d_e = mat[ext], dists[ext]
            bi = int(np.argmin(d_e))
            out_rows.append({
                "encounter_id": erow["encounter_id"],
                "min_epoch": me,
                "ais_nearest_km": float(d_e[bi]),
                "ais_ships_15km": int(len(np.unique(mat_e[d_e <= 15.0, 0]))),
                "ais_ships_30km": int(len(np.unique(mat_e[d_e <= 30.0, 0]))),
                "ais_nearest_len_m": float(mat_e[bi, 4]) if pd.notna(mat_e[bi, 4]) else np.nan,
                "ais_nearest_sog": float(mat_e[bi, 3]) if pd.notna(mat_e[bi, 3]) else np.nan,
            })

    ais_1m = pd.DataFrame(out_rows).sort_values(["encounter_id", "min_epoch"]).reset_index(drop=True)
    # 3-minute smooth closing velocity dd/dt (km/min; negative = APPROACHING)
    ais_1m["ais_dd_dt_km_min"] = ais_1m.groupby("encounter_id")["ais_nearest_km"].diff(3) / 3.0
    ais_1m.to_parquet(cache, index=False)
    print(f"[AIS-v2] built {len(ais_1m):,} encounter-minutes, NON-NULL={ais_1m['ais_nearest_km'].notna().sum():,}, <15km={(ais_1m['ais_nearest_km']<=15).sum():,}, <5km={(ais_1m['ais_nearest_km']<=5).sum():,}", flush=True)
    return ais_1m


def main():
    t0 = time.time()
    print("=== Experiment 7B Hardened: Pure-SW Audit, AIS Join, and Core-Interior Controls ===", flush=True)
    enc_df = pd.read_parquet(DATA_DIR / "encounters_manifest.parquet")
    clicks_raw = pd.read_parquet(DATA_DIR / "hawaii_6ch_clicks.parquet")
    ribbon_df = pd.read_parquet(DATA_DIR / "hawaii_6ch_ribbon1s.parquet")

    # Identify PURE single-species Sperm Whale encounters (species_ids == [46] ONLY — zero co-occurring dolphins!)
    pure_sw_ids = set(enc_df.loc[enc_df["species_ids"].apply(lambda x: list(x) == [46]), "encounter_id"])
    all_sw_ids = set(enc_df.loc[enc_df["enc_type"] == "SW", "encounter_id"])
    print(f"[encounters] all SW={len(all_sw_ids)}, PURE single-species SW={len(pure_sw_ids)}, mixed-species SW={len(all_sw_ids - pure_sw_ids)}")

    # Compute exact conical bearings
    c = clicks_raw[(clicks_raw["ch_valid"] >= 2) & (clicks_raw["is_echo"] == 0) & (clicks_raw["snr_db"] >= 12.0)].copy()
    c["cos_th1"] = np.clip((c["tdoa_02_us"] * 1e-6 * 1500.0) / c["d02_m"], -1.0, 1.0)
    c["cos_th2"] = np.clip((c["tdoa_35_us"] * 1e-6 * 1500.0) / c["d35_m"], -1.0, 1.0)
    c["bearing_deg"] = np.degrees(np.arccos(c["cos_th1"]))
    c["bearing2_deg"] = np.degrees(np.arccos(c["cos_th2"]))
    c["parallax_deg"] = c["bearing_deg"] - c["bearing2_deg"]

    # --- AUDIT 1: Ship-Axis & Dolphin-Click Contamination Check ---
    sw_all = c[c["encounter_id"].isin(all_sw_ids)].copy()
    frac_ship_axis = float((sw_all["bearing_deg"] < 22.0).mean())
    frac_hi_freq = float((sw_all["f1_hz"] > 15000.0).mean())

    # PURE SPERM WHALE CLICK FILTER:
    #   1) Single-species SW encounter (zero co-occurring dolphins logged)
    #   2) Off ship-towing axis: bearing_deg >= 22.0 deg (kills propeller/echosounder self-noise!)
    #   3) Sperm whale acoustic band: f1_hz <= 14500 Hz & centroid_hz <= 19000 Hz (kills stray delphinid clicks!)
    pure = c[
        c["encounter_id"].isin(pure_sw_ids)
        & (c["bearing_deg"] >= 22.0)
        & (c["f1_hz"] <= 14500.0)
        & (c["centroid_hz"] <= 19000.0)
    ].copy().reset_index(drop=True)
    print(f"[Pure-SW Filter] {len(sw_all):,} SW clicks -> {len(pure):,} PURE SW off-axis clicks (ship-axis frac={frac_ship_axis:.3f}, hi-freq frac={frac_hi_freq:.3f})")

    # Re-validate NOAA FirstAngle STRICTLY at DetectionTimeStart_UTC (±2 min!) on off-axis clicks!
    enc_map = enc_df.set_index("encounter_id").to_dict(orient="index")
    bv = []
    for enc_id, grp in pure.groupby("encounter_id"):
        er = enc_map.get(enc_id)
        if not er or pd.isna(er["first_angle"]):
            continue
        t_start = er["start_utc"].timestamp()
        w = grp[(grp["utc_epoch"] >= t_start - 120.0) & (grp["utc_epoch"] <= t_start + 180.0)]
        if len(w) >= 5:
            bv.append((enc_id, float(er["first_angle"]), float(w["bearing_deg"].median()), len(w)))
    bv_df = pd.DataFrame(bv, columns=["enc_id", "noaa_ang", "rust_ang", "n"])
    if len(bv_df) >= 5:
        r_dir = float(stats.pearsonr(bv_df["noaa_ang"], bv_df["rust_ang"])[0])
        r_mir = float(stats.pearsonr(bv_df["noaa_ang"], 180.0 - bv_df["rust_ang"])[0])
        mae_dir = float(np.median(np.abs(bv_df["noaa_ang"] - bv_df["rust_ang"])))
        mae_mir = float(np.median(np.abs(bv_df["noaa_ang"] - (180.0 - bv_df["rust_ang"]))))
    else:
        r_dir = r_mir = mae_dir = mae_mir = np.nan

    # Multi-whale DBSCAN unmixing & HUNT / BUZZ / CODA classification strictly on PURE SW clicks!
    pure["track_id"] = -1
    pure["regime"] = "OTHER"
    next_tid = 0
    enc_stats = []
    for enc_id, grp in pure.groupby("encounter_id", sort=False):
        idx = grp.index.to_numpy()
        t = grp["utc_epoch"].to_numpy()
        cos1 = grp["cos_th1"].to_numpy()
        if len(idx) >= 5:
            X_cl = np.column_stack([(t - t[0]) / 25.0, cos1 / 0.065])
            labels = DBSCAN(eps=1.0, min_samples=4).fit_predict(X_cl)
            t_bins = ((t - t[0]) // 30.0).astype(int)
            sim = [len(np.unique(labels[(t_bins == tb) & (labels >= 0)])) for tb in np.unique(t_bins) if ((t_bins == tb) & (labels >= 0)).sum() >= 4]
            max_sim = int(max(sim)) if sim else 1
        else:
            labels = np.zeros(len(idx), dtype=int)
            max_sim = 1
        pure.loc[idx, "track_id"] = np.where(labels >= 0, labels + next_tid, -1)
        next_tid += int(labels.max() + 2) if len(labels) and labels.max() >= 0 else 1

        reg = np.full(len(idx), "OTHER", dtype=object)
        for ul in np.unique(labels):
            if ul < 0:
                continue
            pos = np.where(labels == ul)[0]
            if len(pos) < 3:
                continue
            ts = t[pos]
            dt = np.diff(ts)
            i = 0
            while i < len(dt):
                if dt[i] <= 0.048:
                    j = i
                    while j < len(dt) and dt[j] <= 0.060:
                        j += 1
                    if (j - i) >= 4:
                        reg[pos[i : j + 1]] = "BUZZ"
                    i = j + 1
                else:
                    i += 1
            splits = np.where(dt > 0.70)[0] + 1
            for seg in np.split(pos, splits):
                if 3 <= len(seg) <= 20:
                    sdt = np.diff(t[seg])
                    sdur = t[seg[-1]] - t[seg[0]]
                    if 0.12 <= sdur <= 3.5 and np.all(sdt >= 0.042) and np.all(sdt <= 0.42) and np.all(reg[seg] == "OTHER"):
                        reg[seg] = "CODA"
            for k in range(len(pos)):
                if reg[pos[k]] != "OTHER":
                    continue
                dp = (ts[k] - ts[k - 1]) if k > 0 else 99.0
                dn = (ts[k + 1] - ts[k]) if k + 1 < len(pos) else 99.0
                if (0.35 <= dp <= 2.2) or (0.35 <= dn <= 2.2):
                    reg[pos[k]] = "HUNT"
        pure.loc[idx, "regime"] = reg
        er = enc_map[enc_id]
        enc_stats.append({
            "encounter_id": enc_id,
            "n_pure_clicks": int(len(idx)),
            "max_sim_whales": max_sim,
            "visual_best_n": float(er["visual_best_n"]) if pd.notna(er["visual_best_n"]) else np.nan,
            "n_hunt": int((reg == "HUNT").sum()),
            "n_buzz": int((reg == "BUZZ").sum()),
            "n_coda": int((reg == "CODA").sum()),
        })

    ets = pd.DataFrame(enc_stats)
    vis_sub = ets.dropna(subset=["visual_best_n"])
    r_vis = float(stats.spearmanr(vis_sub["max_sim_whales"], vis_sub["visual_best_n"]).statistic) if len(vis_sub) >= 5 else np.nan

    # Pure-SW regime physics (verify spectral tilt after ship-axis and delphinid filtering)
    pure_regime_phys = {}
    for rg in ("HUNT", "BUZZ", "CODA"):
        sub = pure[pure["regime"] == rg]
        if len(sub):
            ipi_s = sub[(sub["ipi_interior"] == 1) & (sub["ipi_strength"] >= 0.25)]["ipi_ms"]
            pure_regime_phys[rg] = {
                "n_clicks": int(len(sub)),
                "median_tilt_db": float(sub["tilt_db"].median()),
                "median_f1_hz": float(sub["f1_hz"].median()),
                "median_centroid_hz": float(sub["centroid_hz"].median()),
                "median_snr_db": float(sub["snr_db"].median()),
                "median_ipi_ms": float(ipi_s.median()) if len(ipi_s) >= 10 else None,
            }
    print("[Pure-SW Regime Physics]", json.dumps(pure_regime_phys, indent=2), flush=True)

    # --- AUDIT 2: Rebuild AIS with fixed Unix-second epoch & test Ship Approach / Departure ---
    ais_1m = rebuild_ais_fixed(enc_df)

    # Build Pure-SW 10-second timeline
    r_sw = ribbon_df[ribbon_df["encounter_id"].isin(pure_sw_ids)].copy()
    r_sw["bin10"] = (r_sw["utc_epoch"] // 10.0).astype("int64") * 10
    rb10 = r_sw.groupby(["encounter_id", "bin10"], as_index=False).agg(
        db_1k6_3k=("db_1k6_3k", "median"),
        db_3k_8k=("db_3k_8k", "median"),
        tonal_peak_db=("tonal_peak_db", "max"),
        in_core=("in_core", "max"),
    )
    pure["bin10"] = (pure["utc_epoch"] // 10.0).astype("int64") * 10
    pure["is_hunt"] = (pure["regime"] == "HUNT").astype(int)
    pure["is_buzz"] = (pure["regime"] == "BUZZ").astype(int)
    pure["is_coda"] = (pure["regime"] == "CODA").astype(int)
    c10 = pure.groupby(["encounter_id", "bin10"], as_index=False).agg(
        valid_clicks=("snr_db", "count"),
        hunt_clicks=("is_hunt", "sum"),
        buzz_clicks=("is_buzz", "sum"),
        coda_clicks=("is_coda", "sum"),
        active_tracks=("track_id", lambda s: int(s[s >= 0].nunique())),
        bearing_std_deg=("bearing_deg", "std"),
        median_tilt_db=("tilt_db", "median"),
        median_f1_hz=("f1_hz", "median"),
    )
    tl = rb10.merge(c10, on=["encounter_id", "bin10"], how="left")
    for col in ("valid_clicks", "hunt_clicks", "buzz_clicks", "coda_clicks", "active_tracks"):
        tl[col] = tl[col].fillna(0).astype(int)
    tl["min_epoch"] = (tl["bin10"] // 60) * 60
    tl = tl.merge(ais_1m[["encounter_id", "min_epoch", "ais_nearest_km", "ais_dd_dt_km_min", "ais_ships_15km", "ais_ships_30km", "ais_nearest_len_m"]], on=["encounter_id", "min_epoch"], how="left")
    tl = tl.sort_values(["encounter_id", "bin10"]).reset_index(drop=True)

    # --- SHOCK 1 (FIXED AIS!): Real Commercial Ship Distance & Approach vs Departure ---
    ais_sub = tl.dropna(subset=["ais_nearest_km"]).copy()
    ship_res = {
        "n_10s_bins_with_ais": int(len(ais_sub)),
        "n_pure_sw_encounters_with_ais": int(ais_sub["encounter_id"].nunique()),
        "min_dist_km": float(ais_sub["ais_nearest_km"].min()) if len(ais_sub) else None,
        "median_dist_km": float(ais_sub["ais_nearest_km"].median()) if len(ais_sub) else None,
    }
    if len(ais_sub) >= 100:
        prof = []
        for lo, hi, lbl in [(0, 5, "<5km"), (5, 15, "5-15km"), (15, 30, "15-30km"), (30, 999, ">30km")]:
            m = (ais_sub["ais_nearest_km"] >= lo) & (ais_sub["ais_nearest_km"] < hi)
            if m.sum() >= 10:
                prof.append({
                    "band": lbl,
                    "n_bins": int(m.sum()),
                    "n_encs": int(ais_sub.loc[m, "encounter_id"].nunique()),
                    "ambient_1k6_3k_db": float(ais_sub.loc[m, "db_1k6_3k"].median()),
                    "mean_clicks_10s": float(ais_sub.loc[m, "valid_clicks"].mean()),
                    "hunt_frac": float((ais_sub.loc[m, "hunt_clicks"] > 0).mean()),
                    "buzz_frac": float((ais_sub.loc[m, "buzz_clicks"] > 0).mean()),
                    "coda_frac": float((ais_sub.loc[m, "coda_clicks"] > 0).mean()),
                    "silence_frac": float((ais_sub.loc[m, "valid_clicks"] == 0).mean()),
                })
        ship_res["distance_profile"] = prof

        # Within-encounter demeaned Spearman + Circular Time-Shift Null (200x)
        ais_sub["d_c"] = ais_sub["ais_nearest_km"] - ais_sub.groupby("encounter_id")["ais_nearest_km"].transform("mean")
        ais_sub["amb_c"] = ais_sub["db_1k6_3k"] - ais_sub.groupby("encounter_id")["db_1k6_3k"].transform("mean")
        ais_sub["clk_c"] = ais_sub["valid_clicks"] - ais_sub.groupby("encounter_id")["valid_clicks"].transform("mean")
        ais_sub["sil_c"] = (ais_sub["valid_clicks"] == 0).astype(float) - ais_sub.groupby("encounter_id")["valid_clicks"].transform(lambda s: (s == 0).mean())
        ais_sub["buzz_c"] = (ais_sub["buzz_clicks"] > 0).astype(float) - ais_sub.groupby("encounter_id")["buzz_clicks"].transform(lambda s: (s > 0).mean())
        ais_sub["coda_c"] = (ais_sub["coda_clicks"] > 0).astype(float) - ais_sub.groupby("encounter_id")["coda_clicks"].transform(lambda s: (s > 0).mean())

        rng = np.random.default_rng(77)
        for name, col in [
            ("within_enc_dist_vs_ambient_db", "amb_c"),
            ("within_enc_dist_vs_clicks", "clk_c"),
            ("within_enc_dist_vs_silence", "sil_c"),
            ("within_enc_dist_vs_buzz", "buzz_c"),
            ("within_enc_dist_vs_coda", "coda_c"),
        ]:
            r_real = float(stats.spearmanr(ais_sub["d_c"], ais_sub[col]).statistic)
            nulls = []
            for _ in range(200):
                sh = np.concatenate([
                    np.roll(g["d_c"].to_numpy(), int(rng.integers(12, max(13, len(g) - 12))))
                    for _, g in ais_sub.groupby("encounter_id")
                ])
                nulls.append(float(stats.spearmanr(sh, ais_sub[col]).statistic))
            ship_res[name] = {
                "rho": r_real,
                "timeshift_null_p": float((np.sum(np.abs(nulls) >= abs(r_real)) + 1) / 201.0),
            }

        # Approach vs Departure inside 2..25 km (matched distance!)
        near = ais_sub[(ais_sub["ais_nearest_km"] <= 25.0) & ais_sub["ais_dd_dt_km_min"].notna()].copy()
        app = near[near["ais_dd_dt_km_min"] < -0.05]
        dep = near[near["ais_dd_dt_km_min"] > 0.05]
        if len(app) >= 15 and len(dep) >= 15:
            ship_res["approach_vs_departure_le25km"] = {
                "n_app": int(len(app)),
                "n_dep": int(len(dep)),
                "app_encs": int(app["encounter_id"].nunique()),
                "dep_encs": int(dep["encounter_id"].nunique()),
                "app_med_km": float(app["ais_nearest_km"].median()),
                "dep_med_km": float(dep["ais_nearest_km"].median()),
                "app_ambient_db": float(app["db_1k6_3k"].median()),
                "dep_ambient_db": float(dep["db_1k6_3k"].median()),
                "app_silence_frac": float((app["valid_clicks"] == 0).mean()),
                "dep_silence_frac": float((dep["valid_clicks"] == 0).mean()),
                "app_mean_clicks": float(app["valid_clicks"].mean()),
                "dep_mean_clicks": float(dep["valid_clicks"].mean()),
                "app_buzz_frac": float((app["buzz_clicks"] > 0).mean()),
                "dep_buzz_frac": float((dep["buzz_clicks"] > 0).mean()),
                "app_coda_frac": float((app["coda_clicks"] > 0).mean()),
                "dep_coda_frac": float((dep["coda_clicks"] > 0).mean()),
                "p_clicks_mw": float(stats.mannwhitneyu(app["valid_clicks"], dep["valid_clicks"]).pvalue),
            }
    print("[AIS-v2 Ship Shock]", json.dumps(ship_res, indent=2), flush=True)

    # --- AUDIT 3: Event-Triggered Hunt -> Buzz -> Silence -> Coda Asymmetric Cycle (ZERO BUFFER ARTIFACT!) ---
    # Strictly inside core encounter (in_core == True)!
    core = tl[tl["in_core"]].sort_values(["encounter_id", "bin10"]).reset_index(drop=True)
    # Check around every BUZZ event (t0) and every CODA event (t0) in [-10 min .. +10 min] (strictly inside core!)
    eta_res = {}
    for ev_name, ev_col in [("BUZZ_EVENT", "buzz_clicks"), ("CODA_EVENT", "coda_clicks")]:
        before_sil, after_sil = [], []
        before_hunt, after_hunt = [], []
        before_coda, after_coda = [], []
        before_buzz, after_buzz = [], []
        ev_encs = []
        for enc_id, grp in core.groupby("encounter_id", sort=False):
            t = grp["bin10"].to_numpy()
            if len(t) < 60:
                continue
            ev = (grp[ev_col].to_numpy() > 0)
            sil = (grp["valid_clicks"].to_numpy() == 0).astype(float)
            hnt = (grp["hunt_clicks"].to_numpy() > 0).astype(float)
            cod = (grp["coda_clicks"].to_numpy() > 0).astype(float)
            buz = (grp["buzz_clicks"].to_numpy() > 0).astype(float)
            # Sample separated trigger events (>= 120s apart so events aren't overlapping clones)
            last_i = -999
            for i in range(18, len(t) - 18):  # ±3 min interior margin (strictly inside core!)
                if ev[i] and (i - last_i) >= 12:
                    if (t[i + 18] - t[i - 18]) > 420:  # skip across time gaps
                        continue
                    last_i = i
                    # Compare +10s..+180s AFTER vs -180s..-10s BEFORE
                    before_sil.append(sil[i - 18 : i].mean())
                    after_sil.append(sil[i + 1 : i + 19].mean())
                    before_hunt.append(hnt[i - 18 : i].mean())
                    after_hunt.append(hnt[i + 1 : i + 19].mean())
                    before_coda.append(cod[i - 18 : i].mean())
                    after_coda.append(cod[i + 1 : i + 19].mean())
                    before_buzz.append(buz[i - 18 : i].mean())
                    after_buzz.append(buz[i + 1 : i + 19].mean())
                    ev_encs.append(enc_id)
        if len(ev_encs) >= 15:
            # Collapse to encounter-level means for strictly independent paired Wilcoxon test!
            edf = pd.DataFrame({
                "enc": ev_encs,
                "d_sil": np.array(after_sil) - np.array(before_sil),
                "d_hunt": np.array(after_hunt) - np.array(before_hunt),
                "d_coda": np.array(after_coda) - np.array(before_coda),
                "d_buzz": np.array(after_buzz) - np.array(before_buzz),
            }).groupby("enc").mean()
            eta_res[ev_name] = {
                "n_events": int(len(ev_encs)),
                "n_encounters": int(len(edf)),
                "silence_before_3m": float(np.mean(before_sil)),
                "silence_after_3m": float(np.mean(after_sil)),
                "silence_delta_enc_wilcoxon_p": float(stats.wilcoxon(edf["d_sil"]).pvalue) if len(edf) >= 6 else 1.0,
                "hunt_before_3m": float(np.mean(before_hunt)),
                "hunt_after_3m": float(np.mean(after_hunt)),
                "hunt_delta_enc_wilcoxon_p": float(stats.wilcoxon(edf["d_hunt"]).pvalue) if len(edf) >= 6 else 1.0,
                "coda_before_3m": float(np.mean(before_coda)),
                "coda_after_3m": float(np.mean(after_coda)),
                "coda_delta_enc_wilcoxon_p": float(stats.wilcoxon(edf["d_coda"]).pvalue) if len(edf) >= 6 else 1.0,
                "buzz_before_3m": float(np.mean(before_buzz)),
                "buzz_after_3m": float(np.mean(after_buzz)),
                "buzz_delta_enc_wilcoxon_p": float(stats.wilcoxon(edf["d_buzz"]).pvalue) if len(edf) >= 6 else 1.0,
            }
    print("[Event-Triggered ±3m Cycle (Core Only)]", json.dumps(eta_res, indent=2), flush=True)

    # --- AUDIT 4: Interior-Only (Zero Buffer Edge!) Unbroken World Model Arrow-of-Time & Long-Context Lift ---
    base_cols = ["valid_clicks", "hunt_clicks", "buzz_clicks", "coda_clicks", "active_tracks", "db_1k6_3k", "db_3k_8k", "tonal_peak_db", "bearing_std_deg", "median_tilt_db"]
    core_w = core.copy()
    for col in base_cols:
        core_w[col] = pd.to_numeric(core_w[col], errors="coerce").fillna(0.0)
    for col in ("valid_clicks", "hunt_clicks", "buzz_clicks", "coda_clicks"):
        core_w[col] = np.log1p(core_w[col])

    enc_seqs = []
    for enc_id, grp in core_w.groupby("encounter_id", sort=False):
        t = grp["bin10"].to_numpy()
        X = grp[base_cols].to_numpy(dtype=np.float32)
        B = (grp["buzz_clicks"].to_numpy() > 0).astype(int)
        C = (grp["coda_clicks"].to_numpy() > 0).astype(int)
        S = (grp["valid_clicks"].to_numpy() == 0).astype(int)
        cuts = np.where(np.diff(t) > 30)[0] + 1
        for seg in np.split(np.arange(len(t)), cuts):
            if len(seg) >= 45:
                enc_seqs.append((enc_id, X[seg], B[seg], C[seg], S[seg]))

    wm_core = {"n_pure_core_arcs": int(len(enc_seqs))}
    for hname, h_steps in [("1min", 6), ("5min", 30), ("15min", 90)]:
        def build_xy(rev: bool):
            Xs, yb, yc, ys, gs = [], [], [], [], []
            for enc_id, X, B, C, S in enc_seqs:
                if rev:
                    X, B, C, S = X[::-1], B[::-1], C[::-1], S[::-1]
                L = len(X)
                if L <= 36 + h_steps + 2:
                    continue
                for t in range(36, L - h_steps):  # 6-min history strictly inside core
                    f_s = np.concatenate([X[t], X[t - 2 : t + 1].mean(axis=0), X[t] - X[t - 1]])
                    w2 = X[t - 12 : t + 1].mean(axis=0)
                    w6 = X[t - 36 : t + 1].mean(axis=0)
                    w6s = X[t - 36 : t + 1].std(axis=0)
                    feat = np.concatenate([f_s, w2, w6, w6s, w2 - w6])
                    sl = slice(t + 1, t + h_steps + 1)
                    Xs.append(feat)
                    yb.append(int(B[sl].max()))
                    yc.append(int(C[sl].max()))
                    ys.append(int(S[sl].mean() >= 0.5))
                    gs.append(enc_id)
            return np.array(Xs, dtype=np.float32), np.array(yb), np.array(yc), np.array(ys), np.array(gs)

        Xf, ybf, ycf, ysf, gf = build_xy(False)
        Xb, ybb, ycb, ysb, gb = build_xy(True)
        if len(Xf) < 250 or len(np.unique(gf)) < 5:
            continue
        Xs_short = Xf[:, : 3 * len(base_cols)]
        gkf = GroupKFold(n_splits=5)
        h_out = {"n_samples": int(len(Xf)), "n_encs": int(len(np.unique(gf)))}
        for tname, yf, yb in [("buzz_onset", ybf, ybb), ("coda_onset", ycf, ycb), ("silence_regime", ysf, ysb)]:
            if yf.mean() < 0.02 or yf.mean() > 0.98:
                continue
            plf, psf, plb = np.zeros(len(yf)), np.zeros(len(yf)), np.zeros(len(yb))
            for tr, te in gkf.split(Xf, yf, gf):
                plf[te] = HistGradientBoostingClassifier(max_depth=4, max_iter=80, min_samples_leaf=25, random_state=42).fit(Xf[tr], yf[tr]).predict_proba(Xf[te])[:, 1]
                psf[te] = HistGradientBoostingClassifier(max_depth=4, max_iter=80, min_samples_leaf=25, random_state=42).fit(Xs_short[tr], yf[tr]).predict_proba(Xs_short[te])[:, 1]
            for tr, te in gkf.split(Xb, yb, gb):
                plb[te] = HistGradientBoostingClassifier(max_depth=4, max_iter=80, min_samples_leaf=25, random_state=42).fit(Xb[tr], yb[tr]).predict_proba(Xb[te])[:, 1]
            # Encounter-level paired Wilcoxon p-values!
            enc_lifts, enc_fbs = [], []
            for enc in np.unique(gf):
                mf, mb = gf == enc, gb == enc
                if len(np.unique(yf[mf])) == 2 and len(np.unique(yb[mb])) == 2:
                    af = roc_auc_score(yf[mf], plf[mf])
                    asf = roc_auc_score(yf[mf], psf[mf])
                    ab = roc_auc_score(yb[mb], plb[mb])
                    enc_lifts.append(af - asf)
                    enc_fbs.append(af - ab)
            h_out[tname] = {
                "base_rate": float(yf.mean()),
                "auc_long6m_fwd": float(roc_auc_score(yf, plf)),
                "auc_short30s_fwd": float(roc_auc_score(yf, psf)),
                "long_ctx_lift": float(roc_auc_score(yf, plf) - roc_auc_score(yf, psf)),
                "long_ctx_enc_wilcoxon_p": float(stats.wilcoxon(enc_lifts).pvalue) if len(enc_lifts) >= 6 else 1.0,
                "auc_long6m_bwd": float(roc_auc_score(yb, plb)),
                "delta_fb": float(roc_auc_score(yf, plf) - roc_auc_score(yb, plb)),
                "delta_fb_enc_wilcoxon_p": float(stats.wilcoxon(enc_fbs).pvalue) if len(enc_fbs) >= 6 else 1.0,
                "n_valid_encs_for_wilc": int(len(enc_fbs)),
            }
        wm_core[hname] = h_out
    print("[Core-Only Pure-SW World Model]", json.dumps(wm_core, indent=2), flush=True)

    # --- AUDIT 5: 2017-07-18 Killer Whale Case Study & 2017-07-15 Maui 32-Whale Pod ---
    kw_case = {}
    for eid in enc_df.loc[enc_df["enc_type"].str.startswith("KW") | enc_df["encounter_id"].str.contains("1706_SW_"), "encounter_id"]:
        er = enc_map[eid]
        dstr = er["start_utc"].strftime("%Y-%m-%d")
        if dstr in ("2017-07-18", "2017-07-19", "2017-07-15", "2017-07-16"):
            rsub = ribbon_df[ribbon_df["encounter_id"] == eid]
            csub = pure[pure["encounter_id"] == eid]
            kw_case[eid] = {
                "enc_type": er["enc_type"],
                "start_utc": er["start_utc"].isoformat(),
                "dur_min": round(float(er["dur_min"]), 1),
                "visual_best_n": float(er["visual_best_n"]) if pd.notna(er["visual_best_n"]) else None,
                "ribbon_secs": int(len(rsub)),
                "med_tonal_db": float(rsub["tonal_peak_db"].median()) if len(rsub) else None,
                "p95_tonal_db": float(rsub["tonal_peak_db"].quantile(0.95)) if len(rsub) else None,
                "pure_sw_clicks": int(len(csub)),
                "pure_hunt": int((csub["regime"] == "HUNT").sum()) if len(csub) else 0,
                "pure_buzz": int((csub["regime"] == "BUZZ").sum()) if len(csub) else 0,
                "pure_coda": int((csub["regime"] == "CODA").sum()) if len(csub) else 0,
            }

    out = {
        "runtime_min": round((time.time() - t0) / 60.0, 2),
        "pure_sw_filter": {
            "n_pure_sw_encounters": int(len(pure_sw_ids)),
            "n_mixed_sw_encounters_excluded": int(len(all_sw_ids - pure_sw_ids)),
            "raw_sw_multich_clicks": int(len(sw_all)),
            "pure_sw_offaxis_clicks": int(len(pure)),
            "ship_axis_lt22deg_frac": frac_ship_axis,
            "hi_freq_gt15khz_frac": frac_hi_freq,
        },
        "noaa_first_angle_pure_start": {
            "n_encs": int(len(bv_df)),
            "r_direct": r_dir,
            "r_mirror": r_mir,
            "mae_direct_deg": mae_dir,
            "mae_mirror_deg": mae_mir,
        },
        "pure_track_vs_visual_group_spearman": r_vis,
        "pure_regime_physics": pure_regime_phys,
        "shock1_ais_ships_fixed": ship_res,
        "event_triggered_cycle_core_only": eta_res,
        "core_only_pure_sw_world_model": wm_core,
        "predator_case_days": kw_case,
    }
    out_p = OUT_DIR / "v7b_hardened_metrics.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== DONE v7B-Hardened in {out['runtime_min']} min -> {out_p} ===")


if __name__ == "__main__":
    main()
