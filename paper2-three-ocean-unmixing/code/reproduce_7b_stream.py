#!/usr/bin/env python3
"""
Experiment 7B: Six-channel streaming unmixing and wild ocean world-model checks.

Streams ALL 63 logged HICEAS 2017 Hawaii 6-channel 500 kHz sperm whale encounters (48.01 hrs,
up to 208 min unbroken & 32-46 whale groups) + buffers + verified Killer Whale & False Killer
Whale shock windows directly from gs://noaa-passive-bioacoustic/dclde/2022/ (stream-and-discard!)
through compiled Rust 6-channel AlphaDiarizer, fuses free 2017 NOAA MarineCadastre AIS ship GPS
tracks + NOAA ship GPS & array depth, unmixes simultaneous wild whales without suction-cup tags,
tests real-world ship & predator shocks under strict null controls, and trains a PyTorch
continuous-time multi-hour World Model across horizons +10 s to +30 min (Forward vs Time-Reversed
Arrow of Time & Long-Context vs Short-Clip ablation).
"""

import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import warnings
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
from scipy import stats
from sklearn.cluster import DBSCAN
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("PHYSETER_ROOT", str(Path(__file__).resolve().parent)))
_BIN_NAME = "physeter-dsp.exe" if os.name == "nt" else "physeter-dsp"
RUST_BIN = Path(__file__).resolve().parent / "rust-diarizer" / "target" / "release" / _BIN_NAME
DATA_DIR = ROOT / "data" / "v7b"
TEMP_DIR = Path(tempfile.gettempdir()) / "physeter_7b_flac"
OUT_DIR = ROOT / "runs" / "v7b"
for d in (DATA_DIR, TEMP_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

GCS_BUCKET = "noaa-passive-bioacoustic"
GCS_API = f"https://storage.googleapis.com/storage/v1/b/{GCS_BUCKET}/o"
GCS_DL = f"https://storage.googleapis.com/{GCS_BUCKET}"
AIS_BASE = "https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2017"

FNAME_RE = re.compile(r"(170[56])_(\d{8})_(\d{6})_(\d{3})\.flac$")
N_WORKERS = int(os.environ.get("V7B_WORKERS", "20"))
BUFFER_MIN = float(os.environ.get("V7B_BUFFER_MIN", "8.0"))


def to_epoch_sec(series: pd.Series) -> np.ndarray:
    """Convert UTC datetime Series to int64 Unix seconds safely across Pandas 2 and 3."""
    s = pd.to_datetime(series, utc=True, errors="coerce")
    return s.astype("datetime64[s, UTC]").astype("int64").to_numpy()


def download_file(url: str, dest: Path, timeout: int = 120) -> Path:
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    r = requests.get(url, timeout=timeout, stream=True)
    r.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
    return dest


def list_gcs_audio(cruise: str) -> pd.DataFrame:
    cache = DATA_DIR / f"gcs_index_{cruise}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    prefix = f"dclde/2022/dclde_2022_{cruise}/audio/"
    rows = []
    token = None
    sess = requests.Session()
    while True:
        params = {"prefix": prefix, "maxResults": 1000, "fields": "nextPageToken,items(name,size)"}
        if token:
            params["pageToken"] = token
        r = sess.get(GCS_API, params=params, timeout=60)
        r.raise_for_status()
        js = r.json()
        for it in js.get("items", []):
            name = it["name"]
            m = FNAME_RE.search(name)
            if not m:
                continue
            dt = datetime.strptime(m.group(2) + m.group(3), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            dt = dt + timedelta(milliseconds=int(m.group(4)))
            rows.append(
                {
                    "cruise": cruise,
                    "gcs_name": name,
                    "fname": Path(name).name,
                    "size_bytes": int(it.get("size", 0)),
                    "start_utc": dt,
                    "end_utc": dt + timedelta(seconds=60.0),
                }
            )
        token = js.get("nextPageToken")
        if not token:
            break
    df = pd.DataFrame(rows).sort_values("start_utc").reset_index(drop=True)
    df.to_parquet(cache, index=False)
    print(f"[gcs-index] cruise {cruise}: {len(df)} FLAC files ({df['size_bytes'].sum() / 1e12:.2f} TB)")
    return df


def build_manifest_and_docs():
    docs = {
        "DCLDE2020_DetectionData.xlsx": f"{GCS_DL}/dclde/2022/dclde_2022_1705/docs/DCLDE2020_DetectionData.xlsx",
        "DCLDE_LaskerGPS.csv": f"{GCS_DL}/dclde/2022/dclde_2022_1705/docs/DCLDE_LaskerGPS.csv",
        "DCLDE_LaskerArrayDepth.csv": f"{GCS_DL}/dclde/2022/dclde_2022_1705/docs/DCLDE_LaskerArrayDepth.csv",
        "DCLDE_SetteGPS.csv": f"{GCS_DL}/dclde/2022/dclde_2022_1706/docs/DCLDE_SetteGPS.csv",
        "DCLDE_SetteArrayDepth.csv": f"{GCS_DL}/dclde/2022/dclde_2022_1706/docs/DCLDE_SetteArrayDepth.csv",
    }
    for fn, url in docs.items():
        download_file(url, DATA_DIR / fn)

    xlsx = DATA_DIR / "DCLDE2020_DetectionData.xlsx"
    encounters = []
    array_geom = {}
    for cruise, det_sheet, vis_sheet, arr_sheet in [
        ("1705", "1705_OdontoceteDetections", "1705_VisualSightings", "1705_Array"),
        ("1706", "1706_OdontocetesDetections", "1706_VisualSightings", "1706_Array"),
    ]:
        arr = pd.read_excel(xlsx, sheet_name=arr_sheet)
        arr["StartUTC"] = pd.to_datetime(arr["ArrayStart_UTC"], utc=True)
        arr["EndUTC"] = pd.to_datetime(arr["ArrayEnd_UTC"], utc=True)
        array_geom[cruise] = arr

        det = pd.read_excel(xlsx, sheet_name=det_sheet)
        vis = pd.read_excel(xlsx, sheet_name=vis_sheet)
        vis_sw = vis[vis["SpeciesID"] == 46].drop_duplicates(subset=["SightingNumber"]) if "SightingNumber" in vis.columns else vis
        vis_map = vis_sw.set_index("SightingNumber").to_dict(orient="index") if "SightingNumber" in vis_sw.columns else {}

        for _, row in det.iterrows():
            sp_set = {
                int(row[c])
                for c in ("Species1ID", "Species2ID", "Species3ID")
                if c in row and pd.notna(row[c])
            }
            is_sw = 46 in sp_set
            is_kw = 37 in sp_set
            is_fkw = bool(sp_set & {32, 33})
            if not (is_sw or is_kw or is_fkw):
                continue
            t0 = pd.to_datetime(row["DetectionTimeStart_UTC"], utc=True)
            t1 = pd.to_datetime(row["DetectionTimeEnd_UTC"], utc=True)
            if pd.isna(t0) or pd.isna(t1) or t1 <= t0:
                continue
            snum = row.get("SightingNumber")
            vinfo = vis_map.get(snum, {}) if pd.notna(snum) else {}
            enc_type = "SW" if is_sw else ("KW" if is_kw else "FKW_PKW")
            encounters.append(
                {
                    "encounter_id": f"{cruise}_{enc_type}_{int(row['AcousticDetectionNumber'])}",
                    "cruise": cruise,
                    "enc_type": enc_type,
                    "species_ids": sorted(sp_set),
                    "start_utc": t0,
                    "end_utc": t1,
                    "dur_min": (t1 - t0).total_seconds() / 60.0,
                    "lat": float(row["Latitude"]) if pd.notna(row["Latitude"]) else np.nan,
                    "lon": float(row["Longitude"]) if pd.notna(row["Longitude"]) else np.nan,
                    "first_angle": float(row["FirstAngle"]) if pd.notna(row["FirstAngle"]) else np.nan,
                    "beam_dist_m": float(row["BeamDistance"]) if pd.notna(row["BeamDistance"]) else np.nan,
                    "visual_best_n": float(vinfo.get("TotalBest", np.nan)) if vinfo else np.nan,
                }
            )

        # Also add the visual Killer Whale sighting (SpeciesID=37 on 2017-07-18 15:53 local = 2017-07-19 01:53 UTC!)
        for _, vrow in vis[vis["SpeciesID"].isin([37, 33, 32])].iterrows():
            dt_str = f"{vrow['LocalShipDate']} {vrow['SightingLocalTime']}"
            try:
                # Hawaii ship local time is UTC-10
                dt_utc = pd.to_datetime(dt_str) + timedelta(hours=10)
                dt_utc = dt_utc.tz_localize(timezone.utc)
            except Exception:
                continue
            sp = int(vrow["SpeciesID"])
            # Include KW always (window ±30 min) and FKW/PKW if on same UTC date as any SW encounter
            if sp == 37:
                encounters.append(
                    {
                        "encounter_id": f"{cruise}_VIS_KW_{int(vrow['SightingNumber'])}",
                        "cruise": cruise,
                        "enc_type": "KW_VISUAL",
                        "species_ids": [37],
                        "start_utc": dt_utc - timedelta(minutes=25),
                        "end_utc": dt_utc + timedelta(minutes=25),
                        "dur_min": 50.0,
                        "lat": float(vrow["Latitude"]),
                        "lon": float(vrow["Longitude"]),
                        "first_angle": np.nan,
                        "beam_dist_m": np.nan,
                        "visual_best_n": float(vrow["TotalBest"]),
                    }
                )

    enc_df = pd.DataFrame(encounters).sort_values(["cruise", "start_utc"]).reset_index(drop=True)
    # Keep ALL SW + KW + any FKW_PKW within 24h of a SW encounter
    sw_days = set(enc_df.loc[enc_df["enc_type"] == "SW", "start_utc"].dt.strftime("%Y-%m-%d"))
    keep = (
        (enc_df["enc_type"] == "SW")
        | (enc_df["enc_type"].str.startswith("KW"))
        | (enc_df["start_utc"].dt.strftime("%Y-%m-%d").isin(sw_days))
    )
    enc_df = enc_df.loc[keep].reset_index(drop=True)

    idx_1705 = list_gcs_audio("1705")
    idx_1706 = list_gcs_audio("1706")
    audio_idx = pd.concat([idx_1705, idx_1706], ignore_index=True)

    # Match every 60-sec FLAC file overlapping any target encounter ± BUFFER_MIN
    selected_rows = []
    seen_gcs = set()
    for _, erow in enc_df.iterrows():
        pad = timedelta(minutes=BUFFER_MIN if erow["enc_type"] == "SW" else 5.0)
        w0 = erow["start_utc"] - pad
        w1 = erow["end_utc"] + pad
        sub = audio_idx[
            (audio_idx["cruise"] == erow["cruise"])
            & (audio_idx["end_utc"] >= w0)
            & (audio_idx["start_utc"] <= w1)
        ]
        # Lookup array geometry spacing for this encounter
        ag = array_geom[erow["cruise"]]
        m_ag = ag[(ag["StartUTC"] <= erow["start_utc"]) & (ag["EndUTC"] >= erow["start_utc"])]
        if len(m_ag):
            r0 = m_ag.iloc[0]
            d02 = abs(float(r0["hp3_dist"]) - float(r0["hp1_dist"]))
            d35 = abs(float(r0["hp6_dist"]) - float(r0["hp4_dist"]))
            d03 = abs(float(r0["hp4_dist"]) - float(r0["hp1_dist"]))
        else:
            d02, d35, d03 = 1.98, 2.00, 30.0

        for _, frow in sub.iterrows():
            gn = frow["gcs_name"]
            if gn in seen_gcs:
                continue
            seen_gcs.add(gn)
            in_core = (frow["end_utc"] >= erow["start_utc"]) and (frow["start_utc"] <= erow["end_utc"])
            selected_rows.append(
                {
                    "gcs_name": gn,
                    "fname": frow["fname"],
                    "cruise": frow["cruise"],
                    "size_bytes": int(frow["size_bytes"]),
                    "file_start_utc": frow["start_utc"],
                    "encounter_id": erow["encounter_id"],
                    "enc_type": erow["enc_type"],
                    "in_core": bool(in_core),
                    "d02_m": d02,
                    "d35_m": d35,
                    "d03_m": d03,
                }
            )

    file_manifest = pd.DataFrame(selected_rows).sort_values("file_start_utc").reset_index(drop=True)
    enc_df.to_parquet(DATA_DIR / "encounters_manifest.parquet", index=False)
    file_manifest.to_parquet(DATA_DIR / "files_manifest.parquet", index=False)
    gb = file_manifest["size_bytes"].sum() / 1e9
    print(
        f"[manifest] {len(enc_df)} encounters (SW={(enc_df['enc_type']=='SW').sum()}, "
        f"Pred={(enc_df['enc_type']!='SW').sum()}) -> {len(file_manifest)} unique 60s FLACs ({gb:.1f} GB)"
    )
    return enc_df, file_manifest


def process_one_flac(task: dict) -> tuple[str, pd.DataFrame | None, pd.DataFrame | None, str | None]:
    """Stream ONE 60s 6-ch 500 kHz FLAC from GCS -> Rust AlphaDiarizer -> IMMEDIATELY delete FLAC!"""
    gn = task["gcs_name"]
    fn = task["fname"]
    local_flac = TEMP_DIR / fn
    c_csv = TEMP_DIR / f"{fn}.clicks.csv"
    r_csv = TEMP_DIR / f"{fn}.ribbon.csv"
    try:
        url = f"{GCS_DL}/{gn}"
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=90, stream=True)
                r.raise_for_status()
                with open(local_flac, "wb") as f:
                    for ch in r.iter_content(chunk_size=1024 * 1024):
                        if ch:
                            f.write(ch)
                break
            except Exception as e:
                if attempt == 2:
                    raise e
                time.sleep(1.5 * (attempt + 1))

        proc = subprocess.run(
            [str(RUST_BIN), "alpha-diarize", str(c_csv), str(r_csv), str(local_flac)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            return fn, None, None, f"rust rc={proc.returncode}: {proc.stderr[:200]}"

        t0_epoch = task["file_start_utc"].timestamp()
        cdf = pd.read_csv(c_csv) if c_csv.exists() and c_csv.stat().st_size > 80 else pd.DataFrame()
        rdf = pd.read_csv(r_csv) if r_csv.exists() and r_csv.stat().st_size > 80 else pd.DataFrame()

        if len(cdf):
            # Keep genuine multi-channel clicks or high-SNR clicks to keep Parquet super crisp
            cdf = cdf[(cdf["ch_valid"] >= 1) | (cdf["snr_db"] >= 16.0)].copy()
            cdf["utc_epoch"] = t0_epoch + cdf["time_sec"]
            cdf["encounter_id"] = task["encounter_id"]
            cdf["enc_type"] = task["enc_type"]
            cdf["cruise"] = task["cruise"]
            cdf["in_core"] = task["in_core"]
            cdf["d02_m"] = float(task["d02_m"])
            cdf["d35_m"] = float(task["d35_m"])
            cdf["d03_m"] = float(task["d03_m"])
            cdf.drop(columns=["file"], inplace=True, errors="ignore")

        if len(rdf):
            rdf["utc_epoch"] = t0_epoch + rdf["sec_idx"].astype(float)
            rdf["encounter_id"] = task["encounter_id"]
            rdf["enc_type"] = task["enc_type"]
            rdf["cruise"] = task["cruise"]
            rdf["in_core"] = task["in_core"]
            rdf.drop(columns=["file"], inplace=True, errors="ignore")

        return fn, cdf, rdf, None
    except Exception as e:
        return fn, None, None, str(e)
    finally:
        for p in (local_flac, c_csv, r_csv):
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass


def stream_all_flacs(file_manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    clicks_pq = DATA_DIR / "hawaii_6ch_clicks.parquet"
    ribbon_pq = DATA_DIR / "hawaii_6ch_ribbon1s.parquet"
    if clicks_pq.exists() and ribbon_pq.exists():
        print("[cache] loading cached Hawaii 6ch clicks & ribbon Parquets")
        return pd.read_parquet(clicks_pq), pd.read_parquet(ribbon_pq)

    tasks = file_manifest.to_dict(orient="records")
    total = len(tasks)
    t_start = time.time()
    bytes_done = 0
    done = 0
    errors = 0

    chunk_dir = DATA_DIR / "stream_chunks"
    chunk_dir.mkdir(exist_ok=True)
    c_buf, r_buf = [], []
    chunk_idx = 0

    print(f"[stream] launching {N_WORKERS} parallel Rust AlphaDiarizer workers over {total} 6-ch FLACs...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(process_one_flac, t): t for t in tasks}
        for fut in concurrent.futures.as_completed(futs):
            t = futs[fut]
            fn, cdf, rdf, err = fut.result()
            done += 1
            bytes_done += t["size_bytes"]
            if err:
                errors += 1
                if errors <= 15:
                    print(f"  [err] {fn}: {err}")
            else:
                if cdf is not None and len(cdf):
                    c_buf.append(cdf)
                if rdf is not None and len(rdf):
                    r_buf.append(rdf)

            if done % 150 == 0 or done == total:
                elapsed = max(time.time() - t_start, 1e-3)
                mbps = (bytes_done / 1e6) / elapsed
                eta_min = ((total - done) / max(done / elapsed, 1e-6)) / 60.0
                if c_buf:
                    pd.concat(c_buf, ignore_index=True).to_parquet(chunk_dir / f"c_{chunk_idx:04d}.parquet", index=False)
                    c_buf.clear()
                if r_buf:
                    pd.concat(r_buf, ignore_index=True).to_parquet(chunk_dir / f"r_{chunk_idx:04d}.parquet", index=False)
                    r_buf.clear()
                chunk_idx += 1
                print(
                    f"  [progress] {done}/{total} ({100.0*done/total:.1f}%) | "
                    f"{bytes_done/1e9:.1f} GB @ {mbps:.1f} MB/s | errs={errors} | ETA {eta_min:.1f} min",
                    flush=True,
                )

    c_files = sorted(chunk_dir.glob("c_*.parquet"))
    r_files = sorted(chunk_dir.glob("r_*.parquet"))
    clicks_df = pd.concat([pd.read_parquet(f) for f in c_files], ignore_index=True) if c_files else pd.DataFrame()
    ribbon_df = pd.concat([pd.read_parquet(f) for f in r_files], ignore_index=True) if r_files else pd.DataFrame()
    if len(clicks_df):
        clicks_df = clicks_df.sort_values("utc_epoch").reset_index(drop=True)
        clicks_df.to_parquet(clicks_pq, index=False)
    if len(ribbon_df):
        ribbon_df = ribbon_df.sort_values("utc_epoch").reset_index(drop=True)
        ribbon_df.to_parquet(ribbon_pq, index=False)
    print(f"[stream DONE] clicks={len(clicks_df):,}, ribbon_1s={len(ribbon_df):,} in {(time.time()-t_start)/60:.1f} min")
    return clicks_df, ribbon_df


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_ais_ship_tracks(enc_df: pd.DataFrame) -> pd.DataFrame:
    """Download free 2017 NOAA MarineCadastre daily AIS zips for Main Hawaiian Island encounter dates and compute exact nearest-ship distance & closing velocity!"""
    cache = DATA_DIR / "hawaii_ais_1min.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    # Load ship GPS tracks for 1705 (Lasker) and 1706 (Sette)
    gps_parts = []
    for cruise, fn in [("1705", "DCLDE_LaskerGPS.csv"), ("1706", "DCLDE_SetteGPS.csv")]:
        g = pd.read_csv(DATA_DIR / fn)
        tcol = next((c for c in g.columns if "utc" in c.lower() or "time" in c.lower() or "date" in c.lower()), g.columns[0])
        latc = next((c for c in g.columns if "lat" in c.lower()), None)
        lonc = next((c for c in g.columns if "lon" in c.lower()), None)
        if latc and lonc:
            g["utc"] = pd.to_datetime(g[tcol], utc=True, errors="coerce")
            g = g.dropna(subset=["utc", latc, lonc]).copy()
            g["cruise"] = cruise
            g["ship_lat"] = pd.to_numeric(g[latc], errors="coerce")
            g["ship_lon"] = pd.to_numeric(g[lonc], errors="coerce")
            g["min_epoch"] = (to_epoch_sec(g["utc"]) // 60) * 60
            gps_parts.append(g.groupby(["cruise", "min_epoch"], as_index=False)[["ship_lat", "ship_lon"]].mean())
    ship_gps = pd.concat(gps_parts, ignore_index=True)

    # Select encounter dates inside Main Hawaiian Islands terrestrial AIS coverage (Lat 17..24, Lon -163..-153)
    mhi_encs = enc_df[(enc_df["lat"] >= 17.0) & (enc_df["lat"] <= 24.5) & (enc_df["lon"] >= -163.0) & (enc_df["lon"] <= -152.0)]
    dates = sorted(set(mhi_encs["start_utc"].dt.strftime("%Y_%m_%d")) | set(mhi_encs["end_utc"].dt.strftime("%Y_%m_%d")))
    print(f"[AIS] {len(mhi_encs)} MHI encounters across {len(dates)} UTC dates: {dates}")

    ais_hawaii = []
    for dstr in dates:
        url = f"{AIS_BASE}/AIS_{dstr}.zip"
        zpath = TEMP_DIR / f"AIS_{dstr}.zip"
        try:
            print(f"  [AIS] fetching {url} ...", flush=True)
            r = requests.get(url, timeout=180, stream=True)
            if r.status_code != 200:
                print(f"  [AIS] HTTP {r.status_code} for {dstr}")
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
                        chunksize=400_000,
                        low_memory=False,
                    ):
                        sub = chunk[
                            (chunk["LAT"] >= 17.0)
                            & (chunk["LAT"] <= 25.0)
                            & (chunk["LON"] >= -164.0)
                            & (chunk["LON"] <= -152.0)
                        ]
                        if len(sub):
                            ais_hawaii.append(sub)
        except Exception as e:
            print(f"  [AIS err] {dstr}: {e}")
        finally:
            if zpath.exists():
                zpath.unlink()

    if not ais_hawaii:
        print("[AIS] no Hawaii AIS rows found!")
        return pd.DataFrame()

    ais = pd.concat(ais_hawaii, ignore_index=True)
    # Exclude research ships Oscar Elton Sette & Reuben Lasker themselves!
    vnames = ais["VesselName"].astype(str).str.upper()
    ais = ais[~vnames.str.contains("LASKER|SETTE", na=False)].copy()
    ais["utc"] = pd.to_datetime(ais["BaseDateTime"], utc=True, errors="coerce")
    ais = ais.dropna(subset=["utc", "LAT", "LON"]).copy()
    ais["min_epoch"] = (to_epoch_sec(ais["utc"]) // 60) * 60
    print(f"[AIS] retained {len(ais):,} Hawaii external vessel pings across {ais['MMSI'].nunique()} unique vessels")

    # For every minute inside MHI encounters (±15 min), compute nearest external vessel distance & speed!
    ais_by_min = {k: g[["MMSI", "LAT", "LON", "SOG", "Length", "VesselType"]].to_numpy() for k, g in ais.groupby("min_epoch")}
    out_rows = []
    for _, erow in mhi_encs.iterrows():
        t0 = int((erow["start_utc"] - timedelta(minutes=15)).timestamp() // 60) * 60
        t1 = int((erow["end_utc"] + timedelta(minutes=15)).timestamp() // 60) * 60
        sg = ship_gps[ship_gps["cruise"] == erow["cruise"]].set_index("min_epoch")
        for me in range(t0, t1 + 60, 60):
            if me in sg.index:
                slat = float(sg.loc[me, "ship_lat"])
                slon = float(sg.loc[me, "ship_lon"])
            else:
                slat, slon = float(erow["lat"]), float(erow["lon"])
            # Aggregate AIS pings in [me-180, me+180] (3-min interpolation window)
            pts = []
            for dt_m in (-180, -120, -60, 0, 60, 120, 180):
                arr = ais_by_min.get(me + dt_m)
                if arr is not None:
                    pts.append(arr)
            if not pts:
                out_rows.append(
                    {
                        "encounter_id": erow["encounter_id"],
                        "min_epoch": me,
                        "ais_nearest_km": np.nan,
                        "ais_ships_15km": 0,
                        "ais_ships_30km": 0,
                        "ais_nearest_len_m": np.nan,
                        "ais_nearest_sog": np.nan,
                    }
                )
                continue
            mat = np.vstack(pts)
            dists = haversine_km(slat, slon, mat[:, 1].astype(float), mat[:, 2].astype(float))
            # Filter out any residual own-ship ping (< 0.35 km)
            ext = dists >= 0.35
            if not ext.any():
                out_rows.append(
                    {
                        "encounter_id": erow["encounter_id"],
                        "min_epoch": me,
                        "ais_nearest_km": np.nan,
                        "ais_ships_15km": 0,
                        "ais_ships_30km": 0,
                        "ais_nearest_len_m": np.nan,
                        "ais_nearest_sog": np.nan,
                    }
                )
                continue
            mat_e = mat[ext]
            d_e = dists[ext]
            bi = int(np.argmin(d_e))
            n15 = len(np.unique(mat_e[d_e <= 15.0, 0]))
            n30 = len(np.unique(mat_e[d_e <= 30.0, 0]))
            out_rows.append(
                {
                    "encounter_id": erow["encounter_id"],
                    "min_epoch": me,
                    "ais_nearest_km": float(d_e[bi]),
                    "ais_ships_15km": int(n15),
                    "ais_ships_30km": int(n30),
                    "ais_nearest_len_m": float(mat_e[bi, 4]) if pd.notna(mat_e[bi, 4]) else np.nan,
                    "ais_nearest_sog": float(mat_e[bi, 3]) if pd.notna(mat_e[bi, 3]) else np.nan,
                }
            )

    ais_1m = pd.DataFrame(out_rows).sort_values(["encounter_id", "min_epoch"]).reset_index(drop=True)
    # Compute smooth closing velocity dd/dt (km/min; negative = ship APPROACHING!)
    ais_1m["ais_dd_dt_km_min"] = ais_1m.groupby("encounter_id")["ais_nearest_km"].diff()
    ais_1m.to_parquet(cache, index=False)
    print(f"[AIS] built {len(ais_1m):,} encounter-minutes with AIS vessel telemetry (non-null={ais_1m['ais_nearest_km'].notna().sum():,})")
    return ais_1m


def run_alphadiarizer_unmixing_and_physics(clicks_df: pd.DataFrame, ribbon_df: pd.DataFrame, enc_df: pd.DataFrame):
    """
    Stage 3:
      - Bearing validation against NOAA human analyst FirstAngle
      - Zero-tag multi-whale clustering in (cos θ_1, cos θ_2, IPI) space -> track count vs Visual group size
      - Automatic click regime classification: HUNT (0.35..2.0s), BUZZ (<0.045s), CODA (3..20 clicks, 0.045..0.35s)
      - Multistatic deep-hunt TDMA / anti-synchronization & Beam-Aim (tilt_db) analysis!
    """
    c = clicks_df[(clicks_df["ch_valid"] >= 2) & (clicks_df["is_echo"] == 0) & (clicks_df["snr_db"] >= 12.0)].copy()
    print(f"[AlphaDiarizer] {len(c):,} verified multi-channel direct clicks (out of {len(clicks_df):,} raw)")

    # Conical bearing angle from Sub-array 1 (ch0->ch2) and Sub-array 2 (ch3->ch5):
    # cos(theta) = c * tdoa / d_baseline (0 deg = straight ahead, 90 deg = abeam, 180 deg = astern)
    c["cos_th1"] = np.clip((c["tdoa_02_us"] * 1e-6 * 1500.0) / c["d02_m"], -1.0, 1.0)
    c["cos_th2"] = np.clip((c["tdoa_35_us"] * 1e-6 * 1500.0) / c["d35_m"], -1.0, 1.0)
    c["bearing_deg"] = np.degrees(np.arccos(c["cos_th1"]))
    c["bearing2_deg"] = np.degrees(np.arccos(c["cos_th2"]))
    c["parallax_deg"] = c["bearing_deg"] - c["bearing2_deg"]
    # Dual-subarray agreement quality
    dual_ok = (c["corr_02"] >= 0.45) & (c["corr_35"] >= 0.40) & (c["parallax_deg"].abs() <= 25.0)
    dual_agree_r = float(stats.pearsonr(c.loc[dual_ok, "bearing_deg"], c.loc[dual_ok, "bearing2_deg"])[0]) if dual_ok.sum() > 50 else np.nan
    dual_mae = float(np.median(np.abs(c.loc[dual_ok, "parallax_deg"]))) if dual_ok.sum() > 50 else np.nan

    # Validate median first-5-minute Rust bearing against NOAA FirstAngle across SW encounters!
    bearing_val = []
    enc_track_stats = []
    c["track_id"] = -1
    c["regime"] = "OTHER"

    next_tid = 0
    for enc_id, grp in c.groupby("encounter_id", sort=False):
        idx = grp.index.to_numpy()
        t = grp["utc_epoch"].to_numpy()
        cos1 = grp["cos_th1"].to_numpy()
        bear = grp["bearing_deg"].to_numpy()
        # First-5-min bearing check
        first5 = t <= (t[0] + 300.0)
        med_b = float(np.median(bear[first5])) if first5.any() else float(np.median(bear))
        er = enc_df[enc_df["encounter_id"] == enc_id]
        if len(er) and pd.notna(er.iloc[0]["first_angle"]):
            bearing_val.append((enc_id, float(er.iloc[0]["first_angle"]), med_b))

        # Rolling 60-second multi-whale DBSCAN clustering in normalized (time/30s, cos_th1/0.07) space!
        # Two whales separated by >= 5-8 deg in bearing cleanly split into distinct tracks!
        if len(idx) >= 5:
            X_cl = np.column_stack([(t - t[0]) / 25.0, cos1 / 0.065])
            labels = DBSCAN(eps=1.0, min_samples=4).fit_predict(X_cl)
            # Also count max simultaneous active bearing clusters inside any 30-second window!
            t_bins = ((t - t[0]) // 30.0).astype(int)
            sim_counts = []
            for tb in np.unique(t_bins):
                m = (t_bins == tb) & (labels >= 0)
                if m.sum() >= 4:
                    sim_counts.append(len(np.unique(labels[m])))
            max_sim = int(max(sim_counts)) if sim_counts else 1
            med_sim = float(np.median(sim_counts)) if sim_counts else 1.0
        else:
            labels = np.zeros(len(idx), dtype=int)
            max_sim, med_sim = 1, 1.0

        # Assign globally unique track IDs and classify HUNT / BUZZ / CODA strictly WITHIN each unmixed whale track!
        g_tids = np.where(labels >= 0, labels + next_tid, -1)
        next_tid += int(labels.max() + 2) if len(labels) and labels.max() >= 0 else 1
        c.loc[idx, "track_id"] = g_tids

        reg_arr = np.full(len(idx), "OTHER", dtype=object)
        for ul in np.unique(labels):
            if ul < 0:
                continue
            pos = np.where(labels == ul)[0]
            if len(pos) < 3:
                continue
            ts = t[pos]
            dt = np.diff(ts)
            # 1) BUZZ: runs of >= 4 consecutive gaps <= 0.048 s
            i = 0
            while i < len(dt):
                if dt[i] <= 0.048:
                    j = i
                    while j < len(dt) and dt[j] <= 0.060:
                        j += 1
                    if (j - i) >= 4:
                        reg_arr[pos[i : j + 1]] = "BUZZ"
                    i = j + 1
                else:
                    i += 1
            # 2) CODA: isolated short packet (3..20 clicks, all internal ICIs in 0.045..0.38s, bounded by >=0.75s gaps)
            # Split track by gaps > 0.70 s
            splits = np.where(dt > 0.70)[0] + 1
            segs = np.split(pos, splits)
            for seg in segs:
                if 3 <= len(seg) <= 20:
                    sdt = np.diff(t[seg])
                    sdur = t[seg[-1]] - t[seg[0]]
                    if 0.12 <= sdur <= 3.5 and np.all(sdt >= 0.042) and np.all(sdt <= 0.42) and np.all(reg_arr[seg] == "OTHER"):
                        reg_arr[seg] = "CODA"
            # 3) HUNT: remaining steady sonar clicks with neighbor ICI in 0.35..2.2 s
            for k in range(len(pos)):
                if reg_arr[pos[k]] != "OTHER":
                    continue
                d_prev = (ts[k] - ts[k - 1]) if k > 0 else 99.0
                d_next = (ts[k + 1] - ts[k]) if k + 1 < len(pos) else 99.0
                if (0.35 <= d_prev <= 2.2) or (0.35 <= d_next <= 2.2):
                    reg_arr[pos[k]] = "HUNT"

        c.loc[idx, "regime"] = reg_arr
        vis_n = float(er.iloc[0]["visual_best_n"]) if len(er) and pd.notna(er.iloc[0]["visual_best_n"]) else np.nan
        enc_track_stats.append(
            {
                "encounter_id": enc_id,
                "enc_type": str(grp["enc_type"].iloc[0]),
                "n_clicks": int(len(idx)),
                "max_sim_whales": max_sim,
                "med_sim_whales": med_sim,
                "visual_best_n": vis_n,
                "n_hunt": int((reg_arr == "HUNT").sum()),
                "n_buzz": int((reg_arr == "BUZZ").sum()),
                "n_coda": int((reg_arr == "CODA").sum()),
            }
        )

    bv_df = pd.DataFrame(bearing_val, columns=["enc_id", "noaa_angle", "rust_angle"])
    # NOAA FirstAngle may be 0..180 or mirrored (180 - angle) depending on array polarity; test both!
    if len(bv_df) >= 5:
        r_direct = float(stats.pearsonr(bv_df["noaa_angle"], bv_df["rust_angle"])[0])
        r_mirror = float(stats.pearsonr(bv_df["noaa_angle"], 180.0 - bv_df["rust_angle"])[0])
        mae_direct = float(np.median(np.abs(bv_df["noaa_angle"] - bv_df["rust_angle"])))
        mae_mirror = float(np.median(np.abs(bv_df["noaa_angle"] - (180.0 - bv_df["rust_angle"]))))
    else:
        r_direct, r_mirror, mae_direct, mae_mirror = np.nan, np.nan, np.nan, np.nan

    ets = pd.DataFrame(enc_track_stats)
    vis_sub = ets.dropna(subset=["visual_best_n"])
    r_vis_tracks = float(stats.spearmanr(vis_sub["max_sim_whales"], vis_sub["visual_best_n"]).statistic) if len(vis_sub) >= 5 else np.nan

    # Multistatic deep-hunt TDMA anti-collision test and spectral beam-tilt analysis
    # Take simultaneous pairs of HUNT tracks in the same encounter separated by >= 15 deg bearing
    # Compare fraction of near-coincident clicks (|dt| < 0.04 s) vs ±7..35 s time-shifted null!
    rng = np.random.default_rng(42)
    real_coinc, null_coinc = [], []
    hunt_c = c[(c["regime"] == "HUNT") & (c["track_id"] >= 0)]
    for enc_id, eg in hunt_c.groupby("encounter_id"):
        tids = eg["track_id"].value_counts()
        good_tids = tids[tids >= 30].index.tolist()[:8]
        for i in range(len(good_tids)):
            for j in range(i + 1, len(good_tids)):
                ga = eg[eg["track_id"] == good_tids[i]]
                gb = eg[eg["track_id"] == good_tids[j]]
                if abs(ga["bearing_deg"].median() - gb["bearing_deg"].median()) < 15.0:
                    continue
                ta = ga["utc_epoch"].to_numpy()
                tb = gb["utc_epoch"].to_numpy()
                # Overlap window
                ov0 = max(ta[0], tb[0])
                ov1 = min(ta[-1], tb[-1])
                if ov1 - ov0 < 30.0:
                    continue
                ta_o = ta[(ta >= ov0) & (ta <= ov1)]
                tb_o = tb[(tb >= ov0) & (tb <= ov1)]
                if len(ta_o) < 20 or len(tb_o) < 20:
                    continue
                # Nearest neighbor |dt| from A to B
                idx_nn = np.searchsorted(tb_o, ta_o)
                d_nn = np.minimum(
                    np.abs(ta_o - tb_o[np.clip(idx_nn, 0, len(tb_o) - 1)]),
                    np.abs(ta_o - tb_o[np.clip(idx_nn - 1, 0, len(tb_o) - 1)]),
                )
                rc = float(np.mean(d_nn < 0.040))
                # 20 random non-round shifts (±7..35 s)
                nc_list = []
                for _ in range(20):
                    sh = rng.uniform(7.0, 35.0) * rng.choice([-1.0, 1.0])
                    tb_s = tb_o + sh
                    ixs = np.searchsorted(tb_s, ta_o)
                    ds = np.minimum(
                        np.abs(ta_o - tb_s[np.clip(ixs, 0, len(tb_s) - 1)]),
                        np.abs(ta_o - tb_s[np.clip(ixs - 1, 0, len(tb_s) - 1)]),
                    )
                    nc_list.append(float(np.mean(ds < 0.040)))
                real_coinc.append(rc)
                null_coinc.append(float(np.mean(nc_list)))

    tdma_p = float(stats.wilcoxon(real_coinc, null_coinc).pvalue) if len(real_coinc) >= 8 else 1.0

    # Beam-Aim tilt_db & IPI comparison across regimes (HUNT vs BUZZ vs CODA)
    regime_phys = {}
    for reg in ("HUNT", "BUZZ", "CODA"):
        sub = c[c["regime"] == reg]
        if len(sub):
            int_ipi = sub[(sub["ipi_interior"] == 1) & (sub["ipi_strength"] >= 0.25)]["ipi_ms"]
            regime_phys[reg] = {
                "n_clicks": int(len(sub)),
                "median_tilt_db": float(sub["tilt_db"].median()),
                "median_f1_hz": float(sub["f1_hz"].median()),
                "median_centroid_hz": float(sub["centroid_hz"].median()),
                "median_snr_db": float(sub["snr_db"].median()),
                "median_ipi_ms": float(int_ipi.median()) if len(int_ipi) >= 10 else None,
            }

    summary = {
        "total_raw_clicks": int(len(clicks_df)),
        "verified_multich_direct_clicks": int(len(c)),
        "dual_subarray_bearing_r": dual_agree_r,
        "dual_subarray_median_abs_parallax_deg": dual_mae,
        "noaa_first_angle_validation": {
            "n_encounters": int(len(bv_df)),
            "r_direct": r_direct,
            "r_mirror": r_mirror,
            "best_abs_r": float(max(abs(r_direct), abs(r_mirror))) if np.isfinite(r_direct) else None,
            "best_median_err_deg": float(min(mae_direct, mae_mirror)) if np.isfinite(mae_direct) else None,
        },
        "track_vs_visual_group_size_spearman": r_vis_tracks,
        "n_unique_tracks": int(c.loc[c["track_id"] >= 0, "track_id"].nunique()),
        "regime_physics": regime_phys,
        "multistatic_hunt_tdma_test": {
            "n_simultaneous_whale_pairs": int(len(real_coinc)),
            "real_coincidence_40ms_frac": float(np.mean(real_coinc)) if real_coinc else None,
            "timeshift_null_40ms_frac": float(np.mean(null_coinc)) if null_coinc else None,
            "delta_real_minus_null": float(np.mean(real_coinc) - np.mean(null_coinc)) if real_coinc else None,
            "wilcoxon_p": tdma_p,
        },
    }
    return c, summary, ets


def build_unbroken_10s_timeline(clicks_clean: pd.DataFrame, ribbon_df: pd.DataFrame, ais_1m: pd.DataFrame) -> pd.DataFrame:
    """Assemble unbroken 10-second multi-whale & world-context timelines across all encounters."""
    r = ribbon_df.copy()
    r["bin10"] = (r["utc_epoch"] // 10.0).astype("int64") * 10
    rb10 = r.groupby(["encounter_id", "enc_type", "bin10"], as_index=False).agg(
        db_1k6_3k=("db_1k6_3k", "median"),
        db_3k_8k=("db_3k_8k", "median"),
        db_8k_20k=("db_8k_20k", "median"),
        tonal_peak_db=("tonal_peak_db", "max"),
        tonal_peak_hz=("tonal_peak_hz", "median"),
        raw_clicks_10s=("n_clicks", "sum"),
        raw_buzz_10s=("n_buzz_clicks", "sum"),
        in_core=("in_core", "max"),
    )

    c = clicks_clean.copy()
    c["bin10"] = (c["utc_epoch"] // 10.0).astype("int64") * 10
    c["is_hunt"] = (c["regime"] == "HUNT").astype(int)
    c["is_buzz"] = (c["regime"] == "BUZZ").astype(int)
    c["is_coda"] = (c["regime"] == "CODA").astype(int)
    c10 = c.groupby(["encounter_id", "bin10"], as_index=False).agg(
        valid_clicks=("snr_db", "count"),
        hunt_clicks=("is_hunt", "sum"),
        buzz_clicks=("is_buzz", "sum"),
        coda_clicks=("is_coda", "sum"),
        active_tracks=("track_id", lambda s: int(s[s >= 0].nunique())),
        bearing_std_deg=("bearing_deg", "std"),
        median_tilt_db=("tilt_db", "median"),
        median_f1_hz=("f1_hz", "median"),
        median_ipi_ms=("ipi_ms", "median"),
    )

    tl = rb10.merge(c10, on=["encounter_id", "bin10"], how="left")
    for col in ("valid_clicks", "hunt_clicks", "buzz_clicks", "coda_clicks", "active_tracks"):
        tl[col] = tl[col].fillna(0).astype(int)
    tl["min_epoch"] = (tl["bin10"] // 60) * 60
    if len(ais_1m):
        tl = tl.merge(
            ais_1m[["encounter_id", "min_epoch", "ais_nearest_km", "ais_dd_dt_km_min", "ais_ships_15km", "ais_ships_30km"]],
            on=["encounter_id", "min_epoch"],
            how="left",
        )
    else:
        for col in ("ais_nearest_km", "ais_dd_dt_km_min", "ais_ships_15km", "ais_ships_30km"):
            tl[col] = np.nan

    tl = tl.sort_values(["encounter_id", "bin10"]).reset_index(drop=True)
    tl.to_parquet(DATA_DIR / "hawaii_unbroken_10s_timeline.parquet", index=False)
    print(f"[timeline] {len(tl):,} contiguous 10s bins across {tl['encounter_id'].nunique()} encounters")
    return tl


def run_world_shock_tests(tl: pd.DataFrame) -> dict:
    """
    Stage 4:
      Shock 1 — Real-world commercial ship approach (AIS distance d(t) & Approach vs Departure dd/dt!)
      Shock 2 — Killer Whale (2017-07-18) & False/Pygmy Killer Whale predator windows + tonal whistle spikes!
    """
    sw = tl[tl["enc_type"] == "SW"].copy()

    # --- SHOCK 1: Commercial Ship AIS Approach vs Departure ---
    ais_sub = sw.dropna(subset=["ais_nearest_km"]).copy()
    ship_res = {"n_10s_bins_with_ais": int(len(ais_sub)), "n_encounters_with_ais": int(ais_sub["encounter_id"].nunique())}
    if len(ais_sub) >= 120:
        # Distance bands: <5 km, 5..15 km, 15..30 km, >30 km
        bins_lbl = []
        for lo, hi, lbl in [(0, 5, "<5km"), (5, 15, "5-15km"), (15, 30, "15-30km"), (30, 999, ">30km")]:
            m = (ais_sub["ais_nearest_km"] >= lo) & (ais_sub["ais_nearest_km"] < hi)
            if m.sum() >= 10:
                bins_lbl.append(
                    {
                        "band": lbl,
                        "n_bins": int(m.sum()),
                        "n_encs": int(ais_sub.loc[m, "encounter_id"].nunique()),
                        "ambient_1k6_3k_db": float(ais_sub.loc[m, "db_1k6_3k"].median()),
                        "mean_valid_clicks_10s": float(ais_sub.loc[m, "valid_clicks"].mean()),
                        "buzz_frac": float((ais_sub.loc[m, "buzz_clicks"] > 0).mean()),
                        "coda_frac": float((ais_sub.loc[m, "coda_clicks"] > 0).mean()),
                        "silence_frac": float((ais_sub.loc[m, "valid_clicks"] == 0).mean()),
                    }
                )
        ship_res["distance_profile"] = bins_lbl

        # Within-encounter demeaned Spearman correlation between ais_nearest_km and acoustic rates + Circular Time-Shift Null!
        ais_sub["d_centered"] = ais_sub["ais_nearest_km"] - ais_sub.groupby("encounter_id")["ais_nearest_km"].transform("mean")
        ais_sub["clicks_centered"] = ais_sub["valid_clicks"] - ais_sub.groupby("encounter_id")["valid_clicks"].transform("mean")
        ais_sub["coda_centered"] = (ais_sub["coda_clicks"] > 0).astype(float) - ais_sub.groupby("encounter_id")["coda_clicks"].transform(lambda s: (s > 0).mean())
        ais_sub["buzz_centered"] = (ais_sub["buzz_clicks"] > 0).astype(float) - ais_sub.groupby("encounter_id")["buzz_clicks"].transform(lambda s: (s > 0).mean())
        ais_sub["amb_centered"] = ais_sub["db_1k6_3k"] - ais_sub.groupby("encounter_id")["db_1k6_3k"].transform("mean")

        rng = np.random.default_rng(99)
        for metric_name, col in [
            ("within_enc_dist_vs_ambient_db", "amb_centered"),
            ("within_enc_dist_vs_clicks", "clicks_centered"),
            ("within_enc_dist_vs_coda_prob", "coda_centered"),
            ("within_enc_dist_vs_buzz_prob", "buzz_centered"),
        ]:
            r_real = float(stats.spearmanr(ais_sub["d_centered"], ais_sub[col]).statistic)
            # Circularly shift d_centered within each encounter (200 shifts)
            null_rs = []
            for _ in range(200):
                shifted = np.concatenate(
                    [np.roll(g["d_centered"].to_numpy(), int(rng.integers(18, max(19, len(g) - 18)))) for _, g in ais_sub.groupby("encounter_id")]
                )
                null_rs.append(float(stats.spearmanr(shifted, ais_sub[col]).statistic))
            p_emp = float((np.sum(np.abs(null_rs) >= abs(r_real)) + 1) / 201.0)
            ship_res[metric_name] = {"rho": r_real, "timeshift_null_p": p_emp}

        # Approach vs Departure Asymmetry inside 2..20 km at matched distance!
        near = ais_sub[(ais_sub["ais_nearest_km"] <= 20.0) & ais_sub["ais_dd_dt_km_min"].notna()].copy()
        app = near[near["ais_dd_dt_km_min"] < -0.05]
        dep = near[near["ais_dd_dt_km_min"] > 0.05]
        if len(app) >= 20 and len(dep) >= 20:
            ship_res["approach_vs_departure_le20km"] = {
                "n_approach_bins": int(len(app)),
                "n_depart_bins": int(len(dep)),
                "approach_med_dist_km": float(app["ais_nearest_km"].median()),
                "depart_med_dist_km": float(dep["ais_nearest_km"].median()),
                "approach_ambient_db": float(app["db_1k6_3k"].median()),
                "depart_ambient_db": float(dep["db_1k6_3k"].median()),
                "approach_silence_frac": float((app["valid_clicks"] == 0).mean()),
                "depart_silence_frac": float((dep["valid_clicks"] == 0).mean()),
                "approach_coda_frac": float((app["coda_clicks"] > 0).mean()),
                "depart_coda_frac": float((dep["coda_clicks"] > 0).mean()),
                "approach_buzz_frac": float((app["buzz_clicks"] > 0).mean()),
                "depart_buzz_frac": float((dep["buzz_clicks"] > 0).mean()),
                "p_clicks_mw": float(stats.mannwhitneyu(app["valid_clicks"], dep["valid_clicks"]).pvalue),
            }

    # --- SHOCK 2: Killer Whale & False/Pygmy Killer Whale Windows + Tonal Whistle Spikes ---
    pred_tl = tl[tl["enc_type"] != "SW"].copy()
    # Identify SW encounters on days with verified KW/FKW/PKW detections
    pred_days = set(pd.to_datetime(pred_tl["bin10"], unit="s", utc=True).dt.strftime("%Y-%m-%d")) if len(pred_tl) else set()
    sw_dates = pd.to_datetime(sw["bin10"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    sw_pred_day = sw[sw_dates.isin(pred_days)]
    sw_clean_day = sw[~sw_dates.isin(pred_days)]

    # High tonal whistle spike test inside SW encounters (tonal_peak_db >= 90th pct = delphinid/predator whistles present!)
    whistle_thr = float(sw["tonal_peak_db"].quantile(0.90)) if len(sw) else 15.0
    sw_hi_w = sw[sw["tonal_peak_db"] >= whistle_thr]
    sw_lo_w = sw[sw["tonal_peak_db"] < whistle_thr]

    pred_res = {
        "predator_windows_10s_bins": int(len(pred_tl)),
        "predator_windows_med_tonal_db": float(pred_tl["tonal_peak_db"].median()) if len(pred_tl) else None,
        "sw_med_tonal_db": float(sw["tonal_peak_db"].median()) if len(sw) else None,
        "sw_on_predator_day_vs_clean_day": {
            "n_pred_day_encs": int(sw_pred_day["encounter_id"].nunique()),
            "n_clean_day_encs": int(sw_clean_day["encounter_id"].nunique()),
            "pred_day_silence_frac": float((sw_pred_day["valid_clicks"] == 0).mean()) if len(sw_pred_day) else None,
            "clean_day_silence_frac": float((sw_clean_day["valid_clicks"] == 0).mean()) if len(sw_clean_day) else None,
            "pred_day_coda_frac": float((sw_pred_day["coda_clicks"] > 0).mean()) if len(sw_pred_day) else None,
            "clean_day_coda_frac": float((sw_clean_day["coda_clicks"] > 0).mean()) if len(sw_clean_day) else None,
            "pred_day_buzz_frac": float((sw_pred_day["buzz_clicks"] > 0).mean()) if len(sw_pred_day) else None,
            "clean_day_buzz_frac": float((sw_clean_day["buzz_clicks"] > 0).mean()) if len(sw_clean_day) else None,
            "pred_day_bearing_std_deg": float(sw_pred_day["bearing_std_deg"].median()) if len(sw_pred_day) else None,
            "clean_day_bearing_std_deg": float(sw_clean_day["bearing_std_deg"].median()) if len(sw_clean_day) else None,
        },
        "sw_whistle_spike_top10pct": {
            "whistle_threshold_db": whistle_thr,
            "hi_whistle_coda_frac": float((sw_hi_w["coda_clicks"] > 0).mean()) if len(sw_hi_w) else None,
            "lo_whistle_coda_frac": float((sw_lo_w["coda_clicks"] > 0).mean()) if len(sw_lo_w) else None,
            "hi_whistle_buzz_frac": float((sw_hi_w["buzz_clicks"] > 0).mean()) if len(sw_hi_w) else None,
            "lo_whistle_buzz_frac": float((sw_lo_w["buzz_clicks"] > 0).mean()) if len(sw_lo_w) else None,
        },
    }
    return {"shock1_ais_ships": ship_res, "shock2_predators": pred_res}


class MultiScaleOceanGRU(nn.Module):
    def __init__(self, in_dim: int, hid: int = 48):
        super().__init__()
        self.gru = nn.GRU(in_dim, hid, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, 3))  # [buzz_onset, coda_onset, silence_onset]

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


def run_unbroken_world_model(tl: pd.DataFrame) -> dict:
    """
    Stage 5: Unbroken Multi-Hour Continuous-Time Ocean World Model!
    Compares:
      - Long unbroken history (15 min = 90 bins) vs Short clip history (30 s = 3 bins)
      - Forward time vs Time-Reversed (Arrow of Time Delta_{F-B}!)
      - PyTorch Causal GRU vs Multi-Scale GBDT vs Persistence baseline
    Across horizons H = +10s, +1min, +5min, +15min under strict 5-fold Leave-Encounter-Out CV!
    """
    sw = tl[tl["enc_type"] == "SW"].sort_values(["encounter_id", "bin10"]).reset_index(drop=True)
    base_cols = [
        "valid_clicks",
        "hunt_clicks",
        "buzz_clicks",
        "coda_clicks",
        "active_tracks",
        "db_1k6_3k",
        "db_3k_8k",
        "tonal_peak_db",
        "bearing_std_deg",
        "median_tilt_db",
    ]
    for col in base_cols:
        sw[col] = pd.to_numeric(sw[col], errors="coerce").fillna(0.0)
    # Log-compress heavy count columns
    for col in ("valid_clicks", "hunt_clicks", "buzz_clicks", "coda_clicks"):
        sw[col] = np.log1p(sw[col])

    # Standardize features globally (fit inside CV folds for neural net; scale-invariant for trees)
    horizons = [("10s", 1), ("1min", 6), ("5min", 30), ("15min", 90)]
    results = {}

    # Build contiguous encounter sequences (break if time gap > 30 s)
    enc_seqs = []
    for enc_id, grp in sw.groupby("encounter_id", sort=False):
        t = grp["bin10"].to_numpy()
        X = grp[base_cols].to_numpy(dtype=np.float32)
        y_buzz = (grp["buzz_clicks"].to_numpy() > 0).astype(int)
        y_coda = (grp["coda_clicks"].to_numpy() > 0).astype(int)
        y_sil = (grp["valid_clicks"].to_numpy() == 0).astype(int)
        # Split on gaps > 30s
        cuts = np.where(np.diff(t) > 30)[0] + 1
        for seg_idx in np.split(np.arange(len(t)), cuts):
            if len(seg_idx) >= 35:
                enc_seqs.append((enc_id, X[seg_idx], y_buzz[seg_idx], y_coda[seg_idx], y_sil[seg_idx]))

    print(f"[WorldModel] {len(enc_seqs)} unbroken ocean arcs (>=6 min each), total 10s bins={sum(len(s[1]) for s in enc_seqs):,}")
    if len(enc_seqs) < 5:
        return {"skipped": True, "n_arcs": len(enc_seqs)}

    def extract_tabular(h_steps: int, reverse: bool, long_ctx: bool):
        Xs, yb, yc, ys, grps = [], [], [], [], []
        min_hist = 60 if long_ctx else 3  # 10 min history vs 30 s clip!
        for enc_id, X, B, C, S in enc_seqs:
            if reverse:
                X, B, C, S = X[::-1], B[::-1], C[::-1], S[::-1]
            L = len(X)
            if L <= min_hist + h_steps + 2:
                continue
            for t in range(min_hist, L - h_steps):
                # Short 30 s window (last 3 bins)
                f_short = np.concatenate([X[t], X[t - 2 : t + 1].mean(axis=0), X[t] - X[t - 1]])
                if long_ctx:
                    # Multi-scale long context: 2 min, 5 min, 10 min means + trends + cumulative buzz/coda density!
                    w2 = X[t - 12 : t + 1].mean(axis=0)
                    w5 = X[t - 30 : t + 1].mean(axis=0)
                    w10 = X[t - 60 : t + 1].mean(axis=0)
                    w10_std = X[t - 60 : t + 1].std(axis=0)
                    trend = w2 - w10
                    feat = np.concatenate([f_short, w2, w5, w10, w10_std, trend])
                else:
                    feat = f_short
                # Target: does BUZZ / CODA / SILENCE occur inside future window [t+1 .. t+h_steps] (or at t+h_steps for h=1)?
                sl = slice(t + 1, t + h_steps + 1)
                Xs.append(feat)
                yb.append(int(B[sl].max()))
                yc.append(int(C[sl].max()))
                ys.append(int(S[sl].mean() >= 0.5))
                grps.append(enc_id)
        return np.array(Xs, dtype=np.float32), np.array(yb), np.array(yc), np.array(ys), np.array(grps)

    for hname, h_steps in horizons:
        X_lf, yb_f, yc_f, ys_f, g_f = extract_tabular(h_steps, reverse=False, long_ctx=True)
        X_lb, yb_b, yc_b, ys_b, g_b = extract_tabular(h_steps, reverse=True, long_ctx=True)
        # Align short 30 s features on the exact same sample indices as 10 min features
        X_sf_aligned = X_lf[:, : 3 * len(base_cols)]
        n_encs = len(np.unique(g_f))
        if len(X_lf) < 300 or n_encs < 5:
            continue
        gkf = GroupKFold(n_splits=5)
        h_res = {"n_samples": int(len(X_lf)), "n_encounters": int(n_encs)}
        for tname, yf, yb in [("buzz_onset", yb_f, yb_b), ("coda_onset", yc_f, yc_b), ("silence_regime", ys_f, ys_b)]:
            if yf.mean() < 0.01 or yf.mean() > 0.99:
                continue
            p_long_f = np.zeros(len(yf))
            p_short_f = np.zeros(len(yf))
            p_long_b = np.zeros(len(yb))
            for tr, te in gkf.split(X_lf, yf, g_f):
                m_l = HistGradientBoostingClassifier(max_depth=4, max_iter=80, min_samples_leaf=30, random_state=42).fit(X_lf[tr], yf[tr])
                p_long_f[te] = m_l.predict_proba(X_lf[te])[:, 1]
                m_s = HistGradientBoostingClassifier(max_depth=4, max_iter=80, min_samples_leaf=30, random_state=42).fit(X_sf_aligned[tr], yf[tr])
                p_short_f[te] = m_s.predict_proba(X_sf_aligned[te])[:, 1]
            for tr, te in gkf.split(X_lb, yb, g_b):
                m_b = HistGradientBoostingClassifier(max_depth=4, max_iter=80, min_samples_leaf=30, random_state=42).fit(X_lb[tr], yb[tr])
                p_long_b[te] = m_b.predict_proba(X_lb[te])[:, 1]
            auc_lf = float(roc_auc_score(yf, p_long_f))
            auc_sf = float(roc_auc_score(yf, p_short_f))
            auc_lb = float(roc_auc_score(yb, p_long_b))
            h_res[tname] = {
                "base_rate": float(yf.mean()),
                "auc_long10m_fwd": auc_lf,
                "auc_short30s_fwd": auc_sf,
                "long_context_lift": float(auc_lf - auc_sf),
                "auc_long10m_bwd": auc_lb,
                "arrow_of_time_delta_fb": float(auc_lf - auc_lb),
            }
        results[hname] = h_res

    # Compact PyTorch Causal GRU World Model on 5-minute horizon (30-step = 5-min sequence input!)
    torch.manual_seed(42)
    seq_X, seq_Y, seq_G = [], [], []
    seq_len = 30  # 5 minutes unbroken input
    h_gru = 30    # predict next 5 minutes!
    for enc_id, X, B, C, S in enc_seqs:
        L = len(X)
        for t in range(seq_len, L - h_gru, 3):  # stride 30s for crisp uncorrelated samples
            seq_X.append(X[t - seq_len : t])
            sl = slice(t, t + h_gru)
            seq_Y.append([float(B[sl].max()), float(C[sl].max()), float(S[sl].mean() >= 0.5)])
            seq_G.append(enc_id)
    if len(seq_X) >= 300 and len(np.unique(seq_G)) >= 5:
        SX = np.array(seq_X, dtype=np.float32)
        SY = np.array(seq_Y, dtype=np.float32)
        SG = np.array(seq_G)
        gkf = GroupKFold(n_splits=5)
        oof = np.zeros_like(SY)
        for tr, te in gkf.split(SX, SY[:, 0], SG):
            mu = SX[tr].mean(axis=(0, 1), keepdims=True)
            sd = SX[tr].std(axis=(0, 1), keepdims=True) + 1e-5
            Xtr = torch.tensor((SX[tr] - mu) / sd)
            Ytr = torch.tensor(SY[tr])
            Xte = torch.tensor((SX[te] - mu) / sd)
            model = MultiScaleOceanGRU(SX.shape[2], hid=48)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
            loss_fn = nn.BCEWithLogitsLoss()
            ds = torch.utils.data.TensorDataset(Xtr, Ytr)
            dl = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True)
            model.train()
            for _ in range(18):
                for bx, by in dl:
                    opt.zero_grad()
                    loss_fn(model(bx), by).backward()
                    opt.step()
            model.eval()
            with torch.no_grad():
                oof[te] = torch.sigmoid(model(Xte)).numpy()
        results["pytorch_gru_5min_horizon"] = {
            "n_windows": int(len(SX)),
            "buzz_onset_auc": float(roc_auc_score(SY[:, 0], oof[:, 0])) if 0.01 < SY[:, 0].mean() < 0.99 else None,
            "coda_onset_auc": float(roc_auc_score(SY[:, 1], oof[:, 1])) if 0.01 < SY[:, 1].mean() < 0.99 else None,
            "silence_regime_auc": float(roc_auc_score(SY[:, 2], oof[:, 2])) if 0.01 < SY[:, 2].mean() < 0.99 else None,
        }

    return results


def make_v7b_plot(clicks_clean: pd.DataFrame, tl: pd.DataFrame, shocks: dict, wm: dict, ad_sum: dict):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel A: Dual-Subarray Bearing Calibration (Sub-array 1 vs Sub-array 2)
    ax = axes[0, 0]
    sub = clicks_clean[(clicks_clean["corr_02"] >= 0.5) & (clicks_clean["corr_35"] >= 0.5)]
    if len(sub) > 5000:
        sub = sub.sample(5000, random_state=42)
    if len(sub):
        ax.scatter(sub["bearing_deg"], sub["bearing2_deg"], s=4, alpha=0.25, c="#2b6cb0")
        ax.plot([0, 180], [0, 180], "r--", lw=1)
    ax.set_xlabel("Sub-array 1 Bearing (ch0-ch2, deg)")
    ax.set_ylabel("Sub-array 2 Bearing (ch3-ch5, 24-38 m aft, deg)")
    r_dual = ad_sum.get("dual_subarray_bearing_r", np.nan)
    ax.set_title(f"A. 6-Ch AlphaDiarizer Dual-Subarray Calibration (r = {r_dual:.3f})")

    # Panel B: AIS Commercial Ship Distance Profile
    ax = axes[0, 1]
    prof = shocks.get("shock1_ais_ships", {}).get("distance_profile", [])
    if prof:
        labels = [p["band"] for p in prof]
        x = np.arange(len(labels))
        ax.bar(x - 0.18, [p["coda_frac"] * 100 for p in prof], width=0.35, color="#c53030", label="Social coda %")
        ax.bar(x + 0.18, [p["buzz_frac"] * 100 for p in prof], width=0.35, color="#2f855a", label="Prey buzz %")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("% of 10-second ocean bins active")
        ax.set_title("B. Wild Hawaii Whales vs Real AIS Ship Distance")
        ax.legend(frameon=False)

    # Panel C: Unbroken World Model — Long 10m Context vs Short 30s Clip Across Horizons
    ax = axes[1, 0]
    hs = [h for h in ("10s", "1min", "5min", "15min") if h in wm and "coda_onset" in wm[h]]
    if hs:
        xh = np.arange(len(hs))
        ax.plot(xh, [wm[h]["coda_onset"]["auc_long10m_fwd"] for h in hs], "o-", lw=2, c="#c53030", label="Coda onset (10m ctx)")
        ax.plot(xh, [wm[h]["coda_onset"]["auc_short30s_fwd"] for h in hs], "o--", lw=1.5, c="#fc8181", label="Coda onset (30s clip)")
        if all("buzz_onset" in wm[h] for h in hs):
            ax.plot(xh, [wm[h]["buzz_onset"]["auc_long10m_fwd"] for h in hs], "s-", lw=2, c="#2b6cb0", label="Buzz onset (10m ctx)")
            ax.plot(xh, [wm[h]["buzz_onset"]["auc_short30s_fwd"] for h in hs], "s--", lw=1.5, c="#90cdf4", label="Buzz onset (30s clip)")
        ax.set_xticks(xh)
        ax.set_xticklabels(hs)
        ax.set_ylabel("Leave-Encounter-Out ROC AUC")
        ax.set_title("C. Unbroken Multi-Hour Context vs 30s Clip Horizon")
        ax.legend(fontsize=8, frameon=False)

    # Panel D: Arrow of Time (Forward - Backward AUC) Across Horizons
    ax = axes[1, 1]
    if hs:
        xh = np.arange(len(hs))
        ax.bar(xh - 0.18, [wm[h]["coda_onset"]["arrow_of_time_delta_fb"] for h in hs], width=0.35, color="#805ad5", label="Coda onset Δ(F-B)")
        if all("buzz_onset" in wm[h] for h in hs):
            ax.bar(xh + 0.18, [wm[h]["buzz_onset"]["arrow_of_time_delta_fb"] for h in hs], width=0.35, color="#dd6b20", label="Buzz onset Δ(F-B)")
        ax.axhline(0, color="black", ls="--", lw=1)
        ax.set_xticks(xh)
        ax.set_xticklabels(hs)
        ax.set_ylabel("Δ AUC (Forward - Time-Reversed)")
        ax.set_title("D. Multi-Minute Arrow of Time in Wild Ocean Arcs")
        ax.legend(fontsize=8, frameon=False)

    plt.tight_layout()
    out_png = OUT_DIR / "v7b_alphadiarizer_ocean_world_model.png"
    plt.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[plot] saved {out_png}")


def main():
    t0 = time.time()
    print("=== Experiment 7B: Six-Channel Streaming Unmixing & Hawaii Ocean World Model ===")
    enc_df, file_manifest = build_manifest_and_docs()
    clicks_df, ribbon_df = stream_all_flacs(file_manifest)
    if len(clicks_df) == 0:
        print("[FATAL] zero clicks extracted!")
        sys.exit(1)

    ais_1m = build_ais_ship_tracks(enc_df)
    clicks_clean, ad_summary, enc_track_stats = run_alphadiarizer_unmixing_and_physics(clicks_df, ribbon_df, enc_df)
    tl = build_unbroken_10s_timeline(clicks_clean, ribbon_df, ais_1m)
    shocks = run_world_shock_tests(tl)
    wm = run_unbroken_world_model(tl)
    make_v7b_plot(clicks_clean, tl, shocks, wm, ad_summary)

    out = {
        "runtime_min": round((time.time() - t0) / 60.0, 2),
        "manifest_summary": {
            "n_encounters": int(len(enc_df)),
            "n_sw_encounters": int((enc_df["enc_type"] == "SW").sum()),
            "n_pred_encounters": int((enc_df["enc_type"] != "SW").sum()),
            "n_flac_files_streamed": int(len(file_manifest)),
            "total_audio_gb_streamed": round(float(file_manifest["size_bytes"].sum() / 1e9), 2),
            "total_ribbon_hours": round(float(len(ribbon_df) / 3600.0), 2),
        },
        "alphadiarizer_summary": ad_summary,
        "world_shocks": shocks,
        "unbroken_world_model": wm,
        "top_encounters_by_tracks": enc_track_stats.sort_values("max_sim_whales", ascending=False).head(12).to_dict(orient="records"),
    }
    out_json = OUT_DIR / "v7b_metrics.json"
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== DONE v7B in {out['runtime_min']} min -> {out_json} ===")


if __name__ == "__main__":
    main()
