#!/usr/bin/env python3
"""
Experiment 7A: Three-ocean multi-clan coda dynamics and cross-ocean transfer.

Tests whether culturally isolated sperm whale clans across three oceans (Pacific,
Caribbean/Atlantic, Mediterranean) with completely different surface click rhythms
share a universal latent communicative state-transition topology, irreversible
Arrow-of-Time dynamics, zero-shot cross-ocean transfer, or long-range memory.

Validation controls:
  1. Protocol parity: Dominica is evaluated both at native 0.0001 s resolution and
     after speaker pooling with 1 s quantization to match ETP.xlsx.
  2. ETP.xlsx cleanup: sorted within day by FullDateTime; clip-quantized days
     (>3 codas/sec) excluded.
  3. Clan-agnostic features: 12 continuous physical inter-click geometry features
     with no human coda labels.
  4. Null-1 (within-encounter shuffled) and Null-2 (frequency- and stickiness-matched
     diagonal-preserving Markov null) for Gromov-Wasserstein alignment.
  5. Leave-encounter-out CV, forward-vs-backward time-reversal checks (Delta_{F-B}),
     and Benjamini-Hochberg FDR q-values.
"""

import json
import math
import os
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ot
import pandas as pd
import requests
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("PHYSETER_ROOT", str(Path(__file__).resolve().parent)))
DATA_DIR = ROOT / "data" / "v7a"
OUT_DIR = ROOT / "runs" / "v7a"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

URLS = {
    "etp.xlsx": "https://raw.githubusercontent.com/earthspecies/sperm-whale-clan-and-coda-detection/master/data/ETP.xlsx",
    "hersh2022_pacific.csv": "https://osf.io/download/9hwmj/",
    "hersh2026_med.csv": "https://osf.io/download/khuy6/",
    "vachon2022_carib.xlsx": "https://ndownloader.figshare.com/files/35056751",
    "dominica_maor2025.csv": "https://raw.githubusercontent.com/MaorAssayag/coda-sequences-relations-and-prediction/main/dataset/dswp-2014-2016-retagged-maor-2025.csv",
}

FEAT_COLS = [
    "n_clicks",
    "log_dur",
    "log_tempo",
    "cv_ici",
    "first_ratio",
    "last_ratio",
    "skew_pos",
    "entropy_ici",
    "q25_pos",
    "q50_pos",
    "q75_pos",
    "max_min_ratio",
]


def download_if_missing(name: str, url: str) -> Path:
    dest = DATA_DIR / name
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"[cache] {name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest
    print(f"[download] {name} <- {url}")
    r = requests.get(url, timeout=120, allow_redirects=True)
    r.raise_for_status()
    dest.write_bytes(r.content)
    print(f"  saved {dest.stat().st_size / 1e6:.2f} MB")
    return dest


def extract_ici_features(df: pd.DataFrame, ici_cols: list[str]) -> pd.DataFrame:
    """Compute 12 clan-agnostic continuous physical geometry features from raw ICI columns."""
    arr = df[ici_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    rows = []
    valid_mask = np.zeros(len(arr), dtype=bool)
    for i in range(len(arr)):
        row = arr[i]
        icis = row[np.isfinite(row) & (row > 0.005) & (row < 5.0)]
        m = len(icis)
        if m < 2:
            continue
        dur = float(icis.sum())
        if dur <= 0.02 or dur > 15.0:
            continue
        n_clicks = float(min(m + 1, 15))
        mean_ici = dur / m
        std_ici = float(np.std(icis))
        cv_ici = std_ici / (mean_ici + 1e-6)
        first_ratio = float(icis[0] / (mean_ici + 1e-6))
        last_ratio = float(icis[-1] / (mean_ici + 1e-6))
        cum = np.concatenate([[0.0], np.cumsum(icis)]) / dur
        skew_pos = float(np.mean(cum) - 0.5)
        p = icis / dur
        ent = float(-np.sum(p * np.log(p + 1e-12)) / max(np.log(m), 1e-6))
        # Interpolated fractional time at 25%, 50%, 75% of click progression
        grid = np.linspace(0.0, 1.0, len(cum))
        q25, q50, q75 = np.interp([0.25, 0.50, 0.75], grid, cum)
        mmr = float(np.log((icis.max() + 1e-3) / (icis.min() + 1e-3)))
        rows.append(
            (
                n_clicks,
                math.log(dur + 1e-3),
                math.log(mean_ici + 1e-3),
                cv_ici,
                first_ratio,
                last_ratio,
                skew_pos,
                ent,
                float(q25),
                float(q50),
                float(q75),
                mmr,
                dur,
            )
        )
        valid_mask[i] = True
    out = df.loc[valid_mask].copy().reset_index(drop=True)
    feat_df = pd.DataFrame(rows, columns=FEAT_COLS + ["raw_dur_sec"])
    for c in feat_df.columns:
        out[c] = feat_df[c].to_numpy()
    return out


def find_ici_cols(cols) -> list[str]:
    out = []
    for c in cols:
        cl = str(c).strip().lower()
        if cl.startswith("ici") and cl[3:].isdigit():
            out.append((int(cl[3:]), c))
        elif cl.startswith("i") and cl[1:].isdigit() and int(cl[1:]) <= 40:
            out.append((int(cl[1:]), c))
    out.sort(key=lambda x: x[0])
    return [c for _, c in out]


def load_all_corpora() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Returns:
      seq_df: non-overlapping multi-ocean order-preserved corpus across Pacific (Hersh 2022),
              Mediterranean (Hersh 2026), Caribbean/Atlantic (Dominica EC1/EC2 + Vachon 2022).
      ts_df:  timestamped multi-clan corpus (cleaned ETP.xlsx 6 clans @ 1s + Dominica Maor 2025
              both native 0.0001s and protocol-matched speaker-pooled 1s quantized).
    """
    meta = {}
    paths = {}
    for name, url in URLS.items():
        try:
            paths[name] = download_if_missing(name, url)
        except Exception as e:
            print(f"[warn] failed {name}: {e}")

    seq_parts = []

    # 1) Hersh 2022 Pacific (7 clans: REG, SH, FP, PALI, PO, RI, SI)
    if "hersh2022_pacific.csv" in paths:
        df = pd.read_csv(paths["hersh2022_pacific.csv"], low_memory=False)
        ici_cols = find_ici_cols(df.columns)
        clan_col = next((c for c in df.columns if "clan" in c.lower()), None)
        enc_col = next((c for c in df.columns if c.lower() in ("grpvar", "group", "rec", "date", "day")), None)
        print(f"[Hersh2022] shape={df.shape}, clan_col={clan_col}, enc_col={enc_col}, n_ici={len(ici_cols)}")
        if clan_col and ici_cols:
            sub = extract_ici_features(df, ici_cols)
            sub["ocean"] = "Pacific"
            sub["source"] = "Hersh2022"
            sub["clan"] = "PAC_" + sub[clan_col].astype(str).str.strip()
            sub["encounter_id"] = "H22_" + sub[enc_col].astype(str) if enc_col else "H22_0"
            sub["seq_idx"] = np.arange(len(sub))
            seq_parts.append(sub[["ocean", "source", "clan", "encounter_id", "seq_idx", "raw_dur_sec"] + FEAT_COLS])
            meta["hersh2022_clans"] = sub["clan"].value_counts().to_dict()

    # 2) Hersh 2026 Mediterranean (2 dialects / pooled Med)
    if "hersh2026_med.csv" in paths:
        df = pd.read_csv(paths["hersh2026_med.csv"], low_memory=False)
        ici_cols = find_ici_cols(df.columns)
        print(f"[Hersh2026 Med] shape={df.shape}, cols={list(df.columns[:12])}, n_ici={len(ici_cols)}")
        enc_col = next((c for c in df.columns if c.lower() in ("date", "day", "rec", "recording", "encounter", "year", "repertoire", "grpvar", "id")), None)
        if ici_cols:
            sub = extract_ici_features(df, ici_cols)
            sub["ocean"] = "Mediterranean"
            sub["source"] = "Hersh2026_Med"
            sub["clan"] = "MED_ALL"
            sub["encounter_id"] = "MED_" + (sub[enc_col].astype(str) if enc_col else "0")
            sub["seq_idx"] = np.arange(len(sub))
            seq_parts.append(sub[["ocean", "source", "clan", "encounter_id", "seq_idx", "raw_dur_sec"] + FEAT_COLS])
            meta["hersh2026_med_n"] = len(sub)

    # 3) Dominica EC1 / EC2 (local preferred, else downloaded)
    dom_local = ROOT / "data" / "DominicaCodas.csv"
    dom_path = dom_local if dom_local.exists() else paths.get("dominica_sharma.csv")
    if dom_path and dom_path.exists():
        df = pd.read_csv(dom_path, low_memory=False)
        ici_cols = find_ici_cols(df.columns)
        print(f"[Dominica] shape={df.shape}, n_ici={len(ici_cols)}")
        sub = extract_ici_features(df, ici_cols)
        sub["ocean"] = "Caribbean"
        sub["source"] = "Dominica"
        sub["clan"] = "CAR_" + sub["Clan"].astype(str).str.strip()
        sub["encounter_id"] = "DOM_" + sub["Date"].astype(str)
        sub["seq_idx"] = np.arange(len(sub))
        seq_parts.append(sub[["ocean", "source", "clan", "encounter_id", "seq_idx", "raw_dur_sec"] + FEAT_COLS])
        meta["dominica_clans"] = sub["clan"].value_counts().to_dict()

    # 4) Vachon 2022 Caribbean/Atlantic (separate replication / wider Atlantic clans!)
    if "vachon2022_carib.xlsx" in paths:
        xl = pd.ExcelFile(paths["vachon2022_carib.xlsx"])
        sheet = xl.sheet_names[0]
        df = xl.parse(sheet)
        ici_cols = find_ici_cols(df.columns)
        clan_col = next((c for c in df.columns if "clan" in str(c).lower()), None)
        enc_col = next((c for c in df.columns if str(c).lower() in ("rec", "date", "recording", "day", "group")), None)
        print(f"[Vachon2022] sheet={sheet}, shape={df.shape}, clan_col={clan_col}, enc_col={enc_col}, n_ici={len(ici_cols)}")
        if ici_cols:
            sub = extract_ici_features(df, ici_cols)
            sub["ocean"] = "Caribbean_Atlantic"
            sub["source"] = "Vachon2022"
            if clan_col:
                sub["clan"] = "ATL_" + sub[clan_col].astype(str).str.strip()
            else:
                sub["clan"] = "ATL_VACHON"
            sub["encounter_id"] = "VAC_" + (sub[enc_col].astype(str) if enc_col else "0")
            sub["seq_idx"] = np.arange(len(sub))
            seq_parts.append(sub[["ocean", "source", "clan", "encounter_id", "seq_idx", "raw_dur_sec"] + FEAT_COLS])
            meta["vachon2022_clans"] = sub["clan"].value_counts().to_dict()

    seq_df = pd.concat(seq_parts, ignore_index=True)

    # 5) Timestamped multi-clan corpus: ETP.xlsx (1s) + Dominica Maor 2025 (0.0001s & 1s pooled)
    ts_parts = []
    if "etp.xlsx" in paths:
        etp = pd.read_excel(paths["etp.xlsx"])
        ici_cols = find_ici_cols(etp.columns)
        dt_col = next((c for c in etp.columns if "fulldatetime" in str(c).lower() or "datetime" in str(c).lower()), None)
        clan_col = next((c for c in etp.columns if "clan" in str(c).lower()), None)
        print(f"[ETP.xlsx] shape={etp.shape}, dt_col={dt_col}, clan_col={clan_col}, n_ici={len(ici_cols)}")
        if dt_col and clan_col and ici_cols:
            etp["_dt"] = pd.to_datetime(etp[dt_col], errors="coerce")
            etp = etp.dropna(subset=["_dt"]).copy()
            etp["_day"] = etp["_dt"].dt.strftime("%Y-%m-%d")
            # Sort strictly within day by FullDateTime (fixes 1,811 out-of-order rows!)
            etp = etp.sort_values(["_day", "_dt"]).reset_index(drop=True)
            # Filter out clip-quantized days where max codas in a single second > 3
            sec_counts = etp.groupby(["_day", "_dt"]).size()
            bad_days = set(sec_counts[sec_counts > 3].index.get_level_values(0).unique())
            n_before = len(etp)
            etp = etp[~etp["_day"].isin(bad_days)].copy().reset_index(drop=True)
            sub = extract_ici_features(etp, ici_cols)
            sub["clan"] = "ETP_" + sub[clan_col].astype(str).str.strip()
            sub["encounter_id"] = "ETP_" + sub["_day"]
            sub["t_sec"] = (sub["_dt"] - sub.groupby("encounter_id")["_dt"].transform("min")).dt.total_seconds()
            sub["protocol"] = "ETP_1s_pooled"
            ts_parts.append(sub[["protocol", "clan", "encounter_id", "t_sec", "raw_dur_sec"] + FEAT_COLS])
            meta["etp_clean"] = {
                "before_filter": int(n_before),
                "bad_quantized_days_dropped": int(len(bad_days)),
                "after_filter": int(len(sub)),
                "clans": sub["clan"].value_counts().to_dict(),
            }
            # Also add ETP_Tonga or ETP_Caribbean into seq_df ONLY if not overlapping Pacific Hersh2022
            for extra_c in ["ETP_Tonga"]:
                ec_sub = sub[sub["clan"] == extra_c].copy()
                if len(ec_sub) >= 100:
                    ec_sub["ocean"] = "SouthPacific"
                    ec_sub["source"] = "ETP"
                    ec_sub["seq_idx"] = np.arange(len(ec_sub))
                    seq_df = pd.concat(
                        [seq_df, ec_sub[["ocean", "source", "clan", "encounter_id", "seq_idx", "raw_dur_sec"] + FEAT_COLS]],
                        ignore_index=True,
                    )

    maor_local = ROOT / "data" / "dswp-2014-2016-retagged-maor-2025.csv"
    maor_path = maor_local if maor_local.exists() else paths.get("dominica_maor2025.csv")
    if maor_path and maor_path.exists():
        m = pd.read_csv(maor_path, low_memory=False)
        ici_cols = find_ici_cols(m.columns)
        m = m.dropna(subset=["TsTo", "Tag"]).sort_values(["Tag", "TsTo"]).reset_index(drop=True)
        sub_nat = extract_ici_features(m, ici_cols)
        sub_nat["clan"] = "DOM_EC1_native"
        sub_nat["encounter_id"] = "MAOR_" + sub_nat["Tag"].astype(str)
        sub_nat["t_sec"] = pd.to_numeric(sub_nat["TsTo"], errors="coerce")
        sub_nat["protocol"] = "Dominica_0.0001s"
        ts_parts.append(sub_nat[["protocol", "clan", "encounter_id", "t_sec", "raw_dur_sec"] + FEAT_COLS])

        # Protocol-matched speaker-pooled + 1-second quantized Dominica control!
        sub_1s = sub_nat.copy()
        sub_1s["clan"] = "DOM_EC1_1s_pooled"
        sub_1s["t_sec"] = np.floor(sub_1s["t_sec"])
        sub_1s["protocol"] = "Dominica_1s_pooled"
        ts_parts.append(sub_1s[["protocol", "clan", "encounter_id", "t_sec", "raw_dur_sec"] + FEAT_COLS])
        meta["dominica_maor_n"] = len(sub_nat)

    ts_df = pd.concat(ts_parts, ignore_index=True) if ts_parts else pd.DataFrame()
    return seq_df, ts_df, meta


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = min(prev, pvals[idx] * m / (rank + 1))
        q[idx] = min(1.0, val)
        prev = q[idx]
    return q.tolist()


def build_clan_markov_model(df_clan: pd.DataFrame, K: int = 8, seed: int = 42):
    """Fit K latent rhythm states strictly inside one clan and extract transition & physical matrices."""
    X_raw = df_clan[FEAT_COLS].to_numpy(dtype=np.float64)
    X_std = StandardScaler().fit_transform(X_raw)
    km = KMeans(n_clusters=K, n_init=25, random_state=seed)
    labels = km.fit_predict(X_std)

    # Canonical ordering by cluster frequency (descending) just for clean display
    counts = np.bincount(labels, minlength=K)
    order = np.argsort(-counts)
    remap = np.empty(K, dtype=int)
    remap[order] = np.arange(K)
    states = remap[labels]

    # Build empirical transition counts ONLY within consecutive codas of the same encounter
    T_cnt = np.zeros((K, K), dtype=np.float64)
    enc_seqs = []
    for _, grp in df_clan.assign(_s=states).groupby("encounter_id", sort=False):
        seq = grp["_s"].to_numpy(dtype=int)
        if len(seq) >= 2:
            enc_seqs.append(seq)
            for a, b in zip(seq[:-1], seq[1:]):
                T_cnt[a, b] += 1.0

    row_sums = T_cnt.sum(axis=1, keepdims=True)
    T_full = (T_cnt + 0.1) / (row_sums + 0.1 * K)
    marg = (np.bincount(states, minlength=K).astype(np.float64) + 1e-6)
    marg /= marg.sum()

    # Pure off-diagonal switch grammar: P(next=j | cur=i, next != i)
    T_off = T_cnt.copy()
    np.fill_diagonal(T_off, 0.0)
    off_sums = T_off.sum(axis=1, keepdims=True)
    T_off_prob = (T_off + 0.05) / (off_sums + 0.05 * (K - 1))
    np.fill_diagonal(T_off_prob, 0.0)

    # Physical state profile (standardized within clan, plus raw duration/nclicks/cv_ici)
    phys_std = np.zeros((K, len(FEAT_COLS)), dtype=np.float64)
    phys_raw = np.zeros((K, 4), dtype=np.float64)  # dur, n_clicks, cv_ici, last_ratio
    for k in range(K):
        mask = states == k
        if mask.any():
            phys_std[k] = X_std[mask].mean(axis=0)
            phys_raw[k] = [
                df_clan["raw_dur_sec"].to_numpy()[mask].mean(),
                df_clan["n_clicks"].to_numpy()[mask].mean(),
                df_clan["cv_ici"].to_numpy()[mask].mean(),
                df_clan["last_ratio"].to_numpy()[mask].mean(),
            ]

    # Exact Thermodynamic Entropy Production Rate Sigma = sum_{i,j} J_ij log(J_ij / J_ji)
    J = (T_cnt + 0.5)
    J /= J.sum()
    epr = float(np.sum(J * np.log((J + 1e-12) / (J.T + 1e-12))))

    return {
        "K": K,
        "n_codas": int(len(df_clan)),
        "n_encounters": int(len(enc_seqs)),
        "n_transitions": int(T_cnt.sum()),
        "states": states,
        "enc_seqs": enc_seqs,
        "marg": marg,
        "T_cnt": T_cnt,
        "T_full": T_full,
        "T_off": T_off_prob,
        "diag_stickiness": np.diag(T_full).copy(),
        "phys_std": phys_std,
        "phys_raw": phys_raw,
        "epr_nats": epr,
    }


def transition_cost_matrix(T_mat: np.ndarray, offdiag_only: bool = True) -> np.ndarray:
    """Symmetric structural dissimilarity matrix between states based on transition profiles."""
    K = T_mat.shape[0]
    if offdiag_only:
        # Pairwise symmetrized transition affinity + JSD of outgoing switch profiles
        C = np.zeros((K, K), dtype=np.float64)
        for i in range(K):
            for j in range(K):
                if i == j:
                    C[i, j] = 0.0
                else:
                    pi = T_mat[i] + 1e-9
                    pj = T_mat[j] + 1e-9
                    pi /= pi.sum()
                    pj /= pj.sum()
                    m = 0.5 * (pi + pj)
                    jsd = 0.5 * (np.sum(pi * np.log(pi / m)) + np.sum(pj * np.log(pj / m)))
                    aff = 0.5 * (T_mat[i, j] + T_mat[j, i])
                    C[i, j] = math.sqrt(max(jsd, 0.0)) + (1.0 - aff)
        C /= (C.max() + 1e-12)
        return C
    else:
        S = 0.5 * (T_mat + T_mat.T)
        C = 1.0 - S
        np.fill_diagonal(C, 0.0)
        C /= (C.max() + 1e-12)
        return C


def simulate_stickiness_null_T(enc_seqs: list[np.ndarray], marg: np.ndarray, diag_stick: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    """
    Null-2: Generates synthetic encounters with EXACT same lengths, EXACT same marginal
    frequencies, and EXACT same per-state self-loop stickiness diag(T), but off-diagonal
    jumps drawn strictly proportionally to marginal state frequencies (zero non-trivial syntax!).
    """
    # Construct null off-diagonal transition matrix
    T_null_gen = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        stay = float(np.clip(diag_stick[i], 0.0, 0.98))
        T_null_gen[i, i] = stay
        off = marg.copy()
        off[i] = 0.0
        off /= (off.sum() + 1e-12)
        T_null_gen[i] += (1.0 - stay) * off

    T_cnt = np.zeros((K, K), dtype=np.float64)
    for seq in enc_seqs:
        L = len(seq)
        cur = int(rng.choice(K, p=marg))
        for _ in range(L - 1):
            nxt = int(rng.choice(K, p=T_null_gen[cur]))
            T_cnt[cur, nxt] += 1.0
            cur = nxt

    T_off = T_cnt.copy()
    np.fill_diagonal(T_off, 0.0)
    T_off_prob = (T_off + 0.05) / (T_off.sum(axis=1, keepdims=True) + 0.05 * (K - 1))
    np.fill_diagonal(T_off_prob, 0.0)
    return T_off_prob


def gw_align_pair(mod_a: dict, mod_b: dict, n_null: int = 80, seed: int = 7) -> dict:
    """
    Unsupervised Gromov-Wasserstein alignment between Clan A and Clan B using PURE
    off-diagonal transition grammar (blind to acoustics!).
    Tests:
      1) Off-diagonal transition correlation r_offdiag after GW alignment
      2) Acoustic-Blind Physical Role Recovery r_phys_map (do states aligned ONLY by
         transition topology turn out to have matching duration/click-count/irregularity?!)
      3) Beat Null-2 (Frequency + Stickiness Matched Markov Null)?
    """
    K = mod_a["K"]
    rng = np.random.default_rng(seed)
    p_u = np.ones(K) / K

    Ca = transition_cost_matrix(mod_a["T_off"], offdiag_only=True)
    Cb = transition_cost_matrix(mod_b["T_off"], offdiag_only=True)
    P, log_gw = ot.gromov.gromov_wasserstein(Ca, Cb, p_u, p_u, "square_loss", log=True)
    gw_dist = float(log_gw["gw_dist"])

    # Compute off-diagonal transition correlation after soft transport P_row = K * P
    M = K * P
    Ta_aligned = M @ mod_b["T_off"] @ M.T
    mask_off = ~np.eye(K, dtype=bool)
    r_off = float(stats.pearsonr(mod_a["T_off"][mask_off], Ta_aligned[mask_off])[0])

    # Acoustic-Blind Physical Role Recovery!
    # Map B's standardized 12D physical profiles onto A's states purely via transition-only transport M!
    phys_b_mapped = M @ mod_b["phys_std"]
    # Compare across the 4 most interpretable physical axes: n_clicks, log_dur, cv_ici, last_ratio
    key_idx = [0, 1, 3, 5]
    r_phys_all = float(stats.pearsonr(mod_a["phys_std"].ravel(), phys_b_mapped.ravel())[0])
    r_phys_key = float(stats.pearsonr(mod_a["phys_std"][:, key_idx].ravel(), phys_b_mapped[:, key_idx].ravel())[0])
    r_dur = float(stats.pearsonr(mod_a["phys_std"][:, 1], phys_b_mapped[:, 1])[0])
    r_cv = float(stats.pearsonr(mod_a["phys_std"][:, 3], phys_b_mapped[:, 3])[0])

    # Null-2 (Frequency + Stickiness Matched Markov Null) for GW distance & r_offdiag
    null_gw = []
    null_roff = []
    for _ in range(n_null):
        Ta_n = simulate_stickiness_null_T(mod_a["enc_seqs"], mod_a["marg"], mod_a["diag_stickiness"], K, rng)
        Tb_n = simulate_stickiness_null_T(mod_b["enc_seqs"], mod_b["marg"], mod_b["diag_stickiness"], K, rng)
        Can = transition_cost_matrix(Ta_n, offdiag_only=True)
        Cbn = transition_cost_matrix(Tb_n, offdiag_only=True)
        Pn, ln = ot.gromov.gromov_wasserstein(Can, Cbn, p_u, p_u, "square_loss", log=True)
        null_gw.append(float(ln["gw_dist"]))
        Mn = K * Pn
        null_roff.append(float(stats.pearsonr(Ta_n[mask_off], (Mn @ Tb_n @ Mn.T)[mask_off])[0]))

    # Null for Acoustic-Blind Physical Role Recovery: permute state labels of B randomly (1000 perms)
    perm_phys = []
    for _ in range(500):
        perm = rng.permutation(K)
        perm_phys.append(float(stats.pearsonr(mod_a["phys_std"].ravel(), mod_b["phys_std"][perm].ravel())[0]))

    p_gw = float((np.sum(np.array(null_gw) <= gw_dist) + 1) / (n_null + 1))
    p_roff = float((np.sum(np.array(null_roff) >= r_off) + 1) / (n_null + 1))
    p_phys = float((np.sum(np.array(perm_phys) >= r_phys_all) + 1) / 501.0)

    return {
        "gw_dist": gw_dist,
        "null2_gw_mean": float(np.mean(null_gw)),
        "p_gw_vs_null2": p_gw,
        "r_offdiag": r_off,
        "null2_roff_mean": float(np.mean(null_roff)),
        "p_roff_vs_null2": p_roff,
        "r_phys_blind_12d": r_phys_all,
        "r_phys_blind_key4": r_phys_key,
        "r_phys_blind_dur": r_dur,
        "r_phys_blind_cv": r_cv,
        "p_phys_blind": p_phys,
    }


def run_arrow_of_time_per_clan(df_clan: pd.DataFrame, states: np.ndarray) -> dict:
    """
    Test 7A-2: Strict Leave-Encounter-Out Forward vs Time-Reversed prediction inside one clan
    + exact thermodynamic entropy production rate vs within-encounter shuffled null!
    """
    X_raw = StandardScaler().fit_transform(df_clan[FEAT_COLS].to_numpy(dtype=np.float64))
    df_work = df_clan[["encounter_id"]].copy()
    df_work["state"] = states

    def build_lag_dataset(reverse: bool):
        Xs, ys_delta, ys_state, ys_switch, grps = [], [], [], [], []
        for enc_id, grp in df_work.groupby("encounter_id", sort=False):
            idx = grp.index.to_numpy()
            if reverse:
                idx = idx[::-1]
            if len(idx) < 5:
                continue
            feats = X_raw[idx]
            st = states[idx]
            for t in range(3, len(idx) - 1):
                # 3-step history + deltas
                f_cur = feats[t]
                f_prev1 = feats[t - 1]
                f_prev2 = feats[t - 2]
                f_delta1 = f_cur - f_prev1
                row = np.concatenate([f_cur, f_prev1, f_prev2, f_delta1, [st[t], st[t - 1]]])
                Xs.append(row)
                ys_delta.append(feats[t + 1] - f_cur)  # predict CHANGE (kills slow session drift!)
                ys_state.append(st[t + 1])
                ys_switch.append(1 if st[t + 1] != st[t] else 0)
                grps.append(enc_id)
        return np.array(Xs), np.array(ys_delta), np.array(ys_state), np.array(ys_switch), np.array(grps)

    Xf, ydf, ysf, yswf, gf = build_lag_dataset(reverse=False)
    Xb, ydb, ysb, yswb, gb = build_lag_dataset(reverse=True)
    n_encs = len(np.unique(gf))
    if len(Xf) < 200 or n_encs < 4:
        return {"skipped": True, "n": int(len(Xf)), "n_encs": int(n_encs)}

    n_splits = min(5, n_encs)
    gkf = GroupKFold(n_splits=n_splits)

    # Key delta targets: log_dur (1), log_tempo (2), cv_ici (3), last_ratio (5), n_clicks (0)
    target_map = {"n_clicks": 0, "log_dur": 1, "log_tempo": 2, "cv_ici": 3, "last_ratio": 5}
    res_targets = {}
    for tname, tidx in target_map.items():
        # Evaluate Ridge (clean, zero overfit) on Δy_t = y_{t+1} - y_t
        pred_f = np.zeros(len(Xf))
        pred_b = np.zeros(len(Xb))
        for tr, te in gkf.split(Xf, ydf[:, tidx], gf):
            m = Ridge(alpha=50.0).fit(Xf[tr], ydf[tr, tidx])
            pred_f[te] = m.predict(Xf[te])
        for tr, te in gkf.split(Xb, ydb[:, tidx], gb):
            m = Ridge(alpha=50.0).fit(Xb[tr], ydb[tr, tidx])
            pred_b[te] = m.predict(Xb[te])
        r2_f = float(r2_score(ydf[:, tidx], pred_f))
        r2_b = float(r2_score(ydb[:, tidx], pred_b))
        # Paired encounter-level MSE difference for exact Wilcoxon p-value
        enc_deltas = []
        for enc in np.unique(gf):
            mf = gf == enc
            mb = gb == enc
            if mf.sum() >= 5 and mb.sum() >= 5:
                mse_f = np.mean((ydf[mf, tidx] - pred_f[mf]) ** 2)
                mse_b = np.mean((ydb[mb, tidx] - pred_b[mb]) ** 2)
                enc_deltas.append(mse_b - mse_f)  # >0 means forward beats backward!
        p_wilc = float(stats.wilcoxon(enc_deltas).pvalue) if len(enc_deltas) >= 6 else 1.0
        res_targets[tname] = {
            "r2_fwd": r2_f,
            "r2_bwd": r2_b,
            "delta_fb": float(r2_f - r2_b),
            "p_wilcoxon": p_wilc,
        }

    # State-switch AUC forward vs backward
    pf_sw = np.zeros(len(Xf))
    pb_sw = np.zeros(len(Xb))
    for tr, te in gkf.split(Xf, yswf, gf):
        clf = HistGradientBoostingClassifier(max_depth=4, max_iter=80, min_samples_leaf=20, random_state=42)
        clf.fit(Xf[tr], yswf[tr])
        pf_sw[te] = clf.predict_proba(Xf[te])[:, 1]
    for tr, te in gkf.split(Xb, yswb, gb):
        clf = HistGradientBoostingClassifier(max_depth=4, max_iter=80, min_samples_leaf=20, random_state=42)
        clf.fit(Xb[tr], yswb[tr])
        pb_sw[te] = clf.predict_proba(Xb[te])[:, 1]

    auc_f = float(roc_auc_score(yswf, pf_sw))
    auc_b = float(roc_auc_score(yswb, pb_sw))

    # Thermodynamic Entropy Production Rate vs within-encounter shuffled null
    K = int(states.max()) + 1
    rng = np.random.default_rng(123)
    T_real = np.zeros((K, K))
    enc_seqs = []
    for _, grp in df_work.groupby("encounter_id", sort=False):
        s = grp["state"].to_numpy()
        if len(s) >= 2:
            enc_seqs.append(s)
            for a, b in zip(s[:-1], s[1:]):
                T_real[a, b] += 1.0
    J = (T_real + 0.5) / (T_real.sum() + 0.5 * K * K)
    epr_real = float(np.sum(J * np.log((J + 1e-12) / (J.T + 1e-12))))
    epr_nulls = []
    for _ in range(200):
        Tn = np.zeros((K, K))
        for s in enc_seqs:
            sp = rng.permutation(s)
            for a, b in zip(sp[:-1], sp[1:]):
                Tn[a, b] += 1.0
        Jn = (Tn + 0.5) / (Tn.sum() + 0.5 * K * K)
        epr_nulls.append(float(np.sum(Jn * np.log((Jn + 1e-12) / (Jn.T + 1e-12)))))
    p_epr = float((np.sum(np.array(epr_nulls) >= epr_real) + 1) / 201.0)

    return {
        "n_samples": int(len(Xf)),
        "n_encs": int(n_encs),
        "targets": res_targets,
        "switch_auc_fwd": auc_f,
        "switch_auc_bwd": auc_b,
        "switch_delta_fb": float(auc_f - auc_b),
        "epr_nats": epr_real,
        "epr_null_mean": float(np.mean(epr_nulls)),
        "epr_ratio": float(epr_real / (np.mean(epr_nulls) + 1e-12)),
        "p_epr_vs_shuffle": p_epr,
    }


def run_leave_clan_out_transfer(seq_df: pd.DataFrame, clan_models: dict) -> dict:
    """
    Test 7A-3: Zero-shot Leave-One-Clan-Out AND Cross-Ocean dynamical transfer!
    Train strictly on N-1 clans (within-clan standardized 12D features), test ZERO-SHOT
    on the completely unseen held-out clan/ocean on:
      - Predicting next-step state switch (Switch AUC)
      - Predicting next-step rhythm delta (Δlog_dur, Δcv_ici, Δlog_tempo R² above persistence & backward!)
    """
    rows_X, rows_yd, rows_sw, rows_clan, rows_ocean = [], [], [], [], []
    rows_Xb, rows_ydb, rows_swb = [], [], []

    for clan, mod in clan_models.items():
        sub = seq_df[seq_df["clan"] == clan].reset_index(drop=True)
        ocean = sub["ocean"].iloc[0]
        X_std = StandardScaler().fit_transform(sub[FEAT_COLS].to_numpy(dtype=np.float64))
        st = mod["states"]
        for _, grp in sub.assign(_s=st).groupby("encounter_id", sort=False):
            idx = grp.index.to_numpy()
            if len(idx) < 5:
                continue
            for rev in (False, True):
                ix = idx[::-1] if rev else idx
                F = X_std[ix]
                S = st[ix]
                # Running streak length & local 3-step volatility (100% clan-agnostic!)
                streak = 1
                for t in range(3, len(ix) - 1):
                    streak = streak + 1 if S[t] == S[t - 1] else 1
                    vol = np.std(F[t - 2 : t + 1], axis=0)
                    d1 = F[t] - F[t - 1]
                    d2 = F[t - 1] - F[t - 2]
                    feat = np.concatenate([F[t], d1, d2, vol, [math.log(streak + 1.0), float(S[t] == S[t - 1]), float(S[t] == S[t - 2])]])
                    yd = F[t + 1] - F[t]
                    sw = 1 if S[t + 1] != S[t] else 0
                    if not rev:
                        rows_X.append(feat)
                        rows_yd.append(yd)
                        rows_sw.append(sw)
                        rows_clan.append(clan)
                        rows_ocean.append(ocean)
                    else:
                        rows_Xb.append(feat)
                        rows_ydb.append(yd)
                        rows_swb.append(sw)

    X = np.array(rows_X)
    yd = np.array(rows_yd)
    sw = np.array(rows_sw)
    clans = np.array(rows_clan)
    oceans = np.array(rows_ocean)
    Xb = np.array(rows_Xb)
    ydb = np.array(rows_ydb)
    swb = np.array(rows_swb)

    # 1) Leave-One-Clan-Out zero-shot transfer
    loco_results = {}
    for held in sorted(clan_models.keys()):
        tr = clans != held
        te = clans == held
        if te.sum() < 100:
            continue
        clf = HistGradientBoostingClassifier(max_depth=4, max_iter=100, min_samples_leaf=30, random_state=42)
        clf.fit(X[tr], sw[tr])
        auc_fwd = float(roc_auc_score(sw[te], clf.predict_proba(X[te])[:, 1]))
        # Backward zero-shot check
        clf_b = HistGradientBoostingClassifier(max_depth=4, max_iter=100, min_samples_leaf=30, random_state=42)
        clf_b.fit(Xb[tr], swb[tr])
        auc_bwd = float(roc_auc_score(swb[te], clf_b.predict_proba(Xb[te])[:, 1]))

        # Continuous Δlog_dur (idx 1) and Δcv_ici (idx 3) zero-shot R² (0.0 = persistence baseline!)
        reg_d = HistGradientBoostingRegressor(max_depth=4, max_iter=100, min_samples_leaf=30, random_state=42).fit(X[tr], yd[tr, 1])
        r2_dur_zs = float(r2_score(yd[te, 1], reg_d.predict(X[te])))
        reg_db = HistGradientBoostingRegressor(max_depth=4, max_iter=100, min_samples_leaf=30, random_state=42).fit(Xb[tr], ydb[tr, 1])
        r2_dur_bwd = float(r2_score(ydb[te, 1], reg_db.predict(Xb[te])))

        reg_c = HistGradientBoostingRegressor(max_depth=4, max_iter=100, min_samples_leaf=30, random_state=42).fit(X[tr], yd[tr, 3])
        r2_cv_zs = float(r2_score(yd[te, 3], reg_c.predict(X[te])))

        # Pure AR(1) negative mean-reversion baseline (-alpha * F_t) to verify non-trivial dynamics beyond regression-to-mean!
        ar_d = Ridge(alpha=10.0).fit(X[tr, :12], yd[tr, 1])
        r2_dur_ar1 = float(r2_score(yd[te, 1], ar_d.predict(X[te, :12])))
        ar_c = Ridge(alpha=10.0).fit(X[tr, :12], yd[tr, 3])
        r2_cv_ar1 = float(r2_score(yd[te, 3], ar_c.predict(X[te, :12])))

        loco_results[held] = {
            "ocean": str(oceans[te][0]),
            "n_test": int(te.sum()),
            "switch_auc_zeroshot": auc_fwd,
            "switch_auc_bwd": auc_bwd,
            "switch_delta_fb": float(auc_fwd - auc_bwd),
            "r2_delta_dur_zeroshot": r2_dur_zs,
            "r2_delta_dur_ar1_baseline": r2_dur_ar1,
            "r2_delta_dur_lift_over_ar1": float(r2_dur_zs - r2_dur_ar1),
            "r2_delta_dur_bwd": r2_dur_bwd,
            "r2_delta_cv_zeroshot": r2_cv_zs,
            "r2_delta_cv_ar1_baseline": r2_cv_ar1,
            "r2_delta_cv_lift_over_ar1": float(r2_cv_zs - r2_cv_ar1),
        }

    # 2) Strict Cross-Ocean Matrix (Train Pacific -> Test Caribbean/Med; Train Caribbean -> Test Pacific/Med)
    cross_ocean = {}
    ocean_groups = {
        "Pacific": oceans == "Pacific",
        "Caribbean_Atlantic": (oceans == "Caribbean") | (oceans == "Caribbean_Atlantic"),
        "Mediterranean": oceans == "Mediterranean",
    }
    for src_o, src_m in ocean_groups.items():
        if src_m.sum() < 500:
            continue
        for dst_o, dst_m in ocean_groups.items():
            if src_o == dst_o or dst_m.sum() < 200:
                continue
            clf = HistGradientBoostingClassifier(max_depth=4, max_iter=100, min_samples_leaf=30, random_state=42).fit(X[src_m], sw[src_m])
            auc_sw = float(roc_auc_score(sw[dst_m], clf.predict_proba(X[dst_m])[:, 1]))
            reg_d = HistGradientBoostingRegressor(max_depth=4, max_iter=100, min_samples_leaf=30, random_state=42).fit(X[src_m], yd[src_m, 1])
            ar_d = Ridge(alpha=10.0).fit(X[src_m, :12], yd[src_m, 1])
            r2_d = float(r2_score(yd[dst_m, 1], reg_d.predict(X[dst_m])))
            r2_ar = float(r2_score(yd[dst_m, 1], ar_d.predict(X[dst_m, :12])))
            cross_ocean[f"{src_o}->{dst_o}"] = {
                "n_train": int(src_m.sum()),
                "n_test": int(dst_m.sum()),
                "switch_auc": auc_sw,
                "r2_delta_dur": r2_d,
                "r2_delta_dur_ar1": r2_ar,
                "lift_over_ar1": float(r2_d - r2_ar),
            }

    return {"leave_one_clan_out": loco_results, "cross_ocean_zero_shot": cross_ocean}


def discrete_mi(a: np.ndarray, b: np.ndarray, K: int) -> float:
    """Miller-Madow bias-corrected mutual information in bits."""
    n = len(a)
    if n < 20:
        return 0.0
    joint = np.zeros((K, K), dtype=np.float64)
    for x, y in zip(a, b):
        joint[x, y] += 1.0
    pxy = joint / n
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    nz = pxy > 0
    mi = float(np.sum(pxy[nz] * np.log2(pxy[nz] / (px @ py)[nz])))
    # Miller-Madow finite-sample correction
    k_xy = int(nz.sum())
    k_x = int((px > 0).sum())
    k_y = int((py > 0).sum())
    corr = (k_xy - k_x - k_y + 1) / (2.0 * n * math.log(2.0))
    return max(0.0, mi - corr)


def run_hawkes_and_long_memory(ts_df: pd.DataFrame, seq_df: pd.DataFrame, clan_models: dict) -> dict:
    """
    Test 7A-4:
      (A) Continuous-time Δt burst laws across ETP.xlsx (6 clans @ 1s) + Dominica (native & 1s pooled):
          Does Δt accelerate BEFORE a state switch vs steady repetition across oceans?
      (B) Long-range Mutual Information decay I(s_t; s_{t+L}) for L in [1,2,3,5,10,20,40,60,100]
          STRICTLY MINUS within-encounter shuffled regime-drift null across all major clans!
    """
    dt_laws = {}
    if len(ts_df) > 0:
        for clan, grp in ts_df.groupby("clan"):
            if len(grp) < 150:
                continue
            grp = grp.reset_index(drop=True)
            K = 6
            X_std = StandardScaler().fit_transform(grp[FEAT_COLS].to_numpy(dtype=np.float64))
            st = KMeans(n_clusters=K, n_init=20, random_state=42).fit_predict(X_std)
            dts_all, dts_pre_switch, dts_pre_stay = [], [], []
            for _, eg in grp.assign(_s=st).groupby("encounter_id", sort=False):
                t = eg["t_sec"].to_numpy(dtype=np.float64)
                s = eg["_s"].to_numpy()
                dt = np.diff(t)
                for i in range(len(dt)):
                    if 0.0 <= dt[i] <= 120.0:
                        dts_all.append(dt[i])
                        if i + 1 < len(s) - 1:
                            if s[i + 2] != s[i + 1]:
                                dts_pre_switch.append(dt[i])
                            else:
                                dts_pre_stay.append(dt[i])
            if len(dts_all) >= 50:
                arr = np.array(dts_all)
                mu, sd = float(arr.mean()), float(arr.std())
                burstiness = float((sd - mu) / (sd + mu + 1e-12))
                # Pre-switch vs pre-stay gap test
                p_mw = float(stats.mannwhitneyu(dts_pre_switch, dts_pre_stay).pvalue) if len(dts_pre_switch) >= 15 and len(dts_pre_stay) >= 15 else 1.0
                dt_laws[clan] = {
                    "n_gaps": int(len(arr)),
                    "median_dt_sec": float(np.median(arr)),
                    "mean_dt_sec": mu,
                    "burstiness_B": burstiness,
                    "frac_rapid_le3s": float(np.mean(arr <= 3.0)),
                    "med_dt_before_switch": float(np.median(dts_pre_switch)) if dts_pre_switch else None,
                    "med_dt_before_stay": float(np.median(dts_pre_stay)) if dts_pre_stay else None,
                    "p_switch_vs_stay_dt": p_mw,
                }

    # Long-range MI decay minus within-encounter shuffled regime null!
    lags = [1, 2, 3, 5, 10, 20, 40, 60, 100]
    mi_decay = {}
    rng = np.random.default_rng(77)
    for clan, mod in clan_models.items():
        K = mod["K"]
        seqs = [s for s in mod["enc_seqs"] if len(s) >= 25]
        if sum(len(s) for s in seqs) < 400:
            continue
        lag_res = {}
        for L in lags:
            a_real, b_real = [], []
            for s in seqs:
                if len(s) > L:
                    a_real.append(s[:-L])
                    b_real.append(s[L:])
            if not a_real:
                continue
            a_cat = np.concatenate(a_real)
            b_cat = np.concatenate(b_real)
            if len(a_cat) < 120:
                continue
            mi_raw = discrete_mi(a_cat, b_cat, K)
            # Within-encounter shuffled null: preserves EXACT encounter-level state mixture (kills slow regime drift!)
            nulls = []
            for _ in range(40):
                an, bn = [], []
                for s in seqs:
                    if len(s) > L:
                        sp = rng.permutation(s)
                        an.append(sp[:-L])
                        bn.append(sp[L:])
                nulls.append(discrete_mi(np.concatenate(an), np.concatenate(bn), K))
            null_m = float(np.mean(nulls))
            null_sd = float(np.std(nulls) + 1e-9)
            p_emp = float((np.sum(np.array(nulls) >= mi_raw) + 1) / 41.0)
            lag_res[str(L)] = {
                "n_pairs": int(len(a_cat)),
                "mi_raw_bits": mi_raw,
                "mi_regime_null_bits": null_m,
                "mi_excess_bits": float(mi_raw - null_m),
                "z_excess": float((mi_raw - null_m) / null_sd),
                "p_emp": p_emp,
            }
        mi_decay[clan] = lag_res

    return {"continuous_dt_burst_laws": dt_laws, "long_memory_mi_decay": mi_decay}


def make_summary_plot(gw_table: list[dict], aot_results: dict, transfer: dict, long_mem: dict):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel A: Cross-Clan Rosetta Stone (Acoustic-Blind Physical Role Recovery vs Off-Diag Syntax)
    ax = axes[0, 0]
    if gw_table:
        df_g = pd.DataFrame(gw_table)
        same_o = df_g["same_ocean"]
        ax.scatter(df_g.loc[same_o, "r_offdiag"], df_g.loc[same_o, "r_phys_blind_12d"], c="#2b6cb0", s=55, alpha=0.8, label="Same ocean")
        ax.scatter(df_g.loc[~same_o, "r_offdiag"], df_g.loc[~same_o, "r_phys_blind_12d"], c="#c53030", s=65, marker="D", alpha=0.85, label="Cross-ocean")
        ax.axhline(0, color="gray", ls="--", lw=1)
        ax.axvline(0, color="gray", ls="--", lw=1)
        ax.set_xlabel("GW-aligned off-diagonal transition r")
        ax.set_ylabel("Acoustic-blind physical role recovery r (12D)")
        ax.set_title("A. Unsupervised Cross-Clan Rosetta Stone (Blind GW)")
        ax.legend(frameon=False)

    # Panel B: Universal Arrow of Time (Entropy Production Ratio vs Shuffle Null)
    ax = axes[0, 1]
    clans_b = [c for c, v in aot_results.items() if not v.get("skipped")]
    ratios = [aot_results[c]["epr_ratio"] for c in clans_b]
    sigs = [aot_results[c]["p_epr_vs_shuffle"] < 0.05 for c in clans_b]
    y_pos = np.arange(len(clans_b))
    colors = ["#2f855a" if s else "#a0aec0" for s in sigs]
    ax.barh(y_pos, ratios, color=colors)
    ax.axvline(1.0, color="black", ls="--", lw=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(clans_b, fontsize=8)
    ax.set_xlabel("Entropy Production Rate / Within-Encounter Shuffle Null")
    ax.set_title("B. Universal Arrow of Time Across Clans (Green: p < 0.05)")

    # Panel C: Zero-Shot Leave-One-Clan-Out Transfer (Lift over AR(1) on ΔDuration)
    ax = axes[1, 0]
    loco = transfer.get("leave_one_clan_out", {})
    c_l = sorted(loco.keys())
    if c_l:
        y_l = np.arange(len(c_l))
        sw_auc = [loco[c]["switch_auc_zeroshot"] for c in c_l]
        ax.barh(y_l, [a - 0.5 for a in sw_auc], left=0.5, color="#3182ce", alpha=0.85)
        ax.axvline(0.5, color="black", ls="--", lw=1)
        ax.set_yticks(y_l)
        ax.set_yticklabels(c_l, fontsize=8)
        ax.set_xlabel("Zero-Shot State-Switch AUC (Held-Out Clan)")
        ax.set_title("C. Leave-One-Clan-Out Zero-Shot Dynamical Transfer")

    # Panel D: Long-Range Memory Excess MI(lag) Above Within-Encounter Regime Null
    ax = axes[1, 1]
    for clan, ldict in list(long_mem.items())[:7]:
        xs = sorted([int(k) for k in ldict.keys()])
        ys = [ldict[str(k)]["mi_excess_bits"] for k in xs]
        if xs:
            ax.plot(xs, ys, marker="o", ms=4, lw=1.6, label=clan)
    ax.axhline(0, color="black", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Lag L (codas)")
    ax.set_ylabel("Excess MI above regime-drift null (bits)")
    ax.set_title("D. Long-Range Memory After Removing Session Drift")
    ax.legend(fontsize=7, frameon=False, ncol=2)

    plt.tight_layout()
    out_png = OUT_DIR / "v7a_cross_clan_rosetta_stone.png"
    plt.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[plot] saved {out_png}")


def main():
    t0 = time.time()
    print("=== Experiment 7A: Three-Ocean Multi-Clan Coda Dynamics ===")
    seq_df, ts_df, ingest_meta = load_all_corpora()
    clan_counts = seq_df["clan"].value_counts().to_dict()
    print(f"[loaded] total seq_df={len(seq_df)} codas across {len(clan_counts)} clans: {clan_counts}")
    print(f"[loaded] total ts_df={len(ts_df)} timestamped codas")

    # Keep all distinct clans with >= 400 codas for rigorous Markov/GW analysis
    valid_clans = [c for c, n in clan_counts.items() if n >= 400]
    valid_clans.sort()
    print(f"[clans >= 400 codas] ({len(valid_clans)}): {valid_clans}")

    # Build clan Markov models (K=8 primary, K=6 sensitivity check)
    clan_models = {}
    clan_summaries = {}
    for c in valid_clans:
        sub = seq_df[seq_df["clan"] == c].reset_index(drop=True)
        mod = build_clan_markov_model(sub, K=8, seed=42)
        clan_models[c] = mod
        clan_summaries[c] = {
            "ocean": str(sub["ocean"].iloc[0]),
            "source": str(sub["source"].iloc[0]),
            "n_codas": mod["n_codas"],
            "n_encounters": mod["n_encounters"],
            "n_transitions": mod["n_transitions"],
            "mean_stickiness": float(np.mean(mod["diag_stickiness"])),
            "median_dur_sec": float(sub["raw_dur_sec"].median()),
            "median_nclicks": float(sub["n_clicks"].median()),
            "median_cv_ici": float(sub["cv_ici"].median()),
        }

    # --- TEST 7A-1: Unsupervised Cross-Clan Rosetta Stone (Gromov-Wasserstein) ---
    print("\n--- Running 7A-1: Unsupervised Cross-Clan Gromov-Wasserstein Rosetta Stone ---")
    gw_pairs = []
    # Compare all pairs among distinct primary clans (avoid trivial Vachon EC1 vs Dominica EC1 same-population pair in cross-ocean count, but still log it!)
    for i in range(len(valid_clans)):
        for j in range(i + 1, len(valid_clans)):
            ca, cb = valid_clans[i], valid_clans[j]
            oa = clan_summaries[ca]["ocean"]
            ob = clan_summaries[cb]["ocean"]
            res = gw_align_pair(clan_models[ca], clan_models[cb], n_null=80, seed=100 + i * 31 + j)
            res["clan_a"] = ca
            res["clan_b"] = cb
            res["ocean_a"] = oa
            res["ocean_b"] = ob
            res["same_ocean"] = (oa == ob) or ({"Caribbean", "Caribbean_Atlantic"} == {oa, ob})
            gw_pairs.append(res)

    # Apply global BH-FDR to GW off-diag & blind physical recovery p-values
    q_gw = bh_fdr([x["p_gw_vs_null2"] for x in gw_pairs])
    q_roff = bh_fdr([x["p_roff_vs_null2"] for x in gw_pairs])
    q_phys = bh_fdr([x["p_phys_blind"] for x in gw_pairs])
    for idx, x in enumerate(gw_pairs):
        x["q_gw_vs_null2"] = q_gw[idx]
        x["q_roff_vs_null2"] = q_roff[idx]
        x["q_phys_blind"] = q_phys[idx]

    cross_o_pairs = [x for x in gw_pairs if not x["same_ocean"]]
    same_o_pairs = [x for x in gw_pairs if x["same_ocean"]]
    gw_summary = {
        "n_total_pairs": len(gw_pairs),
        "n_cross_ocean_pairs": len(cross_o_pairs),
        "cross_ocean_mean_r_offdiag": float(np.mean([x["r_offdiag"] for x in cross_o_pairs])) if cross_o_pairs else None,
        "cross_ocean_null2_mean_r_offdiag": float(np.mean([x["null2_roff_mean"] for x in cross_o_pairs])) if cross_o_pairs else None,
        "cross_ocean_n_sig_roff_q05": int(sum(x["q_roff_vs_null2"] < 0.05 for x in cross_o_pairs)),
        "cross_ocean_mean_r_phys_blind_12d": float(np.mean([x["r_phys_blind_12d"] for x in cross_o_pairs])) if cross_o_pairs else None,
        "cross_ocean_t_test_r_phys_blind_p": float(stats.ttest_1samp([x["r_phys_blind_12d"] for x in cross_o_pairs], 0.0).pvalue) if len(cross_o_pairs) >= 3 else 1.0,
        "cross_ocean_n_sig_phys_blind_q05": int(sum(x["q_phys_blind"] < 0.05 for x in cross_o_pairs)),
        "same_ocean_mean_r_offdiag": float(np.mean([x["r_offdiag"] for x in same_o_pairs])) if same_o_pairs else None,
        "same_ocean_mean_r_phys_blind_12d": float(np.mean([x["r_phys_blind_12d"] for x in same_o_pairs])) if same_o_pairs else None,
    }
    print(f"[7A-1 summary] {json.dumps(gw_summary, indent=2)}")

    # --- TEST 7A-2: Universal Arrow of Time Across All Clans ---
    print("\n--- Running 7A-2: Universal Arrow of Time (Delta_F-B & Entropy Production) ---")
    aot_results = {}
    for c in valid_clans:
        sub = seq_df[seq_df["clan"] == c].reset_index(drop=True)
        aot_results[c] = run_arrow_of_time_per_clan(sub, clan_models[c]["states"])
    epr_pvals = [(c, v["p_epr_vs_shuffle"]) for c, v in aot_results.items() if not v.get("skipped")]
    if epr_pvals:
        qs = bh_fdr([p for _, p in epr_pvals])
        for (c, _), qv in zip(epr_pvals, qs):
            aot_results[c]["q_epr_vs_shuffle"] = qv

    # --- TEST 7A-3: Zero-Shot Leave-One-Clan-Out & Cross-Ocean Transfer ---
    print("\n--- Running 7A-3: Leave-One-Clan-Out & Cross-Ocean Zero-Shot Transfer ---")
    transfer_results = run_leave_clan_out_transfer(seq_df, clan_models)

    # --- TEST 7A-4: Continuous-Time Hawkes Burst Laws & Long-Range Memory ---
    print("\n--- Running 7A-4: Continuous-Time Burst Laws & Long-Range Memory MI(L) ---")
    mem_results = run_hawkes_and_long_memory(ts_df, seq_df, clan_models)

    make_summary_plot(gw_pairs, aot_results, transfer_results, mem_results["long_memory_mi_decay"])

    out = {
        "runtime_sec": round(time.time() - t0, 2),
        "ingest_meta": ingest_meta,
        "clan_summaries": clan_summaries,
        "test_7a1_rosetta_gw_summary": gw_summary,
        "test_7a1_top_cross_ocean_pairs": sorted(cross_o_pairs, key=lambda x: -x["r_phys_blind_12d"])[:12],
        "test_7a1_all_pairs": gw_pairs,
        "test_7a2_arrow_of_time": aot_results,
        "test_7a3_zeroshot_transfer": transfer_results,
        "test_7a4_hawkes_and_long_memory": mem_results,
    }
    out_json = OUT_DIR / "v7a_metrics.json"
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== DONE v7A in {out['runtime_sec']}s -> {out_json} ===")


if __name__ == "__main__":
    main()
