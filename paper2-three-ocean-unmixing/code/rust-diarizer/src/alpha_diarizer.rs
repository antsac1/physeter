//! Six-channel streaming ocean hydrophone array DSP for towed arrays (e.g., NOAA DCLDE 2022,
//! 6 channels at 500 kHz with 1,600 Hz hardware high-pass filter) and multi-channel recorders.
//!
//! Per-click measurements:
//! - Dual-subarray TDOA bearings: Sub-array 1 (`ch0->ch1`, `ch0->ch2`, ~1 m and ~2 m aperture)
//!   and Sub-array 2 (`ch3->ch5`, ~2 m aperture located 24 to 38 m aft).
//! - Long-baseline cross-array TDOA (`ch0->ch3`, +/-28 ms search) for wavefront coherence
//!   and dual-subarray parallax.
//! - Interior local-maximum inter-pulse interval (IPI, 2.0 to 10.0 ms).
//! - 8 ms refractory Teager-Kaiser Energy Operator (TKEO) detector to resolve rapid prey buzzes
//!   (10 to 30 ms ICI) and dense multi-whale coda bouts.
//! - Continuous 1 Hz soundscape ribbon (four spectral bands plus 3 to 15 kHz narrowband tonal
//!   prominence and click/buzz counts).

use crate::audio::{extract_interior_ipi, fft_cross_corr_lag_us};
use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct MultiChClick {
    pub time_sec: f64,
    pub peak_amp: f64,
    pub snr_db: f64,
    pub tdoa_01_us: f64,
    pub corr_01: f64,
    pub tdoa_02_us: f64,
    pub corr_02: f64,
    pub tdoa_35_us: f64,
    pub corr_35: f64,
    pub tdoa_03_us: f64,
    pub corr_03: f64,
    pub ch_valid_count: u8,
    pub ipi_ms: f64,
    pub ipi_strength: f64,
    pub ipi_is_interior: bool,
    pub f1_hz: f64,
    pub centroid_hz: f64,
    pub bandwidth_hz: f64,
    pub tilt_db: f64,
    pub ambient_low_db: f64,
    pub click_dur_ms: f64,
    pub is_echo: bool,
    pub echo_lag_ms: f64,
}

#[derive(Debug, Clone)]
pub struct Ribbon1s {
    pub sec_idx: usize,
    pub db_1k6_3k: f64,
    pub db_3k_8k: f64,
    pub db_8k_20k: f64,
    pub db_20k_45k: f64,
    pub tonal_peak_db: f64,
    pub tonal_peak_hz: f64,
    pub n_clicks: usize,
    pub n_valid_clicks: usize,
    pub n_buzz_clicks: usize,
    pub med_tdoa02_us: f64,
}

/// Fast single-pass forward+backward 2nd-order Butterworth high-pass filter on f32 slice.
fn zero_phase_hp_f32(x: &[f32], sr: f64, cutoff_hz: f64) -> Vec<f32> {
    let n = x.len();
    if n < 8 || cutoff_hz <= 0.0 || cutoff_hz >= 0.45 * sr {
        return x.to_vec();
    }
    let w0 = 2.0 * PI * cutoff_hz / sr;
    let cos_w0 = w0.cos();
    let alpha = w0.sin() / 2.0f64.sqrt();
    let a0 = 1.0 + alpha;
    let b0 = ((1.0 + cos_w0) * 0.5 / a0) as f32;
    let b1 = (-(1.0 + cos_w0) / a0) as f32;
    let b2 = b0;
    let a1 = (-2.0 * cos_w0 / a0) as f32;
    let a2 = ((1.0 - alpha) / a0) as f32;

    let mut fwd = vec![0.0f32; n];
    let (mut z1, mut z2) = (0.0f32, 0.0f32);
    for i in 0..n {
        let xi = x[i];
        let yi = b0 * xi + z1;
        z1 = b1 * xi - a1 * yi + z2;
        z2 = b2 * xi - a2 * yi;
        fwd[i] = yi;
    }
    let mut out = vec![0.0f32; n];
    z1 = 0.0;
    z2 = 0.0;
    for i in (0..n).rev() {
        let xi = fwd[i];
        let yi = b0 * xi + z1;
        z1 = b1 * xi - a1 * yi + z2;
        z2 = b2 * xi - a2 * yi;
        out[i] = yi;
    }
    out
}

fn fft_radix2_inplace(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * PI / (len as f64);
        let (ws, wc) = ang.sin_cos();
        let half = len >> 1;
        let mut i = 0;
        while i < n {
            let (mut wr, mut wi) = (1.0, 0.0);
            for k in 0..half {
                let ur = re[i + k];
                let ui = im[i + k];
                let vr = re[i + k + half] * wr - im[i + k + half] * wi;
                let vi = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + half] = ur - vr;
                im[i + k + half] = ui - vi;
                let nwr = wr * wc - wi * ws;
                wi = wr * ws + wi * wc;
                wr = nwr;
            }
            i += len;
        }
        len <<= 1;
    }
}

fn hann_psd_f32(seg: &[f32], n_fft: usize) -> Vec<f64> {
    let n = n_fft.next_power_of_two();
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    let m = seg.len().min(n);
    let denom = (m.saturating_sub(1)).max(1) as f64;
    for i in 0..m {
        let w = 0.5 * (1.0 - (2.0 * PI * (i as f64) / denom).cos());
        re[i] = (seg[i] as f64) * w;
    }
    fft_radix2_inplace(&mut re, &mut im);
    let norm = 1.0 / ((m.max(1) as f64) * (m.max(1) as f64));
    (0..=(n / 2))
        .map(|k| (re[k] * re[k] + im[k] * im[k]) * norm)
        .collect()
}

fn median_f64(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let m = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[m]
    } else {
        0.5 * (vals[m - 1] + vals[m])
    }
}

/// Fast f32-slice FFT cross-correlation lag in microseconds (`b` delayed relative to `a`).
fn xcorr_f32_lag_us(a: &[f32], b: &[f32], sr: f64, max_lag_sec: f64) -> (f64, f64) {
    let m = a.len().min(b.len());
    if m < 16 {
        return (0.0, 0.0);
    }
    let af: Vec<f64> = a[..m].iter().map(|&v| v as f64).collect();
    let bf: Vec<f64> = b[..m].iter().map(|&v| v as f64).collect();
    fft_cross_corr_lag_us(&af, &bf, sr, max_lag_sec)
}

/// Compute 1-second continuous soundscape ribbon on `ch0` (Welch averaged 2048-pt Hann FFT).
fn compute_ribbon_chunk(
    hp0: &[f32],
    sr: f64,
    start_sec_idx: usize,
    clicks: &[MultiChClick],
    chunk_offset_sec: f64,
) -> Vec<Ribbon1s> {
    let sps = sr.round() as usize;
    if sps < 2048 || hp0.len() < sps / 2 {
        return Vec::new();
    }
    let n_secs = hp0.len() / sps;
    let n_fft = 2048usize;
    let df = sr / (n_fft as f64);
    let mut ribbons = Vec::with_capacity(n_secs);

    for s in 0..n_secs {
        let lo = s * sps;
        let hi = (lo + sps).min(hp0.len());
        let seg = &hp0[lo..hi];
        // Average 8 non-overlapping 2048-sample windows across this 1-second slice
        let step = ((seg.len().saturating_sub(n_fft)) / 8).max(n_fft);
        let mut avg = vec![0.0f64; n_fft / 2 + 1];
        let mut cnt = 0usize;
        let mut pos = 0usize;
        while pos + n_fft <= seg.len() && cnt < 8 {
            let p = hann_psd_f32(&seg[pos..pos + n_fft], n_fft);
            for k in 0..avg.len() {
                avg[k] += p[k];
            }
            cnt += 1;
            pos += step;
        }
        if cnt > 0 {
            let inv = 1.0 / (cnt as f64);
            for v in &mut avg {
                *v *= inv;
            }
        }
        let (mut e1, mut e2, mut e3, mut e4) = (0.0, 0.0, 0.0, 0.0);
        let mut tonal_bins = Vec::new();
        let mut max_tonal_val = 0.0f64;
        let mut max_tonal_hz = 0.0f64;
        for (k, &p) in avg.iter().enumerate() {
            let f = (k as f64) * df;
            if (1600.0..3000.0).contains(&f) {
                e1 += p;
            } else if (3000.0..8000.0).contains(&f) {
                e2 += p;
            } else if (8000.0..20000.0).contains(&f) {
                e3 += p;
            } else if (20000.0..45000.0).contains(&f) {
                e4 += p;
            }
            if (3000.0..=15000.0).contains(&f) {
                tonal_bins.push(p);
                if p > max_tonal_val {
                    max_tonal_val = p;
                    max_tonal_hz = f;
                }
            }
        }
        let med_tonal = median_f64(&mut tonal_bins).max(1e-18);
        let tonal_peak_db = 10.0 * ((max_tonal_val + 1e-18) / med_tonal).log10();

        let t0 = chunk_offset_sec + (s as f64);
        let t1 = t0 + 1.0;
        let mut n_clicks = 0usize;
        let mut n_valid = 0usize;
        let mut n_buzz = 0usize;
        let mut tdoas = Vec::new();
        let mut prev_t: Option<f64> = None;
        for c in clicks {
            if c.time_sec >= t0 && c.time_sec < t1 {
                n_clicks += 1;
                if c.ch_valid_count >= 2 && !c.is_echo {
                    n_valid += 1;
                    tdoas.push(c.tdoa_02_us);
                    if let Some(pt) = prev_t {
                        if c.time_sec - pt < 0.045 {
                            n_buzz += 1;
                        }
                    }
                    prev_t = Some(c.time_sec);
                }
            }
        }
        let med_tdoa02_us = if tdoas.is_empty() {
            f64::NAN
        } else {
            median_f64(&mut tdoas)
        };

        ribbons.push(Ribbon1s {
            sec_idx: start_sec_idx + s,
            db_1k6_3k: 10.0 * (e1 + 1e-18).log10(),
            db_3k_8k: 10.0 * (e2 + 1e-18).log10(),
            db_8k_20k: 10.0 * (e3 + 1e-18).log10(),
            db_20k_45k: 10.0 * (e4 + 1e-18).log10(),
            tonal_peak_db,
            tonal_peak_hz: max_tonal_hz,
            n_clicks,
            n_valid_clicks: n_valid,
            n_buzz_clicks: n_buzz,
            med_tdoa02_us,
        });
    }
    ribbons
}

/// Process one 15-second multi-channel chunk (already decimated to ~100 kHz).
fn process_multich_chunk(
    ch_raw: &[Vec<f32>],
    sr: f64,
    time_offset_sec: f64,
    start_sec_idx: usize,
) -> (Vec<MultiChClick>, Vec<Ribbon1s>) {
    let n_ch = ch_raw.len();
    let n = ch_raw[0].len();
    if n < 2048 {
        return (Vec::new(), Vec::new());
    }

    // DC remove + 2.0 kHz zero-phase HPF on channels we actually use (0,1,2,3,5)
    let filter_ch = |idx: usize| -> Vec<f32> {
        let s = &ch_raw[idx];
        let mean = (s.iter().map(|&v| v as f64).sum::<f64>() / (n as f64)) as f32;
        let centered: Vec<f32> = s.iter().map(|&v| v - mean).collect();
        zero_phase_hp_f32(&centered, sr, 2000.0)
    };

    let hp0 = filter_ch(0);
    let hp1 = if n_ch >= 2 { Some(filter_ch(1)) } else { None };
    let hp2 = if n_ch >= 3 { Some(filter_ch(2)) } else { None };
    let hp3 = if n_ch >= 4 { Some(filter_ch(3)) } else { None };
    let hp5 = if n_ch >= 6 { Some(filter_ch(5)) } else { None };

    // Fast TKEO envelope with 1.0 ms moving average
    let mut tkeo = vec![0.0f32; n];
    for i in 1..(n - 1) {
        tkeo[i] = (hp0[i] * hp0[i] - hp0[i - 1] * hp0[i + 1]).abs();
    }
    let win = ((0.0010 * sr).round() as usize).max(3);
    let half_w = win / 2;
    let mut pref = vec![0.0f64; n + 1];
    for i in 0..n {
        pref[i + 1] = pref[i] + (tkeo[i] as f64);
    }
    let mut env = vec![0.0f64; n];
    for i in 0..n {
        let lo = i.saturating_sub(half_w);
        let hi = (i + half_w + 1).min(n);
        env[i] = (pref[hi] - pref[lo]) / ((hi - lo) as f64);
    }

    // Local 0.25 s MAD noise floor
    let blk = ((0.25 * sr) as usize).max(256);
    let n_blk = n.div_ceil(blk);
    let mut blk_med = vec![0.0f64; n_blk];
    let mut blk_mad = vec![0.0f64; n_blk];
    let mut scratch = Vec::with_capacity(512);
    for b in 0..n_blk {
        let lo = b * blk;
        let hi = ((b + 1) * blk).min(n);
        let step = ((hi - lo) / 256).max(1);
        scratch.clear();
        let mut idx = lo;
        while idx < hi {
            scratch.push(env[idx]);
            idx += step;
        }
        let m = median_f64(&mut scratch);
        for v in &mut scratch {
            *v = (*v - m).abs();
        }
        let mad = median_f64(&mut scratch);
        blk_med[b] = m;
        blk_mad[b] = mad;
    }
    let mut gm = blk_med.clone();
    let global_med = median_f64(&mut gm);
    let mut gd = blk_mad.clone();
    let global_mad = median_f64(&mut gd);

    // 8.0 ms refractory period preserves fast prey buzzes (10..30 ms ICI)!
    let min_sep = ((0.008 * sr) as usize).max(16);
    let mut peaks: Vec<(usize, f64, f64)> = Vec::new();
    for i in 1..(n - 1) {
        let v = env[i];
        if v <= env[i - 1] || v < env[i + 1] {
            continue;
        }
        let b = i / blk;
        let loc_med = blk_med[b].min(global_med * 3.0);
        let loc_mad = blk_mad[b].min(global_mad * 3.0).max(1e-18);
        let thresh = loc_med + 16.0 * loc_mad;
        if v < thresh {
            continue;
        }
        let snr_db = 10.0 * ((v / (loc_med + loc_mad + 1e-18)).max(1.0)).log10();
        if snr_db < 10.0 {
            continue;
        }
        if let Some(last) = peaks.last_mut() {
            if i - last.0 < min_sep {
                if v > last.1 {
                    *last = (i, v, snr_db);
                }
                continue;
            }
        }
        peaks.push((i, v, snr_db));
    }

    if peaks.len() > 1500 {
        peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
        peaks.truncate(1500);
        peaks.sort_by_key(|p| p.0);
    }

    // Constant-lag multipath bounce flagger (6..45 ms for towed array sea-surface reflection)
    let peak_ms: Vec<f64> = peaks.iter().map(|p| (p.0 as f64) * 1000.0 / sr).collect();
    let mut lag_bins = vec![0usize; 48];
    for i in 0..peaks.len() {
        for j in (i + 1)..peaks.len() {
            let lag = peak_ms[j] - peak_ms[i];
            if lag > 45.0 {
                break;
            }
            if lag >= 6.0 && peaks[j].1 < peaks[i].1 * 0.85 {
                let bin = (lag.round() as usize).min(46);
                lag_bins[bin] += 1;
            }
        }
    }
    let mut best_bin = 0usize;
    let mut best_cnt = 0usize;
    for b in 7..45 {
        let c = lag_bins[b - 1] + lag_bins[b] + lag_bins[b + 1];
        if c > best_cnt {
            best_cnt = c;
            best_bin = b;
        }
    }
    let dom_echo = if best_cnt >= 4 && best_cnt * 6 >= peaks.len() {
        Some(best_bin as f64)
    } else {
        None
    };

    let mut is_echo = vec![false; peaks.len()];
    let mut echo_lag = vec![f64::NAN; peaks.len()];
    if let Some(dl) = dom_echo {
        for j in 1..peaks.len() {
            for i in (0..j).rev() {
                let lag = peak_ms[j] - peak_ms[i];
                if lag > dl + 3.0 {
                    break;
                }
                if !is_echo[i] && (lag - dl).abs() <= 2.0 && peaks[j].1 < peaks[i].1 * 0.90 {
                    is_echo[j] = true;
                    echo_lag[j] = lag;
                    break;
                }
            }
        }
    }

    let half_spec = ((0.004 * sr) as usize).max(64);
    let half_sub = ((0.0045 * sr) as usize).max(64); // ±4.5 ms for ~2m subarray TDOA
    let half_long = ((0.032 * sr) as usize).max(256); // ±32 ms for 24..38m long-baseline TDOA
    let half_ipi_buf = ((0.016 * sr) as usize).max(128);

    let mut clicks = Vec::with_capacity(peaks.len());
    for (idx, &(pk_i, _ev, snr_db)) in peaks.iter().enumerate() {
        let a_lo = pk_i.saturating_sub(half_spec);
        let a_hi = (pk_i + half_spec).min(n);
        let click_peak = hp0[a_lo..a_hi]
            .iter()
            .fold(0.0f64, |m, &v| m.max((v as f64).abs()));

        // 90% energy click duration inside ±4 ms
        let total_e: f64 = hp0[a_lo..a_hi].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() + 1e-18;
        let mut cum = 0.0;
        let (mut i05, mut i95) = (a_lo, a_hi);
        let mut set05 = false;
        for i in a_lo..a_hi {
            cum += (hp0[i] as f64) * (hp0[i] as f64);
            if !set05 && cum >= 0.05 * total_e {
                i05 = i;
                set05 = true;
            }
            if cum >= 0.95 * total_e {
                i95 = i;
                break;
            }
        }
        let click_dur_ms = ((i95.saturating_sub(i05)) as f64) * 1000.0 / sr;

        // Multi-channel TDOA
        let s_lo = pk_i.saturating_sub(half_sub);
        let s_hi = (pk_i + half_sub).min(n);
        let (tdoa_01_us, corr_01) = if let Some(ref h1) = hp1 {
            xcorr_f32_lag_us(&hp0[s_lo..s_hi], &h1[s_lo..s_hi], sr, 0.0012)
        } else {
            (f64::NAN, 0.0)
        };
        let (tdoa_02_us, corr_02) = if let Some(ref h2) = hp2 {
            xcorr_f32_lag_us(&hp0[s_lo..s_hi], &h2[s_lo..s_hi], sr, 0.0020)
        } else {
            (f64::NAN, 0.0)
        };

        // Long-baseline ch0 -> ch3 (24..38 m aft -> up to ±28 ms physical delay!)
        // Decimate 2x (100 kHz -> 50 kHz, Nyquist 25 kHz) for crisp unaliased 9-20 kHz clicks!
        let (tdoa_03_us, corr_03) = if let Some(ref h3) = hp3 {
            let l_lo = pk_i.saturating_sub(half_long);
            let l_hi = (pk_i + half_long).min(n);
            let len = l_hi - l_lo;
            let dec = 2usize;
            let dlen = len / dec;
            if dlen >= 64 {
                let m0 = s_lo.saturating_sub(l_lo) / dec;
                let m1 = (s_hi.saturating_sub(l_lo) / dec).min(dlen);
                let mut a_d = vec![0.0f32; dlen];
                let mut b_d = vec![0.0f32; dlen];
                for j in 0..dlen {
                    let base = l_lo + j * dec;
                    b_d[j] = 0.5 * (h3[base] + h3[base + 1]);
                    if j >= m0 && j < m1 {
                        a_d[j] = 0.5 * (hp0[base] + hp0[base + 1]);
                    }
                }
                xcorr_f32_lag_us(&a_d, &b_d, sr / (dec as f64), 0.028)
            } else {
                (f64::NAN, 0.0)
            }
        } else {
            (f64::NAN, 0.0)
        };

        // Sub-array 2 TDOA (ch3 -> ch5) centered at the long-baseline shifted arrival time!
        let (tdoa_35_us, corr_35) = if let (Some(h3), Some(h5)) = (&hp3, &hp5) {
            let shift_samples = if tdoa_03_us.is_finite() && corr_03 >= 0.20 {
                (tdoa_03_us * 1e-6 * sr).round() as isize
            } else {
                0isize
            };
            let pk3 = ((pk_i as isize) + shift_samples).clamp(0, (n - 1) as isize) as usize;
            let lo3 = pk3.saturating_sub(half_sub);
            let hi3 = (pk3 + half_sub).min(n);
            xcorr_f32_lag_us(&h3[lo3..hi3], &h5[lo3..hi3], sr, 0.0020)
        } else {
            (f64::NAN, 0.0)
        };

        let mut ch_valid_count = 0u8;
        if corr_01 >= 0.40 && tdoa_01_us.abs() <= 850.0 {
            ch_valid_count += 1;
        }
        if corr_02 >= 0.40 && tdoa_02_us.abs() <= 1550.0 {
            ch_valid_count += 1;
        }
        if corr_35 >= 0.35 && tdoa_35_us.abs() <= 1550.0 {
            ch_valid_count += 1;
        }
        if corr_03 >= 0.25 && tdoa_03_us.abs() <= 28000.0 {
            ch_valid_count += 1;
        }

        // True interior local-maximum IPI (2.0..10.0 ms)
        let ipi_lo = pk_i.saturating_sub(half_ipi_buf);
        let ipi_hi = (pk_i + half_ipi_buf).min(n);
        let hp0_f64: Vec<f64> = hp0[ipi_lo..ipi_hi].iter().map(|&v| v as f64).collect();
        let (ipi_ms, ipi_strength, ipi_is_interior) =
            extract_interior_ipi(&hp0_f64, pk_i - ipi_lo, sr);

        // Pre-click ambient PSD subtraction + broadband spectral features (1.6..40 kHz)
        let n_fft = (a_hi - a_lo).max(1024).next_power_of_two();
        let pwr = hann_psd_f32(&hp0[a_lo..a_hi], n_fft);
        let df = sr / (n_fft as f64);

        let amb_lo = pk_i.saturating_sub((0.032 * sr) as usize);
        let amb_hi = pk_i.saturating_sub((0.010 * sr) as usize);
        let pwr_amb = if amb_hi > amb_lo + 64 {
            hann_psd_f32(&hp0[amb_lo..amb_hi], n_fft)
        } else {
            vec![0.0; pwr.len()]
        };

        let k_lo = ((1600.0 / df).ceil() as usize).max(1);
        let k_hi = ((35000.0 / df).floor() as usize).min(pwr.len().saturating_sub(1));
        let mut amb_low_sum = 0.0;
        let mut w_sum = 0.0;
        let mut f_sum = 0.0;
        let mut e_low = 0.0;
        let mut e_high = 0.0;
        let mut best_p = -1.0f64;
        let mut f1_hz = 6000.0;
        for k in k_lo..=k_hi {
            let f = (k as f64) * df;
            if f <= 6000.0 {
                amb_low_sum += pwr_amb[k];
            }
            let pc = (pwr[k] - pwr_amb[k]).max(0.05 * pwr[k]);
            w_sum += pc;
            f_sum += f * pc;
            if (2000.0..=8000.0).contains(&f) {
                e_low += pc;
            } else if (12000.0..=28000.0).contains(&f) {
                e_high += pc;
            }
            if f <= 20000.0 && pc > best_p {
                best_p = pc;
                f1_hz = f;
            }
        }
        let centroid_hz = f_sum / (w_sum + 1e-18);
        let mut var_sum = 0.0;
        for k in k_lo..=k_hi {
            let f = (k as f64) * df;
            let pc = (pwr[k] - pwr_amb[k]).max(0.05 * pwr[k]);
            var_sum += pc * (f - centroid_hz) * (f - centroid_hz);
        }
        let bandwidth_hz = (var_sum / (w_sum + 1e-18)).sqrt();
        let tilt_db = 10.0 * ((e_high + 1e-18) / (e_low + 1e-18)).log10();
        let ambient_low_db = 10.0 * (amb_low_sum + 1e-18).log10();

        clicks.push(MultiChClick {
            time_sec: time_offset_sec + (pk_i as f64) / sr,
            peak_amp: click_peak,
            snr_db,
            tdoa_01_us,
            corr_01,
            tdoa_02_us,
            corr_02,
            tdoa_35_us,
            corr_35,
            tdoa_03_us,
            corr_03,
            ch_valid_count,
            ipi_ms,
            ipi_strength,
            ipi_is_interior,
            f1_hz,
            centroid_hz,
            bandwidth_hz,
            tilt_db,
            ambient_low_db,
            click_dur_ms,
            is_echo: is_echo[idx],
            echo_lag_ms: echo_lag[idx],
        });
    }

    let ribbons = compute_ribbon_chunk(&hp0, sr, start_sec_idx, &clicks, time_offset_sec);
    (clicks, ribbons)
}

/// Stream a multi-channel FLAC (or WAV) through 6-channel AlphaDiarizer and return `(clicks, ribbon_1s, eff_sr, n_ch)`.
pub fn analyze_multich_file(path: &Path) -> Result<(Vec<MultiChClick>, Vec<Ribbon1s>, f64, usize), String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext != "flac" && ext != "wav" {
        return Err(format!("Unsupported extension for alpha-diarize: .{ext}"));
    }

    if ext == "flac" {
        let mut reader = claxon::FlacReader::open(path).map_err(|e| e.to_string())?;
        let info = reader.streaminfo();
        let raw_sr = info.sample_rate as f64;
        let n_ch = (info.channels as usize).min(6).max(1);
        let decim: usize = if raw_sr >= 400_000.0 {
            5 // 500 kHz -> 100 kHz
        } else if raw_sr >= 150_000.0 {
            2
        } else {
            1
        };
        let eff_sr = raw_sr / (decim as f64);
        let inv_scale = 1.0f32 / ((1i64 << (info.bits_per_sample.saturating_sub(1).min(31))) as f32);
        let inv_decim = inv_scale / (decim as f32);
        let chunk_sec = 15usize;
        let chunk_cap = (eff_sr.round() as usize) * chunk_sec;

        let mut bufs: Vec<Vec<f32>> = (0..n_ch).map(|_| Vec::with_capacity(chunk_cap + 2048)).collect();
        let mut accum = vec![0.0f32; n_ch];
        let mut accum_cnt = 0usize;

        let mut all_clicks = Vec::new();
        let mut all_ribbons = Vec::new();
        let mut processed_decim = 0usize;
        let mut sec_cursor = 0usize;

        let mut flush = |bs: &mut Vec<Vec<f32>>| {
            let len = bs[0].len();
            if len >= 2048 {
                let t_off = (processed_decim as f64) / eff_sr;
                let (cl, rb) = process_multich_chunk(bs, eff_sr, t_off, sec_cursor);
                sec_cursor += rb.len();
                all_clicks.extend(cl);
                all_ribbons.extend(rb);
                processed_decim += len;
            }
            for b in bs.iter_mut() {
                b.clear();
            }
        };

        let mut blocks = reader.blocks();
        let mut block_buf = Vec::new();
        while let Some(block) = blocks.read_next_or_eof(block_buf).map_err(|e| e.to_string())? {
            let blen = block.duration() as usize;
            if decim == 1 {
                for c in 0..n_ch {
                    let ch_slice = block.channel(c as u32);
                    bufs[c].extend(ch_slice.iter().map(|&v| (v as f32) * inv_scale));
                }
            } else {
                let ch_slices: Vec<&[i32]> = (0..n_ch).map(|c| block.channel(c as u32)).collect();
                for i in 0..blen {
                    for c in 0..n_ch {
                        accum[c] += ch_slices[c][i] as f32;
                    }
                    accum_cnt += 1;
                    if accum_cnt == decim {
                        for c in 0..n_ch {
                            bufs[c].push(accum[c] * inv_decim);
                            accum[c] = 0.0;
                        }
                        accum_cnt = 0;
                    }
                }
            }
            block_buf = block.into_buffer();
            if bufs[0].len() >= chunk_cap {
                flush(&mut bufs);
            }
        }
        flush(&mut bufs);
        Ok((all_clicks, all_ribbons, eff_sr, n_ch))
    } else {
        let mut reader = hound::WavReader::open(path).map_err(|e| e.to_string())?;
        let spec = reader.spec();
        let raw_sr = spec.sample_rate as f64;
        let total_ch = spec.channels.max(1) as usize;
        let n_ch = total_ch.min(6);
        let decim: usize = if raw_sr >= 400_000.0 { 5 } else if raw_sr >= 150_000.0 { 2 } else { 1 };
        let eff_sr = raw_sr / (decim as f64);
        let scale = (1i64 << (spec.bits_per_sample.saturating_sub(1).min(31))) as f32;
        let inv_decim = 1.0f32 / (decim as f32);
        let chunk_cap = (eff_sr.round() as usize) * 15;
        let mut bufs: Vec<Vec<f32>> = (0..n_ch).map(|_| Vec::with_capacity(chunk_cap + 1024)).collect();
        let mut accum = vec![0.0f32; n_ch];
        let mut accum_cnt = 0usize;
        let mut all_clicks = Vec::new();
        let mut all_ribbons = Vec::new();
        let mut processed = 0usize;
        let mut sec_cursor = 0usize;

        let mut flush = |bs: &mut Vec<Vec<f32>>| {
            let len = bs[0].len();
            if len >= 2048 {
                let t_off = (processed as f64) / eff_sr;
                let (cl, rb) = process_multich_chunk(bs, eff_sr, t_off, sec_cursor);
                sec_cursor += rb.len();
                all_clicks.extend(cl);
                all_ribbons.extend(rb);
                processed += len;
            }
            for b in bs.iter_mut() {
                b.clear();
            }
        };

        let samples_f32: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Float => reader
                .samples::<f32>()
                .map(|s| s.unwrap_or(0.0))
                .collect(),
            hound::SampleFormat::Int => reader
                .samples::<i32>()
                .map(|s| (s.unwrap_or(0) as f32) / scale)
                .collect(),
        };
        let n_frames = samples_f32.len() / total_ch;
        for f in 0..n_frames {
            for c in 0..n_ch {
                accum[c] += samples_f32[f * total_ch + c];
            }
            accum_cnt += 1;
            if accum_cnt == decim {
                for c in 0..n_ch {
                    bufs[c].push(accum[c] * inv_decim);
                    accum[c] = 0.0;
                }
                accum_cnt = 0;
                if bufs[0].len() >= chunk_cap {
                    flush(&mut bufs);
                }
            }
        }
        flush(&mut bufs);
        Ok((all_clicks, all_ribbons, eff_sr, n_ch))
    }
}

pub fn run_alpha_diarize_cli(clicks_csv: &Path, ribbon_csv: &Path, files: &[String]) -> Result<(), String> {
    let cf = File::create(clicks_csv).map_err(|e| e.to_string())?;
    let rf = File::create(ribbon_csv).map_err(|e| e.to_string())?;
    let mut cw = BufWriter::new(cf);
    let mut rw = BufWriter::new(rf);

    writeln!(
        cw,
        "file,time_sec,peak_amp,snr_db,tdoa_01_us,corr_01,tdoa_02_us,corr_02,tdoa_35_us,corr_35,tdoa_03_us,corr_03,ch_valid,ipi_ms,ipi_strength,ipi_interior,f1_hz,centroid_hz,bandwidth_hz,tilt_db,ambient_low_db,click_dur_ms,is_echo,echo_lag_ms"
    )
    .map_err(|e| e.to_string())?;
    writeln!(
        rw,
        "file,sec_idx,db_1k6_3k,db_3k_8k,db_8k_20k,db_20k_45k,tonal_peak_db,tonal_peak_hz,n_clicks,n_valid_clicks,n_buzz_clicks,med_tdoa02_us"
    )
    .map_err(|e| e.to_string())?;

    for f in files {
        let pb = Path::new(f);
        let fname = pb.file_name().and_then(|s| s.to_str()).unwrap_or(f);
        match analyze_multich_file(pb) {
            Ok((clicks, ribbons, _sr, _ch)) => {
                for c in &clicks {
                    writeln!(
                        cw,
                        "{},{:.6},{:.5},{:.2},{:.2},{:.3},{:.2},{:.3},{:.2},{:.3},{:.2},{:.3},{},{:.3},{:.3},{},{:.1},{:.1},{:.1},{:.2},{:.2},{:.3},{},{:.2}",
                        fname,
                        c.time_sec,
                        c.peak_amp,
                        c.snr_db,
                        c.tdoa_01_us,
                        c.corr_01,
                        c.tdoa_02_us,
                        c.corr_02,
                        c.tdoa_35_us,
                        c.corr_35,
                        c.tdoa_03_us,
                        c.corr_03,
                        c.ch_valid_count,
                        c.ipi_ms,
                        c.ipi_strength,
                        if c.ipi_is_interior { 1 } else { 0 },
                        c.f1_hz,
                        c.centroid_hz,
                        c.bandwidth_hz,
                        c.tilt_db,
                        c.ambient_low_db,
                        c.click_dur_ms,
                        if c.is_echo { 1 } else { 0 },
                        c.echo_lag_ms
                    )
                    .map_err(|e| e.to_string())?;
                }
                for r in &ribbons {
                    writeln!(
                        rw,
                        "{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.1},{},{},{},{:.2}",
                        fname,
                        r.sec_idx,
                        r.db_1k6_3k,
                        r.db_3k_8k,
                        r.db_8k_20k,
                        r.db_20k_45k,
                        r.tonal_peak_db,
                        r.tonal_peak_hz,
                        r.n_clicks,
                        r.n_valid_clicks,
                        r.n_buzz_clicks,
                        r.med_tdoa02_us
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
            Err(e) => {
                eprintln!("[alpha-diarize error] {}: {}", f, e);
            }
        }
    }
    cw.flush().map_err(|e| e.to_string())?;
    rw.flush().map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn six_channel_tdoa_recovers_dual_subarray_and_long_baseline() {
        let sr = 100_000.0; // post 5x decimation from 500 kHz
        let n = 100_000; // 1.0 sec
        let mut ch = vec![vec![0.0f32; n]; 6];
        // Whale click arriving at ch0 at t=0.40s:
        // sub1 lags: ch1 = +300 us (+30 samp), ch2 = +600 us (+60 samp)
        // long baseline: ch3 = +8500 us (+850 samp), ch5 = ch3 + 540 us (+904 samp -> parallax!)
        let base = 40_000usize;
        let lags = [0usize, 30, 60, 850, 877, 904];
        for (c, &lag) in lags.iter().enumerate() {
            for k in 0..80 {
                let dt = ((k as f64) - 40.0) / sr;
                let v = ((-0.5 * (dt / 0.00012).powi(2)).exp() * (2.0 * PI * 9000.0 * dt).sin()) as f32;
                ch[c][base + lag + k] += v;
            }
        }
        let (clicks, ribbons) = process_multich_chunk(&ch, sr, 0.0, 0);
        assert!(!clicks.is_empty(), "expected synthetic 6-ch click");
        assert_eq!(ribbons.len(), 1);
        let c = &clicks[0];
        assert!((c.tdoa_01_us - 300.0).abs() < 15.0, "tdoa_01={}", c.tdoa_01_us);
        assert!((c.tdoa_02_us - 600.0).abs() < 15.0, "tdoa_02={}", c.tdoa_02_us);
        assert!((c.tdoa_03_us - 8500.0).abs() < 30.0, "tdoa_03={}", c.tdoa_03_us);
        assert!((c.tdoa_35_us - 540.0).abs() < 20.0, "tdoa_35={}", c.tdoa_35_us);
        assert_eq!(c.ch_valid_count, 4);
    }
}
