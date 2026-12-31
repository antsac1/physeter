//! Core underwater acoustic primitives used by `alpha_diarizer`:
//! - Radix-2 FFT
//! - Sub-sample FFT cross-correlation time-delay estimation (`fft_cross_corr_lag_us`)
//! - Interior local-maximum nose-bounce inter-pulse interval estimation (`extract_interior_ipi`)

use std::f64::consts::PI;

/// In-place radix-2 Cooley-Tukey FFT.
fn fft_radix2(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());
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
        let (wlen_s, wlen_c) = ang.sin_cos();
        let half = len >> 1;
        let mut i = 0;
        while i < n {
            let mut wr = 1.0;
            let mut wi = 0.0;
            for k in 0..half {
                let u_r = re[i + k];
                let u_i = im[i + k];
                let v_r = re[i + k + half] * wr - im[i + k + half] * wi;
                let v_i = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = u_r + v_r;
                im[i + k] = u_i + v_i;
                re[i + k + half] = u_r - v_r;
                im[i + k + half] = u_i - v_i;
                let next_wr = wr * wlen_c - wi * wlen_s;
                wi = wr * wlen_s + wi * wlen_c;
                wr = next_wr;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// FFT cross-correlation lag in microseconds (`b` delayed relative to `a`: lag > 0 means `b` arrives later).
pub fn fft_cross_corr_lag_us(a: &[f64], b: &[f64], sr: f64, max_lag_sec: f64) -> (f64, f64) {
    let m = a.len().min(b.len());
    if m < 16 {
        return (0.0, 0.0);
    }
    let e_a: f64 = a[..m].iter().map(|&v| v * v).sum();
    let e_b: f64 = b[..m].iter().map(|&v| v * v).sum();
    let denom = (e_a * e_b).sqrt();
    if denom < 1e-18 {
        return (0.0, 0.0);
    }

    let n = (m * 2).next_power_of_two();
    let mut ar = vec![0.0; n];
    let mut ai = vec![0.0; n];
    let mut br = vec![0.0; n];
    let mut bi = vec![0.0; n];
    ar[..m].copy_from_slice(&a[..m]);
    br[..m].copy_from_slice(&b[..m]);
    fft_radix2(&mut ar, &mut ai);
    fft_radix2(&mut br, &mut bi);

    let mut cr = vec![0.0; n];
    let mut ci = vec![0.0; n];
    for k in 0..n {
        let re = ar[k] * br[k] + ai[k] * bi[k];
        let im = ar[k] * bi[k] - ai[k] * br[k];
        cr[k] = re;
        ci[k] = -im;
    }
    fft_radix2(&mut cr, &mut ci);
    let inv_n = 1.0 / (n as f64);

    let max_lag = ((max_lag_sec * sr).round() as isize).min((m / 2) as isize);
    let mut best_lag = 0isize;
    let mut best_val = -1.0f64;

    let get_cc = |lag: isize| -> f64 {
        let idx = if lag >= 0 {
            lag as usize
        } else {
            (n as isize + lag) as usize
        };
        (cr[idx] * inv_n).abs() / denom
    };

    for lag in -max_lag..=max_lag {
        let v = get_cc(lag);
        if v > best_val {
            best_val = v;
            best_lag = lag;
        }
    }

    let refined_lag = if best_lag > -max_lag && best_lag < max_lag {
        let ym = get_cc(best_lag - 1);
        let y0 = best_val;
        let yp = get_cc(best_lag + 1);
        let d = ym - 2.0 * y0 + yp;
        if d.abs() > 1e-12 {
            let delta = (0.5 * (ym - yp) / d).clamp(-0.5, 0.5);
            (best_lag as f64) + delta
        } else {
            best_lag as f64
        }
    } else {
        best_lag as f64
    };

    (refined_lag * 1_000_000.0 / sr, best_val.min(1.0))
}

/// Extract interior local-maximum inter-pulse interval (IPI) in [2.0, 10.0] ms via
/// decimated envelope autocorrelation. Returns `(ipi_ms, ipi_strength, is_interior_peak)`.
pub fn extract_interior_ipi(hp: &[f64], pk_i: usize, sr: f64) -> (f64, f64, bool) {
    let n = hp.len();
    let half_ipi = ((0.014 * sr) as usize).max(64);
    let ipi_stride = ((sr / 50_000.0).floor() as usize).max(1);
    let ipi_sr = sr / (ipi_stride as f64);

    let i_lo = pk_i.saturating_sub(half_ipi);
    let i_hi = (pk_i + half_ipi).min(n);
    let mut seg_env = Vec::with_capacity((i_hi - i_lo) / ipi_stride + 1);
    let mut pos = i_lo;
    while pos < i_hi {
        let end_p = (pos + ipi_stride).min(i_hi);
        let mut m = 0.0f64;
        for &v in &hp[pos..end_p] {
            let a = v.abs();
            if a > m {
                m = a;
            }
        }
        seg_env.push(m);
        pos += ipi_stride;
    }
    let e0: f64 = seg_env.iter().map(|&v| v * v).sum::<f64>() + 1e-18;
    let lag_lo = ((0.0020 * ipi_sr).round() as usize).max(4);
    let lag_hi = ((0.0100 * ipi_sr).round() as usize)
        .max(lag_lo + 4)
        .min(seg_env.len().saturating_sub(2));
    if lag_hi <= lag_lo + 2 {
        return (2.0, 0.0, false);
    }

    let eval_lo = lag_lo.saturating_sub(1);
    let eval_hi = (lag_hi + 1).min(seg_env.len().saturating_sub(1));
    let mut ac = vec![0.0f64; eval_hi - eval_lo + 1];
    for lag in eval_lo..=eval_hi {
        let mut acc = 0.0;
        for k in 0..(seg_env.len() - lag) {
            acc += seg_env[k] * seg_env[k + lag];
        }
        ac[lag - eval_lo] = acc / e0;
    }

    let mut best_int_lag = 0usize;
    let mut best_int_r = -1.0f64;
    for lag in lag_lo..=lag_hi {
        let idx = lag - eval_lo;
        if idx > 0 && idx + 1 < ac.len() && ac[idx] > ac[idx - 1] && ac[idx] >= ac[idx + 1] {
            if ac[idx] > best_int_r {
                best_int_r = ac[idx];
                best_int_lag = lag;
            }
        }
    }

    if best_int_r > 0.0 {
        ((best_int_lag as f64) * 1000.0 / ipi_sr, best_int_r, true)
    } else {
        let mut best_l = lag_lo;
        let mut best_r = 0.0f64;
        for lag in lag_lo..=lag_hi {
            let v = ac[lag - eval_lo];
            if v > best_r {
                best_r = v;
                best_l = lag;
            }
        }
        ((best_l as f64) * 1000.0 / ipi_sr, best_r, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_tdoa_recovers_submicrosecond_delay() {
        let sr = 500_000.0;
        let n = 4096;
        let true_delay_samples = 175usize; // 350.0 us at 500 kHz
        let mut a = vec![0.0; n];
        let mut b = vec![0.0; n];
        for i in 1000..1120 {
            let t = (i - 1000) as f64;
            let env = (-0.5 * ((t - 60.0) / 15.0).powi(2)).exp();
            let val = env * (2.0 * PI * 12_000.0 * t / sr).sin();
            a[i] = val;
            b[i + true_delay_samples] = val;
        }
        let (lag_us, corr) = fft_cross_corr_lag_us(&a, &b, sr, 0.004);
        assert!(corr > 0.99, "expected high corr, got {corr}");
        assert!((lag_us - 350.0).abs() < 2.0, "expected 350us, got {lag_us}");
    }

    #[test]
    fn interior_ipi_recovers_multipulse_and_rejects_monotonic_decay() {
        let sr = 48_000.0;
        let n = 4096;
        let pk = 2048;
        let mut bull = vec![0.0; n];
        for p in 0usize..3 {
            let center: usize = pk + p * 312; // 6.5 ms at 48 kHz
            let amp = 0.6f64.powi(p as i32);
            for i in (center.saturating_sub(40))..(center + 40).min(n) {
                let dt = ((i as f64) - (center as f64)) / sr;
                bull[i] += amp * (-0.5 * (dt / 0.00025).powi(2)).exp() * (2.0 * PI * 8000.0 * dt).sin();
            }
        }
        let (ipi_ms, strength, is_int) = extract_interior_ipi(&bull, pk, sr);
        assert!(is_int, "expected interior peak for multipulse");
        assert!(strength > 0.3, "expected strong IPI, got {strength}");
        assert!((ipi_ms - 6.5).abs() < 0.2, "expected ~6.5 ms IPI, got {ipi_ms}");

        let mut single = vec![0.0; n];
        for i in (pk - 300)..(pk + 300) {
            let dt = ((i as f64) - (pk as f64)) / sr;
            single[i] = (-0.5 * (dt / 0.002).powi(2)).exp();
        }
        let (_, _, single_int) = extract_interior_ipi(&single, pk, sr);
        assert!(!single_int, "monotonic decay must not fake an interior IPI peak");
    }
}
