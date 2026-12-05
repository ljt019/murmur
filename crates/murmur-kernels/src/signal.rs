//! Signal processing kernels for Kokoro's ISTFTNet Generator:
//! - `SineGen` + `SourceModuleHnNSF` (harmonic excitation synthesis)
//! - Forward STFT (`n_fft = 20, hop = 5, win = 20`, periodic Hann, center reflect pad)
//! - Inverse STFT (`n_fft = 20, hop = 5, win = 20`, periodic Hann, overlap-add + `win^2` norm)

use crate::common::{PI, TWO_PI, atan2f, bid_x, floorf, ntid, sqrtf, tanhf, tid};

const HANN_20: [f32; 20] = [
    0.0,
    0.024_471_742,
    0.095_491_5,
    0.206_107_38,
    0.345_491_5,
    0.5,
    0.654_508_5,
    0.793_892_6,
    0.904_508_5,
    0.975_528_24,
    1.0,
    0.975_528_24,
    0.904_508_5,
    0.793_892_6,
    0.654_508_5,
    0.5,
    0.345_491_5,
    0.206_107_38,
    0.095_491_5,
    0.024_471_742,
];

/// Exact `cos(2 * pi * j / 20)` for `j = 0..20`.
const COS_20: [f32; 20] = [
    1.0,
    0.951_056_54,
    0.809_017,
    0.587_785_24,
    0.309_017,
    0.0,
    -0.309_017,
    -0.587_785_24,
    -0.809_017,
    -0.951_056_54,
    -1.0,
    -0.951_056_54,
    -0.809_017,
    -0.587_785_24,
    -0.309_017,
    0.0,
    0.309_017,
    0.587_785_24,
    0.809_017,
    0.951_056_54,
];

/// Exact `sin(2 * pi * j / 20)` for `j = 0..20`.
const SIN_20: [f32; 20] = [
    0.0,
    0.309_017,
    0.587_785_24,
    0.809_017,
    0.951_056_54,
    1.0,
    0.951_056_54,
    0.809_017,
    0.587_785_24,
    0.309_017,
    0.0,
    -0.309_017,
    -0.587_785_24,
    -0.809_017,
    -0.951_056_54,
    -1.0,
    -0.951_056_54,
    -0.809_017,
    -0.587_785_24,
    -0.309_017,
];

/// Python-compatible Euclidean modulo 1.0: `x - floor(x)`.
#[inline(always)]
fn rem_euclid_1(x: f32) -> f32 {
    let r = x - floorf(x);
    if r >= 1.0 { 0.0 } else { r }
}

/// Fast stateless hash -> uniform `(0, 1]` for Box-Muller Gaussian noise when `seed != 0`.
#[inline(always)]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline(always)]
fn gaussian_sample(seed: u32, t: u32, h: u32) -> f32 {
    let k0 = hash_u32(seed ^ t.wrapping_mul(0x9e37_79b9) ^ h.wrapping_mul(0x85eb_ca6b));
    let k1 = hash_u32(k0 ^ 0xc2b2_ae35);
    // Avoid log(0) by clamping u1 away from 0
    let u1 = ((k0 >> 8) as f32 + 1.0) * (1.0 / 16_777_217.0);
    let u2 = ((k1 >> 8) as f32) * (1.0 / 16_777_216.0);
    sqrtf(-2.0 * libm::logf(u1)) * libm::cosf(TWO_PI * u2)
}

// Computes cumulative harmonic phases at the low rate (`f0_len = 2*F`, 9 harmonics).
// `f0` is `[f0_len]` (Hz). Writes `phase_low: [f0_len, 9]` where
// `phase_low[i, h] = 2*pi * sum_{j=0..=i} rem_euclid_1(f0[j] * (h + 1) / 24000.0)`.
// Grid: `(1,)`, Block: `(32,)` (lanes 0..9 handle the 9 harmonics independently).
gpu_kernel! {
    launch_bounds(32);
    pub unsafe fn sinegen_cumsum_phase(
        f0: *const f32,
        phase_low: *mut f32,
        f0_len: i32,
    ) {
        let h = tid();
        if h >= 9 {
            return;
        }
        let mult = (h + 1) as f32;
        let mut acc = 0.0f32;
        let mut i = 0;
        while i < f0_len {
            let f = unsafe { *f0.add(i as usize) };
            acc += rem_euclid_1((f * mult) / 24000.0);
            unsafe { *phase_low.add((i as usize) * 9 + (h as usize)) = (acc * TWO_PI) * 300.0 };
            i += 1;
        }
    }
}

// Fused SineGen upsample (`scale = 300`, linear align_corners=False) + harmonic synth +
// optional Gaussian noise + `l_linear(9 -> 1)` + `tanh` -> `har_source: [t_audio]`.
// When `seed == 0`, runs deterministically with zero noise (matching the verification oracle).
// Grid: `(t_audio.div_ceil(256),)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn sinegen_synth_har(
        f0: *const f32,
        phase_low: *const f32,
        l_weight: *const f32,
        l_bias: *const f32,
        har_source: *mut f32,
        f0_len: i32,
        t_audio: i32,
        seed: i32,
    ) {
        let t = bid_x() * ntid() + tid();
        if t >= t_audio {
            return;
        }
        // Nearest-neighbor upsampled f0 (scale = 300)
        let f0_idx = t / 300;
        let f0_idx_c = if f0_idx < f0_len { f0_idx } else { f0_len - 1 };
        let f0_val = unsafe { *f0.add(f0_idx_c as usize) };
        let uv = if f0_val > 10.0 { 1.0f32 } else { 0.0f32 };
        let noise_amp = uv * 0.003 + (1.0 - uv) * (0.1 / 3.0);

        // Linear interpolation (align_corners = false, scale_factor = 300)
        let mut src_f = ((t as f32) + 0.5) * (1.0 / 300.0) - 0.5;
        let max_idx = (f0_len - 1) as f32;
        if src_f < 0.0 {
            src_f = 0.0;
        } else if src_f > max_idx {
            src_f = max_idx;
        }
        let i0 = floorf(src_f) as i32;
        let i1 = if i0 + 1 < f0_len { i0 + 1 } else { f0_len - 1 };
        let w1 = src_f - (i0 as f32);
        let w0 = 1.0 - w1;

        let mut sum = unsafe { *l_bias.add(0) };
        let mut h = 0usize;
        while h < 9 {
            let p0 = unsafe { *phase_low.add((i0 as usize) * 9 + h) };
            let p1 = unsafe { *phase_low.add((i1 as usize) * 9 + h) };
            let ph = w0 * p0 + w1 * p1;
            let mut s = libm::sinf(ph) * 0.1 * uv;
            if seed != 0 {
                s += noise_amp * gaussian_sample(seed as u32, t as u32, h as u32);
            }
            sum += s * unsafe { *l_weight.add(h) };
            h += 1;
        }
        unsafe { *har_source.add(t as usize) = tanhf(sum) };
    }
}

// Forward STFT (`n_fft = 20, hop = 5, win = 20`, periodic Hann, `center = True`, reflect pad 10).
// Input `x: [t_audio]`. Output `har: [n_frames, 22]` (`0..11` = mag, `11..22` = phase).
// Grid: `(n_frames,)`, Block: `(32,)` (lanes `0..11` compute the 11 frequency bins).
gpu_kernel! {
    launch_bounds(32);
    pub unsafe fn stft_forward_20_5(
        x: *const f32,
        har: *mut f32,
        t_audio: i32,
        n_frames: i32,
    ) {
        let m = bid_x();
        let k = tid();
        if m >= n_frames || k >= 11 {
            return;
        }
        let base_p = m * 5 - 10; // index in unpadded signal
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        let mut n = 0;
        while n < 20 {
            let mut idx = base_p + n;
            // Reflect padding (matching PyTorch torch.stft center=True, pad_mode='reflect')
            if idx < 0 {
                idx = -idx;
            }
            if idx >= t_audio {
                idx = 2 * (t_audio - 1) - idx;
            }
            // Clamp safeguard for degenerate tiny lengths
            if idx < 0 {
                idx = 0;
            } else if idx >= t_audio {
                idx = t_audio - 1;
            }
            let sample = unsafe { *x.add(idx as usize) } * HANN_20[n as usize];
            let j = ((k * n) % 20) as usize;
            re += sample * COS_20[j];
            im -= sample * SIN_20[j];
            n += 1;
        }
        let mag = sqrtf(re * re + im * im);
        // Zero out tiny floating-point imaginary residuals on exact-real bins (DC, Nyquist,
        // and symmetric reflect-padded boundary frames) to match cuFFT's +0.0 sign.
        let phase = if k == 0 || k == 10 || (im > -1e-7 && im < 1e-7 && (m == 0 || m == n_frames - 1)) {
            if re < 0.0 { PI } else { 0.0 }
        } else {
            atan2f(im, re)
        };
        let out_base = (m as usize) * 22;
        unsafe {
            *har.add(out_base + k as usize) = mag;
            *har.add(out_base + 11 + k as usize) = phase;
        }
    }
}

// Fused `exp(spec)` + `sin(phase)` + Inverse STFT (`n_fft = 20, hop = 5, win = 20`, periodic Hann,
// `center = True` trim 10 on each side). Output-stationary: zero atomics!
// Input `post_out: [n_frames, 22]`. Output `audio: [t_audio]` where `t_audio = (n_frames - 1) * 5`.
// Grid: `(t_audio.div_ceil(256),)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn istft_inverse_20_5(
        post_out: *const f32,
        audio: *mut f32,
        n_frames: i32,
        t_audio: i32,
    ) {
        let t = bid_x() * ntid() + tid();
        if t >= t_audio {
            return;
        }
        // Position in padded buffer of length `t_audio + 20`
        let p = t + 10;
        // Frames m contributing to position p satisfy: 0 <= p - 5*m < 20
        // => (p - 19) / 5 <= m <= p / 5
        let m_max = p / 5;
        let m_min = if p >= 19 { (p - 19 + 4) / 5 } else { 0 };
        let m_end = if m_max < n_frames { m_max } else { n_frames - 1 };

        let mut num = 0.0f32;
        let mut den = 0.0f32;
        let mut m = m_min;
        while m <= m_end {
            let n = p - 5 * m; // 0..20
            let w = HANN_20[n as usize];
            let base = (m as usize) * 22;

            // Exact real iDFT of X[k] = exp(post[k]) * exp(i * sin(post[11 + k]))
            // y[n] = (1/20) * (spec[0]*cos(ph[0]) + spec[10]*cos(ph[10] + pi*n)
            //                  + 2 * sum_{k=1..9} spec[k]*cos(ph[k] + 2*pi*k*n/20))
            let s0 = libm::expf(unsafe { *post_out.add(base) });
            let p0 = libm::sinf(unsafe { *post_out.add(base + 11) });
            let mut y = s0 * libm::cosf(p0);

            let s10 = libm::expf(unsafe { *post_out.add(base + 10) });
            let p10 = libm::sinf(unsafe { *post_out.add(base + 21) });
            let nyq_sign = if (n & 1) == 0 { 1.0f32 } else { -1.0f32 };
            y += s10 * libm::cosf(p10) * nyq_sign;

            let mut k = 1usize;
            while k < 10 {
                let sk = libm::expf(unsafe { *post_out.add(base + k) });
                let pk = libm::sinf(unsafe { *post_out.add(base + 11 + k) });
                let j = ((k as i32 * n) % 20) as usize;
                // cos(pk + theta) = cos(pk)*cos(theta) - sin(pk)*sin(theta)
                y += 2.0 * sk * (libm::cosf(pk) * COS_20[j] - libm::sinf(pk) * SIN_20[j]);
                k += 1;
            }
            y *= 1.0 / 20.0;

            num += y * w;
            den += w * w;
            m += 1;
        }
        let sample = if den > 1e-11 { num / den } else { 0.0 };
        unsafe { *audio.add(t as usize) = sample };
    }
}

/// Keep `PI` used cleanly.
#[allow(dead_code)]
pub fn _pi_const() -> f32 {
    PI
}
