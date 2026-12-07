//! Pure-Rust CPU implementations of all murmur compute ops (matching GPU kernels numerically).

pub use crate::gpu::Conv1dGeom;
use crate::gpu::backend::cpu::sgemm_nt;
use crate::gpu::{DeviceView, DeviceViewMut, GemmInput, Stream, bf16, check_len};
use anyhow::{Result, bail};
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};

#[rustfmt::skip]
const HANN_20: [f32; 20] = [
    0.0, 0.024_471_742, 0.095_491_5, 0.206_107_38, 0.345_491_5,
    0.5, 0.654_508_5, 0.793_892_6, 0.904_508_5, 0.975_528_24,
    1.0, 0.975_528_24, 0.904_508_5, 0.793_892_6, 0.654_508_5,
    0.5, 0.345_491_5, 0.206_107_38, 0.095_491_5, 0.024_471_742,
];

#[rustfmt::skip]
const COS_20: [f32; 20] = [
    1.0, 0.951_056_54, 0.809_017, 0.587_785_24, 0.309_017,
    0.0, -0.309_017, -0.587_785_24, -0.809_017, -0.951_056_54,
    -1.0, -0.951_056_54, -0.809_017, -0.587_785_24, -0.309_017,
    0.0, 0.309_017, 0.587_785_24, 0.809_017, 0.951_056_54,
];

const SIN_20: [f32; 20] = {
    let mut t = [0.0f32; 20];
    let mut j = 0;
    while j < 20 {
        t[j] = COS_20[(j + 15) % 20];
        j += 1;
    }
    t
};

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn leaky_relu(x: f32, slope: f32) -> f32 {
    if x >= 0.0 { x } else { x * slope }
}

#[inline(always)]
fn gelu_new(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

/// Branchless pure-f32 degree-9 minimax `sin(x)` (auto-vectorizes to SIMD FMA; <2e-7 max error).
#[inline(always)]
fn sin_fast(x: f32) -> f32 {
    let z = x - (x * (1.0 / TAU)).round_ties_even() * TAU;
    let r = if z > PI * 0.5 {
        PI - z
    } else if z < -PI * 0.5 {
        -PI - z
    } else {
        z
    };
    let r2 = r * r;
    let p = (2.755_731_9e-6 * r2 - 1.984_127e-4) * r2 + 8.333_334e-3;
    r + r * r2 * (p * r2 - 0.166_666_67)
}

#[inline(always)]
fn row_mean_inv_std(row: &[f32], eps: f32) -> (f32, f32) {
    let n = row.len() as f32;
    let mean = row.iter().sum::<f32>() / n;
    let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    (mean, 1.0 / (var + eps).sqrt())
}

#[inline(always)]
fn chunk_rows(total_rows: usize, min_rows: usize) -> usize {
    (total_rows / (rayon::current_num_threads() * 2).max(1)).max(min_rows)
}

fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Defines a block kernel with a runtime-dispatched AVX2+FMA specialization on x86_64
/// (closures cannot inherit `#[target_feature]`, so `inner` must be inlined into a dedicated fn).
macro_rules! avx2_dispatch {
    ($name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $body:block) => {
        fn $name(use_avx2: bool, $($arg: $ty),*) {
            #[inline(always)]
            fn inner($($arg: $ty),*) $body
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2,fma")]
            unsafe fn avx2($($arg: $ty),*) {
                inner($($arg),*)
            }
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                return unsafe { avx2($($arg),*) };
            }
            let _ = use_avx2;
            inner($($arg),*)
        }
    };
}

pub fn albert_embed_norm(
    _stream: &Stream,
    ids: DeviceView<'_, i32>,
    word_emb: DeviceView<'_, f32>,
    pos_emb: DeviceView<'_, f32>,
    type_emb0: DeviceView<'_, f32>,
    ln_w: DeviceView<'_, f32>,
    ln_b: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    seq_len: usize,
    eps: f32,
) -> Result<()> {
    check_len("albert_embed_norm out", out.len(), seq_len * 128)?;
    let (ids, we, pe, te) = (
        ids.as_slice(),
        word_emb.as_slice(),
        pos_emb.as_slice(),
        type_emb0.as_slice(),
    );
    let (lw, lb) = (ln_w.as_slice(), ln_b.as_slice());
    for (t, row) in out.as_mut_slice()[..seq_len * 128]
        .as_chunks_mut::<128>()
        .0
        .iter_mut()
        .enumerate()
    {
        let (w, p) = (&we[ids[t] as usize * 128..][..128], &pe[t * 128..][..128]);
        for c in 0..128 {
            row[c] = w[c] + p[c] + te[c];
        }
        let (mean, inv) = row_mean_inv_std(row, eps);
        for c in 0..128 {
            row[c] = (row[c] - mean) * inv * lw[c] + lb[c];
        }
    }
    Ok(())
}

pub fn gather_rows(
    _stream: &Stream,
    src: DeviceView<'_, f32>,
    idx: DeviceView<'_, i32>,
    mut dst: DeviceViewMut<'_, f32>,
    rows: usize,
    c_dim: usize,
) -> Result<()> {
    check_len("gather_rows idx", idx.len(), rows)?;
    check_len("gather_rows dst", dst.len(), rows * c_dim)?;
    let (src, idx) = (src.as_slice(), idx.as_slice());
    for (r, row) in dst.as_mut_slice()[..rows * c_dim]
        .chunks_exact_mut(c_dim)
        .enumerate()
    {
        row.copy_from_slice(&src[idx[r] as usize * c_dim..][..c_dim]);
    }
    Ok(())
}

pub fn layernorm(
    _stream: &Stream,
    x: DeviceView<'_, f32>,
    x_bias: Option<DeviceView<'_, f32>>,
    gamma: DeviceView<'_, f32>,
    beta: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    t_len: usize,
    c_dim: usize,
    eps: f32,
    lrelu_slope: f32,
    add_out: bool,
) -> Result<()> {
    check_len("layernorm x", x.len(), t_len * c_dim)?;
    check_len("layernorm out", out.len(), t_len * c_dim)?;
    let (x, g, b) = (x.as_slice(), gamma.as_slice(), beta.as_slice());
    let xb = x_bias.as_ref().map(DeviceView::as_slice);
    out.as_mut_slice()[..t_len * c_dim]
        .par_chunks_exact_mut(c_dim)
        .enumerate()
        .for_each(|(t, row)| {
            let xr = &x[t * c_dim..][..c_dim];
            for c in 0..c_dim {
                row[c] = xr[c] + xb.map_or(0.0, |v| v[c]) + if add_out { row[c] } else { 0.0 };
            }
            let (mean, inv) = row_mean_inv_std(row, eps);
            for c in 0..c_dim {
                let y = (row[c] - mean) * inv * g[c] + b[c];
                row[c] = if lrelu_slope > 0.0 {
                    leaky_relu(y, lrelu_slope)
                } else {
                    y
                };
            }
        });
    Ok(())
}

pub fn ada_layernorm_concat_style(
    _stream: &Stream,
    x: DeviceView<'_, f32>,
    gamma_beta: DeviceView<'_, f32>,
    gb_bias: Option<DeviceView<'_, f32>>,
    style: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    t_len: usize,
    c_dim: usize,
    s_dim: usize,
    eps: f32,
) -> Result<()> {
    let total = c_dim + s_dim;
    check_len("ada_ln out", out.len(), t_len * total)?;
    let (x, gb, st) = (x.as_slice(), gamma_beta.as_slice(), style.as_slice());
    let gbb = gb_bias.as_ref().map(DeviceView::as_slice);
    let g: Vec<f32> = (0..c_dim)
        .map(|c| 1.0 + gb[c] + gbb.map_or(0.0, |v| v[c]))
        .collect();
    let b: Vec<f32> = (0..c_dim)
        .map(|c| gb[c_dim + c] + gbb.map_or(0.0, |v| v[c_dim + c]))
        .collect();
    for (t, row) in out.as_mut_slice()[..t_len * total]
        .chunks_exact_mut(total)
        .enumerate()
    {
        let xr = &x[t * c_dim..][..c_dim];
        let (mean, inv) = row_mean_inv_std(xr, eps);
        for c in 0..c_dim {
            row[c] = g[c] * ((xr[c] - mean) * inv) + b[c];
        }
        row[c_dim..].copy_from_slice(&st[..s_dim]);
    }
    Ok(())
}

pub fn concat_style(
    _stream: &Stream,
    x: DeviceView<'_, f32>,
    style: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    t_len: usize,
    c_dim: usize,
    s_dim: usize,
) -> Result<()> {
    let total = c_dim + s_dim;
    check_len("concat_style out", out.len(), t_len * total)?;
    let (x, st) = (x.as_slice(), style.as_slice());
    for (t, row) in out.as_mut_slice()[..t_len * total]
        .chunks_exact_mut(total)
        .enumerate()
    {
        row[..c_dim].copy_from_slice(&x[t * c_dim..][..c_dim]);
        row[c_dim..].copy_from_slice(&st[..s_dim]);
    }
    Ok(())
}

pub fn add_bias_act(
    _stream: &Stream,
    mut x: DeviceViewMut<'_, f32>,
    bias: Option<DeviceView<'_, f32>>,
    t_len: usize,
    c_dim: usize,
    act: i32,
    slope: f32,
) -> Result<()> {
    let n = t_len * c_dim;
    if n == 0 {
        return Ok(());
    }
    check_len("add_bias_act x", x.len(), n)?;
    let b = bias.as_ref().map(DeviceView::as_slice);
    x.as_mut_slice()[..n]
        .par_chunks_exact_mut(c_dim)
        .for_each(|row| {
            for (c, v) in row.iter_mut().enumerate() {
                if let Some(b) = b {
                    *v += b[c];
                }
                *v = match act {
                    1 => gelu_new(*v),
                    2 => leaky_relu(*v, slope),
                    _ => *v,
                };
            }
        });
    Ok(())
}

pub fn sigmoid_sum_dur(
    _stream: &Stream,
    logits: DeviceView<'_, f32>,
    mut pred_dur: DeviceViewMut<'_, i32>,
    seq_len: usize,
    max_dur: usize,
    speed: f32,
) -> Result<()> {
    if max_dur > 64 {
        bail!("sigmoid_sum_dur supports max_dur <= 64, got {max_dur}");
    }
    check_len("sigmoid_sum_dur logits", logits.len(), seq_len * max_dur)?;
    check_len("sigmoid_sum_dur pred_dur", pred_dur.len(), seq_len)?;
    let (inv_speed, logits) = (1.0 / speed, logits.as_slice());
    for (t, d) in pred_dur.as_mut_slice()[..seq_len].iter_mut().enumerate() {
        let sum: f32 = logits[t * max_dur..][..max_dur]
            .iter()
            .map(|&v| sigmoid(v))
            .sum();
        *d = (sum * inv_speed).round_ties_even().max(1.0) as i32;
    }
    Ok(())
}

avx2_dispatch!(adain_stats(chunk: &[f32], c_dim: usize, s: &mut [f64], s2: &mut [f64]) {
    for row in chunk.chunks_exact(c_dim) {
        for c in 0..c_dim {
            let v = row[c] as f64;
            s[c] += v;
            s2[c] += v * v;
        }
    }
});

avx2_dispatch!(adain_apply(
    o_blk: &mut [f32],
    x_blk: &[f32],
    scale: &[f32],
    shift: &[f32],
    alp: Option<&[f32]>,
    c_dim: usize,
) {
    for (o_row, x_row) in o_blk.chunks_exact_mut(c_dim).zip(x_blk.chunks_exact(c_dim)) {
        if let Some(alp) = alp {
            for c in 0..c_dim {
                let xt = x_row[c] * scale[c] + shift[c];
                let a = alp[c];
                let s = sin_fast(a * xt);
                o_row[c] = xt + (s * s) / a;
            }
        } else {
            for c in 0..c_dim {
                o_row[c] = leaky_relu(x_row[c] * scale[c] + shift[c], 0.2);
            }
        }
    }
});

pub fn adain1d_act(
    _stream: &Stream,
    x: DeviceView<'_, f32>,
    gamma_beta: DeviceView<'_, f32>,
    gb_bias: Option<DeviceView<'_, f32>>,
    alpha: Option<DeviceView<'_, f32>>,
    _partials: DeviceViewMut<'_, f32>,
    mut mean_buf: DeviceViewMut<'_, f32>,
    mut inv_std_buf: DeviceViewMut<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    t_len: usize,
    c_dim: usize,
) -> Result<()> {
    let n_total = t_len * c_dim;
    check_len("adain mean", mean_buf.len(), c_dim)?;
    check_len("adain inv_std", inv_std_buf.len(), c_dim)?;
    check_len("adain out", out.len(), n_total)?;

    let (x, gb) = (&x.as_slice()[..n_total], gamma_beta.as_slice());
    let gbb = gb_bias.as_ref().map(DeviceView::as_slice);
    let alp = alpha.as_ref().map(DeviceView::as_slice);
    let (use_avx2, step) = (has_avx2_fma(), chunk_rows(t_len, 64) * c_dim);

    let (sum, sum2) = x
        .par_chunks(step)
        .fold(
            || (vec![0.0f64; c_dim], vec![0.0f64; c_dim]),
            |(mut s, mut s2), chunk| {
                adain_stats(use_avx2, chunk, c_dim, &mut s, &mut s2);
                (s, s2)
            },
        )
        .reduce(
            || (vec![0.0f64; c_dim], vec![0.0f64; c_dim]),
            |(mut sa, mut s2a), (sb, s2b)| {
                for c in 0..c_dim {
                    sa[c] += sb[c];
                    s2a[c] += s2b[c];
                }
                (sa, s2a)
            },
        );

    let inv_t = 1.0 / t_len as f64;
    let (mean, inv_std) = (
        &mut mean_buf.as_mut_slice()[..c_dim],
        &mut inv_std_buf.as_mut_slice()[..c_dim],
    );
    let (mut scale, mut shift) = (vec![0.0f32; c_dim], vec![0.0f32; c_dim]);
    for c in 0..c_dim {
        let m = sum[c] * inv_t;
        let is = (1.0 / ((sum2[c] * inv_t - m * m).max(0.0) + 1e-5).sqrt()) as f32;
        mean[c] = m as f32;
        inv_std[c] = is;
        let g = 1.0 + gb[c] + gbb.map_or(0.0, |v| v[c]);
        let b = gb[c_dim + c] + gbb.map_or(0.0, |v| v[c_dim + c]);
        scale[c] = g * is;
        shift[c] = b - g * is * (m as f32);
    }

    out.as_mut_slice()[..n_total]
        .par_chunks_mut(step)
        .zip(x.par_chunks(step))
        .for_each(|(o_blk, x_blk)| adain_apply(use_avx2, o_blk, x_blk, &scale, &shift, alp, c_dim));
    Ok(())
}

pub fn add_scaled(
    _stream: &Stream,
    a: Option<DeviceView<'_, f32>>,
    b: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    n: usize,
    scale: f32,
) -> Result<()> {
    check_len("add_scaled b", b.len(), n)?;
    check_len("add_scaled out", out.len(), n)?;
    let (b, dst) = (&b.as_slice()[..n], &mut out.as_mut_slice()[..n]);
    match a {
        Some(a) => {
            for ((d, &av), &bv) in dst.iter_mut().zip(&a.as_slice()[..n]).zip(b) {
                *d = (av + bv) * scale;
            }
        }
        None => {
            for (d, &bv) in dst.iter_mut().zip(b) {
                *d = (*d + bv) * scale;
            }
        }
    }
    Ok(())
}

pub fn add3_div3(
    _stream: &Stream,
    a: DeviceView<'_, f32>,
    b: DeviceView<'_, f32>,
    c: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    n: usize,
    lrelu_slope: f32,
) -> Result<()> {
    check_len("add3_div3 out", out.len(), n)?;
    let (a, b, c) = (&a.as_slice()[..n], &b.as_slice()[..n], &c.as_slice()[..n]);
    out.as_mut_slice()[..n]
        .par_chunks_mut(16_384)
        .enumerate()
        .for_each(|(ci, chunk)| {
            let base = ci * 16_384;
            for (i, d) in chunk.iter_mut().enumerate() {
                let idx = base + i;
                *d = leaky_relu((a[idx] + b[idx] + c[idx]) * (1.0 / 3.0), lrelu_slope);
            }
        });
    Ok(())
}

pub fn nearest_upsample2x(
    _stream: &Stream,
    src: DeviceView<'_, f32>,
    mut dst: DeviceViewMut<'_, f32>,
    t_in: usize,
    c_dim: usize,
) -> Result<()> {
    let total = 2 * t_in * c_dim;
    check_len("nearest_upsample2x dst", dst.len(), total)?;
    let (src, out) = (src.as_slice(), &mut dst.as_mut_slice()[..total]);
    for t in 0..t_in {
        let s = &src[t * c_dim..][..c_dim];
        out[(2 * t) * c_dim..][..c_dim].copy_from_slice(s);
        out[(2 * t + 1) * c_dim..][..c_dim].copy_from_slice(s);
    }
    Ok(())
}

pub fn concat_channels4(
    _stream: &Stream,
    a: DeviceView<'_, f32>,
    b: DeviceView<'_, f32>,
    c_in: DeviceView<'_, f32>,
    d_in: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    t_len: usize,
    c0: usize,
    c1: usize,
    c2: usize,
    c3: usize,
) -> Result<()> {
    let tot = c0 + c1 + c2 + c3;
    check_len("concat4 out", out.len(), t_len * tot)?;
    let (a, b, c, d) = (a.as_slice(), b.as_slice(), c_in.as_slice(), d_in.as_slice());
    for (t, row) in out.as_mut_slice()[..t_len * tot]
        .chunks_exact_mut(tot)
        .enumerate()
    {
        row[..c0].copy_from_slice(&a[t * c0..][..c0]);
        row[c0..c0 + c1].copy_from_slice(&b[t * c1..][..c1]);
        row[c0 + c1..c0 + c1 + c2].copy_from_slice(&c[t * c2..][..c2]);
        if c3 > 0 {
            row[c0 + c1 + c2..].copy_from_slice(&d[t * c3..][..c3]);
        }
    }
    Ok(())
}

pub fn albert_mha(
    _stream: &Stream,
    q: DeviceView<'_, f32>,
    k: DeviceView<'_, f32>,
    v: DeviceView<'_, f32>,
    q_bias: DeviceView<'_, f32>,
    k_bias: DeviceView<'_, f32>,
    v_bias: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    seq_len: usize,
) -> Result<()> {
    let n = seq_len * 768;
    check_len("albert_mha q", q.len(), n)?;
    check_len("albert_mha k", k.len(), n)?;
    check_len("albert_mha v", v.len(), n)?;
    check_len("albert_mha out", out.len(), n)?;
    let (q, k, v) = (q.as_slice(), k.as_slice(), v.as_slice());
    let (qb, kb, vb) = (q_bias.as_slice(), k_bias.as_slice(), v_bias.as_slice());

    out.as_mut_slice()[..n]
        .par_chunks_exact_mut(768)
        .enumerate()
        .for_each(|(qi, out_row)| {
            let mut scores = vec![0.0f32; seq_len];
            for h in 0..12 {
                let off = h * 64;
                let qh: [f32; 64] = std::array::from_fn(|d| q[qi * 768 + off + d] + qb[off + d]);
                let mut max_s = f32::NEG_INFINITY;
                for (ki, sc) in scores.iter_mut().enumerate() {
                    let (kr, kbr) = (&k[ki * 768 + off..][..64], &kb[off..][..64]);
                    let s = (0..64).map(|d| qh[d] * (kr[d] + kbr[d])).sum::<f32>() * 0.125;
                    *sc = s;
                    max_s = max_s.max(s);
                }
                let mut sum_p = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum_p += *sc;
                }
                let inv_p = 1.0 / sum_p;
                let (dst_h, vbr) = (&mut out_row[off..off + 64], &vb[off..][..64]);
                dst_h.fill(0.0);
                for (ki, &p) in scores.iter().enumerate() {
                    let (w, vr) = (p * inv_p, &v[ki * 768 + off..][..64]);
                    for d in 0..64 {
                        dst_h[d] += w * (vr[d] + vbr[d]);
                    }
                }
            }
        });
    Ok(())
}

fn run_lstm_dir(
    x_ih: &[f32],
    b_ih: &[f32],
    w_hh: &[f32],
    seq_len: usize,
    reverse: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * 256];
    let (mut h, mut c, mut gates) = ([0.0f32; 256], [0.0f32; 256], [0.0f32; 1024]);
    for step in 0..seq_len {
        let t = if reverse { seq_len - 1 - step } else { step };
        if step > 0 {
            sgemm_nt(&h, w_hh, &mut gates, 1, 1024, 256);
        } else {
            gates.fill(0.0);
        }
        let xr = &x_ih[t * 1024..][..1024];
        for j in 0..256 {
            let gi = sigmoid(gates[j] + xr[j] + b_ih[j]);
            let gf = sigmoid(gates[256 + j] + xr[256 + j] + b_ih[256 + j]);
            let gg = (gates[512 + j] + xr[512 + j] + b_ih[512 + j]).tanh();
            let go = sigmoid(gates[768 + j] + xr[768 + j] + b_ih[768 + j]);
            c[j] = gf * c[j] + gi * gg;
            h[j] = go * c[j].tanh();
        }
        out[t * 256..][..256].copy_from_slice(&h);
    }
    out
}

pub fn bilstm_h256(
    _stream: &Stream,
    x_ih_fwd: DeviceView<'_, f32>,
    x_ih_bwd: DeviceView<'_, f32>,
    b_ih_fwd: DeviceView<'_, f32>,
    b_ih_bwd: DeviceView<'_, f32>,
    w_hh_fwd: DeviceView<'_, f32>,
    w_hh_bwd: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    _barrier: DeviceViewMut<'_, u32>,
    seq_len: usize,
) -> Result<()> {
    check_len("bilstm out", out.len(), seq_len * 512)?;
    let (fwd, bwd) = rayon::join(
        || {
            run_lstm_dir(
                x_ih_fwd.as_slice(),
                b_ih_fwd.as_slice(),
                w_hh_fwd.as_slice(),
                seq_len,
                false,
            )
        },
        || {
            run_lstm_dir(
                x_ih_bwd.as_slice(),
                b_ih_bwd.as_slice(),
                w_hh_bwd.as_slice(),
                seq_len,
                true,
            )
        },
    );
    for (t, row) in out.as_mut_slice()[..seq_len * 512]
        .as_chunks_mut::<512>()
        .0
        .iter_mut()
        .enumerate()
    {
        row[..256].copy_from_slice(&fwd[t * 256..][..256]);
        row[256..].copy_from_slice(&bwd[t * 256..][..256]);
    }
    Ok(())
}

fn im2col_rows<T: Copy + Send + Sync>(
    src: &[f32],
    out: &mut [T],
    t_in: usize,
    t_out: usize,
    pad: isize,
    g: Conv1dGeom,
    k_pad: usize,
    zero: T,
    copy_seg: impl Fn(&mut [T], &[f32]) + Sync,
) {
    let step = chunk_rows(t_out, 64);
    out.par_chunks_mut(step * k_pad)
        .enumerate()
        .for_each(|(bi, blk)| {
            let base = bi * step;
            for (i, row) in blk.chunks_exact_mut(k_pad).enumerate() {
                let t_base = ((base + i) * g.stride) as isize - pad;
                for kk in 0..g.kernel {
                    let ti = t_base + (kk * g.dil) as isize;
                    let dst_seg = &mut row[kk * g.c_in..][..g.c_in];
                    if ti >= 0 && (ti as usize) < t_in {
                        copy_seg(dst_seg, &src[ti as usize * g.c_in..][..g.c_in]);
                    } else {
                        dst_seg.fill(zero);
                    }
                }
                row[g.kernel * g.c_in..].fill(zero);
            }
        });
}

pub fn im2col<T: GemmInput>(
    _stream: &Stream,
    src: DeviceView<'_, f32>,
    mut dst: DeviceViewMut<'_, T>,
    t_in: usize,
    t_start: usize,
    t_out: usize,
    g: Conv1dGeom,
    k_pad: usize,
) -> Result<()> {
    check_len("im2col dst", dst.len(), t_out * k_pad)?;
    let (src, pad) = (
        src.as_slice(),
        g.pad as isize - (t_start * g.stride) as isize,
    );
    let raw = &mut dst.as_mut_slice()[..t_out * k_pad];
    if T::IS_BF16 {
        im2col_rows(
            src,
            bytemuck::cast_slice_mut(raw),
            t_in,
            t_out,
            pad,
            g,
            k_pad,
            bf16::ZERO,
            |d, s| {
                for (o, &v) in d.iter_mut().zip(s) {
                    *o = bf16::from_f32(v);
                }
            },
        );
    } else {
        im2col_rows(
            src,
            bytemuck::cast_slice_mut(raw),
            t_in,
            t_out,
            pad,
            g,
            k_pad,
            0.0f32,
            |d, s| d.copy_from_slice(s),
        );
    }
    Ok(())
}

avx2_dispatch!(im2col_quant_blk(
    src: &[f32],
    row_blk: &mut [i8],
    sx_blk: &mut [f32],
    base_to: usize,
    t_in: usize,
    pad: isize,
    g: Conv1dGeom,
    k_pad: usize,
) {
    for (i, (row, scale_out)) in row_blk
        .chunks_exact_mut(k_pad)
        .zip(sx_blk.iter_mut())
        .enumerate()
    {
        let t_base = ((base_to + i) * g.stride) as isize - pad;
        let mut amax = 0.0f32;
        for kk in 0..g.kernel {
            let ti = t_base + (kk * g.dil) as isize;
            if ti >= 0 && (ti as usize) < t_in {
                for &v in &src[ti as usize * g.c_in..][..g.c_in] {
                    amax = amax.max(v.abs());
                }
            }
        }
        let (scale, inv) = if amax > 0.0 {
            (amax / 127.0, 127.0 / amax)
        } else {
            (1.0, 0.0)
        };
        *scale_out = scale;
        for kk in 0..g.kernel {
            let ti = t_base + (kk * g.dil) as isize;
            let dst_seg = &mut row[kk * g.c_in..][..g.c_in];
            if ti >= 0 && (ti as usize) < t_in {
                for (d, &v) in dst_seg
                    .iter_mut()
                    .zip(&src[ti as usize * g.c_in..][..g.c_in])
                {
                    *d = (v * inv).clamp(-127.0, 127.0).round_ties_even() as i8;
                }
            } else {
                dst_seg.fill(0);
            }
        }
        row[g.kernel * g.c_in..].fill(0);
    }
});

pub fn im2col_quant_i8(
    _stream: &Stream,
    src: DeviceView<'_, f32>,
    mut dst_q: DeviceViewMut<'_, i8>,
    mut sx: DeviceViewMut<'_, f32>,
    t_in: usize,
    t_start: usize,
    t_out: usize,
    g: Conv1dGeom,
    k_pad: usize,
) -> Result<()> {
    check_len("im2col_quant_i8 dst_q", dst_q.len(), t_out * k_pad)?;
    check_len("im2col_quant_i8 sx", sx.len(), t_out)?;
    let (src, pad) = (
        src.as_slice(),
        g.pad as isize - (t_start * g.stride) as isize,
    );
    let (use_avx2, step) = (has_avx2_fma(), chunk_rows(t_out, 64));

    dst_q.as_mut_slice()[..t_out * k_pad]
        .par_chunks_mut(step * k_pad)
        .zip(sx.as_mut_slice()[..t_out].par_chunks_mut(step))
        .enumerate()
        .for_each(|(bi, (row_blk, sx_blk))| {
            im2col_quant_blk(
                use_avx2,
                src,
                row_blk,
                sx_blk,
                bi * step,
                t_in,
                pad,
                g,
                k_pad,
            );
        });
    Ok(())
}

pub fn col2im_f32(
    _stream: &Stream,
    col: DeviceView<'_, f32>,
    bias: Option<DeviceView<'_, f32>>,
    add_src: Option<DeviceView<'_, f32>>,
    mut dst: DeviceViewMut<'_, f32>,
    t_in: usize,
    t_out: usize,
    c_out: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    reflect_left: bool,
) -> Result<()> {
    check_len("col2im dst", dst.len(), t_out * c_out)?;
    let (col, kc) = (col.as_slice(), kernel * c_out);
    let bias = bias.as_ref().map(DeviceView::as_slice);
    let add_src = add_src.as_ref().map(DeviceView::as_slice);
    let step = chunk_rows(t_out, 64);
    dst.as_mut_slice()[..t_out * c_out]
        .par_chunks_mut(step * c_out)
        .enumerate()
        .for_each(|(bi, blk)| {
            let base = bi * step;
            for (i, out_row) in blk.chunks_exact_mut(c_out).enumerate() {
                let row = base + i;
                let to = if !reflect_left {
                    row
                } else if row == 0 {
                    usize::from(t_out > 2)
                } else {
                    row - 1
                };
                match bias {
                    Some(b) => out_row.copy_from_slice(&b[..c_out]),
                    None => out_row.fill(0.0),
                }
                let p_idx = to + pad;
                for kk in (p_idx % stride..kernel).step_by(stride) {
                    if let Some(num) = p_idx.checked_sub(kk) {
                        let ti = num / stride;
                        if ti < t_in {
                            for (d, &v) in out_row
                                .iter_mut()
                                .zip(&col[ti * kc + kk * c_out..][..c_out])
                            {
                                *d += v;
                            }
                        }
                    }
                }
                if let Some(a) = add_src {
                    for (d, &v) in out_row.iter_mut().zip(&a[row * c_out..][..c_out]) {
                        *d += v;
                    }
                }
            }
        });
    Ok(())
}

pub fn depthwise_conv_transpose1d_s2_k3(
    _stream: &Stream,
    src: DeviceView<'_, f32>,
    w: DeviceView<'_, f32>,
    bias: Option<DeviceView<'_, f32>>,
    mut dst: DeviceViewMut<'_, f32>,
    t_in: usize,
    c_dim: usize,
) -> Result<()> {
    let t_out = 2 * t_in;
    check_len("dw_ct1d dst", dst.len(), t_out * c_dim)?;
    let (src, w, bias) = (
        src.as_slice(),
        w.as_slice(),
        bias.as_ref().map(DeviceView::as_slice),
    );
    dst.as_mut_slice()[..t_out * c_dim]
        .par_chunks_exact_mut(c_dim)
        .enumerate()
        .for_each(|(to, row)| {
            let p_idx = to + 1;
            for (c, d) in row.iter_mut().enumerate() {
                let mut sum = bias.map_or(0.0, |b| b[c]);
                for kk in (p_idx & 1..3).step_by(2) {
                    let ti = (p_idx - kk) >> 1;
                    if ti < t_in {
                        sum += src[ti * c_dim + c] * w[c * 3 + kk];
                    }
                }
                *d = sum;
            }
        });
    Ok(())
}

pub fn conv1d_1ch_k3s2(
    _stream: &Stream,
    src: DeviceView<'_, f32>,
    w: DeviceView<'_, f32>,
    bias: DeviceView<'_, f32>,
    mut dst: DeviceViewMut<'_, f32>,
    t_in: usize,
    t_out: usize,
) -> Result<()> {
    check_len("conv1d_1ch_k3s2 dst", dst.len(), t_out)?;
    let (src, w, b) = (src.as_slice(), w.as_slice(), bias.as_slice()[0]);
    for (to, d) in dst.as_mut_slice()[..t_out].iter_mut().enumerate() {
        let mut sum = b;
        for (kk, &wk) in w[..3].iter().enumerate() {
            let ti = (2 * to) as isize - 1 + kk as isize;
            if ti >= 0 && (ti as usize) < t_in {
                sum += src[ti as usize] * wk;
            }
        }
        *d = sum;
    }
    Ok(())
}

#[inline(always)]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

#[inline(always)]
fn gaussian_sample(seed: u32, t: u32, h: u32) -> f32 {
    let k0 = hash_u32(seed ^ t.wrapping_mul(0x9e37_79b9) ^ h.wrapping_mul(0x85eb_ca6b));
    let k1 = hash_u32(k0 ^ 0xc2b2_ae35);
    let u1 = ((k0 >> 8) as f32 + 1.0) * (1.0 / 16_777_217.0);
    let u2 = ((k1 >> 8) as f32) * (1.0 / 16_777_216.0);
    (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
}

pub fn sinegen_and_stft(
    _stream: &Stream,
    f0: DeviceView<'_, f32>,
    l_weight: DeviceView<'_, f32>,
    l_bias: DeviceView<'_, f32>,
    mut phase_low: DeviceViewMut<'_, f32>,
    mut har_source: DeviceViewMut<'_, f32>,
    mut har: DeviceViewMut<'_, f32>,
    f0_len: usize,
    seed: i32,
) -> Result<()> {
    let (t_audio, n_frames) = (f0_len * 300, f0_len * 60 + 1);
    check_len("sinegen phase_low", phase_low.len(), f0_len * 9)?;
    check_len("sinegen har_source", har_source.len(), t_audio)?;
    check_len("sinegen har", har.len(), n_frames * 22)?;

    let (f0, lw, lb) = (f0.as_slice(), l_weight.as_slice(), l_bias.as_slice()[0]);
    let phase = &mut phase_low.as_mut_slice()[..f0_len * 9];
    let mut acc = [0.0f32; 9];
    for (i, &fi) in f0[..f0_len].iter().enumerate() {
        for (h, ah) in acc.iter_mut().enumerate() {
            let x = (fi * (h + 1) as f32) / 24000.0;
            let r = x - x.floor();
            *ah += if r >= 1.0 { 0.0 } else { r };
            phase[i * 9 + h] = (*ah * TAU) * 300.0;
        }
    }

    let (phase, max_idx) = (phase_low.as_slice(), (f0_len - 1) as f32);
    har_source.as_mut_slice()[..t_audio]
        .par_chunks_mut(4096)
        .enumerate()
        .for_each(|(ci, chunk)| {
            for (j, out) in chunk.iter_mut().enumerate() {
                let t = ci * 4096 + j;
                let uv = if f0[t / 300] > 10.0 { 1.0f32 } else { 0.0f32 };
                let noise_amp = uv * 0.003 + (1.0 - uv) * (0.1 / 3.0);
                let src_f = (((t as f32) + 0.5) * (1.0 / 300.0) - 0.5).clamp(0.0, max_idx);
                let (i0, i1) = (
                    src_f.floor() as usize,
                    (src_f.floor() as usize + 1).min(f0_len - 1),
                );
                let w1 = src_f - i0 as f32;
                let mut sum = lb;
                for (h, &lwh) in lw[..9].iter().enumerate() {
                    let ph = (1.0 - w1) * phase[i0 * 9 + h] + w1 * phase[i1 * 9 + h];
                    let s = ph.sin() * 0.1 * uv
                        + noise_amp * gaussian_sample(seed as u32, t as u32, h as u32);
                    sum += s * lwh;
                }
                *out = sum.tanh();
            }
        });

    let (hs, ta) = (har_source.as_slice(), t_audio as isize);
    har.as_mut_slice()[..n_frames * 22]
        .par_chunks_exact_mut(22)
        .enumerate()
        .for_each(|(m, out_row)| {
            let base_p = (m * 5) as isize - 10;
            let win: [f32; 20] = std::array::from_fn(|n| {
                let mut idx = base_p + n as isize;
                if idx < 0 {
                    idx = -idx;
                }
                if idx >= ta {
                    idx = 2 * (ta - 1) - idx;
                }
                hs[idx as usize] * HANN_20[n]
            });
            for k in 0..11 {
                let (mut re, mut im) = (0.0f32, 0.0f32);
                for (n, &sample) in win.iter().enumerate() {
                    let j = (k * n) % 20;
                    re += sample * COS_20[j];
                    im -= sample * SIN_20[j];
                }
                out_row[k] = (re * re + im * im).sqrt();
                out_row[11 + k] =
                    if k == 0 || k == 10 || (im.abs() < 1e-7 && (m == 0 || m + 1 == n_frames)) {
                        if re < 0.0 { PI } else { 0.0 }
                    } else {
                        im.atan2(re)
                    };
            }
        });
    Ok(())
}

pub fn istft_inverse(
    _stream: &Stream,
    mut post_out: DeviceViewMut<'_, f32>,
    mut audio: DeviceViewMut<'_, f32>,
    n_frames: usize,
) -> Result<()> {
    let t_audio = (n_frames - 1) * 5;
    check_len("istft post_out", post_out.len(), n_frames * 22)?;
    check_len("istft audio", audio.len(), t_audio)?;

    post_out.as_mut_slice()[..n_frames * 22]
        .par_chunks_exact_mut(22)
        .for_each(|row| {
            for k in 0..11 {
                let s = row[k].exp();
                let (ps, pc) = row[11 + k].sin().sin_cos();
                row[k] = s * pc;
                row[11 + k] = s * ps;
            }
        });

    let post = post_out.as_slice();
    audio.as_mut_slice()[..t_audio]
        .par_chunks_mut(4096)
        .enumerate()
        .for_each(|(ci, chunk)| {
            for (j, out) in chunk.iter_mut().enumerate() {
                let p = ci * 4096 + j + 10;
                let (m_min, m_end) = (
                    if p >= 19 { (p - 15) / 5 } else { 0 },
                    (p / 5).min(n_frames - 1),
                );
                let (mut num, mut den) = (0.0f32, 0.0f32);
                for m in m_min..=m_end {
                    let (n, row) = (p - 5 * m, &post[m * 22..][..22]);
                    let w = HANN_20[n];
                    let mut y = row[0] + if (n & 1) == 0 { row[10] } else { -row[10] };
                    for k in 1..10 {
                        let jj = (k * n) % 20;
                        y += 2.0 * (row[k] * COS_20[jj] - row[11 + k] * SIN_20[jj]);
                    }
                    num += y * (1.0 / 20.0) * w;
                    den += w * w;
                }
                *out = if den > 1e-11 { num / den } else { 0.0 };
            }
        });
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn vpdpbusd(
    mut acc: std::arch::x86_64::__m512i,
    a_u8: std::arch::x86_64::__m512i,
    b_i8: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512i {
    unsafe {
        std::arch::asm!(
            "vpdpbusd {acc}, {a}, {b}",
            acc = inout(zmm_reg) acc, a = in(zmm_reg) a_u8, b = in(zmm_reg) b_i8,
            options(pure, nomem, nostack),
        );
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dot_i8_vnni_tile<const MR: usize, const NC: usize>(
    a: [*const i8; MR],
    b: [*const i8; NC],
    k: usize,
) -> [[i32; NC]; MR] {
    use std::arch::x86_64::*;
    let (flip, zero) = (_mm512_set1_epi8(-128i8), _mm512_setzero_si512());
    let mut c = [[zero; NC]; MR];
    let mut bsum = [zero; NC];
    let mut kk = 0usize;
    while kk < k {
        let mut va = [zero; MR];
        for i in 0..MR {
            va[i] = _mm512_xor_si512(
                unsafe { _mm512_loadu_si512(a[i].add(kk) as *const __m512i) },
                flip,
            );
        }
        for j in 0..NC {
            let vb = unsafe { _mm512_loadu_si512(b[j].add(kk) as *const __m512i) };
            bsum[j] = unsafe { vpdpbusd(bsum[j], flip, vb) };
            for i in 0..MR {
                c[i][j] = unsafe { vpdpbusd(c[i][j], va[i], vb) };
            }
        }
        kk += 64;
    }
    let mut bs = [0i32; NC];
    for j in 0..NC {
        bs[j] = _mm512_reduce_add_epi32(bsum[j]);
    }
    let mut out = [[0i32; NC]; MR];
    for i in 0..MR {
        for j in 0..NC {
            out[i][j] = _mm512_reduce_add_epi32(c[i][j]).wrapping_sub(bs[j]);
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2_tile<const MR: usize, const NC: usize>(
    a: [*const i8; MR],
    b: [*const i8; NC],
    k: usize,
) -> [[i32; NC]; MR] {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let mut c = [[zero; NC]; MR];
    let mut kk = 0usize;
    while kk < k {
        let mut va = [zero; MR];
        for i in 0..MR {
            va[i] =
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(a[i].add(kk) as *const __m128i)) };
        }
        for j in 0..NC {
            let vb =
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(b[j].add(kk) as *const __m128i)) };
            for i in 0..MR {
                c[i][j] = _mm256_add_epi32(c[i][j], _mm256_madd_epi16(va[i], vb));
            }
        }
        kk += 16;
    }
    let mut out = [[0i32; NC]; MR];
    for i in 0..MR {
        for j in 0..NC {
            let v = c[i][j];
            let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
            out[i][j] = _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s)));
        }
    }
    out
}

#[inline(always)]
fn dot_i8_one(a: &[i8], b: &[i8], k: usize, mode: u8) -> i32 {
    #[cfg(target_arch = "x86_64")]
    match mode {
        2 => return unsafe { dot_i8_vnni_tile::<1, 1>([a.as_ptr()], [b.as_ptr()], k)[0][0] },
        1 => return unsafe { dot_i8_avx2_tile::<1, 1>([a.as_ptr()], [b.as_ptr()], k)[0][0] },
        _ => {}
    }
    let _ = (k, mode);
    a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn run_tiled_rows<const MR: usize>(
    blk: &mut [f32],
    xq: &[i8],
    wq: &[i8],
    r_base: usize,
    n: usize,
    k: usize,
    mode: u8,
    tile: impl Fn([*const i8; MR], [*const i8; 4]) -> [[i32; 4]; MR],
    store: impl Fn(&mut [f32], usize, usize, usize, i32),
) -> usize {
    let (rows, mut r) = (blk.len() / n, 0);
    while r + MR <= rows {
        let gr = r_base + r;
        let a = std::array::from_fn(|i| xq[(gr + i) * k..].as_ptr());
        let mut c = 0;
        while c + 4 <= n {
            let b = std::array::from_fn(|j| wq[(c + j) * k..].as_ptr());
            for (i, row) in tile(a, b).iter().enumerate() {
                for (j, &v) in row.iter().enumerate() {
                    store(blk, r + i, gr + i, c + j, v);
                }
            }
            c += 4;
        }
        for col in c..n {
            for i in 0..MR {
                let d = dot_i8_one(&xq[(gr + i) * k..][..k], &wq[col * k..][..k], k, mode);
                store(blk, r + i, gr + i, col, d);
            }
        }
        r += MR;
    }
    r
}

pub fn gemm_w8a8_i8_f32(
    _stream: &Stream,
    x_q: DeviceView<'_, i8>,
    sx: DeviceView<'_, f32>,
    w_q: DeviceView<'_, i8>,
    sw: DeviceView<'_, f32>,
    bias: Option<DeviceView<'_, f32>>,
    res: Option<DeviceView<'_, f32>>,
    mut y: DeviceViewMut<'_, f32>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    if !k.is_multiple_of(64) {
        bail!("gemm_w8a8_i8_f32 requires k % 64 == 0, got k={k}");
    }
    check_len("gemm_w8a8 x_q", x_q.len(), m * k)?;
    check_len("gemm_w8a8 sx", sx.len(), m)?;
    check_len("gemm_w8a8 w_q", w_q.len(), n * k)?;
    check_len("gemm_w8a8 sw", sw.len(), n)?;
    check_len("gemm_w8a8 y", y.len(), m * n)?;

    let (xq, sx, wq, sw) = (x_q.as_slice(), sx.as_slice(), w_q.as_slice(), sw.as_slice());
    let (bias, res) = (
        bias.as_ref().map(DeviceView::as_slice),
        res.as_ref().map(DeviceView::as_slice),
    );
    #[cfg(target_arch = "x86_64")]
    let mode: u8 = if std::is_x86_feature_detected!("avx512vnni")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512f")
    {
        2
    } else {
        u8::from(std::is_x86_feature_detected!("avx2"))
    };
    #[cfg(not(target_arch = "x86_64"))]
    let mode: u8 = 0;

    let store = |blk: &mut [f32], r: usize, gr: usize, col: usize, acc: i32| {
        blk[r * n + col] = acc as f32 * sx[gr] * sw[col]
            + bias.map_or(0.0, |b| b[col])
            + res.map_or(0.0, |rv| rv[gr * n + col]);
    };

    let blk_rows = (chunk_rows(m, 32) + 3) & !3;
    y.as_mut_slice()[..m * n]
        .par_chunks_mut(blk_rows * n)
        .enumerate()
        .for_each(|(bi, blk)| {
            let (r_base, rows) = (bi * blk_rows, blk.len() / n);
            #[cfg(target_arch = "x86_64")]
            let start_r = match mode {
                2 => run_tiled_rows::<4>(
                    blk,
                    xq,
                    wq,
                    r_base,
                    n,
                    k,
                    2,
                    |a, b| unsafe { dot_i8_vnni_tile::<4, 4>(a, b, k) },
                    store,
                ),
                1 => run_tiled_rows::<2>(
                    blk,
                    xq,
                    wq,
                    r_base,
                    n,
                    k,
                    1,
                    |a, b| unsafe { dot_i8_avx2_tile::<2, 4>(a, b, k) },
                    store,
                ),
                _ => 0,
            };
            #[cfg(not(target_arch = "x86_64"))]
            let start_r = 0;

            for r in start_r..rows {
                let gr = r_base + r;
                let a_row = &xq[gr * k..][..k];
                for c in 0..n {
                    store(blk, r, gr, c, dot_i8_one(a_row, &wq[c * k..][..k], k, mode));
                }
            }
        });
    Ok(())
}
