//! Typed host wrappers over `murmur-kernels` and W8A8 INT8 Tensor-Core GEMM dispatch.

use super::launch::{Launch, kernels};
use super::{
    DevPtr, DeviceView, DeviceViewMut, GemmInput, Stream, check_len, dev_ptr, dev_ptr_mut, opt_ptr,
};
use anyhow::{Result, bail};

#[derive(Clone, Copy, Debug)]
pub struct Conv1dGeom {
    pub c_in: usize,
    pub kernel: usize,
    pub stride: usize,
    pub pad: usize,
    pub dil: usize,
}

impl Conv1dGeom {
    pub fn dense(c_in: usize) -> Self {
        Self {
            c_in,
            kernel: 1,
            stride: 1,
            pad: 0,
            dil: 1,
        }
    }

    pub fn is_pointwise(self) -> bool {
        self.kernel == 1 && self.stride == 1 && self.pad == 0
    }

    pub fn t_out(self, t_in: usize) -> usize {
        (t_in + 2 * self.pad - self.dil * (self.kernel - 1) - 1) / self.stride + 1
    }
}

pub fn albert_embed_norm(
    stream: &Stream,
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
    kernels::albert_embed_norm(
        Launch::new(seq_len as u32, 128),
        stream,
        dev_ptr(&ids),
        dev_ptr(&word_emb),
        dev_ptr(&pos_emb),
        dev_ptr(&type_emb0),
        dev_ptr(&ln_w),
        dev_ptr(&ln_b),
        dev_ptr_mut(&mut out),
        eps,
    )
}

/// Row gather: `dst[r, c] = src[idx[r], c]` (used for embedding lookup & alignment repeat).
pub fn gather_rows(
    stream: &Stream,
    src: DeviceView<'_, f32>,
    idx: DeviceView<'_, i32>,
    mut dst: DeviceViewMut<'_, f32>,
    rows: usize,
    c_dim: usize,
) -> Result<()> {
    check_len("gather_rows idx", idx.len(), rows)?;
    check_len("gather_rows dst", dst.len(), rows * c_dim)?;
    kernels::gather_rows_f32(
        Launch::new(rows as u32, 256),
        stream,
        dev_ptr(&src),
        dev_ptr(&idx),
        dev_ptr_mut(&mut dst),
        c_dim as i32,
    )
}

/// Per-row LayerNorm; when `add_out` is true, computes `out = LayerNorm(x + x_bias + out)`.
pub fn layernorm(
    stream: &Stream,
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
    let p_out = dev_ptr_mut(&mut out);
    kernels::layernorm_f32(
        Launch::new(t_len as u32, 256),
        stream,
        dev_ptr(&x),
        opt_ptr(&x_bias),
        if add_out { p_out } else { DevPtr::NULL },
        dev_ptr(&gamma),
        dev_ptr(&beta),
        p_out,
        c_dim as i32,
        eps,
        lrelu_slope,
    )
}

pub fn ada_layernorm_concat_style(
    stream: &Stream,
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
    check_len("ada_ln out", out.len(), t_len * (c_dim + s_dim))?;
    kernels::ada_layernorm_concat_style(
        Launch::new(t_len as u32, 256),
        stream,
        dev_ptr(&x),
        dev_ptr(&gamma_beta),
        opt_ptr(&gb_bias),
        dev_ptr(&style),
        dev_ptr_mut(&mut out),
        c_dim as i32,
        s_dim as i32,
        eps,
    )
}

pub fn concat_style(
    stream: &Stream,
    x: DeviceView<'_, f32>,
    style: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    t_len: usize,
    c_dim: usize,
    s_dim: usize,
) -> Result<()> {
    check_len("concat_style out", out.len(), t_len * (c_dim + s_dim))?;
    kernels::concat_style_f32(
        Launch::new(t_len as u32, 256),
        stream,
        dev_ptr(&x),
        dev_ptr(&style),
        dev_ptr_mut(&mut out),
        c_dim as i32,
        s_dim as i32,
    )
}

/// `act`: 0 = none, 1 = gelu_new, 2 = leaky_relu(slope).
pub fn add_bias_act(
    stream: &Stream,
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
    kernels::add_bias_act_f32(
        Launch::elems(n),
        stream,
        dev_ptr_mut(&mut x),
        opt_ptr(&bias),
        n as i32,
        c_dim as i32,
        act,
        slope,
    )
}

pub fn sigmoid_sum_dur(
    stream: &Stream,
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
    kernels::sigmoid_sum_dur(
        Launch::new(seq_len as u32, 64),
        stream,
        dev_ptr(&logits),
        dev_ptr_mut(&mut pred_dur),
        max_dur as i32,
        1.0 / speed,
    )
}

/// Fused InstanceNorm1d + affine `(1+gamma)*x + beta` + Snake1D (`alpha.is_some()`) or LeakyReLU(0.2).
pub fn adain1d_act(
    stream: &Stream,
    x: DeviceView<'_, f32>,
    gamma_beta: DeviceView<'_, f32>,
    gb_bias: Option<DeviceView<'_, f32>>,
    alpha: Option<DeviceView<'_, f32>>,
    mut partials: DeviceViewMut<'_, f32>,
    mut mean: DeviceViewMut<'_, f32>,
    mut inv_std: DeviceViewMut<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    t_len: usize,
    c_dim: usize,
) -> Result<()> {
    let n_total = t_len * c_dim;
    let num_t_blocks = (t_len / 512).clamp(1, 32);
    check_len("adain partials", partials.len(), num_t_blocks * c_dim * 3)?;
    check_len("adain mean", mean.len(), c_dim)?;
    check_len("adain inv_std", inv_std.len(), c_dim)?;
    check_len("adain out", out.len(), n_total)?;

    let p_partials = dev_ptr_mut(&mut partials);
    let p_mean = dev_ptr_mut(&mut mean);
    let p_inv_std = dev_ptr_mut(&mut inv_std);
    kernels::adain_stats_partials(
        Launch::new(c_dim.div_ceil(32) as u32, 256).grid_y(num_t_blocks as u32),
        stream,
        dev_ptr(&x),
        p_partials,
        t_len as i32,
        c_dim as i32,
    )?;
    kernels::adain_stats_finalize(
        Launch::elems(c_dim),
        stream,
        p_partials,
        p_mean,
        p_inv_std,
        c_dim as i32,
        num_t_blocks as i32,
        1e-5f32,
    )?;
    kernels::adain_apply_act_f32(
        Launch::elems(n_total),
        stream,
        dev_ptr(&x),
        p_mean,
        p_inv_std,
        dev_ptr(&gamma_beta),
        opt_ptr(&gb_bias),
        opt_ptr(&alpha),
        dev_ptr_mut(&mut out),
        n_total as i32,
        c_dim as i32,
    )
}

/// `out = (a.unwrap_or(out) + b) * scale`.
pub fn add_scaled(
    stream: &Stream,
    a: Option<DeviceView<'_, f32>>,
    b: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    n: usize,
    scale: f32,
) -> Result<()> {
    check_len("add_scaled b", b.len(), n)?;
    check_len("add_scaled out", out.len(), n)?;
    let p_out = dev_ptr_mut(&mut out);
    let p_a = a.as_ref().map_or(p_out, dev_ptr);
    kernels::add_scaled_f32(
        Launch::elems(n),
        stream,
        p_a,
        dev_ptr(&b),
        p_out,
        n as i32,
        scale,
    )
}

pub fn add3_div3(
    stream: &Stream,
    a: DeviceView<'_, f32>,
    b: DeviceView<'_, f32>,
    c: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    n: usize,
    lrelu_slope: f32,
) -> Result<()> {
    check_len("add3_div3 out", out.len(), n)?;
    kernels::add3_div3_f32(
        Launch::elems(n),
        stream,
        dev_ptr(&a),
        dev_ptr(&b),
        dev_ptr(&c),
        dev_ptr_mut(&mut out),
        n as i32,
        lrelu_slope,
    )
}

pub fn nearest_upsample2x(
    stream: &Stream,
    src: DeviceView<'_, f32>,
    mut dst: DeviceViewMut<'_, f32>,
    t_in: usize,
    c_dim: usize,
) -> Result<()> {
    let total = 2 * t_in * c_dim;
    check_len("nearest_upsample2x dst", dst.len(), total)?;
    kernels::nearest_upsample2x_f32(
        Launch::elems(total),
        stream,
        dev_ptr(&src),
        dev_ptr_mut(&mut dst),
        t_in as i32,
        c_dim as i32,
    )
}

pub fn concat_channels4(
    stream: &Stream,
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
    let total = t_len * (c0 + c1 + c2 + c3);
    check_len("concat4 out", out.len(), total)?;
    kernels::concat_channels4_f32(
        Launch::elems(total),
        stream,
        dev_ptr(&a),
        dev_ptr(&b),
        dev_ptr(&c_in),
        dev_ptr(&d_in),
        dev_ptr_mut(&mut out),
        t_len as i32,
        c0 as i32,
        c1 as i32,
        c2 as i32,
        c3 as i32,
    )
}

pub fn albert_mha(
    stream: &Stream,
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
    kernels::albert_mha_f32(
        Launch::new(seq_len.div_ceil(4) as u32, 128).grid_y(12),
        stream,
        dev_ptr(&q),
        dev_ptr(&k),
        dev_ptr(&v),
        dev_ptr(&q_bias),
        dev_ptr(&k_bias),
        dev_ptr(&v_bias),
        dev_ptr_mut(&mut out),
        seq_len as i32,
    )
}

pub fn bilstm_h256(
    stream: &Stream,
    x_ih_fwd: DeviceView<'_, f32>,
    x_ih_bwd: DeviceView<'_, f32>,
    b_ih_fwd: DeviceView<'_, f32>,
    b_ih_bwd: DeviceView<'_, f32>,
    w_hh_fwd: DeviceView<'_, f32>,
    w_hh_bwd: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    mut barrier: DeviceViewMut<'_, u32>,
    seq_len: usize,
) -> Result<()> {
    check_len("bilstm out", out.len(), seq_len * 512)?;
    kernels::bilstm_h256_coop(
        Launch::new(32, 256).grid_y(2).cooperative(),
        stream,
        dev_ptr(&x_ih_fwd),
        dev_ptr(&x_ih_bwd),
        dev_ptr(&b_ih_fwd),
        dev_ptr(&b_ih_bwd),
        dev_ptr(&w_hh_fwd),
        dev_ptr(&w_hh_bwd),
        dev_ptr_mut(&mut out),
        dev_ptr_mut(&mut barrier),
        seq_len as i32,
    )
}

fn im2col_block_size(c_in: usize, k_pad: usize) -> u32 {
    match (c_in.is_multiple_of(4) && k_pad.is_multiple_of(4), c_in) {
        (true, ..=128) => 32,
        (true, ..=256) => 64,
        (false, ..=128) => 128,
        _ => 256,
    }
}

pub fn im2col<T: GemmInput>(
    stream: &Stream,
    src: DeviceView<'_, f32>,
    mut dst: DeviceViewMut<'_, T>,
    t_in: usize,
    t_start: usize,
    t_out: usize,
    g: Conv1dGeom,
    k_pad: usize,
) -> Result<()> {
    check_len("im2col dst", dst.len(), t_out * k_pad)?;
    let kernel = if T::IS_BF16 {
        kernels::im2col_bf16
    } else {
        kernels::im2col_f32
    };
    kernel(
        Launch::new(t_out as u32, im2col_block_size(g.c_in, k_pad)),
        stream,
        dev_ptr(&src),
        dev_ptr_mut(&mut dst),
        t_in as i32,
        g.c_in as i32,
        g.kernel as i32,
        g.stride as i32,
        g.pad as i32 - (t_start * g.stride) as i32,
        g.dil as i32,
        k_pad as i32,
    )
}

pub fn im2col_quant_i8(
    stream: &Stream,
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
    let launch = if g.c_in == 128 && k_pad == g.kernel * 128 {
        // Warp-per-row fast path: 4 warps/block = 4 output rows/block, zero smem/barriers.
        Launch::new(t_out.div_ceil(4) as u32, 128)
    } else {
        Launch::new(t_out as u32, im2col_block_size(g.c_in, k_pad).max(64))
    };
    kernels::im2col_quant_i8(
        launch,
        stream,
        dev_ptr(&src),
        dev_ptr_mut(&mut dst_q),
        dev_ptr_mut(&mut sx),
        t_in as i32,
        t_out as i32,
        g.c_in as i32,
        g.kernel as i32,
        g.stride as i32,
        g.pad as i32 - (t_start * g.stride) as i32,
        g.dil as i32,
        k_pad as i32,
    )
}

pub fn col2im_f32(
    stream: &Stream,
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
    kernels::col2im_f32(
        Launch::new(t_out as u32, 256),
        stream,
        dev_ptr(&col),
        opt_ptr(&bias),
        opt_ptr(&add_src),
        dev_ptr_mut(&mut dst),
        t_in as i32,
        t_out as i32,
        c_out as i32,
        kernel as i32,
        stride as i32,
        pad as i32,
        i32::from(reflect_left),
    )
}

pub fn depthwise_conv_transpose1d_s2_k3(
    stream: &Stream,
    src: DeviceView<'_, f32>,
    w: DeviceView<'_, f32>,
    bias: Option<DeviceView<'_, f32>>,
    mut dst: DeviceViewMut<'_, f32>,
    t_in: usize,
    c_dim: usize,
) -> Result<()> {
    check_len("dw_ct1d dst", dst.len(), 2 * t_in * c_dim)?;
    kernels::depthwise_conv_transpose1d_s2_k3_f32(
        Launch::new((2 * t_in) as u32, 256),
        stream,
        dev_ptr(&src),
        dev_ptr(&w),
        opt_ptr(&bias),
        dev_ptr_mut(&mut dst),
        t_in as i32,
        c_dim as i32,
    )
}

pub fn conv1d_1ch_k3s2(
    stream: &Stream,
    src: DeviceView<'_, f32>,
    w: DeviceView<'_, f32>,
    bias: DeviceView<'_, f32>,
    mut dst: DeviceViewMut<'_, f32>,
    t_in: usize,
    t_out: usize,
) -> Result<()> {
    check_len("conv1d_1ch_k3s2 dst", dst.len(), t_out)?;
    kernels::conv1d_1ch_k3s2_f32(
        Launch::elems(t_out),
        stream,
        dev_ptr(&src),
        dev_ptr(&w),
        dev_ptr(&bias),
        dev_ptr_mut(&mut dst),
        t_in as i32,
        t_out as i32,
    )
}

pub fn sinegen_and_stft(
    stream: &Stream,
    f0: DeviceView<'_, f32>,
    l_weight: DeviceView<'_, f32>,
    l_bias: DeviceView<'_, f32>,
    mut phase_low: DeviceViewMut<'_, f32>,
    mut har_source: DeviceViewMut<'_, f32>,
    mut har: DeviceViewMut<'_, f32>,
    f0_len: usize,
    seed: i32,
) -> Result<()> {
    let t_audio = f0_len * 300;
    let n_frames = t_audio / 5 + 1;
    check_len("sinegen phase_low", phase_low.len(), f0_len * 9)?;
    check_len("sinegen har_source", har_source.len(), t_audio)?;
    check_len("sinegen har", har.len(), n_frames * 22)?;

    let p_phase = dev_ptr_mut(&mut phase_low);
    let p_har_src = dev_ptr_mut(&mut har_source);
    kernels::sinegen_cumsum_phase(
        Launch::new(1, 32),
        stream,
        dev_ptr(&f0),
        p_phase,
        f0_len as i32,
    )?;
    kernels::sinegen_synth_har(
        Launch::elems(t_audio),
        stream,
        dev_ptr(&f0),
        p_phase,
        dev_ptr(&l_weight),
        dev_ptr(&l_bias),
        p_har_src,
        f0_len as i32,
        t_audio as i32,
        seed,
    )?;
    kernels::stft_forward_20_5(
        Launch::new(n_frames as u32, 32),
        stream,
        p_har_src,
        dev_ptr_mut(&mut har),
        t_audio as i32,
        n_frames as i32,
    )
}

pub fn istft_inverse(
    stream: &Stream,
    mut post_out: DeviceViewMut<'_, f32>,
    mut audio: DeviceViewMut<'_, f32>,
    n_frames: usize,
) -> Result<()> {
    let t_audio = (n_frames - 1) * 5;
    check_len("istft post_out", post_out.len(), n_frames * 22)?;
    check_len("istft audio", audio.len(), t_audio)?;
    let p_post = dev_ptr_mut(&mut post_out);
    kernels::istft_prep_20(
        Launch::elems(n_frames * 11),
        stream,
        p_post,
        n_frames as i32,
    )?;
    kernels::istft_inverse_20_5(
        Launch::elems(t_audio),
        stream,
        p_post,
        dev_ptr_mut(&mut audio),
        n_frames as i32,
        t_audio as i32,
    )
}

type GemmW8A8Fn = fn(
    Launch,
    &Stream,
    DevPtr,
    DevPtr,
    DevPtr,
    DevPtr,
    DevPtr,
    DevPtr,
    DevPtr,
    i32,
    i32,
    i32,
) -> Result<()>;

/// Fused W8A8 INT8 Tensor-Core GEMM outputting `f32`:
/// `y[m, n] = (x_q[m, k] @ w_q[n, k]^T) * sx[m] * sw[n] + bias[n] + res[m, n]`.
/// Requires `k % 64 == 0` and `k > 0`.
pub fn gemm_w8a8_i8_f32(
    stream: &Stream,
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

    #[cfg(feature = "cuda")]
    let (launch, bm, bn, threads, stages): (GemmW8A8Fn, usize, usize, u32, usize) = {
        // Tile selection tuned for Kokoro's shapes (sm_86 / sm_89 / sm_120):
        // C0 (64x128, 4 stages, 128 threads, 48 KB smem -> 2 blocks/SM on sm_86) wins across
        // all Generator & Decoder shapes with N >= 128.
        if m >= 48 && n >= 128 {
            (kernels::gemm_w8a8_i8_c0, 64, 128, 128, 4)
        } else if m >= 48 {
            (kernels::gemm_w8a8_i8_c4, 64, 64, 128, 4)
        } else {
            (kernels::gemm_w8a8_i8_c5, 32, 64, 128, 4)
        }
    };

    #[cfg(feature = "rocm")]
    let (launch, bm, bn, threads, stages): (GemmW8A8Fn, usize, usize, u32, usize) = {
        // RDNA 3.5 gfx1151 WMMA tiles (2 stages * (BM + BN) * 64 bytes LDS):
        if m >= 512 && n >= 256 {
            (kernels::gemm_w8a8_i8_c2, 128, 256, 256, 2)
        } else if m >= 128 && n >= 128 {
            (kernels::gemm_w8a8_i8_c1, 128, 128, 256, 2)
        } else if m >= 48 && n >= 128 {
            (kernels::gemm_w8a8_i8_c0, 64, 128, 128, 2)
        } else if m >= 48 {
            (kernels::gemm_w8a8_i8_c3, 64, 64, 128, 2)
        } else {
            (kernels::gemm_w8a8_i8_c4, 32, 64, 128, 2)
        }
    };

    launch(
        Launch::new(m.div_ceil(bm) as u32, threads)
            .grid_y(n.div_ceil(bn) as u32)
            .smem(stages * (bm + bn) * 64),
        stream,
        dev_ptr(&x_q),
        dev_ptr(&sx),
        dev_ptr(&w_q),
        dev_ptr(&sw),
        opt_ptr(&bias),
        opt_ptr(&res),
        dev_ptr_mut(&mut y),
        m as i32,
        n as i32,
        k as i32,
    )
}
