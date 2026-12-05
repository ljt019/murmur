//! Typed host wrappers over `murmur-kernels` and W8A8 INT8 Tensor-Core GEMM dispatch.

use super::launch::kernels;
use super::{DevPtr, DeviceView, DeviceViewMut, Stream, bf16, check_len, dev_ptr, opt_ptr};
use anyhow::{Result, bail};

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
        seq_len as u32,
        128u32,
        0,
        stream,
        dev_ptr(&ids),
        dev_ptr(&word_emb),
        dev_ptr(&pos_emb),
        dev_ptr(&type_emb0),
        dev_ptr(&ln_w),
        dev_ptr(&ln_b),
        dev_ptr(&out),
        eps,
    )?;
    let _ = &mut out;
    Ok(())
}

pub fn embed_lookup(
    stream: &Stream,
    ids: DeviceView<'_, i32>,
    emb: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    seq_len: usize,
    dim: usize,
) -> Result<()> {
    check_len("embed_lookup out", out.len(), seq_len * dim)?;
    kernels::embed_lookup_f32(
        seq_len as u32,
        256u32,
        0,
        stream,
        dev_ptr(&ids),
        dev_ptr(&emb),
        dev_ptr(&out),
        dim as i32,
    )?;
    let _ = &mut out;
    Ok(())
}

pub fn layernorm(
    stream: &Stream,
    x: DeviceView<'_, f32>,
    residual: Option<DeviceView<'_, f32>>,
    gamma: Option<DeviceView<'_, f32>>,
    beta: Option<DeviceView<'_, f32>>,
    mut out: DeviceViewMut<'_, f32>,
    t_len: usize,
    c_dim: usize,
    eps: f32,
    lrelu_slope: f32,
) -> Result<()> {
    check_len("layernorm x", x.len(), t_len * c_dim)?;
    check_len("layernorm out", out.len(), t_len * c_dim)?;
    kernels::layernorm_f32(
        t_len as u32,
        256u32,
        0,
        stream,
        dev_ptr(&x),
        opt_ptr(&residual),
        opt_ptr(&gamma),
        opt_ptr(&beta),
        dev_ptr(&out),
        c_dim as i32,
        eps,
        lrelu_slope,
    )?;
    let _ = &mut out;
    Ok(())
}

/// In-place `res_and_out = LayerNorm(x + res_and_out)`.
pub fn layernorm_add_inplace(
    stream: &Stream,
    x: DeviceView<'_, f32>,
    gamma: Option<DeviceView<'_, f32>>,
    beta: Option<DeviceView<'_, f32>>,
    mut res_and_out: DeviceViewMut<'_, f32>,
    t_len: usize,
    c_dim: usize,
    eps: f32,
    lrelu_slope: f32,
) -> Result<()> {
    check_len("layernorm x", x.len(), t_len * c_dim)?;
    check_len("layernorm out", res_and_out.len(), t_len * c_dim)?;
    let p = dev_ptr(&res_and_out);
    kernels::layernorm_f32(
        t_len as u32,
        256u32,
        0,
        stream,
        dev_ptr(&x),
        p,
        opt_ptr(&gamma),
        opt_ptr(&beta),
        p,
        c_dim as i32,
        eps,
        lrelu_slope,
    )?;
    let _ = &mut res_and_out;
    Ok(())
}

pub fn ada_layernorm_concat_style(
    stream: &Stream,
    x: DeviceView<'_, f32>,
    gamma_beta: DeviceView<'_, f32>,
    style: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    t_len: usize,
    c_dim: usize,
    s_dim: usize,
    eps: f32,
) -> Result<()> {
    check_len("ada_ln out", out.len(), t_len * (c_dim + s_dim))?;
    kernels::ada_layernorm_concat_style(
        t_len as u32,
        256u32,
        0,
        stream,
        dev_ptr(&x),
        dev_ptr(&gamma_beta),
        dev_ptr(&style),
        dev_ptr(&out),
        c_dim as i32,
        s_dim as i32,
        eps,
    )?;
    let _ = &mut out;
    Ok(())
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
        t_len as u32,
        256u32,
        0,
        stream,
        dev_ptr(&x),
        dev_ptr(&style),
        dev_ptr(&out),
        c_dim as i32,
        s_dim as i32,
    )?;
    let _ = &mut out;
    Ok(())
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
        n.div_ceil(256) as u32,
        256u32,
        0,
        stream,
        dev_ptr(&x),
        opt_ptr(&bias),
        n as i32,
        c_dim as i32,
        act,
        slope,
    )?;
    let _ = &mut x;
    Ok(())
}

pub fn sigmoid_sum_dur(
    stream: &Stream,
    logits: DeviceView<'_, f32>,
    mut pred_dur: DeviceViewMut<'_, i32>,
    seq_len: usize,
    max_dur: usize,
    speed: f32,
) -> Result<()> {
    kernels::sigmoid_sum_dur(
        seq_len as u32,
        64u32,
        0,
        stream,
        dev_ptr(&logits),
        dev_ptr(&pred_dur),
        max_dur as i32,
        1.0 / speed,
    )?;
    let _ = &mut pred_dur;
    Ok(())
}

pub fn align_repeat(
    stream: &Stream,
    src: DeviceView<'_, f32>,
    frame_to_tok: DeviceView<'_, i32>,
    mut dst: DeviceViewMut<'_, f32>,
    frames: usize,
    c_dim: usize,
) -> Result<()> {
    check_len("align_repeat dst", dst.len(), frames * c_dim)?;
    kernels::align_repeat_f32(
        frames as u32,
        256u32,
        0,
        stream,
        dev_ptr(&src),
        dev_ptr(&frame_to_tok),
        dev_ptr(&dst),
        c_dim as i32,
    )?;
    let _ = &mut dst;
    Ok(())
}

/// Fused InstanceNorm1d + affine `(1+gamma)*x + beta` + activation (`act=0` none, `1` LeakyReLU, `2` Snake1D).
pub fn adain1d_act(
    stream: &Stream,
    x: DeviceView<'_, f32>,
    gamma_beta: DeviceView<'_, f32>,
    alpha: Option<DeviceView<'_, f32>>,
    mut partials: DeviceViewMut<'_, f32>,
    mut mean: DeviceViewMut<'_, f32>,
    mut inv_std: DeviceViewMut<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    t_len: usize,
    c_dim: usize,
    act: i32,
    slope: f32,
) -> Result<()> {
    let n_total = t_len * c_dim;
    let num_t_blocks = (t_len / 512).clamp(1, 32);
    check_len("adain partials", partials.len(), num_t_blocks * c_dim * 3)?;
    check_len("adain mean", mean.len(), c_dim)?;
    check_len("adain inv_std", inv_std.len(), c_dim)?;
    check_len("adain out", out.len(), n_total)?;

    kernels::adain_stats_partials(
        (c_dim.div_ceil(32) as u32, num_t_blocks as u32),
        256u32,
        0,
        stream,
        dev_ptr(&x),
        dev_ptr(&partials),
        t_len as i32,
        c_dim as i32,
    )?;
    kernels::adain_stats_finalize(
        c_dim.div_ceil(256) as u32,
        256u32,
        0,
        stream,
        dev_ptr(&partials),
        dev_ptr(&mean),
        dev_ptr(&inv_std),
        c_dim as i32,
        num_t_blocks as i32,
        1e-5f32,
    )?;
    kernels::adain_apply_act_f32(
        n_total.div_ceil(256) as u32,
        256u32,
        0,
        stream,
        dev_ptr(&x),
        dev_ptr(&mean),
        dev_ptr(&inv_std),
        dev_ptr(&gamma_beta),
        opt_ptr(&alpha),
        dev_ptr(&out),
        n_total as i32,
        c_dim as i32,
        act,
        slope,
    )?;
    let _ = (&mut partials, &mut mean, &mut inv_std, &mut out);
    Ok(())
}

pub fn add_scaled(
    stream: &Stream,
    a: DeviceView<'_, f32>,
    b: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    n: usize,
    scale: f32,
) -> Result<()> {
    check_len("add_scaled out", out.len(), n)?;
    kernels::add_scaled_f32(
        n.div_ceil(256) as u32,
        256u32,
        0,
        stream,
        dev_ptr(&a),
        dev_ptr(&b),
        dev_ptr(&out),
        n as i32,
        scale,
    )?;
    let _ = &mut out;
    Ok(())
}

/// In-place `a_and_out = (a_and_out + b) * scale`.
pub fn add_scaled_inplace(
    stream: &Stream,
    mut a_and_out: DeviceViewMut<'_, f32>,
    b: DeviceView<'_, f32>,
    n: usize,
    scale: f32,
) -> Result<()> {
    check_len("add_scaled_inplace a", a_and_out.len(), n)?;
    check_len("add_scaled_inplace b", b.len(), n)?;
    let p = dev_ptr(&a_and_out);
    kernels::add_scaled_f32(
        n.div_ceil(256) as u32,
        256u32,
        0,
        stream,
        p,
        dev_ptr(&b),
        p,
        n as i32,
        scale,
    )?;
    let _ = &mut a_and_out;
    Ok(())
}

pub fn add3_div3(
    stream: &Stream,
    a: DeviceView<'_, f32>,
    b: DeviceView<'_, f32>,
    c: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    n: usize,
) -> Result<()> {
    check_len("add3_div3 out", out.len(), n)?;
    kernels::add3_div3_f32(
        n.div_ceil(256) as u32,
        256u32,
        0,
        stream,
        dev_ptr(&a),
        dev_ptr(&b),
        dev_ptr(&c),
        dev_ptr(&out),
        n as i32,
    )?;
    let _ = &mut out;
    Ok(())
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
        total.div_ceil(256) as u32,
        256u32,
        0,
        stream,
        dev_ptr(&src),
        dev_ptr(&dst),
        t_in as i32,
        c_dim as i32,
    )?;
    let _ = &mut dst;
    Ok(())
}

pub fn reflection_pad_left1(
    stream: &Stream,
    src: DeviceView<'_, f32>,
    mut dst: DeviceViewMut<'_, f32>,
    t_in: usize,
    c_dim: usize,
) -> Result<()> {
    let total = (t_in + 1) * c_dim;
    check_len("reflection_pad_left1 dst", dst.len(), total)?;
    kernels::reflection_pad_left1_f32(
        total.div_ceil(256) as u32,
        256u32,
        0,
        stream,
        dev_ptr(&src),
        dev_ptr(&dst),
        t_in as i32,
        c_dim as i32,
    )?;
    let _ = &mut dst;
    Ok(())
}

pub fn concat_channels3(
    stream: &Stream,
    a: DeviceView<'_, f32>,
    b: DeviceView<'_, f32>,
    c_in: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    t_len: usize,
    c0: usize,
    c1: usize,
    c2: usize,
) -> Result<()> {
    let total = t_len * (c0 + c1 + c2);
    check_len("concat3 out", out.len(), total)?;
    kernels::concat_channels3_f32(
        total.div_ceil(256) as u32,
        256u32,
        0,
        stream,
        dev_ptr(&a),
        dev_ptr(&b),
        dev_ptr(&c_in),
        dev_ptr(&out),
        t_len as i32,
        c0 as i32,
        c1 as i32,
        c2 as i32,
    )?;
    let _ = &mut out;
    Ok(())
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
        total.div_ceil(256) as u32,
        256u32,
        0,
        stream,
        dev_ptr(&a),
        dev_ptr(&b),
        dev_ptr(&c_in),
        dev_ptr(&d_in),
        dev_ptr(&out),
        t_len as i32,
        c0 as i32,
        c1 as i32,
        c2 as i32,
        c3 as i32,
    )?;
    let _ = &mut out;
    Ok(())
}

pub fn albert_mha(
    stream: &Stream,
    q: DeviceView<'_, f32>,
    k: DeviceView<'_, f32>,
    v: DeviceView<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    seq_len: usize,
    hidden: usize,
) -> Result<()> {
    kernels::albert_mha_f32(
        (seq_len.div_ceil(4) as u32, 12u32),
        128u32,
        0,
        stream,
        dev_ptr(&q),
        dev_ptr(&k),
        dev_ptr(&v),
        dev_ptr(&out),
        seq_len as i32,
        hidden as i32,
    )?;
    let _ = &mut out;
    Ok(())
}

pub fn bilstm_h256(
    stream: &Stream,
    x_ih_fwd: DeviceView<'_, f32>,
    x_ih_bwd: DeviceView<'_, f32>,
    w_hh_fwd: DeviceView<'_, f32>,
    w_hh_bwd: DeviceView<'_, f32>,
    mut h_a: DeviceViewMut<'_, f32>,
    mut h_b: DeviceViewMut<'_, f32>,
    mut c_state: DeviceViewMut<'_, f32>,
    mut out: DeviceViewMut<'_, f32>,
    seq_len: usize,
) -> Result<()> {
    check_len("bilstm out", out.len(), seq_len * 512)?;
    let pa = dev_ptr(&h_a);
    let pb = dev_ptr(&h_b);
    for step in 0..seq_len {
        let (h_prev, h_next) = if step % 2 == 0 { (pa, pb) } else { (pb, pa) };
        kernels::bilstm_step_h256(
            (8u32, 2u32),
            256u32,
            0,
            stream,
            dev_ptr(&x_ih_fwd),
            dev_ptr(&x_ih_bwd),
            dev_ptr(&w_hh_fwd),
            dev_ptr(&w_hh_bwd),
            h_prev,
            h_next,
            dev_ptr(&c_state),
            dev_ptr(&out),
            step as i32,
            seq_len as i32,
        )?;
    }
    let _ = (&mut h_a, &mut h_b, &mut c_state, &mut out);
    Ok(())
}

pub fn im2col_f32(
    stream: &Stream,
    src: DeviceView<'_, f32>,
    mut dst: DeviceViewMut<'_, f32>,
    t_in: usize,
    t_out: usize,
    c_in: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    dil: usize,
    k_pad: usize,
) -> Result<()> {
    check_len("im2col_f32 dst", dst.len(), t_out * k_pad)?;
    let block = if c_in.is_multiple_of(4) && k_pad.is_multiple_of(4) {
        if c_in <= 128 {
            32u32
        } else if c_in <= 256 {
            64u32
        } else {
            256u32
        }
    } else if c_in <= 128 {
        128u32
    } else {
        256u32
    };
    kernels::im2col_f32(
        t_out as u32,
        block,
        0,
        stream,
        dev_ptr(&src),
        dev_ptr(&dst),
        t_in as i32,
        c_in as i32,
        kernel as i32,
        stride as i32,
        pad as i32,
        dil as i32,
        k_pad as i32,
    )?;
    let _ = &mut dst;
    Ok(())
}

pub fn im2col_bf16(
    stream: &Stream,
    src: DeviceView<'_, f32>,
    mut dst: DeviceViewMut<'_, bf16>,
    t_in: usize,
    t_out: usize,
    c_in: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    dil: usize,
    k_pad: usize,
) -> Result<()> {
    check_len("im2col_bf16 dst", dst.len(), t_out * k_pad)?;
    let block = if c_in.is_multiple_of(4) && k_pad.is_multiple_of(4) {
        if c_in <= 128 {
            32u32
        } else if c_in <= 256 {
            64u32
        } else {
            256u32
        }
    } else if c_in <= 128 {
        128u32
    } else {
        256u32
    };
    kernels::im2col_bf16(
        t_out as u32,
        block,
        0,
        stream,
        dev_ptr(&src),
        dev_ptr(&dst),
        t_in as i32,
        c_in as i32,
        kernel as i32,
        stride as i32,
        pad as i32,
        dil as i32,
        k_pad as i32,
    )?;
    let _ = &mut dst;
    Ok(())
}

pub fn im2col_quant_i8(
    stream: &Stream,
    src: DeviceView<'_, f32>,
    mut dst_q: DeviceViewMut<'_, i8>,
    mut sx: DeviceViewMut<'_, f32>,
    t_in: usize,
    t_out: usize,
    c_in: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    dil: usize,
    k_pad: usize,
) -> Result<()> {
    check_len("im2col_quant_i8 dst_q", dst_q.len(), t_out * k_pad)?;
    check_len("im2col_quant_i8 sx", sx.len(), t_out)?;
    let (grid, block) = if c_in == 128 && k_pad == kernel * 128 {
        // Warp-per-row fast path: 4 warps/block = 4 output rows/block, zero smem/barriers.
        (t_out.div_ceil(4) as u32, 128u32)
    } else if c_in.is_multiple_of(4) && k_pad.is_multiple_of(4) {
        let b = if c_in <= 256 { 64u32 } else { 256u32 };
        (t_out as u32, b)
    } else {
        (t_out as u32, 256u32)
    };
    kernels::im2col_quant_i8(
        grid,
        block,
        0,
        stream,
        dev_ptr(&src),
        dev_ptr(&dst_q),
        dev_ptr(&sx),
        t_in as i32,
        t_out as i32,
        c_in as i32,
        kernel as i32,
        stride as i32,
        pad as i32,
        dil as i32,
        k_pad as i32,
    )?;
    let _ = (&mut dst_q, &mut sx);
    Ok(())
}

pub fn quantize_rows_i8(
    stream: &Stream,
    src: DeviceView<'_, f32>,
    mut dst_q: DeviceViewMut<'_, i8>,
    mut sx: DeviceViewMut<'_, f32>,
    m: usize,
    k_in: usize,
    k_pad: usize,
) -> Result<()> {
    check_len("quantize_rows dst_q", dst_q.len(), m * k_pad)?;
    check_len("quantize_rows sx", sx.len(), m)?;
    kernels::quantize_rows_i8_f32(
        m as u32,
        256u32,
        0,
        stream,
        dev_ptr(&src),
        dev_ptr(&dst_q),
        dev_ptr(&sx),
        k_in as i32,
        k_pad as i32,
    )?;
    let _ = (&mut dst_q, &mut sx);
    Ok(())
}

pub fn cast_f32_to_bf16(
    stream: &Stream,
    src: DeviceView<'_, f32>,
    mut dst: DeviceViewMut<'_, bf16>,
    n: usize,
) -> Result<()> {
    check_len("cast_f32_to_bf16 dst", dst.len(), n)?;
    kernels::cast_f32_to_bf16(
        n.div_ceil(256) as u32,
        256u32,
        0,
        stream,
        dev_ptr(&src),
        dev_ptr(&dst),
        n as i32,
    )?;
    let _ = &mut dst;
    Ok(())
}

pub fn col2im_f32(
    stream: &Stream,
    col: DeviceView<'_, f32>,
    bias: Option<DeviceView<'_, f32>>,
    mut dst: DeviceViewMut<'_, f32>,
    t_in: usize,
    t_out: usize,
    c_out: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
) -> Result<()> {
    check_len("col2im dst", dst.len(), t_out * c_out)?;
    kernels::col2im_f32(
        t_out as u32,
        256u32,
        0,
        stream,
        dev_ptr(&col),
        opt_ptr(&bias),
        dev_ptr(&dst),
        t_in as i32,
        t_out as i32,
        c_out as i32,
        kernel as i32,
        stride as i32,
        pad as i32,
    )?;
    let _ = &mut dst;
    Ok(())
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
        (2 * t_in) as u32,
        256u32,
        0,
        stream,
        dev_ptr(&src),
        dev_ptr(&w),
        opt_ptr(&bias),
        dev_ptr(&dst),
        t_in as i32,
        c_dim as i32,
    )?;
    let _ = &mut dst;
    Ok(())
}

pub fn conv1d_direct(
    stream: &Stream,
    src: DeviceView<'_, f32>,
    w: DeviceView<'_, f32>,
    bias: Option<DeviceView<'_, f32>>,
    mut dst: DeviceViewMut<'_, f32>,
    t_in: usize,
    t_out: usize,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    dil: usize,
) -> Result<()> {
    check_len("conv1d_direct dst", dst.len(), t_out * c_out)?;
    kernels::conv1d_direct_f32(
        t_out as u32,
        256u32,
        0,
        stream,
        dev_ptr(&src),
        dev_ptr(&w),
        opt_ptr(&bias),
        dev_ptr(&dst),
        t_in as i32,
        t_out as i32,
        c_in as i32,
        c_out as i32,
        kernel as i32,
        stride as i32,
        pad as i32,
        dil as i32,
    )?;
    let _ = &mut dst;
    Ok(())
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

    kernels::sinegen_cumsum_phase(
        1u32,
        32u32,
        0,
        stream,
        dev_ptr(&f0),
        dev_ptr(&phase_low),
        f0_len as i32,
    )?;
    kernels::sinegen_synth_har(
        t_audio.div_ceil(256) as u32,
        256u32,
        0,
        stream,
        dev_ptr(&f0),
        dev_ptr(&phase_low),
        dev_ptr(&l_weight),
        dev_ptr(&l_bias),
        dev_ptr(&har_source),
        f0_len as i32,
        t_audio as i32,
        seed,
    )?;
    kernels::stft_forward_20_5(
        n_frames as u32,
        32u32,
        0,
        stream,
        dev_ptr(&har_source),
        dev_ptr(&har),
        t_audio as i32,
        n_frames as i32,
    )?;
    let _ = (&mut phase_low, &mut har_source, &mut har);
    Ok(())
}

pub fn istft_inverse(
    stream: &Stream,
    post_out: DeviceView<'_, f32>,
    mut audio: DeviceViewMut<'_, f32>,
    n_frames: usize,
) -> Result<()> {
    let t_audio = (n_frames - 1) * 5;
    check_len("istft audio", audio.len(), t_audio)?;
    kernels::istft_inverse_20_5(
        t_audio.div_ceil(256) as u32,
        256u32,
        0,
        stream,
        dev_ptr(&post_out),
        dev_ptr(&audio),
        n_frames as i32,
        t_audio as i32,
    )?;
    let _ = &mut audio;
    Ok(())
}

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

    let px = dev_ptr(&x_q);
    let psx = dev_ptr(&sx);
    let pw = dev_ptr(&w_q);
    let psw = dev_ptr(&sw);
    let pb: DevPtr = opt_ptr(&bias);
    let pr: DevPtr = opt_ptr(&res);
    let py = dev_ptr(&y);

    #[cfg(feature = "cuda")]
    {
        // Tile selection tuned for Kokoro's shapes (sm_86 / sm_89 / sm_120):
        // C0: 64x128, 4 stages, 128 threads, smem = 4*(64+128)*64 = 49152
        // C1: 128x128, 4 stages, 256 threads, smem = 4*(128+128)*64 = 65536
        // C2: 128x256, 3 stages, 256 threads, smem = 3*(128+256)*64 = 73728
        // C3: 256x128, 3 stages, 256 threads, smem = 3*(256+128)*64 = 73728
        // C4: 64x64,   4 stages, 128 threads, smem = 4*(64+64)*64  = 32768
        // C5: 32x64,   4 stages, 128 threads, smem = 4*(32+64)*64  = 24576
        // Optional env override for W8A8 tile tuning on Stage 0/1 Generator shapes.
        static FORCED_CFG: std::sync::OnceLock<Option<u8>> = std::sync::OnceLock::new();
        let forced = *FORCED_CFG.get_or_init(|| {
            std::env::var("MURMUR_W8A8_CFG")
                .ok()
                .and_then(|s| s.parse::<u8>().ok())
        });
        // Tile selection tuned for Kokoro's shapes (sm_86 / sm_89 / sm_120):
        // C0 (64x128, 4 stages, 128 threads, 48 KB smem -> 2 blocks/SM on sm_86) wins across
        // all Generator & Decoder shapes with N >= 128.
        let cfg: u8 = if let Some(c) = forced {
            c
        } else if m >= 48 && n >= 128 {
            0
        } else if m >= 48 {
            4
        } else {
            5
        };
        match cfg {
            3 => {
                let (bm, bn, threads, smem) = (256usize, 128usize, 256u32, 3 * (256 + 128) * 64);
                kernels::gemm_w8a8_i8_c3(
                    (m.div_ceil(bm) as u32, n.div_ceil(bn) as u32),
                    threads,
                    smem,
                    stream,
                    px,
                    psx,
                    pw,
                    psw,
                    pb,
                    pr,
                    py,
                    m as i32,
                    n as i32,
                    k as i32,
                )?;
            }
            2 => {
                let (bm, bn, threads, smem) = (128usize, 256usize, 256u32, 3 * (128 + 256) * 64);
                kernels::gemm_w8a8_i8_c2(
                    (m.div_ceil(bm) as u32, n.div_ceil(bn) as u32),
                    threads,
                    smem,
                    stream,
                    px,
                    psx,
                    pw,
                    psw,
                    pb,
                    pr,
                    py,
                    m as i32,
                    n as i32,
                    k as i32,
                )?;
            }
            1 => {
                let (bm, bn, threads, smem) = (128usize, 128usize, 256u32, 4 * (128 + 128) * 64);
                kernels::gemm_w8a8_i8_c1(
                    (m.div_ceil(bm) as u32, n.div_ceil(bn) as u32),
                    threads,
                    smem,
                    stream,
                    px,
                    psx,
                    pw,
                    psw,
                    pb,
                    pr,
                    py,
                    m as i32,
                    n as i32,
                    k as i32,
                )?;
            }
            0 => {
                let (bm, bn, threads, smem) = (64usize, 128usize, 128u32, 4 * (64 + 128) * 64);
                kernels::gemm_w8a8_i8_c0(
                    (m.div_ceil(bm) as u32, n.div_ceil(bn) as u32),
                    threads,
                    smem,
                    stream,
                    px,
                    psx,
                    pw,
                    psw,
                    pb,
                    pr,
                    py,
                    m as i32,
                    n as i32,
                    k as i32,
                )?;
            }
            4 => {
                let (bm, bn, threads, smem) = (64usize, 64usize, 128u32, 4 * (64 + 64) * 64);
                kernels::gemm_w8a8_i8_c4(
                    (m.div_ceil(bm) as u32, n.div_ceil(bn) as u32),
                    threads,
                    smem,
                    stream,
                    px,
                    psx,
                    pw,
                    psw,
                    pb,
                    pr,
                    py,
                    m as i32,
                    n as i32,
                    k as i32,
                )?;
            }
            _ => {
                let (bm, bn, threads, smem) = (32usize, 64usize, 128u32, 4 * (32 + 64) * 64);
                kernels::gemm_w8a8_i8_c5(
                    (m.div_ceil(bm) as u32, n.div_ceil(bn) as u32),
                    threads,
                    smem,
                    stream,
                    px,
                    psx,
                    pw,
                    psw,
                    pb,
                    pr,
                    py,
                    m as i32,
                    n as i32,
                    k as i32,
                )?;
            }
        }
    }

    #[cfg(feature = "rocm")]
    {
        // RDNA 3.5 gfx1151 WMMA tiles (2 stages * (BM + BN) * 64 bytes LDS):
        if m >= 512 && n >= 256 {
            let (bm, bn, threads, smem) = (128usize, 256usize, 256u32, 2 * (128 + 256) * 64);
            kernels::gemm_w8a8_i8_c2(
                (m.div_ceil(bm) as u32, n.div_ceil(bn) as u32),
                threads,
                smem,
                stream,
                px,
                psx,
                pw,
                psw,
                pb,
                pr,
                py,
                m as i32,
                n as i32,
                k as i32,
            )?;
        } else if m >= 128 && n >= 128 {
            let (bm, bn, threads, smem) = (128usize, 128usize, 256u32, 2 * (128 + 128) * 64);
            kernels::gemm_w8a8_i8_c1(
                (m.div_ceil(bm) as u32, n.div_ceil(bn) as u32),
                threads,
                smem,
                stream,
                px,
                psx,
                pw,
                psw,
                pb,
                pr,
                py,
                m as i32,
                n as i32,
                k as i32,
            )?;
        } else if m >= 48 && n >= 128 {
            let (bm, bn, threads, smem) = (64usize, 128usize, 128u32, 2 * (64 + 128) * 64);
            kernels::gemm_w8a8_i8_c0(
                (m.div_ceil(bm) as u32, n.div_ceil(bn) as u32),
                threads,
                smem,
                stream,
                px,
                psx,
                pw,
                psw,
                pb,
                pr,
                py,
                m as i32,
                n as i32,
                k as i32,
            )?;
        } else if m >= 48 {
            let (bm, bn, threads, smem) = (64usize, 64usize, 128u32, 2 * (64 + 64) * 64);
            kernels::gemm_w8a8_i8_c3(
                (m.div_ceil(bm) as u32, n.div_ceil(bn) as u32),
                threads,
                smem,
                stream,
                px,
                psx,
                pw,
                psw,
                pb,
                pr,
                py,
                m as i32,
                n as i32,
                k as i32,
            )?;
        } else {
            let (bm, bn, threads, smem) = (32usize, 64usize, 128u32, 2 * (32 + 64) * 64);
            kernels::gemm_w8a8_i8_c4(
                (m.div_ceil(bm) as u32, n.div_ceil(bn) as u32),
                threads,
                smem,
                stream,
                px,
                psx,
                pw,
                psw,
                pb,
                pr,
                py,
                m as i32,
                n as i32,
                k as i32,
            )?;
        }
    }

    let _ = &mut y;
    Ok(())
}
