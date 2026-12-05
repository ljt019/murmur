#![allow(clippy::too_many_arguments)]
//! Core Kokoro-82M GPU inference engine.
//!
//! Runs the complete StyleTTS2 + ISTFTNet forward pass on GPU in `[T, C]` row-major layout with
//! reusable disjoint scratch arenas and selectable FP32 / BF16 / INT8 W8A8 compute precision.

use crate::config::KokoroConfig;
use crate::gpu::{
    self, BlasContext, DeviceBuf, DeviceView, DeviceViewMut, GpuInfo, Stream, bf16, ops,
};
use crate::weights::{
    AdaInFc, AdaInResBlock1Weights, AdainResBlk1dWeights, BiLstmLayer, Conv1dLayer,
    ConvTranspose1dLayer, KokoroWeights, LinearLayer, MatrixWeight, QuantMode,
};
use anyhow::{Result, bail};
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};

const RSQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;

#[derive(Debug, Clone)]
pub struct StageTrace {
    pub bert_dur: Vec<f32>,
    pub d_en: Vec<f32>,
    pub d: Vec<f32>,
    pub f0_pred: Vec<f32>,
    pub n_pred: Vec<f32>,
    pub t_en: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct SynthOutput {
    pub audio: Vec<f32>,
    pub pred_dur: Vec<i32>,
    pub trace: Option<StageTrace>,
}

struct GemmScratch {
    im2col_f32: DeviceBuf<f32>,
    im2col_bf16: DeviceBuf<bf16>,
    im2col_i8: DeviceBuf<i8>,
    row_scales: DeviceBuf<f32>,
    col_f32: DeviceBuf<f32>,
}

struct AdainScratch {
    gamma_beta: DeviceBuf<f32>, // 2180
    partials: DeviceBuf<f32>,   // 32 * 1090 * 3
    mean: DeviceBuf<f32>,       // 1090
    inv_std: DeviceBuf<f32>,    // 1090
}

struct LstmScratch {
    h_a: DeviceBuf<f32>,    // 512
    h_b: DeviceBuf<f32>,    // 512
    c: DeviceBuf<f32>,      // 512
    ih_fwd: DeviceBuf<f32>, // T * 1024
    ih_bwd: DeviceBuf<f32>, // T * 1024
}

struct Scratch {
    gemm: GemmScratch,
    adain: AdainScratch,
    lstm: LstmScratch,
    ids: DeviceBuf<i32>,
    pred_dur: DeviceBuf<i32>,
    frame_to_tok: DeviceBuf<i32>,
    style: DeviceBuf<f32>, // 256: [0..128]=s_dec, [128..256]=s_style
    // Encoder buffers (length L <= 512)
    albert_x: DeviceBuf<f32>,
    albert_q: DeviceBuf<f32>,
    albert_k: DeviceBuf<f32>,
    albert_v: DeviceBuf<f32>,
    albert_attn: DeviceBuf<f32>,
    albert_tmp: DeviceBuf<f32>,
    d_en: DeviceBuf<f32>,
    d_buf: DeviceBuf<f32>,
    t_en: DeviceBuf<f32>,
    // Frame-rate & audio-rate buffers (length F..600F)
    asr: DeviceBuf<f32>,
    asr_res: DeviceBuf<f32>,
    en: DeviceBuf<f32>,
    shared: DeviceBuf<f32>,
    f0_pred: DeviceBuf<f32>,
    n_pred: DeviceBuf<f32>,
    f0_down: DeviceBuf<f32>,
    n_down: DeviceBuf<f32>,
    phase_low: DeviceBuf<f32>,
    har_source: DeviceBuf<f32>,
    har: DeviceBuf<f32>,
    work0: DeviceBuf<f32>,
    work1: DeviceBuf<f32>,
    work2: DeviceBuf<f32>,
    work3: DeviceBuf<f32>,
    res_a: DeviceBuf<f32>,
    res_b: DeviceBuf<f32>,
    res_c: DeviceBuf<f32>,
    audio: DeviceBuf<f32>,
}

impl Scratch {
    fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            gemm: GemmScratch {
                im2col_f32: gpu::alloc(stream, 512 * 2560)?,
                im2col_bf16: gpu::alloc(stream, 512 * 2560)?,
                im2col_i8: gpu::alloc(stream, 512 * 2560)?,
                row_scales: gpu::alloc(stream, 16384)?,
                col_f32: gpu::alloc(stream, 1)?,
            },
            adain: AdainScratch {
                gamma_beta: gpu::alloc(stream, 2180)?,
                partials: gpu::alloc(stream, 32 * 1090 * 3)?,
                mean: gpu::alloc(stream, 1090)?,
                inv_std: gpu::alloc(stream, 1090)?,
            },
            lstm: LstmScratch {
                h_a: gpu::alloc(stream, 512)?,
                h_b: gpu::alloc(stream, 512)?,
                c: gpu::alloc(stream, 512)?,
                ih_fwd: gpu::alloc(stream, 512 * 1024)?,
                ih_bwd: gpu::alloc(stream, 512 * 1024)?,
            },
            ids: gpu::alloc(stream, 512)?,
            pred_dur: gpu::alloc(stream, 512)?,
            frame_to_tok: gpu::alloc(stream, 4096)?,
            style: gpu::alloc(stream, 256)?,
            albert_x: gpu::alloc(stream, 512 * 768)?,
            albert_q: gpu::alloc(stream, 512 * 768)?,
            albert_k: gpu::alloc(stream, 512 * 768)?,
            albert_v: gpu::alloc(stream, 512 * 768)?,
            albert_attn: gpu::alloc(stream, 512 * 768)?,
            albert_tmp: gpu::alloc(stream, 512 * 2048)?,
            d_en: gpu::alloc(stream, 512 * 640)?,
            d_buf: gpu::alloc(stream, 512 * 640)?,
            t_en: gpu::alloc(stream, 512 * 512)?,
            asr: gpu::alloc(stream, 1024 * 512)?,
            asr_res: gpu::alloc(stream, 1024 * 64)?,
            en: gpu::alloc(stream, 1024 * 640)?,
            shared: gpu::alloc(stream, 1024 * 512)?,
            f0_pred: gpu::alloc(stream, 2048)?,
            n_pred: gpu::alloc(stream, 2048)?,
            f0_down: gpu::alloc(stream, 1024)?,
            n_down: gpu::alloc(stream, 1024)?,
            phase_low: gpu::alloc(stream, 2048 * 9)?,
            har_source: gpu::alloc(stream, 1024 * 600)?,
            har: gpu::alloc(stream, (1024 * 120 + 1) * 22)?,
            work0: gpu::alloc(stream, 512 * 1024)?,
            work1: gpu::alloc(stream, 512 * 1024)?,
            work2: gpu::alloc(stream, 512 * 1024)?,
            work3: gpu::alloc(stream, 512 * 1024)?,
            res_a: gpu::alloc(stream, 1)?,
            res_b: gpu::alloc(stream, 1)?,
            res_c: gpu::alloc(stream, 1)?,
            audio: gpu::alloc(stream, 1024 * 600)?,
        })
    }
}

// -------------------------------------------------------------------------------------------------
// Disjoint low-level layer runners
// -------------------------------------------------------------------------------------------------

fn run_matrix_gemm(
    stream: &Stream,
    blas: &BlasContext,
    gs: &mut GemmScratch,
    x: DeviceView<'_, f32>,
    weight: &MatrixWeight,
    bias: Option<DeviceView<'_, f32>>,
    res: Option<DeviceView<'_, f32>>,
    mut out: DeviceViewMut<'_, f32>,
    m: usize,
    act: i32,
    slope: f32,
) -> Result<()> {
    match weight {
        MatrixWeight::Fp32 {
            w,
            out_features,
            in_features,
        } => {
            blas.sgemm_nt(
                stream,
                x,
                w.as_view(),
                out.slice_mut(..),
                m,
                *out_features,
                *in_features,
            )?;
            if bias.is_some() || act != 0 {
                ops::add_bias_act(
                    stream,
                    out.slice_mut(..),
                    bias,
                    m,
                    *out_features,
                    act,
                    slope,
                )?;
            }
            if let Some(r) = res {
                ops::add_scaled_inplace(stream, out.slice_mut(..), r, m * *out_features, 1.0)?;
            }
        }
        MatrixWeight::Bf16 {
            w,
            out_features,
            in_features,
        } => {
            gpu::grow(stream, &mut gs.im2col_bf16, m * *in_features)?;
            ops::cast_f32_to_bf16(
                stream,
                x,
                gs.im2col_bf16.slice_mut(..m * *in_features),
                m * *in_features,
            )?;
            blas.gemm_bf16_nt_f32(
                stream,
                gs.im2col_bf16.slice(..m * *in_features),
                w.as_view(),
                out.slice_mut(..),
                m,
                *out_features,
                *in_features,
            )?;
            if bias.is_some() || act != 0 {
                ops::add_bias_act(
                    stream,
                    out.slice_mut(..),
                    bias,
                    m,
                    *out_features,
                    act,
                    slope,
                )?;
            }
            if let Some(r) = res {
                ops::add_scaled_inplace(stream, out.slice_mut(..), r, m * *out_features, 1.0)?;
            }
        }
        MatrixWeight::Int8 {
            q,
            scales,
            out_features,
            in_features,
            k_pad,
        } => {
            gpu::grow(stream, &mut gs.im2col_i8, m * *k_pad)?;
            gpu::grow(stream, &mut gs.row_scales, m)?;
            ops::quantize_rows_i8(
                stream,
                x,
                gs.im2col_i8.slice_mut(..m * *k_pad),
                gs.row_scales.slice_mut(..m),
                m,
                *in_features,
                *k_pad,
            )?;
            ops::gemm_w8a8_i8_f32(
                stream,
                gs.im2col_i8.slice(..m * *k_pad),
                gs.row_scales.slice(..m),
                q.as_view(),
                scales.as_view(),
                bias,
                res,
                out.slice_mut(..),
                m,
                *out_features,
                *k_pad,
            )?;
            if act != 0 {
                ops::add_bias_act(
                    stream,
                    out.slice_mut(..),
                    None,
                    m,
                    *out_features,
                    act,
                    slope,
                )?;
            }
        }
    }
    Ok(())
}

fn run_linear(
    stream: &Stream,
    blas: &BlasContext,
    gs: &mut GemmScratch,
    x: DeviceView<'_, f32>,
    layer: &LinearLayer,
    out: DeviceViewMut<'_, f32>,
    m: usize,
    act: i32,
    slope: f32,
) -> Result<()> {
    run_matrix_gemm(
        stream,
        blas,
        gs,
        x,
        &layer.weight,
        layer.bias.as_ref().map(|b| b.as_view()),
        None,
        out,
        m,
        act,
        slope,
    )
}

fn run_conv1d(
    stream: &Stream,
    blas: &BlasContext,
    gs: &mut GemmScratch,
    x: DeviceView<'_, f32>,
    layer: &Conv1dLayer,
    res: Option<DeviceView<'_, f32>>,
    mut out: DeviceViewMut<'_, f32>,
    t_in: usize,
) -> Result<usize> {
    let t_out = (t_in + 2 * layer.pad - layer.dil * (layer.kernel - 1) - 1) / layer.stride + 1;
    let bias = layer.bias.as_ref().map(|b| b.as_view());

    if layer.kernel == 1 && layer.stride == 1 && layer.pad == 0 {
        run_matrix_gemm(
            stream,
            blas,
            gs,
            x,
            &layer.weight,
            bias,
            res,
            out,
            t_out,
            0,
            0.0,
        )?;
        return Ok(t_out);
    }

    match &layer.weight {
        MatrixWeight::Fp32 {
            w,
            out_features,
            in_features,
        } => {
            gpu::grow(stream, &mut gs.im2col_f32, t_out * *in_features)?;
            ops::im2col_f32(
                stream,
                x,
                gs.im2col_f32.slice_mut(..t_out * *in_features),
                t_in,
                t_out,
                layer.c_in,
                layer.kernel,
                layer.stride,
                layer.pad,
                layer.dil,
                *in_features,
            )?;
            blas.sgemm_nt(
                stream,
                gs.im2col_f32.slice(..t_out * *in_features),
                w.as_view(),
                out.slice_mut(..),
                t_out,
                *out_features,
                *in_features,
            )?;
            if bias.is_some() {
                ops::add_bias_act(
                    stream,
                    out.slice_mut(..),
                    bias,
                    t_out,
                    *out_features,
                    0,
                    0.0,
                )?;
            }
            if let Some(r) = res {
                ops::add_scaled_inplace(stream, out.slice_mut(..), r, t_out * *out_features, 1.0)?;
            }
        }
        MatrixWeight::Bf16 {
            w,
            out_features,
            in_features,
        } => {
            gpu::grow(stream, &mut gs.im2col_bf16, t_out * *in_features)?;
            ops::im2col_bf16(
                stream,
                x,
                gs.im2col_bf16.slice_mut(..t_out * *in_features),
                t_in,
                t_out,
                layer.c_in,
                layer.kernel,
                layer.stride,
                layer.pad,
                layer.dil,
                *in_features,
            )?;
            blas.gemm_bf16_nt_f32(
                stream,
                gs.im2col_bf16.slice(..t_out * *in_features),
                w.as_view(),
                out.slice_mut(..),
                t_out,
                *out_features,
                *in_features,
            )?;
            if bias.is_some() {
                ops::add_bias_act(
                    stream,
                    out.slice_mut(..),
                    bias,
                    t_out,
                    *out_features,
                    0,
                    0.0,
                )?;
            }
            if let Some(r) = res {
                ops::add_scaled_inplace(stream, out.slice_mut(..), r, t_out * *out_features, 1.0)?;
            }
        }
        MatrixWeight::Int8 {
            q,
            scales,
            out_features,
            k_pad,
            ..
        } => {
            gpu::grow(stream, &mut gs.im2col_i8, t_out * *k_pad)?;
            gpu::grow(stream, &mut gs.row_scales, t_out)?;
            ops::im2col_quant_i8(
                stream,
                x,
                gs.im2col_i8.slice_mut(..t_out * *k_pad),
                gs.row_scales.slice_mut(..t_out),
                t_in,
                t_out,
                layer.c_in,
                layer.kernel,
                layer.stride,
                layer.pad,
                layer.dil,
                *k_pad,
            )?;
            ops::gemm_w8a8_i8_f32(
                stream,
                gs.im2col_i8.slice(..t_out * *k_pad),
                gs.row_scales.slice(..t_out),
                q.as_view(),
                scales.as_view(),
                bias,
                res,
                out.slice_mut(..),
                t_out,
                *out_features,
                *k_pad,
            )?;
        }
    }
    Ok(t_out)
}

fn run_conv_transpose1d(
    stream: &Stream,
    blas: &BlasContext,
    gs: &mut GemmScratch,
    x: DeviceView<'_, f32>,
    layer: &ConvTranspose1dLayer,
    out: DeviceViewMut<'_, f32>,
    t_in: usize,
) -> Result<usize> {
    let t_out = (t_in - 1) * layer.stride - 2 * layer.pad + layer.kernel;
    let col_cols = layer.kernel * layer.c_out;
    gpu::grow(stream, &mut gs.col_f32, t_in * col_cols)?;

    // Step 1: GEMM x [t_in, c_in] @ w_col [kernel * c_out, c_in]^T -> col_f32 [t_in, kernel * c_out]
    match &layer.weight {
        MatrixWeight::Fp32 {
            w,
            out_features,
            in_features,
        } => {
            blas.sgemm_nt(
                stream,
                x,
                w.as_view(),
                gs.col_f32.slice_mut(..t_in * *out_features),
                t_in,
                *out_features,
                *in_features,
            )?;
        }
        MatrixWeight::Bf16 {
            w,
            out_features,
            in_features,
        } => {
            gpu::grow(stream, &mut gs.im2col_bf16, t_in * *in_features)?;
            ops::cast_f32_to_bf16(
                stream,
                x,
                gs.im2col_bf16.slice_mut(..t_in * *in_features),
                t_in * *in_features,
            )?;
            blas.gemm_bf16_nt_f32(
                stream,
                gs.im2col_bf16.slice(..t_in * *in_features),
                w.as_view(),
                gs.col_f32.slice_mut(..t_in * *out_features),
                t_in,
                *out_features,
                *in_features,
            )?;
        }
        MatrixWeight::Int8 {
            q,
            scales,
            out_features,
            in_features,
            k_pad,
        } => {
            gpu::grow(stream, &mut gs.im2col_i8, t_in * *k_pad)?;
            gpu::grow(stream, &mut gs.row_scales, t_in)?;
            ops::quantize_rows_i8(
                stream,
                x,
                gs.im2col_i8.slice_mut(..t_in * *k_pad),
                gs.row_scales.slice_mut(..t_in),
                t_in,
                *in_features,
                *k_pad,
            )?;
            ops::gemm_w8a8_i8_f32(
                stream,
                gs.im2col_i8.slice(..t_in * *k_pad),
                gs.row_scales.slice(..t_in),
                q.as_view(),
                scales.as_view(),
                None,
                None,
                gs.col_f32.slice_mut(..t_in * *out_features),
                t_in,
                *out_features,
                *k_pad,
            )?;
        }
    }

    // Step 2: output-stationary col2im + bias
    ops::col2im_f32(
        stream,
        gs.col_f32.slice(..t_in * col_cols),
        layer.bias.as_ref().map(|b| b.as_view()),
        out,
        t_in,
        t_out,
        layer.c_out,
        layer.kernel,
        layer.stride,
        layer.pad,
    )?;
    Ok(t_out)
}

fn run_bilstm(
    stream: &Stream,
    blas: &BlasContext,
    ls: &mut LstmScratch,
    x: DeviceView<'_, f32>,
    layer: &BiLstmLayer,
    out: DeviceViewMut<'_, f32>,
    seq_len: usize,
) -> Result<()> {
    gpu::grow(stream, &mut ls.ih_fwd, seq_len * 1024)?;
    gpu::grow(stream, &mut ls.ih_bwd, seq_len * 1024)?;
    blas.sgemm_nt(
        stream,
        x.slice(..),
        layer.w_ih_fwd.as_view(),
        ls.ih_fwd.slice_mut(..seq_len * 1024),
        seq_len,
        1024,
        layer.in_dim,
    )?;
    ops::add_bias_act(
        stream,
        ls.ih_fwd.slice_mut(..seq_len * 1024),
        Some(layer.bias_fwd.as_view()),
        seq_len,
        1024,
        0,
        0.0,
    )?;
    blas.sgemm_nt(
        stream,
        x,
        layer.w_ih_bwd.as_view(),
        ls.ih_bwd.slice_mut(..seq_len * 1024),
        seq_len,
        1024,
        layer.in_dim,
    )?;
    ops::add_bias_act(
        stream,
        ls.ih_bwd.slice_mut(..seq_len * 1024),
        Some(layer.bias_bwd.as_view()),
        seq_len,
        1024,
        0,
        0.0,
    )?;
    ops::bilstm_h256(
        stream,
        ls.ih_fwd.slice(..seq_len * 1024),
        ls.ih_bwd.slice(..seq_len * 1024),
        layer.w_hh_fwd.as_view(),
        layer.w_hh_bwd.as_view(),
        ls.h_a.as_view_mut(),
        ls.h_b.as_view_mut(),
        ls.c.as_view_mut(),
        out,
        seq_len,
    )
}

fn run_adain_fc(
    stream: &Stream,
    blas: &BlasContext,
    adain: &mut AdainScratch,
    style_128: &DeviceView<'_, f32>,
    fc: &AdaInFc,
) -> Result<()> {
    let out_c = fc.channels * 2;
    blas.sgemm_nt(
        stream,
        style_128.slice(..),
        fc.weight.as_view(),
        adain.gamma_beta.slice_mut(..out_c),
        1,
        out_c,
        128,
    )?;
    ops::add_bias_act(
        stream,
        adain.gamma_beta.slice_mut(..out_c),
        Some(fc.bias.as_view()),
        1,
        out_c,
        0,
        0.0,
    )
}

/// Runs `AdainResBlk1d`: input in `x` (`[t_in, dim_in]`), writes output to `out` (`[t_out, dim_out]`),
/// using `tmp_a` and `tmp_b` as scratch.
fn run_adain_resblk1d(
    stream: &Stream,
    blas: &BlasContext,
    gs: &mut GemmScratch,
    adain: &mut AdainScratch,
    x: DeviceView<'_, f32>,
    style_128: &DeviceView<'_, f32>,
    blk: &AdainResBlk1dWeights,
    tmp_a: &mut DeviceBuf<f32>,
    tmp_b: &mut DeviceBuf<f32>,
    mut out: DeviceViewMut<'_, f32>,
    t_in: usize,
) -> Result<usize> {
    let t_out = if blk.upsample { 2 * t_in } else { t_in };

    // Residual branch: norm1 + LeakyReLU(0.2) -> tmp_a [t_in, dim_in]
    run_adain_fc(stream, blas, adain, style_128, &blk.norm1)?;
    ops::adain1d_act(
        stream,
        x.slice(..),
        adain.gamma_beta.slice(..blk.dim_in * 2),
        None,
        adain.partials.as_view_mut(),
        adain.mean.slice_mut(..blk.dim_in),
        adain.inv_std.slice_mut(..blk.dim_in),
        tmp_a.slice_mut(..t_in * blk.dim_in),
        t_in,
        blk.dim_in,
        1, // LeakyReLU
        0.2,
    )?;

    // Optional depthwise ConvTranspose1d pool (upsample): tmp_a -> tmp_b [t_out, dim_in]
    if let Some((pw, pb)) = &blk.pool {
        ops::depthwise_conv_transpose1d_s2_k3(
            stream,
            tmp_a.slice(..t_in * blk.dim_in),
            pw.as_view(),
            Some(pb.as_view()),
            tmp_b.slice_mut(..t_out * blk.dim_in),
            t_in,
            blk.dim_in,
        )?;
        // conv1: tmp_b [t_out, dim_in] -> tmp_a [t_out, dim_out]
        run_conv1d(
            stream,
            blas,
            gs,
            tmp_b.slice(..t_out * blk.dim_in),
            &blk.conv1,
            None,
            tmp_a.slice_mut(..t_out * blk.dim_out),
            t_out,
        )?;
    } else {
        // conv1: tmp_a [t_in, dim_in] -> tmp_b [t_in, dim_out], then copy/swap
        run_conv1d(
            stream,
            blas,
            gs,
            tmp_a.slice(..t_in * blk.dim_in),
            &blk.conv1,
            None,
            tmp_b.slice_mut(..t_out * blk.dim_out),
            t_in,
        )?;
        gpu::copy(
            stream,
            tmp_b.slice(..t_out * blk.dim_out),
            tmp_a.slice_mut(..t_out * blk.dim_out),
        )?;
    }

    // norm2 + LeakyReLU(0.2): tmp_a -> tmp_b [t_out, dim_out]
    run_adain_fc(stream, blas, adain, style_128, &blk.norm2)?;
    ops::adain1d_act(
        stream,
        tmp_a.slice(..t_out * blk.dim_out),
        adain.gamma_beta.slice(..blk.dim_out * 2),
        None,
        adain.partials.as_view_mut(),
        adain.mean.slice_mut(..blk.dim_out),
        adain.inv_std.slice_mut(..blk.dim_out),
        tmp_b.slice_mut(..t_out * blk.dim_out),
        t_out,
        blk.dim_out,
        1,
        0.2,
    )?;

    // conv2: tmp_b -> tmp_a [t_out, dim_out] (residual result is now in tmp_a)
    run_conv1d(
        stream,
        blas,
        gs,
        tmp_b.slice(..t_out * blk.dim_out),
        &blk.conv2,
        None,
        tmp_a.slice_mut(..t_out * blk.dim_out),
        t_out,
    )?;

    // Shortcut branch -> out [t_out, dim_out]
    if blk.upsample {
        if let Some(c1x1) = &blk.conv1x1 {
            // nearest_upsample2x(x) -> tmp_b [t_out, dim_in], conv1x1 -> out [t_out, dim_out]
            ops::nearest_upsample2x(
                stream,
                x,
                tmp_b.slice_mut(..t_out * blk.dim_in),
                t_in,
                blk.dim_in,
            )?;
            run_matrix_gemm(
                stream,
                blas,
                gs,
                tmp_b.slice(..t_out * blk.dim_in),
                &c1x1.weight,
                None,
                None,
                out.slice_mut(..),
                t_out,
                0,
                0.0,
            )?;
            ops::add_scaled_inplace(
                stream,
                out,
                tmp_a.slice(..t_out * blk.dim_out),
                t_out * blk.dim_out,
                RSQRT2,
            )?;
        } else {
            ops::nearest_upsample2x(
                stream,
                x,
                tmp_b.slice_mut(..t_out * blk.dim_out),
                t_in,
                blk.dim_out,
            )?;
            ops::add_scaled(
                stream,
                tmp_a.slice(..t_out * blk.dim_out),
                tmp_b.slice(..t_out * blk.dim_out),
                out,
                t_out * blk.dim_out,
                RSQRT2,
            )?;
        }
    } else if let Some(c1x1) = &blk.conv1x1 {
        run_matrix_gemm(
            stream,
            blas,
            gs,
            x,
            &c1x1.weight,
            None,
            None,
            tmp_b.slice_mut(..t_out * blk.dim_out),
            t_out,
            0,
            0.0,
        )?;
        ops::add_scaled(
            stream,
            tmp_a.slice(..t_out * blk.dim_out),
            tmp_b.slice(..t_out * blk.dim_out),
            out,
            t_out * blk.dim_out,
            RSQRT2,
        )?;
    } else {
        ops::add_scaled(
            stream,
            tmp_a.slice(..t_out * blk.dim_out),
            x,
            out,
            t_out * blk.dim_out,
            RSQRT2,
        )?;
    }
    Ok(t_out)
}

/// Runs `AdaINResBlock1`: reads `src` (`[t_len, channels]`), writes output to `out` (`[t_len, channels]`),
/// using `tmp_a` and `tmp_b` as scratch with zero intermediate buffer copies!
fn run_adain_resblock1(
    stream: &Stream,
    blas: &BlasContext,
    gs: &mut GemmScratch,
    adain: &mut AdainScratch,
    src: DeviceView<'_, f32>,
    out: &mut DeviceBuf<f32>,
    style_128: &DeviceView<'_, f32>,
    rb: &AdaInResBlock1Weights,
    tmp_a: &mut DeviceBuf<f32>,
    tmp_b: &mut DeviceBuf<f32>,
    t_len: usize,
) -> Result<()> {
    let ch = rb.channels;
    let n = t_len * ch;

    // Iteration 0: src -> tmp_a -> tmp_b -> tmp_a -> out (+ src)
    run_adain_fc(stream, blas, adain, style_128, &rb.adain1[0])?;
    ops::adain1d_act(
        stream,
        src.slice(..),
        adain.gamma_beta.slice(..ch * 2),
        Some(rb.alpha1[0].as_view()),
        adain.partials.as_view_mut(),
        adain.mean.slice_mut(..ch),
        adain.inv_std.slice_mut(..ch),
        tmp_a.slice_mut(..n),
        t_len,
        ch,
        2,
        0.0,
    )?;
    run_conv1d(
        stream,
        blas,
        gs,
        tmp_a.slice(..n),
        &rb.convs1[0],
        None,
        tmp_b.slice_mut(..n),
        t_len,
    )?;
    run_adain_fc(stream, blas, adain, style_128, &rb.adain2[0])?;
    ops::adain1d_act(
        stream,
        tmp_b.slice(..n),
        adain.gamma_beta.slice(..ch * 2),
        Some(rb.alpha2[0].as_view()),
        adain.partials.as_view_mut(),
        adain.mean.slice_mut(..ch),
        adain.inv_std.slice_mut(..ch),
        tmp_a.slice_mut(..n),
        t_len,
        ch,
        2,
        0.0,
    )?;
    run_conv1d(
        stream,
        blas,
        gs,
        tmp_a.slice(..n),
        &rb.convs2[0],
        Some(src),
        out.slice_mut(..n),
        t_len,
    )?;

    // Iteration 1: out -> tmp_a -> tmp_b -> tmp_a -> tmp_b (+ out)
    run_adain_fc(stream, blas, adain, style_128, &rb.adain1[1])?;
    ops::adain1d_act(
        stream,
        out.slice(..n),
        adain.gamma_beta.slice(..ch * 2),
        Some(rb.alpha1[1].as_view()),
        adain.partials.as_view_mut(),
        adain.mean.slice_mut(..ch),
        adain.inv_std.slice_mut(..ch),
        tmp_a.slice_mut(..n),
        t_len,
        ch,
        2,
        0.0,
    )?;
    run_conv1d(
        stream,
        blas,
        gs,
        tmp_a.slice(..n),
        &rb.convs1[1],
        None,
        tmp_b.slice_mut(..n),
        t_len,
    )?;
    run_adain_fc(stream, blas, adain, style_128, &rb.adain2[1])?;
    ops::adain1d_act(
        stream,
        tmp_b.slice(..n),
        adain.gamma_beta.slice(..ch * 2),
        Some(rb.alpha2[1].as_view()),
        adain.partials.as_view_mut(),
        adain.mean.slice_mut(..ch),
        adain.inv_std.slice_mut(..ch),
        tmp_a.slice_mut(..n),
        t_len,
        ch,
        2,
        0.0,
    )?;
    run_conv1d(
        stream,
        blas,
        gs,
        tmp_a.slice(..n),
        &rb.convs2[1],
        Some(out.slice(..n)),
        tmp_b.slice_mut(..n),
        t_len,
    )?;

    // Iteration 2: tmp_b -> tmp_a -> out -> tmp_a -> out (+ tmp_b)
    run_adain_fc(stream, blas, adain, style_128, &rb.adain1[2])?;
    ops::adain1d_act(
        stream,
        tmp_b.slice(..n),
        adain.gamma_beta.slice(..ch * 2),
        Some(rb.alpha1[2].as_view()),
        adain.partials.as_view_mut(),
        adain.mean.slice_mut(..ch),
        adain.inv_std.slice_mut(..ch),
        tmp_a.slice_mut(..n),
        t_len,
        ch,
        2,
        0.0,
    )?;
    run_conv1d(
        stream,
        blas,
        gs,
        tmp_a.slice(..n),
        &rb.convs1[2],
        None,
        out.slice_mut(..n),
        t_len,
    )?;
    run_adain_fc(stream, blas, adain, style_128, &rb.adain2[2])?;
    ops::adain1d_act(
        stream,
        out.slice(..n),
        adain.gamma_beta.slice(..ch * 2),
        Some(rb.alpha2[2].as_view()),
        adain.partials.as_view_mut(),
        adain.mean.slice_mut(..ch),
        adain.inv_std.slice_mut(..ch),
        tmp_a.slice_mut(..n),
        t_len,
        ch,
        2,
        0.0,
    )?;
    run_conv1d(
        stream,
        blas,
        gs,
        tmp_a.slice(..n),
        &rb.convs2[2],
        Some(tmp_b.slice(..n)),
        out.slice_mut(..n),
        t_len,
    )?;
    Ok(())
}

// -------------------------------------------------------------------------------------------------
// Public KokoroEngine
// -------------------------------------------------------------------------------------------------

pub struct KokoroEngine {
    pub gpu_info: GpuInfo,
    pub config: KokoroConfig,
    pub weights: KokoroWeights,
    stream: Stream,
    blas: BlasContext,
    scratch: Scratch,
    seed_counter: AtomicU32,
}

impl KokoroEngine {
    pub fn load(model_dir: &Path, device_id: i32, quant: QuantMode) -> Result<Self> {
        let gpu_info = gpu::init_device(device_id)?;
        gpu::launch::preload_module()?;
        let stream = gpu::new_stream()?;
        let blas = BlasContext::new(&stream)?;
        let config = KokoroConfig::load(&model_dir.join("config.json"))?;
        let weights = KokoroWeights::load(&stream, model_dir, quant)?;
        let scratch = Scratch::new(&stream)?;
        Ok(Self {
            gpu_info,
            config,
            weights,
            stream,
            blas,
            scratch,
            seed_counter: AtomicU32::new(1),
        })
    }

    pub fn quant_mode(&self) -> QuantMode {
        self.weights.quant
    }

    #[allow(dead_code)]
    pub fn stream(&self) -> &Stream {
        &self.stream
    }

    /// Synthesizes 24 kHz mono audio from an IPA phoneme string (`1..=510` chars) and a
    /// 256-dim voice style vector (`ref_s`).
    pub fn forward_phonemes(
        &mut self,
        phonemes: &str,
        ref_s: &[f32],
        speed: f32,
        deterministic: bool,
        capture_trace: bool,
    ) -> Result<SynthOutput> {
        if ref_s.len() != 256 {
            bail!("ref_s must have length 256, got {}", ref_s.len());
        }
        if speed <= 0.0 || !speed.is_finite() {
            bail!("invalid speed {speed}");
        }
        let ids = self.config.encode_phonemes(phonemes)?;
        let seq_len = ids.len();
        if seq_len < 2 {
            return Ok(SynthOutput {
                audio: Vec::new(),
                pred_dur: vec![1; seq_len],
                trace: None,
            });
        }

        let stream = &self.stream;
        let blas = &self.blas;
        let w = &self.weights;
        let s = &mut self.scratch;

        static PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = *PROFILE.get_or_init(|| std::env::var_os("MURMUR_PROFILE").is_some());
        let mut t_mark = std::time::Instant::now();
        let mut prof_parts: Vec<(&'static str, f64)> = Vec::new();
        macro_rules! mark {
            ($name:literal) => {
                if prof {
                    stream.synchronize()?;
                    prof_parts.push(($name, t_mark.elapsed().as_secs_f64() * 1000.0));
                    t_mark = std::time::Instant::now();
                }
            };
        }

        gpu::write(stream, &ids, s.ids.slice_mut(..seq_len))?;
        gpu::write(stream, ref_s, s.style.as_view_mut())?;

        // -----------------------------------------------------------------------------------------
        // Stage A: CustomAlbert (PLBERT) -> bert_dur [L, 768] -> d_en [L, 512]
        // -----------------------------------------------------------------------------------------
        ops::albert_embed_norm(
            stream,
            s.ids.slice(..seq_len),
            w.bert.word_emb.as_view(),
            w.bert.pos_emb.as_view(),
            w.bert.type_emb0.as_view(),
            w.bert.emb_ln_w.as_view(),
            w.bert.emb_ln_b.as_view(),
            s.albert_tmp.slice_mut(..seq_len * 128),
            seq_len,
            1e-12,
        )?;
        run_linear(
            stream,
            blas,
            &mut s.gemm,
            s.albert_tmp.slice(..seq_len * 128),
            &w.bert.map_in,
            s.albert_x.slice_mut(..seq_len * 768),
            seq_len,
            0,
            0.0,
        )?;

        for _ in 0..w.bert.num_layers {
            run_linear(
                stream,
                blas,
                &mut s.gemm,
                s.albert_x.slice(..seq_len * 768),
                &w.bert.q_proj,
                s.albert_q.slice_mut(..seq_len * 768),
                seq_len,
                0,
                0.0,
            )?;
            run_linear(
                stream,
                blas,
                &mut s.gemm,
                s.albert_x.slice(..seq_len * 768),
                &w.bert.k_proj,
                s.albert_k.slice_mut(..seq_len * 768),
                seq_len,
                0,
                0.0,
            )?;
            run_linear(
                stream,
                blas,
                &mut s.gemm,
                s.albert_x.slice(..seq_len * 768),
                &w.bert.v_proj,
                s.albert_v.slice_mut(..seq_len * 768),
                seq_len,
                0,
                0.0,
            )?;
            ops::albert_mha(
                stream,
                s.albert_q.slice(..seq_len * 768),
                s.albert_k.slice(..seq_len * 768),
                s.albert_v.slice(..seq_len * 768),
                s.albert_attn.slice_mut(..seq_len * 768),
                seq_len,
                768,
            )?;
            run_linear(
                stream,
                blas,
                &mut s.gemm,
                s.albert_attn.slice(..seq_len * 768),
                &w.bert.o_proj,
                s.albert_tmp.slice_mut(..seq_len * 768),
                seq_len,
                0,
                0.0,
            )?;
            ops::layernorm_add_inplace(
                stream,
                s.albert_tmp.slice(..seq_len * 768),
                Some(w.bert.attn_ln_w.as_view()),
                Some(w.bert.attn_ln_b.as_view()),
                s.albert_x.slice_mut(..seq_len * 768),
                seq_len,
                768,
                1e-12,
                0.0,
            )?;
            run_linear(
                stream,
                blas,
                &mut s.gemm,
                s.albert_x.slice(..seq_len * 768),
                &w.bert.ffn,
                s.albert_tmp.slice_mut(..seq_len * 2048),
                seq_len,
                1, // gelu_new
                0.0,
            )?;
            run_linear(
                stream,
                blas,
                &mut s.gemm,
                s.albert_tmp.slice(..seq_len * 2048),
                &w.bert.ffn_out,
                s.albert_attn.slice_mut(..seq_len * 768),
                seq_len,
                0,
                0.0,
            )?;
            ops::layernorm_add_inplace(
                stream,
                s.albert_attn.slice(..seq_len * 768),
                Some(w.bert.full_ln_w.as_view()),
                Some(w.bert.full_ln_b.as_view()),
                s.albert_x.slice_mut(..seq_len * 768),
                seq_len,
                768,
                1e-12,
                0.0,
            )?;
        }
        mark!("albert");

        let trace_bert = if capture_trace {
            Some(gpu::download(
                stream,
                s.albert_x.slice(..seq_len * 768),
                seq_len * 768,
            )?)
        } else {
            None
        };

        run_linear(
            stream,
            blas,
            &mut s.gemm,
            s.albert_x.slice(..seq_len * 768),
            &w.bert_encoder,
            s.d_en.slice_mut(..seq_len * 512),
            seq_len,
            0,
            0.0,
        )?;
        let trace_d_en = if capture_trace {
            Some(gpu::download(
                stream,
                s.d_en.slice(..seq_len * 512),
                seq_len * 512,
            )?)
        } else {
            None
        };

        // -----------------------------------------------------------------------------------------
        // Stage B: ProsodyPredictor DurationEncoder + Duration projection -> pred_dur [L]
        // -----------------------------------------------------------------------------------------
        ops::concat_style(
            stream,
            s.d_en.slice(..seq_len * 512),
            s.style.slice(128..256),
            s.d_buf.slice_mut(..seq_len * 640),
            seq_len,
            512,
            128,
        )?;

        for i in 0..3 {
            run_bilstm(
                stream,
                blas,
                &mut s.lstm,
                s.d_buf.slice(..seq_len * 640),
                &w.predictor.dur_lstms[i],
                s.albert_tmp.slice_mut(..seq_len * 512),
                seq_len,
            )?;
            run_adain_fc(
                stream,
                blas,
                &mut s.adain,
                &s.style.slice(128..256),
                &w.predictor.dur_norms[i],
            )?;
            ops::ada_layernorm_concat_style(
                stream,
                s.albert_tmp.slice(..seq_len * 512),
                s.adain.gamma_beta.slice(..1024),
                s.style.slice(128..256),
                s.d_buf.slice_mut(..seq_len * 640),
                seq_len,
                512,
                128,
                1e-5,
            )?;
        }

        let trace_d = if capture_trace {
            Some(gpu::download(
                stream,
                s.d_buf.slice(..seq_len * 640),
                seq_len * 640,
            )?)
        } else {
            None
        };

        run_bilstm(
            stream,
            blas,
            &mut s.lstm,
            s.d_buf.slice(..seq_len * 640),
            &w.predictor.lstm,
            s.albert_tmp.slice_mut(..seq_len * 512),
            seq_len,
        )?;
        run_linear(
            stream,
            blas,
            &mut s.gemm,
            s.albert_tmp.slice(..seq_len * 512),
            &w.predictor.duration_proj,
            s.albert_attn.slice_mut(..seq_len * 50),
            seq_len,
            0,
            0.0,
        )?;
        ops::sigmoid_sum_dur(
            stream,
            s.albert_attn.slice(..seq_len * 50),
            s.pred_dur.slice_mut(..seq_len),
            seq_len,
            self.config.max_dur,
            speed,
        )?;

        let pred_dur = gpu::download(stream, s.pred_dur.slice(..seq_len), seq_len)?;
        let mut frame_to_tok = Vec::with_capacity(pred_dur.iter().map(|&v| v as usize).sum());
        for (tok_idx, &dur) in pred_dur.iter().enumerate() {
            for _ in 0..dur.max(1) {
                frame_to_tok.push(tok_idx as i32);
            }
        }
        let frames = frame_to_tok.len();
        if frames == 0 {
            return Ok(SynthOutput {
                audio: Vec::new(),
                pred_dur,
                trace: None,
            });
        }

        // Ensure frame-dependent buffers are large enough
        let f0_len = 2 * frames;
        let t_audio = f0_len * 300;
        let n_frames = t_audio / 5 + 1; // 120*F + 1
        let t_stage0 = 20 * frames;
        let work_need = (t_stage0 * 256).max(n_frames * 128).max(frames * 2180);
        let res_need = (t_stage0 * 256).max(n_frames * 128);
        gpu::grow(stream, &mut s.frame_to_tok, frames)?;
        gpu::grow(stream, &mut s.asr, frames * 512)?;
        gpu::grow(stream, &mut s.asr_res, frames * 64)?;
        gpu::grow(stream, &mut s.en, frames * 640)?;
        gpu::grow(stream, &mut s.shared, frames * 512)?;
        gpu::grow(stream, &mut s.f0_pred, f0_len)?;
        gpu::grow(stream, &mut s.n_pred, f0_len)?;
        gpu::grow(stream, &mut s.f0_down, frames)?;
        gpu::grow(stream, &mut s.n_down, frames)?;
        gpu::grow(stream, &mut s.phase_low, f0_len * 9)?;
        gpu::grow(stream, &mut s.har_source, t_audio)?;
        gpu::grow(stream, &mut s.har, n_frames * 22)?;
        gpu::grow(stream, &mut s.work0, work_need)?;
        gpu::grow(stream, &mut s.work1, work_need)?;
        gpu::grow(stream, &mut s.work2, work_need)?;
        gpu::grow(stream, &mut s.work3, work_need)?;
        gpu::grow(stream, &mut s.res_a, res_need)?;
        gpu::grow(stream, &mut s.res_b, res_need)?;
        gpu::grow(stream, &mut s.res_c, res_need)?;
        gpu::grow(stream, &mut s.audio, t_audio)?;

        gpu::write(stream, &frame_to_tok, s.frame_to_tok.slice_mut(..frames))?;
        mark!("dur_enc");

        // -----------------------------------------------------------------------------------------
        // Stage C: Alignment (`en`) + ProsodyPredictor.F0Ntrain -> F0_pred, N_pred [2F]
        // -----------------------------------------------------------------------------------------
        ops::align_repeat(
            stream,
            s.d_buf.slice(..seq_len * 640),
            s.frame_to_tok.slice(..frames),
            s.en.slice_mut(..frames * 640),
            frames,
            640,
        )?;
        run_bilstm(
            stream,
            blas,
            &mut s.lstm,
            s.en.slice(..frames * 640),
            &w.predictor.shared,
            s.shared.slice_mut(..frames * 512),
            frames,
        )?;

        // F0 branch
        let s_style = s.style.slice(128..256);
        run_adain_resblk1d(
            stream,
            blas,
            &mut s.gemm,
            &mut s.adain,
            s.shared.slice(..frames * 512),
            &s_style,
            &w.predictor.f0_blocks[0],
            &mut s.work2,
            &mut s.work3,
            s.work0.slice_mut(..frames * 512),
            frames,
        )?;
        run_adain_resblk1d(
            stream,
            blas,
            &mut s.gemm,
            &mut s.adain,
            s.work0.slice(..frames * 512),
            &s_style,
            &w.predictor.f0_blocks[1],
            &mut s.work2,
            &mut s.work3,
            s.work1.slice_mut(..f0_len * 256),
            frames,
        )?;
        run_adain_resblk1d(
            stream,
            blas,
            &mut s.gemm,
            &mut s.adain,
            s.work1.slice(..f0_len * 256),
            &s_style,
            &w.predictor.f0_blocks[2],
            &mut s.work2,
            &mut s.work3,
            s.work0.slice_mut(..f0_len * 256),
            f0_len,
        )?;
        blas.sgemm_nt(
            stream,
            s.work0.slice(..f0_len * 256),
            w.predictor.f0_proj_w.as_view(),
            s.f0_pred.slice_mut(..f0_len),
            f0_len,
            1,
            256,
        )?;
        ops::add_bias_act(
            stream,
            s.f0_pred.slice_mut(..f0_len),
            Some(w.predictor.f0_proj_b.as_view()),
            f0_len,
            1,
            0,
            0.0,
        )?;

        // N branch
        run_adain_resblk1d(
            stream,
            blas,
            &mut s.gemm,
            &mut s.adain,
            s.shared.slice(..frames * 512),
            &s_style,
            &w.predictor.n_blocks[0],
            &mut s.work2,
            &mut s.work3,
            s.work0.slice_mut(..frames * 512),
            frames,
        )?;
        run_adain_resblk1d(
            stream,
            blas,
            &mut s.gemm,
            &mut s.adain,
            s.work0.slice(..frames * 512),
            &s_style,
            &w.predictor.n_blocks[1],
            &mut s.work2,
            &mut s.work3,
            s.work1.slice_mut(..f0_len * 256),
            frames,
        )?;
        run_adain_resblk1d(
            stream,
            blas,
            &mut s.gemm,
            &mut s.adain,
            s.work1.slice(..f0_len * 256),
            &s_style,
            &w.predictor.n_blocks[2],
            &mut s.work2,
            &mut s.work3,
            s.work0.slice_mut(..f0_len * 256),
            f0_len,
        )?;
        blas.sgemm_nt(
            stream,
            s.work0.slice(..f0_len * 256),
            w.predictor.n_proj_w.as_view(),
            s.n_pred.slice_mut(..f0_len),
            f0_len,
            1,
            256,
        )?;
        ops::add_bias_act(
            stream,
            s.n_pred.slice_mut(..f0_len),
            Some(w.predictor.n_proj_b.as_view()),
            f0_len,
            1,
            0,
            0.0,
        )?;

        let (trace_f0, trace_n) = if capture_trace {
            (
                Some(gpu::download(stream, s.f0_pred.slice(..f0_len), f0_len)?),
                Some(gpu::download(stream, s.n_pred.slice(..f0_len), f0_len)?),
            )
        } else {
            (None, None)
        };
        mark!("f0n_pred");

        // -----------------------------------------------------------------------------------------
        // Stage D: TextEncoder -> t_en [L, 512] -> asr [F, 512]
        // -----------------------------------------------------------------------------------------
        ops::embed_lookup(
            stream,
            s.ids.slice(..seq_len),
            w.text_encoder.embedding.as_view(),
            s.t_en.slice_mut(..seq_len * 512),
            seq_len,
            512,
        )?;
        for i in 0..3 {
            run_conv1d(
                stream,
                blas,
                &mut s.gemm,
                s.t_en.slice(..seq_len * 512),
                &w.text_encoder.cnn_conv[i],
                None,
                s.work0.slice_mut(..seq_len * 512),
                seq_len,
            )?;
            ops::layernorm(
                stream,
                s.work0.slice(..seq_len * 512),
                None,
                Some(w.text_encoder.cnn_ln_gamma[i].as_view()),
                Some(w.text_encoder.cnn_ln_beta[i].as_view()),
                s.t_en.slice_mut(..seq_len * 512),
                seq_len,
                512,
                1e-5,
                0.2,
            )?;
        }
        run_bilstm(
            stream,
            blas,
            &mut s.lstm,
            s.t_en.slice(..seq_len * 512),
            &w.text_encoder.lstm,
            s.work0.slice_mut(..seq_len * 512),
            seq_len,
        )?;
        let trace_t_en = if capture_trace {
            Some(gpu::download(
                stream,
                s.work0.slice(..seq_len * 512),
                seq_len * 512,
            )?)
        } else {
            None
        };
        ops::align_repeat(
            stream,
            s.work0.slice(..seq_len * 512),
            s.frame_to_tok.slice(..frames),
            s.asr.slice_mut(..frames * 512),
            frames,
            512,
        )?;

        // -----------------------------------------------------------------------------------------
        // Stage E: Decoder + ISTFTNet Generator -> audio [600F]
        // -----------------------------------------------------------------------------------------
        ops::conv1d_direct(
            stream,
            s.f0_pred.slice(..f0_len),
            w.decoder.f0_conv_w.as_view(),
            Some(w.decoder.f0_conv_b.as_view()),
            s.f0_down.slice_mut(..frames),
            f0_len,
            frames,
            1,
            1,
            3,
            2,
            1,
            1,
        )?;
        ops::conv1d_direct(
            stream,
            s.n_pred.slice(..f0_len),
            w.decoder.n_conv_w.as_view(),
            Some(w.decoder.n_conv_b.as_view()),
            s.n_down.slice_mut(..frames),
            f0_len,
            frames,
            1,
            1,
            3,
            2,
            1,
            1,
        )?;
        blas.sgemm_nt(
            stream,
            s.asr.slice(..frames * 512),
            w.decoder.asr_res_w.as_view(),
            s.asr_res.slice_mut(..frames * 64),
            frames,
            64,
            512,
        )?;
        ops::add_bias_act(
            stream,
            s.asr_res.slice_mut(..frames * 64),
            Some(w.decoder.asr_res_b.as_view()),
            frames,
            64,
            0,
            0.0,
        )?;

        let s_dec = s.style.slice(..128);
        ops::concat_channels3(
            stream,
            s.asr.slice(..frames * 512),
            s.f0_down.slice(..frames),
            s.n_down.slice(..frames),
            s.work0.slice_mut(..frames * 514),
            frames,
            512,
            1,
            1,
        )?;
        run_adain_resblk1d(
            stream,
            blas,
            &mut s.gemm,
            &mut s.adain,
            s.work0.slice(..frames * 514),
            &s_dec,
            &w.decoder.encode,
            &mut s.work2,
            &mut s.work3,
            s.work1.slice_mut(..frames * 1024),
            frames,
        )?;

        for blk_idx in 0..4 {
            ops::concat_channels4(
                stream,
                s.work1.slice(..frames * 1024),
                s.asr_res.slice(..frames * 64),
                s.f0_down.slice(..frames),
                s.n_down.slice(..frames),
                s.work0.slice_mut(..frames * 1090),
                frames,
                1024,
                64,
                1,
                1,
            )?;
            let blk = &w.decoder.decode[blk_idx];
            let out_t = if blk.upsample { f0_len } else { frames };
            run_adain_resblk1d(
                stream,
                blas,
                &mut s.gemm,
                &mut s.adain,
                s.work0.slice(..frames * 1090),
                &s_dec,
                blk,
                &mut s.work2,
                &mut s.work3,
                s.work1.slice_mut(..out_t * blk.dim_out),
                frames,
            )?;
        }

        // Generator: SineGen + forward STFT
        let seed = if deterministic {
            42
        } else {
            let v = self.seed_counter.fetch_add(1, Ordering::Relaxed);
            if v == 0 { 1 } else { v as i32 }
        };
        ops::sinegen_and_stft(
            stream,
            s.f0_pred.slice(..f0_len),
            w.decoder.generator.m_source_w.as_view(),
            w.decoder.generator.m_source_b.as_view(),
            s.phase_low.slice_mut(..f0_len * 9),
            s.har_source.slice_mut(..t_audio),
            s.har.slice_mut(..n_frames * 22),
            f0_len,
            seed,
        )?;
        mark!("dec+sine+stft");

        let mut cur_t = f0_len;
        let mut cur_c = 512usize;
        gpu::copy(
            stream,
            s.work1.slice(..cur_t * cur_c),
            s.work0.slice_mut(..cur_t * cur_c),
        )?;

        for stage in 0..2 {
            ops::add_bias_act(
                stream,
                s.work0.slice_mut(..cur_t * cur_c),
                None,
                cur_t,
                cur_c,
                2,
                0.1,
            )?;

            // x_source = noise_convs[stage](har) -> work1 -> noise_res[stage] -> res_a (zero copies!)
            let nc = &w.decoder.generator.noise_convs[stage];
            let next_c = nc.c_out;
            let src_t = run_conv1d(
                stream,
                blas,
                &mut s.gemm,
                s.har.slice(..n_frames * 22),
                nc,
                None,
                s.work1.slice_mut(
                    ..((n_frames + 2 * nc.pad - nc.dil * (nc.kernel - 1) - 1) / nc.stride + 1)
                        * next_c,
                ),
                n_frames,
            )?;
            run_adain_resblock1(
                stream,
                blas,
                &mut s.gemm,
                &mut s.adain,
                s.work1.slice(..src_t * next_c),
                &mut s.res_a,
                &s_dec,
                &w.decoder.generator.noise_res[stage],
                &mut s.work2,
                &mut s.work3,
                src_t,
            )?;

            // x_up = ups[stage](work0) -> work2 (or directly into work1!)
            let up = &w.decoder.generator.ups[stage];
            let up_t_est = (cur_t - 1) * up.stride - 2 * up.pad + up.kernel;
            let up_t = run_conv_transpose1d(
                stream,
                blas,
                &mut s.gemm,
                s.work0.slice(..cur_t * cur_c),
                up,
                s.work1.slice_mut(..up_t_est * next_c),
                cur_t,
            )?;

            let stage_t = if stage == 1 {
                ops::reflection_pad_left1(
                    stream,
                    s.work1.slice(..up_t * next_c),
                    s.work0.slice_mut(..(up_t + 1) * next_c),
                    up_t,
                    next_c,
                )?;
                ops::add_scaled_inplace(
                    stream,
                    s.work0.slice_mut(..(up_t + 1) * next_c),
                    s.res_a.slice(..(up_t + 1) * next_c),
                    (up_t + 1) * next_c,
                    1.0,
                )?;
                up_t + 1
            } else {
                // Fuse copy + add: work0 = work1 + res_a (zero extra copy!)
                ops::add_scaled(
                    stream,
                    s.work1.slice(..up_t * next_c),
                    s.res_a.slice(..up_t * next_c),
                    s.work0.slice_mut(..up_t * next_c),
                    up_t * next_c,
                    1.0,
                )?;
                up_t
            };
            debug_assert_eq!(stage_t, src_t);

            // 3 parallel resblocks reading work0 directly -> res_a, res_b, res_c (ZERO copies!)
            let rb_base = stage * 3;
            run_adain_resblock1(
                stream,
                blas,
                &mut s.gemm,
                &mut s.adain,
                s.work0.slice(..stage_t * next_c),
                &mut s.res_a,
                &s_dec,
                &w.decoder.generator.resblocks[rb_base],
                &mut s.work2,
                &mut s.work3,
                stage_t,
            )?;
            run_adain_resblock1(
                stream,
                blas,
                &mut s.gemm,
                &mut s.adain,
                s.work0.slice(..stage_t * next_c),
                &mut s.res_b,
                &s_dec,
                &w.decoder.generator.resblocks[rb_base + 1],
                &mut s.work2,
                &mut s.work3,
                stage_t,
            )?;
            run_adain_resblock1(
                stream,
                blas,
                &mut s.gemm,
                &mut s.adain,
                s.work0.slice(..stage_t * next_c),
                &mut s.res_c,
                &s_dec,
                &w.decoder.generator.resblocks[rb_base + 2],
                &mut s.work2,
                &mut s.work3,
                stage_t,
            )?;
            ops::add3_div3(
                stream,
                s.res_a.slice(..stage_t * next_c),
                s.res_b.slice(..stage_t * next_c),
                s.res_c.slice(..stage_t * next_c),
                s.work0.slice_mut(..stage_t * next_c),
                stage_t * next_c,
            )?;

            cur_t = stage_t;
            cur_c = next_c;
            if stage == 0 {
                mark!("gen_s0");
            } else {
                mark!("gen_s1");
            }
        }

        // Post: LeakyReLU(0.01) -> conv_post(128 -> 22, k=7, p=3) -> iSTFT
        ops::add_bias_act(
            stream,
            s.work0.slice_mut(..cur_t * cur_c),
            None,
            cur_t,
            cur_c,
            2,
            0.01,
        )?;
        let post_k = 7 * 128;
        gpu::grow(stream, &mut s.gemm.im2col_f32, cur_t * post_k)?;
        ops::im2col_f32(
            stream,
            s.work0.slice(..cur_t * 128),
            s.gemm.im2col_f32.slice_mut(..cur_t * post_k),
            cur_t,
            cur_t,
            128,
            7,
            1,
            3,
            1,
            post_k,
        )?;
        blas.sgemm_nt(
            stream,
            s.gemm.im2col_f32.slice(..cur_t * post_k),
            w.decoder.generator.conv_post_w.as_view(),
            s.work1.slice_mut(..cur_t * 22),
            cur_t,
            22,
            post_k,
        )?;
        ops::add_bias_act(
            stream,
            s.work1.slice_mut(..cur_t * 22),
            Some(w.decoder.generator.conv_post_b.as_view()),
            cur_t,
            22,
            0,
            0.0,
        )?;

        ops::istft_inverse(
            stream,
            s.work1.slice(..cur_t * 22),
            s.audio.slice_mut(..t_audio),
            cur_t,
        )?;

        let audio = gpu::download(stream, s.audio.slice(..t_audio), t_audio)?;
        if prof {
            stream.synchronize()?;
            prof_parts.push(("post+istft+dl", t_mark.elapsed().as_secs_f64() * 1000.0));
            let total: f64 = prof_parts.iter().map(|(_, ms)| *ms).sum();
            let line: String = prof_parts
                .iter()
                .map(|(k, ms)| format!("{k}={ms:.2}ms"))
                .collect::<Vec<_>>()
                .join(" | ");
            eprintln!("PROFILE [L={seq_len}, F={frames}, tot={total:.2}ms]: {line}");
        }
        let trace = if capture_trace {
            Some(StageTrace {
                bert_dur: trace_bert.unwrap(),
                d_en: trace_d_en.unwrap(),
                d: trace_d.unwrap(),
                f0_pred: trace_f0.unwrap(),
                n_pred: trace_n.unwrap(),
                t_en: trace_t_en.unwrap(),
            })
        } else {
            None
        };

        Ok(SynthOutput {
            audio,
            pred_dur,
            trace,
        })
    }
}
