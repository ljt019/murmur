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
    ConvTranspose1dLayer, KokoroWeights, LinearLayer, MatrixWeight, QuantMode, ResBlock1Stage,
};
use anyhow::{Result, bail};
use std::path::Path;

const RSQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
/// Safety cap on predicted duration frames (`32768 * 600` samples ≈ 819s mono audio at 24 kHz)
/// to prevent pathological inputs from exhausting GPU VRAM.
const MAX_FRAMES: usize = 32_768;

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
    col_f32: DeviceBuf<f32>,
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
            col_f32: gpu::alloc(stream, 1)?,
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

struct Ctx<'a> {
    stream: &'a Stream,
    blas: &'a BlasContext,
    gs: &'a mut GemmScratch,
    adain: &'a mut AdainScratch,
    ls: &'a mut LstmScratch,
}

impl Ctx<'_> {
    fn sgemm_bias(
        &self,
        x: DeviceView<'_, f32>,
        w: DeviceView<'_, f32>,
        bias: DeviceView<'_, f32>,
        mut out: DeviceViewMut<'_, f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        self.blas
            .sgemm_nt(self.stream, x, w, out.slice_mut(..), m, n, k)?;
        ops::add_bias_act(self.stream, out, Some(bias), m, n, 0, 0.0)
    }

    #[allow(clippy::too_many_arguments)]
    fn matrix_gemm(
        &mut self,
        x: DeviceView<'_, f32>,
        weight: &MatrixWeight,
        bias: Option<DeviceView<'_, f32>>,
        res: Option<DeviceView<'_, f32>>,
        mut out: DeviceViewMut<'_, f32>,
        m: usize,
        act: i32,
        slope: f32,
    ) -> Result<()> {
        let out_features = match weight {
            MatrixWeight::Fp32 {
                w,
                out_features,
                in_features,
            } => {
                self.blas.sgemm_nt(
                    self.stream,
                    x,
                    w.as_view(),
                    out.slice_mut(..),
                    m,
                    *out_features,
                    *in_features,
                )?;
                *out_features
            }
            MatrixWeight::Bf16 {
                w,
                out_features,
                in_features,
            } => {
                let n_in = m * *in_features;
                gpu::grow(self.stream, &mut self.gs.im2col_bf16, n_in)?;
                ops::cast_f32_to_bf16(self.stream, x, self.gs.im2col_bf16.slice_mut(..n_in), n_in)?;
                self.blas.gemm_bf16_nt_f32(
                    self.stream,
                    self.gs.im2col_bf16.slice(..n_in),
                    w.as_view(),
                    out.slice_mut(..),
                    m,
                    *out_features,
                    *in_features,
                )?;
                *out_features
            }
            MatrixWeight::Int8 {
                q,
                scales,
                out_features,
                in_features,
                k_pad,
            } => {
                if res.is_some() && act != 0 {
                    bail!("INT8 fused GEMM does not support both residual add and post-activation");
                }
                gpu::grow(self.stream, &mut self.gs.im2col_i8, m * *k_pad)?;
                gpu::grow(self.stream, &mut self.gs.row_scales, m)?;
                ops::quantize_rows_i8(
                    self.stream,
                    x,
                    self.gs.im2col_i8.slice_mut(..m * *k_pad),
                    self.gs.row_scales.slice_mut(..m),
                    m,
                    *in_features,
                    *k_pad,
                )?;
                ops::gemm_w8a8_i8_f32(
                    self.stream,
                    self.gs.im2col_i8.slice(..m * *k_pad),
                    self.gs.row_scales.slice(..m),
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
                    ops::add_bias_act(self.stream, out, None, m, *out_features, act, slope)?;
                }
                return Ok(());
            }
        };
        if bias.is_some() || act != 0 {
            ops::add_bias_act(
                self.stream,
                out.slice_mut(..),
                bias,
                m,
                out_features,
                act,
                slope,
            )?;
        }
        if let Some(r) = res {
            ops::add_scaled_inplace(self.stream, out, r, m * out_features, 1.0)?;
        }
        Ok(())
    }

    fn linear(
        &mut self,
        x: DeviceView<'_, f32>,
        layer: &LinearLayer,
        out: DeviceViewMut<'_, f32>,
        m: usize,
    ) -> Result<()> {
        self.linear_act(x, layer, out, m, 0)
    }

    fn linear_act(
        &mut self,
        x: DeviceView<'_, f32>,
        layer: &LinearLayer,
        out: DeviceViewMut<'_, f32>,
        m: usize,
        act: i32,
    ) -> Result<()> {
        self.matrix_gemm(
            x,
            &layer.weight,
            layer.bias.as_ref().map(|b| b.as_view()),
            None,
            out,
            m,
            act,
            0.0,
        )
    }

    fn conv1d(
        &mut self,
        x: DeviceView<'_, f32>,
        layer: &Conv1dLayer,
        res: Option<DeviceView<'_, f32>>,
        mut out: DeviceViewMut<'_, f32>,
        t_in: usize,
    ) -> Result<usize> {
        let t_out = (t_in + 2 * layer.pad - layer.dil * (layer.kernel - 1) - 1) / layer.stride + 1;
        let bias = layer.bias.as_ref().map(|b| b.as_view());
        if layer.kernel == 1 && layer.stride == 1 && layer.pad == 0 {
            self.matrix_gemm(x, &layer.weight, bias, res, out, t_out, 0, 0.0)?;
            return Ok(t_out);
        }

        let out_features = match &layer.weight {
            MatrixWeight::Fp32 {
                w,
                out_features,
                in_features,
            } => {
                let n = t_out * *in_features;
                gpu::grow(self.stream, &mut self.gs.im2col_f32, n)?;
                ops::im2col_f32(
                    self.stream,
                    x,
                    self.gs.im2col_f32.slice_mut(..n),
                    t_in,
                    t_out,
                    layer.c_in,
                    layer.kernel,
                    layer.stride,
                    layer.pad,
                    layer.dil,
                    *in_features,
                )?;
                self.blas.sgemm_nt(
                    self.stream,
                    self.gs.im2col_f32.slice(..n),
                    w.as_view(),
                    out.slice_mut(..),
                    t_out,
                    *out_features,
                    *in_features,
                )?;
                *out_features
            }
            MatrixWeight::Bf16 {
                w,
                out_features,
                in_features,
            } => {
                let n = t_out * *in_features;
                gpu::grow(self.stream, &mut self.gs.im2col_bf16, n)?;
                ops::im2col_bf16(
                    self.stream,
                    x,
                    self.gs.im2col_bf16.slice_mut(..n),
                    t_in,
                    t_out,
                    layer.c_in,
                    layer.kernel,
                    layer.stride,
                    layer.pad,
                    layer.dil,
                    *in_features,
                )?;
                self.blas.gemm_bf16_nt_f32(
                    self.stream,
                    self.gs.im2col_bf16.slice(..n),
                    w.as_view(),
                    out.slice_mut(..),
                    t_out,
                    *out_features,
                    *in_features,
                )?;
                *out_features
            }
            MatrixWeight::Int8 {
                q,
                scales,
                out_features,
                k_pad,
                ..
            } => {
                gpu::grow(self.stream, &mut self.gs.im2col_i8, t_out * *k_pad)?;
                gpu::grow(self.stream, &mut self.gs.row_scales, t_out)?;
                ops::im2col_quant_i8(
                    self.stream,
                    x,
                    self.gs.im2col_i8.slice_mut(..t_out * *k_pad),
                    self.gs.row_scales.slice_mut(..t_out),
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
                    self.stream,
                    self.gs.im2col_i8.slice(..t_out * *k_pad),
                    self.gs.row_scales.slice(..t_out),
                    q.as_view(),
                    scales.as_view(),
                    bias,
                    res,
                    out,
                    t_out,
                    *out_features,
                    *k_pad,
                )?;
                return Ok(t_out);
            }
        };
        if bias.is_some() {
            ops::add_bias_act(
                self.stream,
                out.slice_mut(..),
                bias,
                t_out,
                out_features,
                0,
                0.0,
            )?;
        }
        if let Some(r) = res {
            ops::add_scaled_inplace(self.stream, out, r, t_out * out_features, 1.0)?;
        }
        Ok(t_out)
    }

    fn conv_transpose1d(
        &mut self,
        col_f32: &mut DeviceBuf<f32>,
        x: DeviceView<'_, f32>,
        layer: &ConvTranspose1dLayer,
        out: DeviceViewMut<'_, f32>,
        t_in: usize,
    ) -> Result<usize> {
        let t_out = (t_in - 1) * layer.stride - 2 * layer.pad + layer.kernel;
        let col_cols = layer.kernel * layer.c_out;
        let n = t_in * col_cols;
        gpu::grow(self.stream, col_f32, n)?;
        // Step 1: GEMM x [t_in, c_in] @ w_col [kernel * c_out, c_in]^T -> col_f32 [t_in, kernel * c_out]
        self.matrix_gemm(
            x,
            &layer.weight,
            None,
            None,
            col_f32.slice_mut(..n),
            t_in,
            0,
            0.0,
        )?;
        // Step 2: output-stationary col2im + bias
        ops::col2im_f32(
            self.stream,
            col_f32.slice(..n),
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

    fn bilstm(
        &mut self,
        x: DeviceView<'_, f32>,
        layer: &BiLstmLayer,
        out: DeviceViewMut<'_, f32>,
        seq_len: usize,
    ) -> Result<()> {
        let n = seq_len * 1024;
        gpu::grow(self.stream, &mut self.ls.ih_fwd, n)?;
        gpu::grow(self.stream, &mut self.ls.ih_bwd, n)?;
        for (w, b, dst) in [
            (&layer.w_ih_fwd, &layer.bias_fwd, &mut self.ls.ih_fwd),
            (&layer.w_ih_bwd, &layer.bias_bwd, &mut self.ls.ih_bwd),
        ] {
            self.blas.sgemm_nt(
                self.stream,
                x.slice(..),
                w.as_view(),
                dst.slice_mut(..n),
                seq_len,
                1024,
                layer.in_dim,
            )?;
            ops::add_bias_act(
                self.stream,
                dst.slice_mut(..n),
                Some(b.as_view()),
                seq_len,
                1024,
                0,
                0.0,
            )?;
        }
        ops::bilstm_h256(
            self.stream,
            self.ls.ih_fwd.slice(..n),
            self.ls.ih_bwd.slice(..n),
            layer.w_hh_fwd.as_view(),
            layer.w_hh_bwd.as_view(),
            self.ls.h_a.as_view_mut(),
            self.ls.h_b.as_view_mut(),
            self.ls.c.as_view_mut(),
            out,
            seq_len,
        )
    }

    fn adain_fc(&mut self, style_128: &DeviceView<'_, f32>, fc: &AdaInFc) -> Result<()> {
        let out_c = fc.channels * 2;
        self.blas.sgemm_nt(
            self.stream,
            style_128.slice(..),
            fc.weight.as_view(),
            self.adain.gamma_beta.slice_mut(..out_c),
            1,
            out_c,
            128,
        )?;
        ops::add_bias_act(
            self.stream,
            self.adain.gamma_beta.slice_mut(..out_c),
            Some(fc.bias.as_view()),
            1,
            out_c,
            0,
            0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn adain_norm_act(
        &mut self,
        x: DeviceView<'_, f32>,
        style_128: &DeviceView<'_, f32>,
        fc: &AdaInFc,
        alpha: Option<DeviceView<'_, f32>>,
        out: DeviceViewMut<'_, f32>,
        t_len: usize,
        act: i32,
        slope: f32,
    ) -> Result<()> {
        let ch = fc.channels;
        self.adain_fc(style_128, fc)?;
        ops::adain1d_act(
            self.stream,
            x,
            self.adain.gamma_beta.slice(..ch * 2),
            alpha,
            self.adain.partials.as_view_mut(),
            self.adain.mean.slice_mut(..ch),
            self.adain.inv_std.slice_mut(..ch),
            out,
            t_len,
            ch,
            act,
            slope,
        )
    }

    /// Runs `AdainResBlk1d`: input in `x` (`[t_in, dim_in]`), writes output to `out` (`[t_out, dim_out]`),
    /// using `tmp_a` and `tmp_b` as scratch.
    #[allow(clippy::too_many_arguments)]
    fn adain_resblk1d(
        &mut self,
        x: DeviceView<'_, f32>,
        style_128: &DeviceView<'_, f32>,
        blk: &AdainResBlk1dWeights,
        tmp_a: &mut DeviceBuf<f32>,
        tmp_b: &mut DeviceBuf<f32>,
        mut out: DeviceViewMut<'_, f32>,
        t_in: usize,
    ) -> Result<usize> {
        let t_out = if blk.upsample { 2 * t_in } else { t_in };
        let n_in = t_in * blk.dim_in;
        let n_out = t_out * blk.dim_out;

        // Residual branch: norm1 + LeakyReLU(0.2) -> tmp_a [t_in, dim_in]
        self.adain_norm_act(
            x.slice(..),
            style_128,
            &blk.norm1,
            None,
            tmp_a.slice_mut(..n_in),
            t_in,
            1,
            0.2,
        )?;

        // Optional depthwise ConvTranspose1d pool (upsample) + conv1 -> tmp_a [t_out, dim_out]
        if let Some((pw, pb)) = &blk.pool {
            let n_up = t_out * blk.dim_in;
            ops::depthwise_conv_transpose1d_s2_k3(
                self.stream,
                tmp_a.slice(..n_in),
                pw.as_view(),
                Some(pb.as_view()),
                tmp_b.slice_mut(..n_up),
                t_in,
                blk.dim_in,
            )?;
            self.conv1d(
                tmp_b.slice(..n_up),
                &blk.conv1,
                None,
                tmp_a.slice_mut(..n_out),
                t_out,
            )?;
        } else {
            self.conv1d(
                tmp_a.slice(..n_in),
                &blk.conv1,
                None,
                tmp_b.slice_mut(..n_out),
                t_in,
            )?;
            gpu::copy(self.stream, tmp_b.slice(..n_out), tmp_a.slice_mut(..n_out))?;
        }

        // norm2 + LeakyReLU(0.2) -> tmp_b, conv2 -> tmp_a [t_out, dim_out]
        self.adain_norm_act(
            tmp_a.slice(..n_out),
            style_128,
            &blk.norm2,
            None,
            tmp_b.slice_mut(..n_out),
            t_out,
            1,
            0.2,
        )?;
        self.conv1d(
            tmp_b.slice(..n_out),
            &blk.conv2,
            None,
            tmp_a.slice_mut(..n_out),
            t_out,
        )?;

        // Shortcut branch -> out [t_out, dim_out]
        if blk.upsample {
            ops::nearest_upsample2x(
                self.stream,
                x,
                tmp_b.slice_mut(..t_out * blk.dim_in),
                t_in,
                blk.dim_in,
            )?;
            if let Some(c1x1) = &blk.conv1x1 {
                self.matrix_gemm(
                    tmp_b.slice(..t_out * blk.dim_in),
                    &c1x1.weight,
                    None,
                    None,
                    out.slice_mut(..),
                    t_out,
                    0,
                    0.0,
                )?;
                ops::add_scaled_inplace(self.stream, out, tmp_a.slice(..n_out), n_out, RSQRT2)?;
            } else {
                ops::add_scaled(
                    self.stream,
                    tmp_a.slice(..n_out),
                    tmp_b.slice(..n_out),
                    out,
                    n_out,
                    RSQRT2,
                )?;
            }
        } else if let Some(c1x1) = &blk.conv1x1 {
            self.matrix_gemm(
                x,
                &c1x1.weight,
                None,
                None,
                tmp_b.slice_mut(..n_out),
                t_out,
                0,
                0.0,
            )?;
            ops::add_scaled(
                self.stream,
                tmp_a.slice(..n_out),
                tmp_b.slice(..n_out),
                out,
                n_out,
                RSQRT2,
            )?;
        } else {
            ops::add_scaled(self.stream, tmp_a.slice(..n_out), x, out, n_out, RSQRT2)?;
        }
        Ok(t_out)
    }

    #[allow(clippy::too_many_arguments)]
    fn adain_resblock1_stage(
        &mut self,
        stage: &ResBlock1Stage,
        style_128: &DeviceView<'_, f32>,
        src: DeviceView<'_, f32>,
        tmp_a: &mut DeviceBuf<f32>,
        dst: &mut DeviceBuf<f32>,
        t_len: usize,
        n: usize,
    ) -> Result<()> {
        self.adain_norm_act(
            src.slice(..),
            style_128,
            &stage.adain1,
            Some(stage.alpha1.as_view()),
            tmp_a.slice_mut(..n),
            t_len,
            2,
            0.0,
        )?;
        self.conv1d(
            tmp_a.slice(..n),
            &stage.conv1,
            None,
            dst.slice_mut(..n),
            t_len,
        )?;
        self.adain_norm_act(
            dst.slice(..n),
            style_128,
            &stage.adain2,
            Some(stage.alpha2.as_view()),
            tmp_a.slice_mut(..n),
            t_len,
            2,
            0.0,
        )?;
        self.conv1d(
            tmp_a.slice(..n),
            &stage.conv2,
            Some(src),
            dst.slice_mut(..n),
            t_len,
        )?;
        Ok(())
    }

    /// Runs `AdaINResBlock1`: reads `src` (`[t_len, channels]`), writes output to `out` (`[t_len, channels]`),
    /// using `tmp_a` and `tmp_b` as scratch with zero intermediate buffer copies.
    #[allow(clippy::too_many_arguments)]
    fn adain_resblock1(
        &mut self,
        src: DeviceView<'_, f32>,
        out: &mut DeviceBuf<f32>,
        style_128: &DeviceView<'_, f32>,
        rb: &AdaInResBlock1Weights,
        tmp_a: &mut DeviceBuf<f32>,
        tmp_b: &mut DeviceBuf<f32>,
        t_len: usize,
    ) -> Result<()> {
        let n = t_len * rb.channels;
        self.adain_resblock1_stage(&rb.stages[0], style_128, src, tmp_a, out, t_len, n)?;
        self.adain_resblock1_stage(
            &rb.stages[1],
            style_128,
            out.slice(..n),
            tmp_a,
            tmp_b,
            t_len,
            n,
        )?;
        self.adain_resblock1_stage(
            &rb.stages[2],
            style_128,
            tmp_b.slice(..n),
            tmp_a,
            out,
            t_len,
            n,
        )
    }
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
    seed_counter: u32,
}

impl KokoroEngine {
    pub fn load(model_dir: &Path, device_id: i32, quant: QuantMode) -> Result<Self> {
        let gpu_info = gpu::init_device(device_id)?;
        tracing::info!(
            "Initialized GPU {} ({} SMs)",
            gpu_info.arch,
            gpu_info.sm_count
        );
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
            seed_counter: 1,
        })
    }

    pub fn quant_mode(&self) -> QuantMode {
        self.weights.quant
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
        if !speed.is_finite() || !(0.25..=4.0).contains(&speed) {
            bail!("invalid speed {speed} (must be within [0.25, 4.0])");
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
        let mut cx = Ctx {
            stream,
            blas,
            gs: &mut s.gemm,
            adain: &mut s.adain,
            ls: &mut s.lstm,
        };

        static PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = *PROFILE.get_or_init(|| std::env::var_os("MURMUR_PROFILE").is_some());
        let mut t_mark = std::time::Instant::now();
        let mut prof_parts: Vec<(&'static str, f64)> = Vec::new();
        let mut mark = |name: &'static str| -> Result<()> {
            if prof {
                stream.synchronize()?;
                prof_parts.push((name, t_mark.elapsed().as_secs_f64() * 1000.0));
                t_mark = std::time::Instant::now();
            }
            Ok(())
        };
        let snap = |v: DeviceView<'_, f32>| -> Result<Option<Vec<f32>>> {
            let len = v.len();
            capture_trace
                .then(|| gpu::download(stream, v, len))
                .transpose()
        };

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
        cx.linear(
            s.albert_tmp.slice(..seq_len * 128),
            &w.bert.map_in,
            s.albert_x.slice_mut(..seq_len * 768),
            seq_len,
        )?;

        for _ in 0..w.bert.num_layers {
            for (proj, dst) in [
                (&w.bert.q_proj, &mut s.albert_q),
                (&w.bert.k_proj, &mut s.albert_k),
                (&w.bert.v_proj, &mut s.albert_v),
            ] {
                cx.linear(
                    s.albert_x.slice(..seq_len * 768),
                    proj,
                    dst.slice_mut(..seq_len * 768),
                    seq_len,
                )?;
            }
            ops::albert_mha(
                stream,
                s.albert_q.slice(..seq_len * 768),
                s.albert_k.slice(..seq_len * 768),
                s.albert_v.slice(..seq_len * 768),
                s.albert_attn.slice_mut(..seq_len * 768),
                seq_len,
                768,
            )?;
            cx.linear(
                s.albert_attn.slice(..seq_len * 768),
                &w.bert.o_proj,
                s.albert_tmp.slice_mut(..seq_len * 768),
                seq_len,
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
            cx.linear_act(
                s.albert_x.slice(..seq_len * 768),
                &w.bert.ffn,
                s.albert_tmp.slice_mut(..seq_len * 2048),
                seq_len,
                1, // gelu_new
            )?;
            cx.linear(
                s.albert_tmp.slice(..seq_len * 2048),
                &w.bert.ffn_out,
                s.albert_attn.slice_mut(..seq_len * 768),
                seq_len,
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
        mark("albert")?;

        let trace_bert = snap(s.albert_x.slice(..seq_len * 768))?;

        cx.linear(
            s.albert_x.slice(..seq_len * 768),
            &w.bert_encoder,
            s.d_en.slice_mut(..seq_len * 512),
            seq_len,
        )?;
        let trace_d_en = snap(s.d_en.slice(..seq_len * 512))?;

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
            cx.bilstm(
                s.d_buf.slice(..seq_len * 640),
                &w.predictor.dur_lstms[i],
                s.albert_tmp.slice_mut(..seq_len * 512),
                seq_len,
            )?;
            cx.adain_fc(&s.style.slice(128..256), &w.predictor.dur_norms[i])?;
            ops::ada_layernorm_concat_style(
                stream,
                s.albert_tmp.slice(..seq_len * 512),
                cx.adain.gamma_beta.slice(..1024),
                s.style.slice(128..256),
                s.d_buf.slice_mut(..seq_len * 640),
                seq_len,
                512,
                128,
                1e-5,
            )?;
        }

        let trace_d = snap(s.d_buf.slice(..seq_len * 640))?;

        cx.bilstm(
            s.d_buf.slice(..seq_len * 640),
            &w.predictor.lstm,
            s.albert_tmp.slice_mut(..seq_len * 512),
            seq_len,
        )?;
        cx.linear(
            s.albert_tmp.slice(..seq_len * 512),
            &w.predictor.duration_proj,
            s.albert_attn.slice_mut(..seq_len * 50),
            seq_len,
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
        let frame_to_tok: Vec<i32> = pred_dur
            .iter()
            .enumerate()
            .flat_map(|(tok_idx, &dur)| std::iter::repeat_n(tok_idx as i32, dur.max(1) as usize))
            .collect();
        let frames = frame_to_tok.len();
        if frames == 0 {
            return Ok(SynthOutput {
                audio: Vec::new(),
                pred_dur,
                trace: None,
            });
        }
        if frames > MAX_FRAMES {
            bail!("predicted duration ({frames} frames) exceeds safety cap ({MAX_FRAMES})");
        }

        // Ensure frame-dependent buffers are large enough
        let f0_len = 2 * frames;
        let t_audio = f0_len * 300;
        let n_frames = t_audio / 5 + 1; // 120*F + 1
        let t_stage0 = 20 * frames;
        let work_need = (t_stage0 * 256).max(n_frames * 128).max(frames * 2180);
        let res_need = (t_stage0 * 256).max(n_frames * 128);
        gpu::grow(stream, &mut s.frame_to_tok, frames)?;
        for (buf, need) in [
            (&mut s.asr, frames * 512),
            (&mut s.asr_res, frames * 64),
            (&mut s.en, frames * 640),
            (&mut s.shared, frames * 512),
            (&mut s.f0_pred, f0_len),
            (&mut s.n_pred, f0_len),
            (&mut s.f0_down, frames),
            (&mut s.n_down, frames),
            (&mut s.phase_low, f0_len * 9),
            (&mut s.har_source, t_audio),
            (&mut s.har, n_frames * 22),
            (&mut s.work0, work_need),
            (&mut s.work1, work_need),
            (&mut s.work2, work_need),
            (&mut s.work3, work_need),
            (&mut s.res_a, res_need),
            (&mut s.res_b, res_need),
            (&mut s.res_c, res_need),
            (&mut s.audio, t_audio),
        ] {
            gpu::grow(stream, buf, need)?;
        }

        gpu::write(stream, &frame_to_tok, s.frame_to_tok.slice_mut(..frames))?;
        mark("dur_enc")?;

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
        cx.bilstm(
            s.en.slice(..frames * 640),
            &w.predictor.shared,
            s.shared.slice_mut(..frames * 512),
            frames,
        )?;

        // F0 and N branches (identical 3x AdainResBlk1d + 256->1 projection)
        let s_style = s.style.slice(128..256);
        for (blocks, proj_w, proj_b, pred_out) in [
            (
                &w.predictor.f0_blocks,
                &w.predictor.f0_proj_w,
                &w.predictor.f0_proj_b,
                &mut s.f0_pred,
            ),
            (
                &w.predictor.n_blocks,
                &w.predictor.n_proj_w,
                &w.predictor.n_proj_b,
                &mut s.n_pred,
            ),
        ] {
            cx.adain_resblk1d(
                s.shared.slice(..frames * 512),
                &s_style,
                &blocks[0],
                &mut s.work2,
                &mut s.work3,
                s.work0.slice_mut(..frames * 512),
                frames,
            )?;
            cx.adain_resblk1d(
                s.work0.slice(..frames * 512),
                &s_style,
                &blocks[1],
                &mut s.work2,
                &mut s.work3,
                s.work1.slice_mut(..f0_len * 256),
                frames,
            )?;
            cx.adain_resblk1d(
                s.work1.slice(..f0_len * 256),
                &s_style,
                &blocks[2],
                &mut s.work2,
                &mut s.work3,
                s.work0.slice_mut(..f0_len * 256),
                f0_len,
            )?;
            cx.sgemm_bias(
                s.work0.slice(..f0_len * 256),
                proj_w.as_view(),
                proj_b.as_view(),
                pred_out.slice_mut(..f0_len),
                f0_len,
                1,
                256,
            )?;
        }

        let trace_f0 = snap(s.f0_pred.slice(..f0_len))?;
        let trace_n = snap(s.n_pred.slice(..f0_len))?;
        mark("f0n_pred")?;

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
            cx.conv1d(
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
        cx.bilstm(
            s.t_en.slice(..seq_len * 512),
            &w.text_encoder.lstm,
            s.work0.slice_mut(..seq_len * 512),
            seq_len,
        )?;
        let trace_t_en = snap(s.work0.slice(..seq_len * 512))?;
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
        for (src, cw, cb, dst) in [
            (
                &s.f0_pred,
                &w.decoder.f0_conv_w,
                &w.decoder.f0_conv_b,
                &mut s.f0_down,
            ),
            (
                &s.n_pred,
                &w.decoder.n_conv_w,
                &w.decoder.n_conv_b,
                &mut s.n_down,
            ),
        ] {
            ops::conv1d_direct(
                stream,
                src.slice(..f0_len),
                cw.as_view(),
                Some(cb.as_view()),
                dst.slice_mut(..frames),
                f0_len,
                frames,
                1,
                1,
                3,
                2,
                1,
                1,
            )?;
        }
        cx.sgemm_bias(
            s.asr.slice(..frames * 512),
            w.decoder.asr_res_w.as_view(),
            w.decoder.asr_res_b.as_view(),
            s.asr_res.slice_mut(..frames * 64),
            frames,
            64,
            512,
        )?;

        let s_dec = s.style.slice(..128);
        ops::concat_channels4(
            stream,
            s.asr.slice(..frames * 512),
            s.f0_down.slice(..frames),
            s.n_down.slice(..frames),
            s.n_down.slice(..0), // c3 = 0 (3-way concat)
            s.work0.slice_mut(..frames * 514),
            frames,
            512,
            1,
            1,
            0,
        )?;
        cx.adain_resblk1d(
            s.work0.slice(..frames * 514),
            &s_dec,
            &w.decoder.encode,
            &mut s.work2,
            &mut s.work3,
            s.work1.slice_mut(..frames * 1024),
            frames,
        )?;

        for blk in &w.decoder.decode {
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
            let out_t = if blk.upsample { f0_len } else { frames };
            cx.adain_resblk1d(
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
            let v = self.seed_counter;
            self.seed_counter = v.wrapping_add(1);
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
        mark("dec+sine+stft")?;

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
            let src_t_est = (n_frames + 2 * nc.pad - nc.dil * (nc.kernel - 1) - 1) / nc.stride + 1;
            let src_t = cx.conv1d(
                s.har.slice(..n_frames * 22),
                nc,
                None,
                s.work1.slice_mut(..src_t_est * next_c),
                n_frames,
            )?;
            cx.adain_resblock1(
                s.work1.slice(..src_t * next_c),
                &mut s.res_a,
                &s_dec,
                &w.decoder.generator.noise_res[stage],
                &mut s.work2,
                &mut s.work3,
                src_t,
            )?;

            // x_up = ups[stage](work0) -> work1
            let up = &w.decoder.generator.ups[stage];
            let up_t_est = (cur_t - 1) * up.stride - 2 * up.pad + up.kernel;
            let up_t = cx.conv_transpose1d(
                &mut s.col_f32,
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
            for (i, dst) in [&mut s.res_a, &mut s.res_b, &mut s.res_c]
                .into_iter()
                .enumerate()
            {
                cx.adain_resblock1(
                    s.work0.slice(..stage_t * next_c),
                    dst,
                    &s_dec,
                    &w.decoder.generator.resblocks[rb_base + i],
                    &mut s.work2,
                    &mut s.work3,
                    stage_t,
                )?;
            }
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
            mark(if stage == 0 { "gen_s0" } else { "gen_s1" })?;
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
        gpu::grow(stream, &mut cx.gs.im2col_f32, cur_t * post_k)?;
        ops::im2col_f32(
            stream,
            s.work0.slice(..cur_t * 128),
            cx.gs.im2col_f32.slice_mut(..cur_t * post_k),
            cur_t,
            cur_t,
            128,
            7,
            1,
            3,
            1,
            post_k,
        )?;
        cx.sgemm_bias(
            cx.gs.im2col_f32.slice(..cur_t * post_k),
            w.decoder.generator.conv_post_w.as_view(),
            w.decoder.generator.conv_post_b.as_view(),
            s.work1.slice_mut(..cur_t * 22),
            cur_t,
            22,
            post_k,
        )?;

        ops::istft_inverse(
            stream,
            s.work1.slice(..cur_t * 22),
            s.audio.slice_mut(..t_audio),
            cur_t,
        )?;

        let audio = gpu::download(stream, s.audio.slice(..t_audio), t_audio)?;
        mark("post+istft+dl")?;
        if prof {
            let total: f64 = prof_parts.iter().map(|(_, ms)| *ms).sum();
            let line: String = prof_parts
                .iter()
                .map(|(k, ms)| format!("{k}={ms:.2}ms"))
                .collect::<Vec<_>>()
                .join(" | ");
            eprintln!("PROFILE [L={seq_len}, F={frames}, tot={total:.2}ms]: {line}");
        }
        let trace = capture_trace.then(|| StageTrace {
            bert_dur: trace_bert.unwrap(),
            d_en: trace_d_en.unwrap(),
            d: trace_d.unwrap(),
            f0_pred: trace_f0.unwrap(),
            n_pred: trace_n.unwrap(),
            t_en: trace_t_en.unwrap(),
        });

        Ok(SynthOutput {
            audio,
            pred_dur,
            trace,
        })
    }
}
