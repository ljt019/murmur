#![allow(clippy::too_many_arguments)]
//! Core Kokoro-82M GPU inference engine.
//!
//! Runs the complete StyleTTS2 + ISTFTNet forward pass on GPU in `[T, C]` row-major layout with
//! reusable disjoint scratch arenas and selectable FP32 / BF16 / INT8 W8A8 compute precision.

use crate::config::KokoroConfig;
use crate::gpu::ops::Conv1dGeom;
use crate::gpu::{
    self, BlasContext, DeviceBuf, DeviceView, DeviceViewMut, GemmInput, GpuInfo, Stream, bf16, ops,
};
use crate::weights::{
    AdaInFc, AdainResBlk1dWeights, BiLstmLayer, Conv1dLayer, ConvTranspose1dLayer, KokoroWeights,
    LinearLayer, MatrixData, MatrixWeight, QuantMode, ResBlock1Stage,
};
use anyhow::{Result, bail};
use std::path::Path;

const RSQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
/// Default preallocated frame capacity (`1200 * 600` samples = 30s/chunk; ~1 GiB total VRAM in INT8).
const DEFAULT_MAX_FRAMES: usize = 1_200;
const MIN_MAX_FRAMES: usize = 128;
/// Fixed per-buffer im2col slab cap (64 MiB); convs larger than this run in aligned row slabs.
const IM2COL_MAX_BYTES: usize = 64 * 1024 * 1024;
const ROW_SCALES_CAP: usize = 65_536;

/// Computes a safe max phonemes-per-chunk limit for the given preallocated `max_frames` and `speed`.
pub fn max_phonemes_for_speed(max_frames: usize, speed: f32) -> usize {
    (((max_frames as f32) / 2.5) * speed.min(1.0)).clamp(32.0, crate::config::MAX_PHONEMES as f32)
        as usize
}

fn scratch_bytes(max_frames: usize, quant: QuantMode) -> usize {
    let (f, n_frames) = (max_frames, 120 * max_frames + 1);
    let fixed = 512 * 7554 + 256 + 50_000 + 32 * 3270 + 2181;
    let frame = f.max(512) * 2048 + f * 33_073 + n_frames * 790;
    let extra = match quant {
        QuantMode::Fp32 => 0,
        QuantMode::Bf16 => IM2COL_MAX_BYTES,
        QuantMode::Int8 => IM2COL_MAX_BYTES + ROW_SCALES_CAP * 4,
    };
    (fixed + frame) * 4 + IM2COL_MAX_BYTES + extra
}

fn resolve_max_frames(
    quant: QuantMode,
    max_vram_mb: Option<usize>,
    used_before_scratch: usize,
    free_after_weights: usize,
) -> Result<usize> {
    let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
    let target = match max_vram_mb {
        Some(mb) => (mb.saturating_mul(1024 * 1024))
            .checked_sub(used_before_scratch)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "--max-vram-mb {mb} is too small for {} weights ({:.0} MiB)",
                    quant.name(),
                    mib(used_before_scratch)
                )
            })?,
        None => scratch_bytes(DEFAULT_MAX_FRAMES, quant).min((free_after_weights / 4) * 3),
    };
    let min_b = scratch_bytes(MIN_MAX_FRAMES, quant);
    if target < min_b {
        bail!(
            "VRAM budget leaves {:.0} MiB for scratch, need >= {:.0} MiB",
            mib(target),
            mib(min_b)
        );
    }
    let (mut lo, mut hi) = (MIN_MAX_FRAMES, 16_384usize);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if scratch_bytes(mid, quant) <= target {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Ok(lo)
}

#[derive(Debug, Clone)]
pub struct SynthOutput {
    pub audio: Vec<f32>,
    pub pred_dur: Vec<i32>,
    pub trace: Vec<(&'static str, Vec<f32>)>,
}

struct LayerScratch {
    im2col_f32: DeviceBuf<f32>,
    im2col_bf16: DeviceBuf<bf16>,
    im2col_i8: DeviceBuf<i8>,
    row_scales: DeviceBuf<f32>,
    partials: DeviceBuf<f32>, // 32 * 1090 * 3
    mean: DeviceBuf<f32>,     // 1090
    inv_std: DeviceBuf<f32>,  // 1090
    barrier: DeviceBuf<u32>,  // 1 (self-resetting cooperative grid barrier)
    ih_fwd: DeviceBuf<f32>,   // T * 1024
    ih_bwd: DeviceBuf<f32>,   // T * 1024
}

struct Scratch {
    layer: LayerScratch,
    col_f32: DeviceBuf<f32>,
    ids: DeviceBuf<i32>,
    pred_dur: DeviceBuf<i32>,
    frame_to_tok: DeviceBuf<i32>,
    style: DeviceBuf<f32>,         // 256: [0..128]=s_dec, [128..256]=s_style
    style_pred_gb: DeviceBuf<f32>, // batched predictor AdaIN gamma/beta projections
    style_dec_gb: DeviceBuf<f32>,  // batched decoder+generator AdaIN gamma/beta projections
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
    har: DeviceBuf<f32>,
    work0: DeviceBuf<f32>,
    work1: DeviceBuf<f32>,
    work2: DeviceBuf<f32>,
    work3: DeviceBuf<f32>,
    res_a: DeviceBuf<f32>,
    res_b: DeviceBuf<f32>,
    audio: DeviceBuf<f32>,
}

impl Scratch {
    fn new(
        stream: &Stream,
        max_frames: usize,
        quant: QuantMode,
        style_pred_len: usize,
        style_dec_len: usize,
    ) -> Result<Self> {
        let (f, f0, t_audio) = (max_frames, 2 * max_frames, 600 * max_frames);
        let n_frames = t_audio / 5 + 1;
        let work_need = (20 * f * 256).max(n_frames * 128).max(f * 2180);
        let lstm_t = f.max(512);
        let bf_n = if quant == QuantMode::Bf16 {
            IM2COL_MAX_BYTES / 2
        } else {
            1
        };
        let (i8_n, sc_n) = if quant == QuantMode::Int8 {
            (IM2COL_MAX_BYTES, ROW_SCALES_CAP)
        } else {
            (1, 1)
        };
        Ok(Self {
            layer: LayerScratch {
                im2col_f32: gpu::alloc(stream, IM2COL_MAX_BYTES / 4)?,
                im2col_bf16: gpu::alloc(stream, bf_n)?,
                im2col_i8: gpu::alloc(stream, i8_n)?,
                row_scales: gpu::alloc(stream, sc_n)?,
                partials: gpu::alloc(stream, 32 * 1090 * 3)?,
                mean: gpu::alloc(stream, 1090)?,
                inv_std: gpu::alloc(stream, 1090)?,
                barrier: gpu::alloc(stream, 1)?,
                ih_fwd: gpu::alloc(stream, lstm_t * 1024)?,
                ih_bwd: gpu::alloc(stream, lstm_t * 1024)?,
            },
            col_f32: gpu::alloc(stream, 30_720 * f)?,
            ids: gpu::alloc(stream, 512)?,
            pred_dur: gpu::alloc(stream, 512)?,
            frame_to_tok: gpu::alloc(stream, f)?,
            style: gpu::alloc(stream, 256)?,
            style_pred_gb: gpu::alloc(stream, style_pred_len)?,
            style_dec_gb: gpu::alloc(stream, style_dec_len)?,
            albert_x: gpu::alloc(stream, 512 * 768)?,
            albert_q: gpu::alloc(stream, 512 * 768)?,
            albert_k: gpu::alloc(stream, 512 * 768)?,
            albert_v: gpu::alloc(stream, 512 * 768)?,
            albert_attn: gpu::alloc(stream, 512 * 768)?,
            albert_tmp: gpu::alloc(stream, 512 * 2048)?,
            d_en: gpu::alloc(stream, 512 * 512)?,
            d_buf: gpu::alloc(stream, 512 * 640)?,
            t_en: gpu::alloc(stream, 512 * 512)?,
            asr: gpu::alloc(stream, f * 512)?,
            asr_res: gpu::alloc(stream, f * 64)?,
            en: gpu::alloc(stream, f * 640)?,
            shared: gpu::alloc(stream, f * 512)?,
            f0_pred: gpu::alloc(stream, f0)?,
            n_pred: gpu::alloc(stream, f0)?,
            f0_down: gpu::alloc(stream, f)?,
            n_down: gpu::alloc(stream, f)?,
            phase_low: gpu::alloc(stream, f0 * 9)?,
            har: gpu::alloc(stream, n_frames * 22)?,
            work0: gpu::alloc(stream, work_need)?,
            work1: gpu::alloc(stream, work_need)?,
            work2: gpu::alloc(stream, work_need)?,
            work3: gpu::alloc(stream, work_need)?,
            res_a: gpu::alloc(stream, work_need)?,
            res_b: gpu::alloc(stream, work_need)?,
            audio: gpu::alloc(stream, t_audio)?,
        })
    }
}

// -------------------------------------------------------------------------------------------------
// Disjoint low-level layer runners
// -------------------------------------------------------------------------------------------------

fn slab_rows(buf_len: usize, k_stride: usize, max_rows: usize) -> usize {
    let raw = (buf_len / k_stride).min(max_rows);
    if raw >= 64 { raw & !63 } else { raw.max(1) }
}

fn im2col_gemm_slabs<T: GemmInput>(
    st: &Stream,
    blas: &BlasContext,
    buf: &mut DeviceBuf<T>,
    x: DeviceView<'_, f32>,
    w: &DeviceBuf<T>,
    mut out: DeviceViewMut<'_, f32>,
    geom: Conv1dGeom,
    t_in: usize,
    t_out: usize,
    n_out: usize,
    k_in: usize,
) -> Result<()> {
    let step = slab_rows(buf.len(), k_in, t_out);
    for t0 in (0..t_out).step_by(step) {
        let rows = (t_out - t0).min(step);
        let n = rows * k_in;
        ops::im2col(
            st,
            x.slice(..),
            buf.slice_mut(..n),
            t_in,
            t0,
            rows,
            geom,
            k_in,
        )?;
        blas.gemm_nt(
            buf.slice(..n),
            w.as_view(),
            out.slice_mut(t0 * n_out..(t0 + rows) * n_out),
            rows,
            n_out,
            k_in,
        )?;
    }
    Ok(())
}

struct Ctx<'a> {
    stream: &'a Stream,
    blas: &'a BlasContext,
    s: &'a mut LayerScratch,
}

impl Ctx<'_> {
    /// Unified FP32 / BF16 / INT8 GEMM for both dense (`geom.is_pointwise()`) and Conv1d layers.
    fn gemm_run(
        &mut self,
        x: DeviceView<'_, f32>,
        geom: Conv1dGeom,
        weight: &MatrixWeight,
        mut bias: Option<DeviceView<'_, f32>>,
        mut res: Option<DeviceView<'_, f32>>,
        mut out: DeviceViewMut<'_, f32>,
        t_in: usize,
        act: i32,
    ) -> Result<usize> {
        let (st, blas) = (self.stream, self.blas);
        let t_out = geom.t_out(t_in);
        let (n_out, k_in) = (weight.out_features, weight.in_features);
        match &weight.data {
            MatrixData::Fp32(w) if geom.is_pointwise() => {
                blas.gemm_nt(x, w.as_view(), out.slice_mut(..), t_out, n_out, k_in)?;
            }
            MatrixData::Fp32(w) => im2col_gemm_slabs(
                st,
                blas,
                &mut self.s.im2col_f32,
                x,
                w,
                out.slice_mut(..),
                geom,
                t_in,
                t_out,
                n_out,
                k_in,
            )?,
            MatrixData::Bf16(w) => im2col_gemm_slabs(
                st,
                blas,
                &mut self.s.im2col_bf16,
                x,
                w,
                out.slice_mut(..),
                geom,
                t_in,
                t_out,
                n_out,
                k_in,
            )?,
            MatrixData::Int8 { q, scales, k_pad } => {
                if res.is_some() && act != 0 {
                    bail!("INT8 fused GEMM does not support both residual add and post-activation");
                }
                let step = slab_rows(self.s.im2col_i8.len(), *k_pad, self.s.row_scales.len());
                for t0 in (0..t_out).step_by(step) {
                    let rows = (t_out - t0).min(step);
                    let n = rows * *k_pad;
                    ops::im2col_quant_i8(
                        st,
                        x.slice(..),
                        self.s.im2col_i8.slice_mut(..n),
                        self.s.row_scales.slice_mut(..rows),
                        t_in,
                        t0,
                        rows,
                        geom,
                        *k_pad,
                    )?;
                    ops::gemm_w8a8_i8_f32(
                        st,
                        self.s.im2col_i8.slice(..n),
                        self.s.row_scales.slice(..rows),
                        q.as_view(),
                        scales.as_view(),
                        bias.as_ref().map(|b| b.slice(..)),
                        res.as_ref()
                            .map(|r| r.slice(t0 * n_out..(t0 + rows) * n_out)),
                        out.slice_mut(t0 * n_out..(t0 + rows) * n_out),
                        rows,
                        n_out,
                        *k_pad,
                    )?;
                }
                bias = None;
                res = None;
            }
        }
        if bias.is_some() || act != 0 {
            ops::add_bias_act(st, out.slice_mut(..), bias, t_out, n_out, act, 0.0)?;
        }
        if let Some(r) = res {
            ops::add_scaled(st, None, r, out, t_out * n_out, 1.0)?;
        }
        Ok(t_out)
    }

    fn linear_rows(
        &mut self,
        x: &DeviceBuf<f32>,
        layer: &LinearLayer,
        out: &mut DeviceBuf<f32>,
        m: usize,
        with_bias: bool,
        act: i32,
    ) -> Result<()> {
        let (k, n) = (layer.weight.in_features, layer.weight.out_features);
        self.gemm_run(
            x.slice(..m * k),
            Conv1dGeom::dense(k),
            &layer.weight,
            with_bias.then(|| layer.bias.as_view()),
            None,
            out.slice_mut(..m * n),
            m,
            act,
        )
        .map(drop)
    }

    fn conv1d_rows(
        &mut self,
        x: &DeviceBuf<f32>,
        layer: &Conv1dLayer,
        res: Option<DeviceView<'_, f32>>,
        out: &mut DeviceBuf<f32>,
        t_in: usize,
    ) -> Result<usize> {
        let n_out = layer.geom.t_out(t_in) * layer.weight.out_features;
        self.gemm_run(
            x.slice(..t_in * layer.geom.c_in),
            layer.geom,
            &layer.weight,
            layer.bias.as_ref().map(|b| b.as_view()),
            res,
            out.slice_mut(..n_out),
            t_in,
            0,
        )
    }

    fn conv_transpose1d_add(
        &mut self,
        col_f32: &mut DeviceBuf<f32>,
        x_and_out: &mut DeviceBuf<f32>,
        add_src: DeviceView<'_, f32>,
        layer: &ConvTranspose1dLayer,
        t_in: usize,
        reflect_left: bool,
    ) -> Result<usize> {
        let up_t = (t_in - 1) * layer.stride - 2 * layer.pad + layer.kernel;
        let t_out = up_t + usize::from(reflect_left);
        let n = t_in * layer.kernel * layer.c_out;
        // Step 1: GEMM x [t_in, c_in] @ w_col [kernel * c_out, c_in]^T -> col_f32 [t_in, kernel * c_out]
        self.gemm_run(
            x_and_out.slice(..t_in * layer.weight.in_features),
            Conv1dGeom::dense(layer.weight.in_features),
            &layer.weight,
            None,
            None,
            col_f32.slice_mut(..n),
            t_in,
            0,
        )?;
        // Step 2: output-stationary col2im + bias + add_src (+ optional fused ReflectionPad1d((1, 0)))
        ops::col2im_f32(
            self.stream,
            col_f32.slice(..n),
            Some(layer.bias.as_view()),
            Some(add_src),
            x_and_out.slice_mut(..t_out * layer.c_out),
            t_in,
            t_out,
            layer.c_out,
            layer.kernel,
            layer.stride,
            layer.pad,
            reflect_left,
        )?;
        Ok(t_out)
    }

    fn bilstm(
        &mut self,
        x: &DeviceBuf<f32>,
        layer: &BiLstmLayer,
        out: &mut DeviceBuf<f32>,
        seq_len: usize,
    ) -> Result<()> {
        let n = seq_len * 1024;
        for (w_ih, dst) in [
            (&layer.w_ih_fwd, &mut self.s.ih_fwd),
            (&layer.w_ih_bwd, &mut self.s.ih_bwd),
        ] {
            self.blas.gemm_nt(
                x.slice(..seq_len * layer.in_features),
                w_ih.as_view(),
                dst.slice_mut(..n),
                seq_len,
                1024,
                layer.in_features,
            )?;
        }
        ops::bilstm_h256(
            self.stream,
            self.s.ih_fwd.slice(..n),
            self.s.ih_bwd.slice(..n),
            layer.b_fwd.as_view(),
            layer.b_bwd.as_view(),
            layer.w_hh_fwd.as_view(),
            layer.w_hh_bwd.as_view(),
            out.slice_mut(..seq_len * 512),
            self.s.barrier.as_view_mut(),
            seq_len,
        )
    }

    /// AdaIN1d followed by Snake1D (when `alpha` is `Some`) or LeakyReLU(0.2) (when `None`).
    fn adain_norm_act(
        &mut self,
        x: DeviceView<'_, f32>,
        gb_bank: (&DeviceBuf<f32>, &DeviceBuf<f32>),
        fc: &AdaInFc,
        alpha: Option<DeviceView<'_, f32>>,
        out: DeviceViewMut<'_, f32>,
        t_len: usize,
    ) -> Result<()> {
        let ch = fc.channels;
        let range = fc.offset..fc.offset + ch * 2;
        ops::adain1d_act(
            self.stream,
            x,
            gb_bank.0.slice(range.clone()),
            Some(gb_bank.1.slice(range)),
            alpha,
            self.s.partials.as_view_mut(),
            self.s.mean.slice_mut(..ch),
            self.s.inv_std.slice_mut(..ch),
            out,
            t_len,
            ch,
        )
    }

    /// Runs `AdainResBlk1d`: input in `x` (`[t_in, dim_in]`), writes output to `out` (`[t_out, dim_out]`),
    /// using `tmp_a` and `tmp_b` as scratch.
    fn adain_resblk1d(
        &mut self,
        x: &DeviceBuf<f32>,
        gb_bank: (&DeviceBuf<f32>, &DeviceBuf<f32>),
        blk: &AdainResBlk1dWeights,
        tmp_a: &mut DeviceBuf<f32>,
        tmp_b: &mut DeviceBuf<f32>,
        out: &mut DeviceBuf<f32>,
        t_in: usize,
    ) -> Result<usize> {
        let upsample = blk.pool.is_some();
        let (dim_in, dim_out) = (blk.conv1.geom.c_in, blk.conv1.weight.out_features);
        let t_out = if upsample { 2 * t_in } else { t_in };
        let (n_in, n_out) = (t_in * dim_in, t_out * dim_out);
        let (x, mut out) = (x.slice(..n_in), out.slice_mut(..n_out));

        // Residual branch: norm1 + optional depthwise upsample pool -> tmp_b [t_out, dim_in],
        // avoiding any device-to-device copy when there is no pool.
        let norm1_dst = if upsample { &mut *tmp_a } else { &mut *tmp_b };
        self.adain_norm_act(
            x.slice(..),
            gb_bank,
            &blk.norm1,
            None,
            norm1_dst.slice_mut(..n_in),
            t_in,
        )?;
        if let Some((pw, pb)) = &blk.pool {
            ops::depthwise_conv_transpose1d_s2_k3(
                self.stream,
                tmp_a.slice(..n_in),
                pw.as_view(),
                Some(pb.as_view()),
                tmp_b.slice_mut(..t_out * dim_in),
                t_in,
                dim_in,
            )?;
        }
        // conv1 -> tmp_a, norm2 -> tmp_b, conv2 -> tmp_a [t_out, dim_out]
        self.conv1d_rows(tmp_b, &blk.conv1, None, tmp_a, t_out)?;
        self.adain_norm_act(
            tmp_a.slice(..n_out),
            gb_bank,
            &blk.norm2,
            None,
            tmp_b.slice_mut(..n_out),
            t_out,
        )?;
        self.conv1d_rows(tmp_b, &blk.conv2, None, tmp_a, t_out)?;

        // Shortcut branch -> out [t_out, dim_out]
        let sc = if upsample {
            ops::nearest_upsample2x(
                self.stream,
                x,
                tmp_b.slice_mut(..t_out * dim_in),
                t_in,
                dim_in,
            )?;
            tmp_b.slice(..t_out * dim_in)
        } else {
            x
        };
        if let Some(c1x1) = &blk.conv1x1 {
            self.gemm_run(
                sc,
                c1x1.geom,
                &c1x1.weight,
                None,
                None,
                out.slice_mut(..),
                t_out,
                0,
            )?;
            ops::add_scaled(self.stream, None, tmp_a.slice(..n_out), out, n_out, RSQRT2)?;
        } else {
            ops::add_scaled(
                self.stream,
                Some(tmp_a.slice(..n_out)),
                sc,
                out,
                n_out,
                RSQRT2,
            )?;
        }
        Ok(t_out)
    }

    fn adain_resblock1_stage(
        &mut self,
        stage: &ResBlock1Stage,
        gb_bank: (&DeviceBuf<f32>, &DeviceBuf<f32>),
        src: DeviceView<'_, f32>,
        tmp_a: &mut DeviceBuf<f32>,
        dst: &mut DeviceBuf<f32>,
        t_len: usize,
    ) -> Result<()> {
        let n = t_len * stage.adain1.channels;
        self.adain_norm_act(
            src.slice(..),
            gb_bank,
            &stage.adain1,
            Some(stage.alpha1.as_view()),
            tmp_a.slice_mut(..n),
            t_len,
        )?;
        self.conv1d_rows(tmp_a, &stage.conv1, None, dst, t_len)?;
        self.adain_norm_act(
            dst.slice(..n),
            gb_bank,
            &stage.adain2,
            Some(stage.alpha2.as_view()),
            tmp_a.slice_mut(..n),
            t_len,
        )?;
        self.conv1d_rows(tmp_a, &stage.conv2, Some(src), dst, t_len)?;
        Ok(())
    }

    /// Runs `AdaINResBlock1`: reads `src` (`[t_len, channels]`), writes output to `out` (`[t_len, channels]`),
    /// using `tmp_a` and `tmp_b` as scratch with zero intermediate buffer copies.
    fn adain_resblock1(
        &mut self,
        src: DeviceView<'_, f32>,
        out: &mut DeviceBuf<f32>,
        gb_bank: (&DeviceBuf<f32>, &DeviceBuf<f32>),
        stages: &[ResBlock1Stage; 3],
        tmp_a: &mut DeviceBuf<f32>,
        tmp_b: &mut DeviceBuf<f32>,
        t_len: usize,
    ) -> Result<()> {
        let n = t_len * stages[0].adain1.channels;
        self.adain_resblock1_stage(&stages[0], gb_bank, src, tmp_a, out, t_len)?;
        self.adain_resblock1_stage(&stages[1], gb_bank, out.slice(..n), tmp_a, tmp_b, t_len)?;
        self.adain_resblock1_stage(&stages[2], gb_bank, tmp_b.slice(..n), tmp_a, out, t_len)
    }
}

// -------------------------------------------------------------------------------------------------
// Public KokoroEngine
// -------------------------------------------------------------------------------------------------

pub struct KokoroEngine {
    pub gpu_info: GpuInfo,
    pub config: KokoroConfig,
    pub weights: KokoroWeights,
    pub max_frames: usize,
    blas: BlasContext,
    stream: Stream,
    scratch: Scratch,
    seed_counter: u32,
}

impl KokoroEngine {
    pub fn load(
        model_dir: &Path,
        device_id: i32,
        quant: QuantMode,
        max_vram_mb: Option<usize>,
    ) -> Result<Self> {
        let gpu_info = gpu::init_device(device_id)?;
        tracing::info!(
            "Initialized GPU {} ({} SMs)",
            gpu_info.arch,
            gpu_info.sm_count
        );
        let free_init = gpu::mem_info().map(|(f, _)| f).unwrap_or(usize::MAX);
        gpu::launch::preload_module()?;
        let stream = gpu::new_stream()?;
        let blas = BlasContext::new(&stream)?;
        let config = KokoroConfig::load(&model_dir.join("config.json"))?;
        if config.plbert.max_position_embeddings > 512 {
            bail!(
                "unsupported max_position_embeddings {} (engine scratch is sized for <= 512)",
                config.plbert.max_position_embeddings
            );
        }
        let weights = KokoroWeights::load(&stream, model_dir, quant)?;
        let free_after_w = gpu::mem_info().map(|(f, _)| f).unwrap_or(usize::MAX);
        let used_before_scratch = free_init.saturating_sub(free_after_w);
        let max_frames = resolve_max_frames(quant, max_vram_mb, used_before_scratch, free_after_w)?;
        let scratch = Scratch::new(
            &stream,
            max_frames,
            quant,
            weights.style_pred.bias.len(),
            weights.style_dec.bias.len(),
        )?;
        let scratch_mib = scratch_bytes(max_frames, quant) as f64 / (1024.0 * 1024.0);
        tracing::info!(
            "Preallocated fixed scratch for max_frames={max_frames} ({:.1}s/chunk) in {scratch_mib:.1} MiB VRAM (zero runtime GPU allocs)",
            max_frames as f64 / 40.0,
        );
        Ok(Self {
            gpu_info,
            config,
            weights,
            max_frames,
            stream,
            blas,
            scratch,
            seed_counter: 1,
        })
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
        if seq_len <= 2 {
            return Ok(SynthOutput {
                audio: Vec::new(),
                pred_dur: vec![1; seq_len],
                trace: Vec::new(),
            });
        }

        let stream = &self.stream;
        let blas = &self.blas;
        let w = &self.weights;
        let s = &mut self.scratch;
        let mut cx = Ctx {
            stream,
            blas,
            s: &mut s.layer,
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
        let mut trace = Vec::new();
        let mut snap = |name: &'static str, v: DeviceView<'_, f32>| -> Result<()> {
            if capture_trace {
                trace.push((name, gpu::download(stream, v)?));
            }
            Ok(())
        };

        gpu::write(stream, &ids, s.ids.slice_mut(..seq_len))?;
        gpu::write(stream, ref_s, s.style.as_view_mut())?;
        // Batch all 73 AdaIN style FC projections into 2 upfront GEMMs (predictor + decoder/generator).
        for (range, layer, dst) in [
            (128..256, &w.style_pred, &mut s.style_pred_gb),
            (0..128, &w.style_dec, &mut s.style_dec_gb),
        ] {
            cx.gemm_run(
                s.style.slice(range),
                Conv1dGeom::dense(128),
                &layer.weight,
                None,
                None,
                dst.as_view_mut(),
                1,
                0,
            )?;
        }
        let pred_gb = (&s.style_pred_gb, &w.style_pred.bias);
        let dec_gb = (&s.style_dec_gb, &w.style_dec.bias);

        // -----------------------------------------------------------------------------------------
        // Stage A: CustomAlbert (PLBERT) -> bert_dur [L, 768] -> d_en [L, 512]
        // -----------------------------------------------------------------------------------------
        let (bert, pred, te, gen_w) =
            (&w.bert, &w.predictor, &w.text_encoder, &w.decoder.generator);
        ops::albert_embed_norm(
            stream,
            s.ids.slice(..seq_len),
            bert.word_emb.as_view(),
            bert.pos_emb.as_view(),
            bert.type_emb0.as_view(),
            bert.emb_ln_w.as_view(),
            bert.emb_ln_b.as_view(),
            s.albert_tmp.slice_mut(..seq_len * 128),
            seq_len,
            1e-12,
        )?;
        cx.linear_rows(
            &s.albert_tmp,
            &bert.map_in,
            &mut s.albert_x,
            seq_len,
            true,
            0,
        )?;

        for _ in 0..12 {
            for (proj, dst) in [
                (&bert.q_proj, &mut s.albert_q),
                (&bert.k_proj, &mut s.albert_k),
                (&bert.v_proj, &mut s.albert_v),
            ] {
                cx.linear_rows(&s.albert_x, proj, dst, seq_len, false, 0)?;
            }
            ops::albert_mha(
                stream,
                s.albert_q.slice(..seq_len * 768),
                s.albert_k.slice(..seq_len * 768),
                s.albert_v.slice(..seq_len * 768),
                bert.q_proj.bias.as_view(),
                bert.k_proj.bias.as_view(),
                bert.v_proj.bias.as_view(),
                s.albert_attn.slice_mut(..seq_len * 768),
                seq_len,
            )?;
            cx.linear_rows(
                &s.albert_attn,
                &bert.o_proj,
                &mut s.albert_tmp,
                seq_len,
                false,
                0,
            )?;
            ops::layernorm(
                stream,
                s.albert_tmp.slice(..seq_len * 768),
                Some(bert.o_proj.bias.as_view()),
                bert.attn_ln_w.as_view(),
                bert.attn_ln_b.as_view(),
                s.albert_x.slice_mut(..seq_len * 768),
                seq_len,
                768,
                1e-12,
                0.0,
                true,
            )?;
            cx.linear_rows(&s.albert_x, &bert.ffn, &mut s.albert_tmp, seq_len, true, 1)?;
            cx.linear_rows(
                &s.albert_tmp,
                &bert.ffn_out,
                &mut s.albert_attn,
                seq_len,
                false,
                0,
            )?;
            ops::layernorm(
                stream,
                s.albert_attn.slice(..seq_len * 768),
                Some(bert.ffn_out.bias.as_view()),
                bert.full_ln_w.as_view(),
                bert.full_ln_b.as_view(),
                s.albert_x.slice_mut(..seq_len * 768),
                seq_len,
                768,
                1e-12,
                0.0,
                true,
            )?;
        }
        mark("albert")?;

        snap("bert_dur", s.albert_x.slice(..seq_len * 768))?;

        cx.linear_rows(&s.albert_x, &w.bert_encoder, &mut s.d_en, seq_len, true, 0)?;
        snap("d_en", s.d_en.slice(..seq_len * 512))?;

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
            cx.bilstm(&s.d_buf, &pred.dur_lstms[i], &mut s.albert_tmp, seq_len)?;
            let fc = &pred.dur_norms[i];
            let range = fc.offset..fc.offset + fc.channels * 2;
            ops::ada_layernorm_concat_style(
                stream,
                s.albert_tmp.slice(..seq_len * 512),
                pred_gb.0.slice(range.clone()),
                Some(pred_gb.1.slice(range)),
                s.style.slice(128..256),
                s.d_buf.slice_mut(..seq_len * 640),
                seq_len,
                512,
                128,
                1e-5,
            )?;
        }

        snap("d", s.d_buf.slice(..seq_len * 640))?;

        cx.bilstm(&s.d_buf, &pred.lstm, &mut s.albert_tmp, seq_len)?;
        cx.linear_rows(
            &s.albert_tmp,
            &pred.duration_proj,
            &mut s.albert_attn,
            seq_len,
            true,
            0,
        )?;
        let dur_bins = pred.duration_proj.weight.out_features;
        ops::sigmoid_sum_dur(
            stream,
            s.albert_attn.slice(..seq_len * dur_bins),
            s.pred_dur.slice_mut(..seq_len),
            seq_len,
            dur_bins,
            speed,
        )?;

        let pred_dur = gpu::download(stream, s.pred_dur.slice(..seq_len))?;
        let frame_to_tok: Vec<i32> = pred_dur
            .iter()
            .enumerate()
            .flat_map(|(tok_idx, &dur)| std::iter::repeat_n(tok_idx as i32, dur.max(1) as usize))
            .collect();
        let frames = frame_to_tok.len();
        if frames > self.max_frames {
            bail!(
                "predicted duration ({frames} frames) exceeds preallocated capacity ({} frames; raise --max-vram-mb or shorten input)",
                self.max_frames
            );
        }

        let f0_len = 2 * frames;
        let t_audio = f0_len * 300;
        let n_frames = t_audio / 5 + 1; // 120*F + 1

        gpu::write(stream, &frame_to_tok, s.frame_to_tok.slice_mut(..frames))?;
        mark("dur_enc")?;

        // -----------------------------------------------------------------------------------------
        // Stage C: Alignment (`en`) + ProsodyPredictor.F0Ntrain -> F0_pred, N_pred [2F]
        // -----------------------------------------------------------------------------------------
        ops::gather_rows(
            stream,
            s.d_buf.slice(..seq_len * 640),
            s.frame_to_tok.slice(..frames),
            s.en.slice_mut(..frames * 640),
            frames,
            640,
        )?;
        cx.bilstm(&s.en, &pred.shared, &mut s.shared, frames)?;

        // F0 and N branches (identical 3x AdainResBlk1d + 256->1 projection)
        for (blocks, proj, pred_out) in [
            (&pred.f0_blocks, &pred.f0_proj, &mut s.f0_pred),
            (&pred.n_blocks, &pred.n_proj, &mut s.n_pred),
        ] {
            let mut t = frames;
            for (i, blk) in blocks.iter().enumerate() {
                // Ping-pong shared -> work0 -> work1 -> work0 (block 1 upsamples 2x).
                let (src, dst) = match i {
                    0 => (&s.shared, &mut s.work0),
                    1 => (&s.work0, &mut s.work1),
                    _ => (&s.work1, &mut s.work0),
                };
                t = cx.adain_resblk1d(src, pred_gb, blk, &mut s.work2, &mut s.work3, dst, t)?;
            }
            cx.linear_rows(&s.work0, proj, pred_out, t, true, 0)?;
        }

        snap("F0_pred", s.f0_pred.slice(..f0_len))?;
        snap("N_pred", s.n_pred.slice(..f0_len))?;
        mark("f0n_pred")?;

        // -----------------------------------------------------------------------------------------
        // Stage D: TextEncoder -> t_en [L, 512] -> asr [F, 512]
        // -----------------------------------------------------------------------------------------
        ops::gather_rows(
            stream,
            te.embedding.as_view(),
            s.ids.slice(..seq_len),
            s.t_en.slice_mut(..seq_len * 512),
            seq_len,
            512,
        )?;
        for i in 0..3 {
            cx.conv1d_rows(&s.t_en, &te.cnn_conv[i], None, &mut s.work0, seq_len)?;
            ops::layernorm(
                stream,
                s.work0.slice(..seq_len * 512),
                Some(te.cnn_bias[i].as_view()),
                te.cnn_ln_gamma[i].as_view(),
                te.cnn_ln_beta[i].as_view(),
                s.t_en.slice_mut(..seq_len * 512),
                seq_len,
                512,
                1e-5,
                0.2,
                false,
            )?;
        }
        cx.bilstm(&s.t_en, &te.lstm, &mut s.work0, seq_len)?;
        snap("t_en", s.work0.slice(..seq_len * 512))?;
        ops::gather_rows(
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
        for (src, (cw, cb), dst) in [
            (&s.f0_pred, &w.decoder.f0_conv, &mut s.f0_down),
            (&s.n_pred, &w.decoder.n_conv, &mut s.n_down),
        ] {
            ops::conv1d_1ch_k3s2(
                stream,
                src.slice(..f0_len),
                cw.as_view(),
                cb.as_view(),
                dst.slice_mut(..frames),
                f0_len,
                frames,
            )?;
        }
        cx.conv1d_rows(&s.asr, &w.decoder.asr_res, None, &mut s.asr_res, frames)?;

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
            &s.work0,
            dec_gb,
            &w.decoder.encode,
            &mut s.work2,
            &mut s.work3,
            &mut s.work1,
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
            cx.adain_resblk1d(
                &s.work0,
                dec_gb,
                blk,
                &mut s.work2,
                &mut s.work3,
                &mut s.work1,
                frames,
            )?;
        }

        // Generator: SineGen + forward STFT (reuses `s.audio` as temporary `har_source`)
        let seed = if deterministic {
            42
        } else {
            self.seed_counter = self.seed_counter.wrapping_add(1).max(1);
            self.seed_counter as i32
        };
        ops::sinegen_and_stft(
            stream,
            s.f0_pred.slice(..f0_len),
            gen_w.m_source_w.as_view(),
            gen_w.m_source_b.as_view(),
            s.phase_low.slice_mut(..f0_len * 9),
            s.audio.slice_mut(..t_audio),
            s.har.slice_mut(..n_frames * 22),
            f0_len,
            seed,
        )?;
        mark("dec+sine+stft")?;

        let mut cur_t = f0_len;
        // Zero-copy handoff from decoder (`work1`) into generator (`work0`), then stage-0 LeakyReLU(0.1).
        std::mem::swap(&mut s.work0, &mut s.work1);
        ops::add_bias_act(
            stream,
            s.work0.slice_mut(..cur_t * 512),
            None,
            cur_t,
            512,
            2,
            0.1,
        )?;

        for stage in 0..2 {
            // x_source = noise_convs[stage](har) -> work1 -> noise_res[stage] -> res_a (zero copies!)
            let nc = &gen_w.noise_convs[stage];
            let next_c = nc.weight.out_features;
            let src_t = cx.conv1d_rows(&s.har, nc, None, &mut s.work1, n_frames)?;
            cx.adain_resblock1(
                s.work1.slice(..src_t * next_c),
                &mut s.res_a,
                dec_gb,
                &gen_w.noise_res[stage],
                &mut s.work2,
                &mut s.work3,
                src_t,
            )?;

            // x_up = ups[stage](work0) + res_a -> work0 (stage 1 fuses ReflectionPad1d((1, 0)))
            let stage_t = cx.conv_transpose1d_add(
                &mut s.col_f32,
                &mut s.work0,
                s.res_a.slice(..src_t * next_c),
                &gen_w.ups[stage],
                cur_t,
                stage == 1,
            )?;
            debug_assert_eq!(stage_t, src_t);
            let stage_n = stage_t * next_c;

            // 3 parallel resblocks reading work0 directly -> res_a, res_b, work1 (ZERO copies!)
            let rb_base = stage * 3;
            for (i, dst) in [&mut s.res_a, &mut s.res_b, &mut s.work1]
                .into_iter()
                .enumerate()
            {
                cx.adain_resblock1(
                    s.work0.slice(..stage_n),
                    dst,
                    dec_gb,
                    &gen_w.resblocks[rb_base + i],
                    &mut s.work2,
                    &mut s.work3,
                    stage_t,
                )?;
            }
            // Fuse next stage's LeakyReLU(0.1) (stage 0) or post LeakyReLU(0.01) (stage 1) into add3_div3.
            ops::add3_div3(
                stream,
                s.res_a.slice(..stage_n),
                s.res_b.slice(..stage_n),
                s.work1.slice(..stage_n),
                s.work0.slice_mut(..stage_n),
                stage_n,
                if stage == 0 { 0.1 } else { 0.01 },
            )?;

            cur_t = stage_t;
            mark(if stage == 0 { "gen_s0" } else { "gen_s1" })?;
        }

        // Post: conv_post(128 -> 22, k=7, p=3) -> iSTFT (LeakyReLU(0.01) fused above)
        cx.conv1d_rows(&s.work0, &gen_w.conv_post, None, &mut s.work1, cur_t)?;

        ops::istft_inverse(
            stream,
            s.work1.slice_mut(..cur_t * 22),
            s.audio.slice_mut(..t_audio),
            cur_t,
        )?;

        let audio = gpu::download(stream, s.audio.slice(..t_audio))?;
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

        Ok(SynthOutput {
            audio,
            pred_dur,
            trace,
        })
    }
}
