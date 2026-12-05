//! Kokoro-82M GPU weight loading, `weight_norm` folding, layout packing, and FP32/BF16/INT8
//! quantization.

use crate::gpu::{self, DeviceBuf, Stream, bf16};
use crate::pt::{PtTensor, load_kokoro_checkpoint};
use anyhow::{Context, Result, anyhow, bail};
use clap::ValueEnum;
use std::collections::HashMap;
use std::path::Path;
use tracing::info;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum QuantMode {
    Fp32,
    Bf16,
    Int8,
}

impl QuantMode {
    pub fn name(self) -> &'static str {
        match self {
            QuantMode::Fp32 => "fp32",
            QuantMode::Bf16 => "bf16",
            QuantMode::Int8 => "int8",
        }
    }
}

/// Matrix weight `[out_features, k_pad]` stored in FP32, BF16, or symmetric per-row INT8.
pub enum MatrixWeight {
    Fp32 {
        w: DeviceBuf<f32>,
        out_features: usize,
        in_features: usize,
    },
    Bf16 {
        w: DeviceBuf<bf16>,
        out_features: usize,
        in_features: usize,
    },
    Int8 {
        q: DeviceBuf<i8>,
        scales: DeviceBuf<f32>,
        out_features: usize,
        in_features: usize,
        k_pad: usize,
    },
}

impl MatrixWeight {
    pub fn vram_bytes(&self) -> usize {
        match self {
            MatrixWeight::Fp32 { w, .. } => w.num_bytes(),
            MatrixWeight::Bf16 { w, .. } => w.num_bytes(),
            MatrixWeight::Int8 { q, scales, .. } => q.num_bytes() + scales.num_bytes(),
        }
    }

    #[allow(dead_code)]
    pub fn k_pad(&self) -> usize {
        match self {
            MatrixWeight::Fp32 { in_features, .. } | MatrixWeight::Bf16 { in_features, .. } => {
                *in_features
            }
            MatrixWeight::Int8 { k_pad, .. } => *k_pad,
        }
    }
}

pub struct LinearLayer {
    pub weight: MatrixWeight,
    pub bias: Option<DeviceBuf<f32>>,
}

pub struct Conv1dLayer {
    pub weight: MatrixWeight, // [c_out, k_pad] where inner col is kk * c_in + ci
    pub bias: Option<DeviceBuf<f32>>,
    pub c_in: usize,
    pub c_out: usize,
    pub kernel: usize,
    pub stride: usize,
    pub pad: usize,
    pub dil: usize,
}

#[allow(dead_code)]
pub struct ConvTranspose1dLayer {
    pub weight: MatrixWeight, // [kernel * c_out, c_in] where row is kk * c_out + co
    pub bias: Option<DeviceBuf<f32>>,
    pub c_in: usize,
    pub c_out: usize,
    pub kernel: usize,
    pub stride: usize,
    pub pad: usize,
}

pub struct BiLstmLayer {
    pub w_ih_fwd: DeviceBuf<f32>, // [1024, in_dim]
    pub w_ih_bwd: DeviceBuf<f32>, // [1024, in_dim]
    pub bias_fwd: DeviceBuf<f32>, // [1024] = bias_ih + bias_hh
    pub bias_bwd: DeviceBuf<f32>, // [1024] = bias_ih_rev + bias_hh_rev
    pub w_hh_fwd: DeviceBuf<f32>, // [1024, 256]
    pub w_hh_bwd: DeviceBuf<f32>, // [1024, 256]
    pub in_dim: usize,
}

pub struct AdaInFc {
    pub weight: DeviceBuf<f32>, // [2*C, 128]
    pub bias: DeviceBuf<f32>,   // [2*C]
    pub channels: usize,
}

pub struct AdainResBlk1dWeights {
    pub conv1: Conv1dLayer,
    pub conv2: Conv1dLayer,
    pub norm1: AdaInFc,
    pub norm2: AdaInFc,
    pub conv1x1: Option<Conv1dLayer>,
    pub pool: Option<(DeviceBuf<f32>, DeviceBuf<f32>)>, // ([C, 3], [C])
    pub upsample: bool,
    pub dim_in: usize,
    pub dim_out: usize,
}

pub struct AdaInResBlock1Weights {
    pub convs1: [Conv1dLayer; 3],
    pub convs2: [Conv1dLayer; 3],
    pub adain1: [AdaInFc; 3],
    pub adain2: [AdaInFc; 3],
    pub alpha1: [DeviceBuf<f32>; 3],
    pub alpha2: [DeviceBuf<f32>; 3],
    pub channels: usize,
}

pub struct AlbertWeights {
    pub word_emb: DeviceBuf<f32>,  // [178, 128]
    pub pos_emb: DeviceBuf<f32>,   // [512, 128]
    pub type_emb0: DeviceBuf<f32>, // [128]
    pub emb_ln_w: DeviceBuf<f32>,  // [128]
    pub emb_ln_b: DeviceBuf<f32>,  // [128]
    pub map_in: LinearLayer,       // 128 -> 768
    pub q_proj: LinearLayer,       // 768 -> 768
    pub k_proj: LinearLayer,       // 768 -> 768
    pub v_proj: LinearLayer,       // 768 -> 768
    pub o_proj: LinearLayer,       // 768 -> 768
    pub attn_ln_w: DeviceBuf<f32>, // [768]
    pub attn_ln_b: DeviceBuf<f32>, // [768]
    pub ffn: LinearLayer,          // 768 -> 2048
    pub ffn_out: LinearLayer,      // 2048 -> 768
    pub full_ln_w: DeviceBuf<f32>, // [768]
    pub full_ln_b: DeviceBuf<f32>, // [768]
    pub num_layers: usize,
}

pub struct TextEncoderWeights {
    pub embedding: DeviceBuf<f32>, // [178, 512]
    pub cnn_conv: [Conv1dLayer; 3],
    pub cnn_ln_gamma: [DeviceBuf<f32>; 3],
    pub cnn_ln_beta: [DeviceBuf<f32>; 3],
    pub lstm: BiLstmLayer,
}

pub struct PredictorWeights {
    pub dur_lstms: [BiLstmLayer; 3],
    pub dur_norms: [AdaInFc; 3],
    pub lstm: BiLstmLayer,
    pub duration_proj: LinearLayer, // 512 -> 50 (kept FP32)
    pub shared: BiLstmLayer,
    pub f0_blocks: [AdainResBlk1dWeights; 3],
    pub n_blocks: [AdainResBlk1dWeights; 3],
    pub f0_proj_w: DeviceBuf<f32>, // [1, 256]
    pub f0_proj_b: DeviceBuf<f32>, // [1]
    pub n_proj_w: DeviceBuf<f32>,  // [1, 256]
    pub n_proj_b: DeviceBuf<f32>,  // [1]
}

pub struct GeneratorWeights {
    pub m_source_w: DeviceBuf<f32>, // [9]
    pub m_source_b: DeviceBuf<f32>, // [1]
    pub ups: [ConvTranspose1dLayer; 2],
    pub noise_convs: [Conv1dLayer; 2], // kept FP32 (tiny input 22 ch)
    pub noise_res: [AdaInResBlock1Weights; 2],
    pub resblocks: [AdaInResBlock1Weights; 6],
    pub conv_post_w: DeviceBuf<f32>, // [22, 7*128] packed for direct conv1d
    pub conv_post_b: DeviceBuf<f32>, // [22]
}

pub struct DecoderWeights {
    pub encode: AdainResBlk1dWeights,
    pub decode: [AdainResBlk1dWeights; 4],
    pub f0_conv_w: DeviceBuf<f32>, // [1, 3]
    pub f0_conv_b: DeviceBuf<f32>, // [1]
    pub n_conv_w: DeviceBuf<f32>,  // [1, 3]
    pub n_conv_b: DeviceBuf<f32>,  // [1]
    pub asr_res_w: DeviceBuf<f32>, // [64, 512]
    pub asr_res_b: DeviceBuf<f32>, // [64]
    pub generator: GeneratorWeights,
}

#[allow(dead_code)]
pub struct KokoroWeights {
    pub quant: QuantMode,
    pub bert: AlbertWeights,
    pub bert_encoder: LinearLayer, // 768 -> 512
    pub text_encoder: TextEncoderWeights,
    pub predictor: PredictorWeights,
    pub decoder: DecoderWeights,
    pub vram_bytes: usize,
}

fn get_t<'a>(map: &'a HashMap<String, PtTensor>, key: &str) -> Result<&'a PtTensor> {
    map.get(key)
        .ok_or_else(|| anyhow!("missing checkpoint tensor {key}"))
}

/// Folds legacy PyTorch `weight_norm` (`weight_g` `[D0, 1, 1]`, `weight_v` `[D0, D1, D2]`):
/// `W[d0, d1, d2] = g[d0] * v[d0, d1, d2] / ||v[d0, :, :]||_2`.
fn fold_weight_norm(g: &PtTensor, v: &PtTensor) -> Result<Vec<f32>> {
    let d0 = v.shape[0];
    if g.data.len() != d0 {
        bail!(
            "weight_norm mismatch: g len {} != v.shape[0] {d0}",
            g.data.len()
        );
    }
    let row_len = v.data.len() / d0;
    let mut out = vec![0.0f32; v.data.len()];
    for o in 0..d0 {
        let src = &v.data[o * row_len..(o + 1) * row_len];
        let dst = &mut out[o * row_len..(o + 1) * row_len];
        let sq_sum: f64 = src.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let norm = sq_sum.sqrt().max(1e-12) as f32;
        let scale = g.data[o] / norm;
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s * scale;
        }
    }
    Ok(out)
}

fn round_up(x: usize, align: usize) -> usize {
    x.div_ceil(align) * align
}

/// Uploads a `[out_features, in_features]` matrix in the requested `QuantMode`.
/// In `Int8` mode, pads `in_features` up to a multiple of 64 with zeros so our Tensor-Core
/// W8A8 GEMM works on every layer (including `514*3` and `1090*3`).
fn upload_matrix(
    stream: &Stream,
    data: &[f32],
    out_features: usize,
    in_features: usize,
    quant: QuantMode,
) -> Result<MatrixWeight> {
    assert_eq!(data.len(), out_features * in_features);
    match quant {
        QuantMode::Fp32 => Ok(MatrixWeight::Fp32 {
            w: gpu::upload(stream, data)?,
            out_features,
            in_features,
        }),
        QuantMode::Bf16 => {
            let bf: Vec<bf16> = data.iter().map(|&v| bf16::from_f32(v)).collect();
            Ok(MatrixWeight::Bf16 {
                w: gpu::upload(stream, &bf)?,
                out_features,
                in_features,
            })
        }
        QuantMode::Int8 => {
            let k_pad = round_up(in_features, 64);
            let mut q = vec![0i8; out_features * k_pad];
            let mut scales = vec![0.0f32; out_features];
            for o in 0..out_features {
                let row = &data[o * in_features..(o + 1) * in_features];
                let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                scales[o] = scale;
                let dst = &mut q[o * k_pad..o * k_pad + in_features];
                for (d, &s) in dst.iter_mut().zip(row.iter()) {
                    *d = (s * inv).clamp(-127.0, 127.0).round_ties_even() as i8;
                }
            }
            Ok(MatrixWeight::Int8 {
                q: gpu::upload(stream, &q)?,
                scales: gpu::upload(stream, &scales)?,
                out_features,
                in_features,
                k_pad,
            })
        }
    }
}

/// Transposes `[c_out, c_in, kernel]` -> `[c_out, kernel * c_in]` (inner index `kk * c_in + ci`)
/// to match our `[T, C]` `im2col` column layout.
fn pack_conv1d_weight(w: &[f32], c_out: usize, c_in: usize, kernel: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; c_out * kernel * c_in];
    for co in 0..c_out {
        for ci in 0..c_in {
            for kk in 0..kernel {
                out[(co * kernel + kk) * c_in + ci] = w[(co * c_in + ci) * kernel + kk];
            }
        }
    }
    out
}

/// Transposes `ConvTranspose1d` `[c_in, c_out, kernel]` -> `[kernel * c_out, c_in]`
/// (row `kk * c_out + co`, col `ci`) for `GEMM(x: [T_in, c_in], w^T)` + `col2im`.
fn pack_conv_transpose1d_weight(w: &[f32], c_in: usize, c_out: usize, kernel: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; kernel * c_out * c_in];
    for ci in 0..c_in {
        for co in 0..c_out {
            for kk in 0..kernel {
                out[(kk * c_out + co) * c_in + ci] = w[(ci * c_out + co) * kernel + kk];
            }
        }
    }
    out
}

fn load_linear(
    stream: &Stream,
    map: &HashMap<String, PtTensor>,
    prefix: &str,
    quant: QuantMode,
    has_bias: bool,
) -> Result<LinearLayer> {
    let w = get_t(map, &format!("{prefix}.weight"))?;
    let (out_f, in_f) = (w.shape[0], w.shape[1]);
    let bias = if has_bias {
        Some(gpu::upload(
            stream,
            &get_t(map, &format!("{prefix}.bias"))?.data,
        )?)
    } else {
        None
    };
    Ok(LinearLayer {
        weight: upload_matrix(stream, &w.data, out_f, in_f, quant)?,
        bias,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_wn_conv1d(
    stream: &Stream,
    map: &HashMap<String, PtTensor>,
    prefix: &str,
    stride: usize,
    pad: usize,
    dil: usize,
    quant: QuantMode,
    has_bias: bool,
) -> Result<Conv1dLayer> {
    let g = get_t(map, &format!("{prefix}.weight_g"))?;
    let v = get_t(map, &format!("{prefix}.weight_v"))?;
    let (c_out, c_in, kernel) = (v.shape[0], v.shape[1], v.shape[2]);
    let folded = fold_weight_norm(g, v)?;
    let packed = pack_conv1d_weight(&folded, c_out, c_in, kernel);
    let bias = if has_bias {
        Some(gpu::upload(
            stream,
            &get_t(map, &format!("{prefix}.bias"))?.data,
        )?)
    } else {
        None
    };
    Ok(Conv1dLayer {
        weight: upload_matrix(stream, &packed, c_out, kernel * c_in, quant)?,
        bias,
        c_in,
        c_out,
        kernel,
        stride,
        pad,
        dil,
    })
}

fn load_plain_conv1d(
    stream: &Stream,
    map: &HashMap<String, PtTensor>,
    prefix: &str,
    stride: usize,
    pad: usize,
    dil: usize,
    quant: QuantMode,
) -> Result<Conv1dLayer> {
    let w = get_t(map, &format!("{prefix}.weight"))?;
    let (c_out, c_in, kernel) = (w.shape[0], w.shape[1], w.shape[2]);
    let packed = pack_conv1d_weight(&w.data, c_out, c_in, kernel);
    let bias = Some(gpu::upload(
        stream,
        &get_t(map, &format!("{prefix}.bias"))?.data,
    )?);
    Ok(Conv1dLayer {
        weight: upload_matrix(stream, &packed, c_out, kernel * c_in, quant)?,
        bias,
        c_in,
        c_out,
        kernel,
        stride,
        pad,
        dil,
    })
}

fn load_wn_conv_transpose1d(
    stream: &Stream,
    map: &HashMap<String, PtTensor>,
    prefix: &str,
    stride: usize,
    pad: usize,
    quant: QuantMode,
) -> Result<ConvTranspose1dLayer> {
    let g = get_t(map, &format!("{prefix}.weight_g"))?;
    let v = get_t(map, &format!("{prefix}.weight_v"))?;
    let (c_in, c_out, kernel) = (v.shape[0], v.shape[1], v.shape[2]);
    let folded = fold_weight_norm(g, v)?;
    let packed = pack_conv_transpose1d_weight(&folded, c_in, c_out, kernel);
    let bias = Some(gpu::upload(
        stream,
        &get_t(map, &format!("{prefix}.bias"))?.data,
    )?);
    Ok(ConvTranspose1dLayer {
        weight: upload_matrix(stream, &packed, kernel * c_out, c_in, quant)?,
        bias,
        c_in,
        c_out,
        kernel,
        stride,
        pad,
    })
}

fn load_bilstm(
    stream: &Stream,
    map: &HashMap<String, PtTensor>,
    prefix: &str,
) -> Result<BiLstmLayer> {
    let w_ih_f = get_t(map, &format!("{prefix}.weight_ih_l0"))?;
    let w_hh_f = get_t(map, &format!("{prefix}.weight_hh_l0"))?;
    let b_ih_f = get_t(map, &format!("{prefix}.bias_ih_l0"))?;
    let b_hh_f = get_t(map, &format!("{prefix}.bias_hh_l0"))?;
    let w_ih_r = get_t(map, &format!("{prefix}.weight_ih_l0_reverse"))?;
    let w_hh_r = get_t(map, &format!("{prefix}.weight_hh_l0_reverse"))?;
    let b_ih_r = get_t(map, &format!("{prefix}.bias_ih_l0_reverse"))?;
    let b_hh_r = get_t(map, &format!("{prefix}.bias_hh_l0_reverse"))?;

    let bias_fwd: Vec<f32> = b_ih_f
        .data
        .iter()
        .zip(&b_hh_f.data)
        .map(|(a, b)| a + b)
        .collect();
    let bias_bwd: Vec<f32> = b_ih_r
        .data
        .iter()
        .zip(&b_hh_r.data)
        .map(|(a, b)| a + b)
        .collect();

    Ok(BiLstmLayer {
        in_dim: w_ih_f.shape[1],
        w_ih_fwd: gpu::upload(stream, &w_ih_f.data)?,
        w_ih_bwd: gpu::upload(stream, &w_ih_r.data)?,
        bias_fwd: gpu::upload(stream, &bias_fwd)?,
        bias_bwd: gpu::upload(stream, &bias_bwd)?,
        w_hh_fwd: gpu::upload(stream, &w_hh_f.data)?,
        w_hh_bwd: gpu::upload(stream, &w_hh_r.data)?,
    })
}

fn load_adain_fc(
    stream: &Stream,
    map: &HashMap<String, PtTensor>,
    prefix: &str,
) -> Result<AdaInFc> {
    let w = get_t(map, &format!("{prefix}.fc.weight"))?;
    let b = get_t(map, &format!("{prefix}.fc.bias"))?;
    Ok(AdaInFc {
        channels: b.data.len() / 2,
        weight: gpu::upload(stream, &w.data)?,
        bias: gpu::upload(stream, &b.data)?,
    })
}

fn load_adain_resblk1d(
    stream: &Stream,
    map: &HashMap<String, PtTensor>,
    prefix: &str,
    upsample: bool,
    quant: QuantMode,
) -> Result<AdainResBlk1dWeights> {
    let conv1 = load_wn_conv1d(
        stream,
        map,
        &format!("{prefix}.conv1"),
        1,
        1,
        1,
        quant,
        true,
    )?;
    let conv2 = load_wn_conv1d(
        stream,
        map,
        &format!("{prefix}.conv2"),
        1,
        1,
        1,
        quant,
        true,
    )?;
    let dim_in = conv1.c_in;
    let dim_out = conv1.c_out;
    let norm1 = load_adain_fc(stream, map, &format!("{prefix}.norm1"))?;
    let norm2 = load_adain_fc(stream, map, &format!("{prefix}.norm2"))?;
    let conv1x1 = if dim_in != dim_out {
        // Shortcut 1x1 conv kept in FP32/BF16 (small, preserves skip path precision)
        let sc_quant = match quant {
            QuantMode::Int8 => QuantMode::Fp32,
            other => other,
        };
        Some(load_wn_conv1d(
            stream,
            map,
            &format!("{prefix}.conv1x1"),
            1,
            0,
            1,
            sc_quant,
            false,
        )?)
    } else {
        None
    };
    let pool = if upsample {
        let g = get_t(map, &format!("{prefix}.pool.weight_g"))?;
        let v = get_t(map, &format!("{prefix}.pool.weight_v"))?;
        let b = get_t(map, &format!("{prefix}.pool.bias"))?;
        let folded = fold_weight_norm(g, v)?;
        Some((gpu::upload(stream, &folded)?, gpu::upload(stream, &b.data)?))
    } else {
        None
    };
    Ok(AdainResBlk1dWeights {
        conv1,
        conv2,
        norm1,
        norm2,
        conv1x1,
        pool,
        upsample,
        dim_in,
        dim_out,
    })
}

fn load_adain_resblock1(
    stream: &Stream,
    map: &HashMap<String, PtTensor>,
    prefix: &str,
    kernel_size: usize,
    dilations: [usize; 3],
    quant: QuantMode,
) -> Result<AdaInResBlock1Weights> {
    let mut convs1 = Vec::with_capacity(3);
    let mut convs2 = Vec::with_capacity(3);
    let mut adain1 = Vec::with_capacity(3);
    let mut adain2 = Vec::with_capacity(3);
    let mut alpha1 = Vec::with_capacity(3);
    let mut alpha2 = Vec::with_capacity(3);
    for (i, &d) in dilations.iter().enumerate() {
        let p1 = (kernel_size * d - d) / 2;
        let p2 = (kernel_size - 1) / 2;
        convs1.push(load_wn_conv1d(
            stream,
            map,
            &format!("{prefix}.convs1.{i}"),
            1,
            p1,
            d,
            quant,
            true,
        )?);
        convs2.push(load_wn_conv1d(
            stream,
            map,
            &format!("{prefix}.convs2.{i}"),
            1,
            p2,
            1,
            quant,
            true,
        )?);
        adain1.push(load_adain_fc(stream, map, &format!("{prefix}.adain1.{i}"))?);
        adain2.push(load_adain_fc(stream, map, &format!("{prefix}.adain2.{i}"))?);
        alpha1.push(gpu::upload(
            stream,
            &get_t(map, &format!("{prefix}.alpha1.{i}"))?.data,
        )?);
        alpha2.push(gpu::upload(
            stream,
            &get_t(map, &format!("{prefix}.alpha2.{i}"))?.data,
        )?);
    }
    let channels = convs1[0].c_in;
    Ok(AdaInResBlock1Weights {
        convs1: convs1.try_into().ok().unwrap(),
        convs2: convs2.try_into().ok().unwrap(),
        adain1: adain1.try_into().ok().unwrap(),
        adain2: adain2.try_into().ok().unwrap(),
        alpha1: alpha1.try_into().ok().unwrap(),
        alpha2: alpha2.try_into().ok().unwrap(),
        channels,
    })
}

impl KokoroWeights {
    pub fn load(stream: &Stream, model_dir: &Path, quant: QuantMode) -> Result<Self> {
        let pth = model_dir.join("kokoro-v1_0.pth");
        let t0 = std::time::Instant::now();
        let map = load_kokoro_checkpoint(&pth)
            .with_context(|| format!("loading checkpoint {}", pth.display()))?;

        // Keep frontend prosody & alignment (ALBERT, TextEncoder, Duration/F0/N Predictor)
        // in FP32 so durations, timestamps, and F0/SineGen phase are bit-identical across
        // all precisions; quantize the heavy Decoder + ISTFTNet Generator (>95% of FLOPs).
        let albert_q = QuantMode::Fp32;
        let prosody_q = QuantMode::Fp32;
        let heavy_q = quant;

        let type_emb_all = get_t(&map, "bert.embeddings.token_type_embeddings.weight")?;
        let bert = AlbertWeights {
            word_emb: gpu::upload(stream, &get_t(&map, "bert.embeddings.word_embeddings.weight")?.data)?,
            pos_emb: gpu::upload(stream, &get_t(&map, "bert.embeddings.position_embeddings.weight")?.data)?,
            type_emb0: gpu::upload(stream, &type_emb_all.data[..128])?,
            emb_ln_w: gpu::upload(stream, &get_t(&map, "bert.embeddings.LayerNorm.weight")?.data)?,
            emb_ln_b: gpu::upload(stream, &get_t(&map, "bert.embeddings.LayerNorm.bias")?.data)?,
            map_in: load_linear(stream, &map, "bert.encoder.embedding_hidden_mapping_in", QuantMode::Fp32, true)?,
            q_proj: load_linear(stream, &map, "bert.encoder.albert_layer_groups.0.albert_layers.0.attention.query", albert_q, true)?,
            k_proj: load_linear(stream, &map, "bert.encoder.albert_layer_groups.0.albert_layers.0.attention.key", albert_q, true)?,
            v_proj: load_linear(stream, &map, "bert.encoder.albert_layer_groups.0.albert_layers.0.attention.value", albert_q, true)?,
            o_proj: load_linear(stream, &map, "bert.encoder.albert_layer_groups.0.albert_layers.0.attention.dense", albert_q, true)?,
            attn_ln_w: gpu::upload(stream, &get_t(&map, "bert.encoder.albert_layer_groups.0.albert_layers.0.attention.LayerNorm.weight")?.data)?,
            attn_ln_b: gpu::upload(stream, &get_t(&map, "bert.encoder.albert_layer_groups.0.albert_layers.0.attention.LayerNorm.bias")?.data)?,
            ffn: load_linear(stream, &map, "bert.encoder.albert_layer_groups.0.albert_layers.0.ffn", albert_q, true)?,
            ffn_out: load_linear(stream, &map, "bert.encoder.albert_layer_groups.0.albert_layers.0.ffn_output", albert_q, true)?,
            full_ln_w: gpu::upload(stream, &get_t(&map, "bert.encoder.albert_layer_groups.0.albert_layers.0.full_layer_layer_norm.weight")?.data)?,
            full_ln_b: gpu::upload(stream, &get_t(&map, "bert.encoder.albert_layer_groups.0.albert_layers.0.full_layer_layer_norm.bias")?.data)?,
            num_layers: 12,
        };

        let bert_encoder = load_linear(stream, &map, "bert_encoder", QuantMode::Fp32, true)?;

        let text_encoder = TextEncoderWeights {
            embedding: gpu::upload(stream, &get_t(&map, "text_encoder.embedding.weight")?.data)?,
            cnn_conv: [
                load_wn_conv1d(
                    stream,
                    &map,
                    "text_encoder.cnn.0.0",
                    1,
                    2,
                    1,
                    prosody_q,
                    true,
                )?,
                load_wn_conv1d(
                    stream,
                    &map,
                    "text_encoder.cnn.1.0",
                    1,
                    2,
                    1,
                    prosody_q,
                    true,
                )?,
                load_wn_conv1d(
                    stream,
                    &map,
                    "text_encoder.cnn.2.0",
                    1,
                    2,
                    1,
                    prosody_q,
                    true,
                )?,
            ],
            cnn_ln_gamma: [
                gpu::upload(stream, &get_t(&map, "text_encoder.cnn.0.1.gamma")?.data)?,
                gpu::upload(stream, &get_t(&map, "text_encoder.cnn.1.1.gamma")?.data)?,
                gpu::upload(stream, &get_t(&map, "text_encoder.cnn.2.1.gamma")?.data)?,
            ],
            cnn_ln_beta: [
                gpu::upload(stream, &get_t(&map, "text_encoder.cnn.0.1.beta")?.data)?,
                gpu::upload(stream, &get_t(&map, "text_encoder.cnn.1.1.beta")?.data)?,
                gpu::upload(stream, &get_t(&map, "text_encoder.cnn.2.1.beta")?.data)?,
            ],
            lstm: load_bilstm(stream, &map, "text_encoder.lstm")?,
        };

        let predictor = PredictorWeights {
            dur_lstms: [
                load_bilstm(stream, &map, "predictor.text_encoder.lstms.0")?,
                load_bilstm(stream, &map, "predictor.text_encoder.lstms.2")?,
                load_bilstm(stream, &map, "predictor.text_encoder.lstms.4")?,
            ],
            dur_norms: [
                load_adain_fc(stream, &map, "predictor.text_encoder.lstms.1")?,
                load_adain_fc(stream, &map, "predictor.text_encoder.lstms.3")?,
                load_adain_fc(stream, &map, "predictor.text_encoder.lstms.5")?,
            ],
            lstm: load_bilstm(stream, &map, "predictor.lstm")?,
            duration_proj: load_linear(
                stream,
                &map,
                "predictor.duration_proj.linear_layer",
                QuantMode::Fp32,
                true,
            )?,
            shared: load_bilstm(stream, &map, "predictor.shared")?,
            f0_blocks: [
                load_adain_resblk1d(stream, &map, "predictor.F0.0", false, prosody_q)?,
                load_adain_resblk1d(stream, &map, "predictor.F0.1", true, prosody_q)?,
                load_adain_resblk1d(stream, &map, "predictor.F0.2", false, prosody_q)?,
            ],
            n_blocks: [
                load_adain_resblk1d(stream, &map, "predictor.N.0", false, prosody_q)?,
                load_adain_resblk1d(stream, &map, "predictor.N.1", true, prosody_q)?,
                load_adain_resblk1d(stream, &map, "predictor.N.2", false, prosody_q)?,
            ],
            f0_proj_w: gpu::upload(stream, &get_t(&map, "predictor.F0_proj.weight")?.data)?,
            f0_proj_b: gpu::upload(stream, &get_t(&map, "predictor.F0_proj.bias")?.data)?,
            n_proj_w: gpu::upload(stream, &get_t(&map, "predictor.N_proj.weight")?.data)?,
            n_proj_b: gpu::upload(stream, &get_t(&map, "predictor.N_proj.bias")?.data)?,
        };

        let f0_conv_w = fold_weight_norm(
            get_t(&map, "decoder.F0_conv.weight_g")?,
            get_t(&map, "decoder.F0_conv.weight_v")?,
        )?;
        let n_conv_w = fold_weight_norm(
            get_t(&map, "decoder.N_conv.weight_g")?,
            get_t(&map, "decoder.N_conv.weight_v")?,
        )?;
        let asr_res_w = fold_weight_norm(
            get_t(&map, "decoder.asr_res.0.weight_g")?,
            get_t(&map, "decoder.asr_res.0.weight_v")?,
        )?;
        let conv_post_folded = fold_weight_norm(
            get_t(&map, "decoder.generator.conv_post.weight_g")?,
            get_t(&map, "decoder.generator.conv_post.weight_v")?,
        )?;
        let conv_post_packed = pack_conv1d_weight(&conv_post_folded, 22, 128, 7);

        let generator = GeneratorWeights {
            m_source_w: gpu::upload(
                stream,
                &get_t(&map, "decoder.generator.m_source.l_linear.weight")?.data,
            )?,
            m_source_b: gpu::upload(
                stream,
                &get_t(&map, "decoder.generator.m_source.l_linear.bias")?.data,
            )?,
            ups: [
                load_wn_conv_transpose1d(stream, &map, "decoder.generator.ups.0", 10, 5, heavy_q)?,
                load_wn_conv_transpose1d(stream, &map, "decoder.generator.ups.1", 6, 3, heavy_q)?,
            ],
            noise_convs: [
                load_plain_conv1d(
                    stream,
                    &map,
                    "decoder.generator.noise_convs.0",
                    6,
                    3,
                    1,
                    QuantMode::Fp32,
                )?,
                load_plain_conv1d(
                    stream,
                    &map,
                    "decoder.generator.noise_convs.1",
                    1,
                    0,
                    1,
                    QuantMode::Fp32,
                )?,
            ],
            noise_res: [
                load_adain_resblock1(
                    stream,
                    &map,
                    "decoder.generator.noise_res.0",
                    7,
                    [1, 3, 5],
                    heavy_q,
                )?,
                load_adain_resblock1(
                    stream,
                    &map,
                    "decoder.generator.noise_res.1",
                    11,
                    [1, 3, 5],
                    heavy_q,
                )?,
            ],
            resblocks: [
                load_adain_resblock1(
                    stream,
                    &map,
                    "decoder.generator.resblocks.0",
                    3,
                    [1, 3, 5],
                    heavy_q,
                )?,
                load_adain_resblock1(
                    stream,
                    &map,
                    "decoder.generator.resblocks.1",
                    7,
                    [1, 3, 5],
                    heavy_q,
                )?,
                load_adain_resblock1(
                    stream,
                    &map,
                    "decoder.generator.resblocks.2",
                    11,
                    [1, 3, 5],
                    heavy_q,
                )?,
                load_adain_resblock1(
                    stream,
                    &map,
                    "decoder.generator.resblocks.3",
                    3,
                    [1, 3, 5],
                    heavy_q,
                )?,
                load_adain_resblock1(
                    stream,
                    &map,
                    "decoder.generator.resblocks.4",
                    7,
                    [1, 3, 5],
                    heavy_q,
                )?,
                load_adain_resblock1(
                    stream,
                    &map,
                    "decoder.generator.resblocks.5",
                    11,
                    [1, 3, 5],
                    heavy_q,
                )?,
            ],
            conv_post_w: gpu::upload(stream, &conv_post_packed)?,
            conv_post_b: gpu::upload(
                stream,
                &get_t(&map, "decoder.generator.conv_post.bias")?.data,
            )?,
        };

        let decoder = DecoderWeights {
            encode: load_adain_resblk1d(stream, &map, "decoder.encode", false, heavy_q)?,
            decode: [
                load_adain_resblk1d(stream, &map, "decoder.decode.0", false, heavy_q)?,
                load_adain_resblk1d(stream, &map, "decoder.decode.1", false, heavy_q)?,
                load_adain_resblk1d(stream, &map, "decoder.decode.2", false, heavy_q)?,
                load_adain_resblk1d(stream, &map, "decoder.decode.3", true, heavy_q)?,
            ],
            f0_conv_w: gpu::upload(stream, &f0_conv_w)?,
            f0_conv_b: gpu::upload(stream, &get_t(&map, "decoder.F0_conv.bias")?.data)?,
            n_conv_w: gpu::upload(stream, &n_conv_w)?,
            n_conv_b: gpu::upload(stream, &get_t(&map, "decoder.N_conv.bias")?.data)?,
            asr_res_w: gpu::upload(stream, &asr_res_w)?,
            asr_res_b: gpu::upload(stream, &get_t(&map, "decoder.asr_res.0.bias")?.data)?,
            generator,
        };

        // Compute approximate weight VRAM footprint
        let vram_bytes = estimate_vram(&bert, &bert_encoder, &text_encoder, &predictor, &decoder);
        info!(
            "Loaded Kokoro-82M ({}) into {:.1} MiB VRAM in {:.2}s",
            quant.name(),
            vram_bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            quant,
            bert,
            bert_encoder,
            text_encoder,
            predictor,
            decoder,
            vram_bytes,
        })
    }
}

fn adain_resblk_bytes(b: &AdainResBlk1dWeights) -> usize {
    b.conv1.weight.vram_bytes()
        + b.conv2.weight.vram_bytes()
        + b.norm1.weight.num_bytes()
        + b.norm2.weight.num_bytes()
        + b.conv1x1.as_ref().map_or(0, |c| c.weight.vram_bytes())
        + b.pool.as_ref().map_or(0, |(w, _)| w.num_bytes())
}

fn adain_resblock1_bytes(b: &AdaInResBlock1Weights) -> usize {
    let mut sum = 0;
    for i in 0..3 {
        sum += b.convs1[i].weight.vram_bytes()
            + b.convs2[i].weight.vram_bytes()
            + b.adain1[i].weight.num_bytes()
            + b.adain2[i].weight.num_bytes();
    }
    sum
}

fn bilstm_bytes(l: &BiLstmLayer) -> usize {
    l.w_ih_fwd.num_bytes()
        + l.w_ih_bwd.num_bytes()
        + l.w_hh_fwd.num_bytes()
        + l.w_hh_bwd.num_bytes()
}

fn estimate_vram(
    bert: &AlbertWeights,
    bert_enc: &LinearLayer,
    te: &TextEncoderWeights,
    pred: &PredictorWeights,
    dec: &DecoderWeights,
) -> usize {
    let mut s = bert.word_emb.num_bytes()
        + bert.pos_emb.num_bytes()
        + bert.map_in.weight.vram_bytes()
        + bert.q_proj.weight.vram_bytes()
        + bert.k_proj.weight.vram_bytes()
        + bert.v_proj.weight.vram_bytes()
        + bert.o_proj.weight.vram_bytes()
        + bert.ffn.weight.vram_bytes()
        + bert.ffn_out.weight.vram_bytes()
        + bert_enc.weight.vram_bytes()
        + te.embedding.num_bytes()
        + bilstm_bytes(&te.lstm);
    for c in &te.cnn_conv {
        s += c.weight.vram_bytes();
    }
    for l in &pred.dur_lstms {
        s += bilstm_bytes(l);
    }
    s += bilstm_bytes(&pred.lstm)
        + bilstm_bytes(&pred.shared)
        + pred.duration_proj.weight.vram_bytes();
    for b in &pred.f0_blocks {
        s += adain_resblk_bytes(b);
    }
    for b in &pred.n_blocks {
        s += adain_resblk_bytes(b);
    }
    s += adain_resblk_bytes(&dec.encode);
    for b in &dec.decode {
        s += adain_resblk_bytes(b);
    }
    for u in &dec.generator.ups {
        s += u.weight.vram_bytes();
    }
    for nc in &dec.generator.noise_convs {
        s += nc.weight.vram_bytes();
    }
    for nr in &dec.generator.noise_res {
        s += adain_resblock1_bytes(nr);
    }
    for rb in &dec.generator.resblocks {
        s += adain_resblock1_bytes(rb);
    }
    s += dec.generator.conv_post_w.num_bytes();
    s
}
