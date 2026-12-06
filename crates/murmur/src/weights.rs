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

pub struct ResBlock1Stage {
    pub conv1: Conv1dLayer,
    pub conv2: Conv1dLayer,
    pub adain1: AdaInFc,
    pub adain2: AdaInFc,
    pub alpha1: DeviceBuf<f32>,
    pub alpha2: DeviceBuf<f32>,
}

pub struct AdaInResBlock1Weights {
    pub stages: [ResBlock1Stage; 3],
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

pub struct KokoroWeights {
    pub quant: QuantMode,
    pub bert: AlbertWeights,
    pub bert_encoder: LinearLayer, // 768 -> 512
    pub text_encoder: TextEncoderWeights,
    pub predictor: PredictorWeights,
    pub decoder: DecoderWeights,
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
    if data.len() != out_features * in_features {
        bail!(
            "matrix weight size mismatch: got {} elements, expected {out_features}x{in_features}",
            data.len()
        );
    }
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

fn try_array<T, const N: usize>(mut f: impl FnMut(usize) -> Result<T>) -> Result<[T; N]> {
    let v: Vec<T> = (0..N).map(&mut f).collect::<Result<_>>()?;
    v.try_into()
        .map_err(|_| anyhow!("try_array length mismatch"))
}

struct Loader<'a> {
    stream: &'a Stream,
    map: &'a HashMap<String, PtTensor>,
}

impl<'a> Loader<'a> {
    fn get(&self, key: &str) -> Result<&'a PtTensor> {
        get_t(self.map, key)
    }

    fn up(&self, key: &str) -> Result<DeviceBuf<f32>> {
        gpu::upload(self.stream, &self.get(key)?.data)
    }

    fn bias(&self, prefix: &str, has_bias: bool) -> Result<Option<DeviceBuf<f32>>> {
        has_bias
            .then(|| self.up(&format!("{prefix}.bias")))
            .transpose()
    }

    fn folded(&self, prefix: &str) -> Result<(&'a PtTensor, Vec<f32>)> {
        let g = self.get(&format!("{prefix}.weight_g"))?;
        let v = self.get(&format!("{prefix}.weight_v"))?;
        Ok((v, fold_weight_norm(g, v)?))
    }

    fn linear(&self, prefix: &str, quant: QuantMode, has_bias: bool) -> Result<LinearLayer> {
        let w = self.get(&format!("{prefix}.weight"))?;
        Ok(LinearLayer {
            weight: upload_matrix(self.stream, &w.data, w.shape[0], w.shape[1], quant)?,
            bias: self.bias(prefix, has_bias)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn conv1d(
        &self,
        prefix: &str,
        stride: usize,
        pad: usize,
        dil: usize,
        quant: QuantMode,
        weight_norm: bool,
        has_bias: bool,
    ) -> Result<Conv1dLayer> {
        let (shape, packed) = if weight_norm {
            let (v, folded) = self.folded(prefix)?;
            (
                v.shape.as_slice(),
                pack_conv1d_weight(&folded, v.shape[0], v.shape[1], v.shape[2]),
            )
        } else {
            let w = self.get(&format!("{prefix}.weight"))?;
            (
                w.shape.as_slice(),
                pack_conv1d_weight(&w.data, w.shape[0], w.shape[1], w.shape[2]),
            )
        };
        let (c_out, c_in, kernel) = (shape[0], shape[1], shape[2]);
        Ok(Conv1dLayer {
            weight: upload_matrix(self.stream, &packed, c_out, kernel * c_in, quant)?,
            bias: self.bias(prefix, has_bias)?,
            c_in,
            c_out,
            kernel,
            stride,
            pad,
            dil,
        })
    }

    fn conv_transpose1d(
        &self,
        prefix: &str,
        stride: usize,
        pad: usize,
        quant: QuantMode,
    ) -> Result<ConvTranspose1dLayer> {
        let (v, folded) = self.folded(prefix)?;
        let (c_in, c_out, kernel) = (v.shape[0], v.shape[1], v.shape[2]);
        let packed = pack_conv_transpose1d_weight(&folded, c_in, c_out, kernel);
        Ok(ConvTranspose1dLayer {
            weight: upload_matrix(self.stream, &packed, kernel * c_out, c_in, quant)?,
            bias: self.bias(prefix, true)?,
            c_in,
            c_out,
            kernel,
            stride,
            pad,
        })
    }

    fn bilstm(&self, prefix: &str) -> Result<BiLstmLayer> {
        let sum_bias = |suffix: &str| -> Result<DeviceBuf<f32>> {
            let a = self.get(&format!("{prefix}.bias_ih_{suffix}"))?;
            let b = self.get(&format!("{prefix}.bias_hh_{suffix}"))?;
            let summed: Vec<f32> = a.data.iter().zip(&b.data).map(|(x, y)| x + y).collect();
            gpu::upload(self.stream, &summed)
        };
        let w_ih_f = self.get(&format!("{prefix}.weight_ih_l0"))?;
        Ok(BiLstmLayer {
            in_dim: w_ih_f.shape[1],
            w_ih_fwd: gpu::upload(self.stream, &w_ih_f.data)?,
            w_ih_bwd: self.up(&format!("{prefix}.weight_ih_l0_reverse"))?,
            bias_fwd: sum_bias("l0")?,
            bias_bwd: sum_bias("l0_reverse")?,
            w_hh_fwd: self.up(&format!("{prefix}.weight_hh_l0"))?,
            w_hh_bwd: self.up(&format!("{prefix}.weight_hh_l0_reverse"))?,
        })
    }

    fn adain_fc(&self, prefix: &str) -> Result<AdaInFc> {
        let b = self.get(&format!("{prefix}.fc.bias"))?;
        Ok(AdaInFc {
            channels: b.data.len() / 2,
            weight: self.up(&format!("{prefix}.fc.weight"))?,
            bias: gpu::upload(self.stream, &b.data)?,
        })
    }

    fn adain_resblk1d(
        &self,
        prefix: &str,
        upsample: bool,
        quant: QuantMode,
    ) -> Result<AdainResBlk1dWeights> {
        let conv1 = self.conv1d(&format!("{prefix}.conv1"), 1, 1, 1, quant, true, true)?;
        let conv2 = self.conv1d(&format!("{prefix}.conv2"), 1, 1, 1, quant, true, true)?;
        let (dim_in, dim_out) = (conv1.c_in, conv1.c_out);
        let conv1x1 = if dim_in != dim_out {
            // Shortcut 1x1 conv kept in FP32/BF16 (small, preserves skip path precision)
            let sc_quant = match quant {
                QuantMode::Int8 => QuantMode::Fp32,
                other => other,
            };
            Some(self.conv1d(&format!("{prefix}.conv1x1"), 1, 0, 1, sc_quant, true, false)?)
        } else {
            None
        };
        let pool = if upsample {
            let (_, folded) = self.folded(&format!("{prefix}.pool"))?;
            Some((
                gpu::upload(self.stream, &folded)?,
                self.up(&format!("{prefix}.pool.bias"))?,
            ))
        } else {
            None
        };
        Ok(AdainResBlk1dWeights {
            conv1,
            conv2,
            norm1: self.adain_fc(&format!("{prefix}.norm1"))?,
            norm2: self.adain_fc(&format!("{prefix}.norm2"))?,
            conv1x1,
            pool,
            upsample,
            dim_in,
            dim_out,
        })
    }

    fn adain_resblock1(
        &self,
        prefix: &str,
        kernel_size: usize,
        quant: QuantMode,
    ) -> Result<AdaInResBlock1Weights> {
        const DILATIONS: [usize; 3] = [1, 3, 5];
        let stages = try_array(|i| {
            let d = DILATIONS[i];
            let p1 = (kernel_size * d - d) / 2;
            let p2 = (kernel_size - 1) / 2;
            Ok(ResBlock1Stage {
                conv1: self.conv1d(&format!("{prefix}.convs1.{i}"), 1, p1, d, quant, true, true)?,
                conv2: self.conv1d(&format!("{prefix}.convs2.{i}"), 1, p2, 1, quant, true, true)?,
                adain1: self.adain_fc(&format!("{prefix}.adain1.{i}"))?,
                adain2: self.adain_fc(&format!("{prefix}.adain2.{i}"))?,
                alpha1: self.up(&format!("{prefix}.alpha1.{i}"))?,
                alpha2: self.up(&format!("{prefix}.alpha2.{i}"))?,
            })
        })?;
        let channels = stages[0].conv1.c_in;
        Ok(AdaInResBlock1Weights { stages, channels })
    }
}

impl KokoroWeights {
    pub fn load(stream: &Stream, model_dir: &Path, quant: QuantMode) -> Result<Self> {
        let pth = model_dir.join("kokoro-v1_0.pth");
        let t0 = std::time::Instant::now();
        let free_before = gpu::mem_info().map(|(free, _)| free).unwrap_or(0);
        let map = load_kokoro_checkpoint(&pth)
            .with_context(|| format!("loading checkpoint {}", pth.display()))?;
        let l = Loader { stream, map: &map };

        // Keep frontend prosody & alignment (ALBERT, TextEncoder, Duration/F0/N Predictor)
        // in FP32 so durations, timestamps, and F0/SineGen phase are bit-identical across
        // all precisions; quantize the heavy Decoder + ISTFTNet Generator (>95% of FLOPs).
        let (albert_q, prosody_q, heavy_q) = (QuantMode::Fp32, QuantMode::Fp32, quant);

        let bert_layer = "bert.encoder.albert_layer_groups.0.albert_layers.0";
        let type_emb_all = l.get("bert.embeddings.token_type_embeddings.weight")?;
        let bert = AlbertWeights {
            word_emb: l.up("bert.embeddings.word_embeddings.weight")?,
            pos_emb: l.up("bert.embeddings.position_embeddings.weight")?,
            type_emb0: gpu::upload(stream, &type_emb_all.data[..128])?,
            emb_ln_w: l.up("bert.embeddings.LayerNorm.weight")?,
            emb_ln_b: l.up("bert.embeddings.LayerNorm.bias")?,
            map_in: l.linear(
                "bert.encoder.embedding_hidden_mapping_in",
                QuantMode::Fp32,
                true,
            )?,
            q_proj: l.linear(&format!("{bert_layer}.attention.query"), albert_q, true)?,
            k_proj: l.linear(&format!("{bert_layer}.attention.key"), albert_q, true)?,
            v_proj: l.linear(&format!("{bert_layer}.attention.value"), albert_q, true)?,
            o_proj: l.linear(&format!("{bert_layer}.attention.dense"), albert_q, true)?,
            attn_ln_w: l.up(&format!("{bert_layer}.attention.LayerNorm.weight"))?,
            attn_ln_b: l.up(&format!("{bert_layer}.attention.LayerNorm.bias"))?,
            ffn: l.linear(&format!("{bert_layer}.ffn"), albert_q, true)?,
            ffn_out: l.linear(&format!("{bert_layer}.ffn_output"), albert_q, true)?,
            full_ln_w: l.up(&format!("{bert_layer}.full_layer_layer_norm.weight"))?,
            full_ln_b: l.up(&format!("{bert_layer}.full_layer_layer_norm.bias"))?,
            num_layers: 12,
        };

        let bert_encoder = l.linear("bert_encoder", QuantMode::Fp32, true)?;

        let text_encoder = TextEncoderWeights {
            embedding: l.up("text_encoder.embedding.weight")?,
            cnn_conv: try_array(|i| {
                l.conv1d(
                    &format!("text_encoder.cnn.{i}.0"),
                    1,
                    2,
                    1,
                    prosody_q,
                    true,
                    true,
                )
            })?,
            cnn_ln_gamma: try_array(|i| l.up(&format!("text_encoder.cnn.{i}.1.gamma")))?,
            cnn_ln_beta: try_array(|i| l.up(&format!("text_encoder.cnn.{i}.1.beta")))?,
            lstm: l.bilstm("text_encoder.lstm")?,
        };

        let predictor = PredictorWeights {
            dur_lstms: try_array(|i| l.bilstm(&format!("predictor.text_encoder.lstms.{}", 2 * i)))?,
            dur_norms: try_array(|i| {
                l.adain_fc(&format!("predictor.text_encoder.lstms.{}", 2 * i + 1))
            })?,
            lstm: l.bilstm("predictor.lstm")?,
            duration_proj: l.linear(
                "predictor.duration_proj.linear_layer",
                QuantMode::Fp32,
                true,
            )?,
            shared: l.bilstm("predictor.shared")?,
            f0_blocks: try_array(|i| {
                l.adain_resblk1d(&format!("predictor.F0.{i}"), i == 1, prosody_q)
            })?,
            n_blocks: try_array(|i| {
                l.adain_resblk1d(&format!("predictor.N.{i}"), i == 1, prosody_q)
            })?,
            f0_proj_w: l.up("predictor.F0_proj.weight")?,
            f0_proj_b: l.up("predictor.F0_proj.bias")?,
            n_proj_w: l.up("predictor.N_proj.weight")?,
            n_proj_b: l.up("predictor.N_proj.bias")?,
        };

        let (_, f0_conv_w) = l.folded("decoder.F0_conv")?;
        let (_, n_conv_w) = l.folded("decoder.N_conv")?;
        let (_, asr_res_w) = l.folded("decoder.asr_res.0")?;
        let (_, conv_post_folded) = l.folded("decoder.generator.conv_post")?;
        let conv_post_packed = pack_conv1d_weight(&conv_post_folded, 22, 128, 7);

        let generator = GeneratorWeights {
            m_source_w: l.up("decoder.generator.m_source.l_linear.weight")?,
            m_source_b: l.up("decoder.generator.m_source.l_linear.bias")?,
            ups: [
                l.conv_transpose1d("decoder.generator.ups.0", 10, 5, heavy_q)?,
                l.conv_transpose1d("decoder.generator.ups.1", 6, 3, heavy_q)?,
            ],
            noise_convs: [
                l.conv1d(
                    "decoder.generator.noise_convs.0",
                    6,
                    3,
                    1,
                    QuantMode::Fp32,
                    false,
                    true,
                )?,
                l.conv1d(
                    "decoder.generator.noise_convs.1",
                    1,
                    0,
                    1,
                    QuantMode::Fp32,
                    false,
                    true,
                )?,
            ],
            noise_res: try_array(|i| {
                l.adain_resblock1(
                    &format!("decoder.generator.noise_res.{i}"),
                    [7, 11][i],
                    heavy_q,
                )
            })?,
            resblocks: try_array(|i| {
                l.adain_resblock1(
                    &format!("decoder.generator.resblocks.{i}"),
                    [3, 7, 11][i % 3],
                    heavy_q,
                )
            })?,
            conv_post_w: gpu::upload(stream, &conv_post_packed)?,
            conv_post_b: l.up("decoder.generator.conv_post.bias")?,
        };

        let decoder = DecoderWeights {
            encode: l.adain_resblk1d("decoder.encode", false, heavy_q)?,
            decode: try_array(|i| {
                l.adain_resblk1d(&format!("decoder.decode.{i}"), i == 3, heavy_q)
            })?,
            f0_conv_w: gpu::upload(stream, &f0_conv_w)?,
            f0_conv_b: l.up("decoder.F0_conv.bias")?,
            n_conv_w: gpu::upload(stream, &n_conv_w)?,
            n_conv_b: l.up("decoder.N_conv.bias")?,
            asr_res_w: gpu::upload(stream, &asr_res_w)?,
            asr_res_b: l.up("decoder.asr_res.0.bias")?,
            generator,
        };

        let vram_bytes =
            free_before.saturating_sub(gpu::mem_info().map(|(free, _)| free).unwrap_or(0));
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
        })
    }
}
