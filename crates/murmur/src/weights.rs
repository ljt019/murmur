//! Kokoro-82M GPU weight loading, `weight_norm` folding, layout packing, and FP32/BF16/INT8
//! quantization.

use crate::gpu::ops::Conv1dGeom;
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
pub enum MatrixData {
    Fp32(DeviceBuf<f32>),
    Bf16(DeviceBuf<bf16>),
    Int8 {
        q: DeviceBuf<i8>,
        scales: DeviceBuf<f32>,
        k_pad: usize,
    },
}

pub struct MatrixWeight {
    pub out_features: usize,
    pub in_features: usize,
    pub data: MatrixData,
}

pub struct LinearLayer {
    pub weight: MatrixWeight,
    pub bias: DeviceBuf<f32>,
}

pub struct Conv1dLayer {
    pub weight: MatrixWeight, // [c_out, k_pad] where inner col is kk * c_in + ci
    pub bias: Option<DeviceBuf<f32>>,
    pub geom: Conv1dGeom,
}

pub struct ConvTranspose1dLayer {
    pub weight: MatrixWeight, // [kernel * c_out, c_in] where row is kk * c_out + co
    pub bias: DeviceBuf<f32>,
    pub c_out: usize,
    pub kernel: usize,
    pub stride: usize,
    pub pad: usize,
}

pub struct BiLstmLayer {
    pub in_features: usize,
    pub w_ih_fwd: DeviceBuf<f32>, // [1024, in_dim]
    pub b_fwd: DeviceBuf<f32>,    // bias_ih + bias_hh
    pub w_ih_bwd: DeviceBuf<f32>, // [1024, in_dim]
    pub b_bwd: DeviceBuf<f32>,    // bias_ih_rev + bias_hh_rev
    pub w_hh_fwd: DeviceBuf<f32>, // [1024, 256]
    pub w_hh_bwd: DeviceBuf<f32>, // [1024, 256]
}

pub struct AdaInFc {
    pub offset: usize,
    pub channels: usize,
}

pub struct AdainResBlk1dWeights {
    pub conv1: Conv1dLayer,
    pub conv2: Conv1dLayer,
    pub norm1: AdaInFc,
    pub norm2: AdaInFc,
    pub conv1x1: Option<Conv1dLayer>,
    pub pool: Option<(DeviceBuf<f32>, DeviceBuf<f32>)>, // ([C, 3], [C]); `Some` iff upsample
}

pub struct ResBlock1Stage {
    pub conv1: Conv1dLayer,
    pub conv2: Conv1dLayer,
    pub adain1: AdaInFc,
    pub adain2: AdaInFc,
    pub alpha1: DeviceBuf<f32>,
    pub alpha2: DeviceBuf<f32>,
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
}

pub struct TextEncoderWeights {
    pub embedding: DeviceBuf<f32>, // [178, 512]
    pub cnn_conv: [Conv1dLayer; 3],
    pub cnn_bias: [DeviceBuf<f32>; 3],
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
    pub f0_proj: LinearLayer, // 256 -> 1
    pub n_proj: LinearLayer,  // 256 -> 1
}

pub struct GeneratorWeights {
    pub m_source_w: DeviceBuf<f32>, // [9]
    pub m_source_b: DeviceBuf<f32>, // [1]
    pub ups: [ConvTranspose1dLayer; 2],
    pub noise_convs: [Conv1dLayer; 2], // kept FP32 (tiny input 22 ch)
    pub noise_res: [[ResBlock1Stage; 3]; 2],
    pub resblocks: [[ResBlock1Stage; 3]; 6],
    pub conv_post: Conv1dLayer, // 128 -> 22, k=7, p=3 (kept FP32)
}

pub struct DecoderWeights {
    pub encode: AdainResBlk1dWeights,
    pub decode: [AdainResBlk1dWeights; 4],
    pub f0_conv: (DeviceBuf<f32>, DeviceBuf<f32>), // ([1, 3], [1])
    pub n_conv: (DeviceBuf<f32>, DeviceBuf<f32>),  // ([1, 3], [1])
    pub asr_res: Conv1dLayer,                      // 512 -> 64, k=1 (kept FP32)
    pub generator: GeneratorWeights,
}

pub struct KokoroWeights {
    pub quant: QuantMode,
    pub bert: AlbertWeights,
    pub bert_encoder: LinearLayer, // 768 -> 512
    pub text_encoder: TextEncoderWeights,
    pub predictor: PredictorWeights,
    pub decoder: DecoderWeights,
    /// Stacked FP32 style-projection FCs for `s_style` (predictor) and `s_dec` (decoder + generator).
    pub style_pred: LinearLayer,
    pub style_dec: LinearLayer,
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
    let mut out = v.data.clone();
    for (row, &gi) in out.chunks_exact_mut(v.data.len() / d0).zip(&g.data) {
        let norm = row
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt()
            .max(1e-12) as f32;
        let scale = gi / norm;
        row.iter_mut().for_each(|d| *d *= scale);
    }
    Ok(out)
}

/// Symmetric per-row INT8 quantization on host, zero-padding each row to `k_pad`.
pub(crate) fn quantize_rows_i8_host(
    data: &[f32],
    rows: usize,
    cols: usize,
    k_pad: usize,
) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; rows * k_pad];
    let mut scales = vec![0.0f32; rows];
    for o in 0..rows {
        let row = &data[o * cols..(o + 1) * cols];
        let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        scales[o] = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        for (d, &s) in q[o * k_pad..o * k_pad + cols].iter_mut().zip(row) {
            *d = (s * inv).clamp(-127.0, 127.0).round_ties_even() as i8;
        }
    }
    (q, scales)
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
    let mat = match quant {
        QuantMode::Fp32 => MatrixData::Fp32(gpu::upload(stream, data)?),
        QuantMode::Bf16 => {
            let bf: Vec<bf16> = data.iter().map(|&v| bf16::from_f32(v)).collect();
            MatrixData::Bf16(gpu::upload(stream, &bf)?)
        }
        QuantMode::Int8 => {
            let k_pad = in_features.next_multiple_of(64);
            let (q, scales) = quantize_rows_i8_host(data, out_features, in_features, k_pad);
            MatrixData::Int8 {
                q: gpu::upload(stream, &q)?,
                scales: gpu::upload(stream, &scales)?,
                k_pad,
            }
        }
    };
    Ok(MatrixWeight {
        out_features,
        in_features,
        data: mat,
    })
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

#[derive(Default)]
struct StyleBank {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl StyleBank {
    fn finish(self, stream: &Stream) -> Result<LinearLayer> {
        let out = self.b.len();
        Ok(LinearLayer {
            weight: upload_matrix(stream, &self.w, out, 128, QuantMode::Fp32)?,
            bias: gpu::upload(stream, &self.b)?,
        })
    }
}

struct Loader<'a> {
    stream: &'a Stream,
    map: &'a HashMap<String, PtTensor>,
}

impl<'a> Loader<'a> {
    fn get(&self, key: &str) -> Result<&'a PtTensor> {
        self.map
            .get(key)
            .ok_or_else(|| anyhow!("missing checkpoint tensor {key}"))
    }

    fn up(&self, key: &str) -> Result<DeviceBuf<f32>> {
        gpu::upload(self.stream, &self.get(key)?.data)
    }

    fn folded(&self, prefix: &str) -> Result<(&'a PtTensor, Vec<f32>)> {
        let g = self.get(&format!("{prefix}.weight_g"))?;
        let v = self.get(&format!("{prefix}.weight_v"))?;
        Ok((v, fold_weight_norm(g, v)?))
    }

    fn folded_with_bias(&self, prefix: &str) -> Result<(DeviceBuf<f32>, DeviceBuf<f32>)> {
        let (_, folded) = self.folded(prefix)?;
        Ok((
            gpu::upload(self.stream, &folded)?,
            self.up(&format!("{prefix}.bias"))?,
        ))
    }

    fn matrix(&self, key: &str, quant: QuantMode) -> Result<MatrixWeight> {
        let w = self.get(key)?;
        upload_matrix(self.stream, &w.data, w.shape[0], w.shape[1], quant)
    }

    fn linear(&self, prefix: &str, quant: QuantMode) -> Result<LinearLayer> {
        Ok(LinearLayer {
            weight: self.matrix(&format!("{prefix}.weight"), quant)?,
            bias: self.up(&format!("{prefix}.bias"))?,
        })
    }

    fn conv1d(
        &self,
        prefix: &str,
        stride: usize,
        pad: usize,
        dil: usize,
        quant: QuantMode,
        has_bias: bool,
    ) -> Result<Conv1dLayer> {
        let folded_buf;
        let (shape, raw): (&[usize], &[f32]) =
            if self.map.contains_key(&format!("{prefix}.weight_g")) {
                let (v, folded) = self.folded(prefix)?;
                folded_buf = folded;
                (&v.shape, &folded_buf)
            } else {
                let w = self.get(&format!("{prefix}.weight"))?;
                (&w.shape, &w.data)
            };
        let (c_out, c_in, kernel) = (shape[0], shape[1], shape[2]);
        let packed = pack_conv1d_weight(raw, c_out, c_in, kernel);
        Ok(Conv1dLayer {
            weight: upload_matrix(self.stream, &packed, c_out, kernel * c_in, quant)?,
            bias: has_bias
                .then(|| self.up(&format!("{prefix}.bias")))
                .transpose()?,
            geom: Conv1dGeom {
                c_in,
                kernel,
                stride,
                pad,
                dil,
            },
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
            bias: self.up(&format!("{prefix}.bias"))?,
            c_out,
            kernel,
            stride,
            pad,
        })
    }

    fn bilstm(&self, prefix: &str) -> Result<BiLstmLayer> {
        let ih = |suffix: &str| -> Result<(usize, DeviceBuf<f32>, DeviceBuf<f32>)> {
            let w = self.get(&format!("{prefix}.weight_ih_{suffix}"))?;
            let a = self.get(&format!("{prefix}.bias_ih_{suffix}"))?;
            let b = self.get(&format!("{prefix}.bias_hh_{suffix}"))?;
            let bias: Vec<f32> = a.data.iter().zip(&b.data).map(|(x, y)| x + y).collect();
            Ok((
                w.shape[1],
                gpu::upload(self.stream, &w.data)?,
                gpu::upload(self.stream, &bias)?,
            ))
        };
        let (in_features, w_ih_fwd, b_fwd) = ih("l0")?;
        let (_, w_ih_bwd, b_bwd) = ih("l0_reverse")?;
        Ok(BiLstmLayer {
            in_features,
            w_ih_fwd,
            b_fwd,
            w_ih_bwd,
            b_bwd,
            w_hh_fwd: self.up(&format!("{prefix}.weight_hh_l0"))?,
            w_hh_bwd: self.up(&format!("{prefix}.weight_hh_l0_reverse"))?,
        })
    }

    fn adain_fc(&self, prefix: &str, bank: &mut StyleBank) -> Result<AdaInFc> {
        let w = self.get(&format!("{prefix}.fc.weight"))?;
        let b = self.get(&format!("{prefix}.fc.bias"))?;
        if w.shape.len() != 2 || w.shape[1] != 128 || b.data.len() != w.shape[0] {
            bail!(
                "unexpected AdaIN FC shape for {prefix}: w={:?}, b={}",
                w.shape,
                b.data.len()
            );
        }
        let offset = bank.b.len();
        bank.w.extend_from_slice(&w.data);
        bank.b.extend_from_slice(&b.data);
        Ok(AdaInFc {
            offset,
            channels: w.shape[0] / 2,
        })
    }

    fn adain_resblk1d(
        &self,
        prefix: &str,
        upsample: bool,
        quant: QuantMode,
        bank: &mut StyleBank,
    ) -> Result<AdainResBlk1dWeights> {
        let conv1 = self.conv1d(&format!("{prefix}.conv1"), 1, 1, 1, quant, true)?;
        let conv2 = self.conv1d(&format!("{prefix}.conv2"), 1, 1, 1, quant, true)?;
        let conv1x1 = if conv1.geom.c_in != conv1.weight.out_features {
            // Shortcut 1x1 conv kept in FP32/BF16 (small, preserves skip path precision)
            let sc_quant = if quant == QuantMode::Int8 {
                QuantMode::Fp32
            } else {
                quant
            };
            Some(self.conv1d(&format!("{prefix}.conv1x1"), 1, 0, 1, sc_quant, false)?)
        } else {
            None
        };
        let pool = upsample
            .then(|| self.folded_with_bias(&format!("{prefix}.pool")))
            .transpose()?;
        Ok(AdainResBlk1dWeights {
            conv1,
            conv2,
            norm1: self.adain_fc(&format!("{prefix}.norm1"), bank)?,
            norm2: self.adain_fc(&format!("{prefix}.norm2"), bank)?,
            conv1x1,
            pool,
        })
    }

    fn adain_resblock1(
        &self,
        prefix: &str,
        kernel_size: usize,
        quant: QuantMode,
        bank: &mut StyleBank,
    ) -> Result<[ResBlock1Stage; 3]> {
        try_array(|i| {
            let d = [1, 3, 5][i];
            let p1 = (kernel_size * d - d) / 2;
            let p2 = (kernel_size - 1) / 2;
            Ok(ResBlock1Stage {
                conv1: self.conv1d(&format!("{prefix}.convs1.{i}"), 1, p1, d, quant, true)?,
                conv2: self.conv1d(&format!("{prefix}.convs2.{i}"), 1, p2, 1, quant, true)?,
                adain1: self.adain_fc(&format!("{prefix}.adain1.{i}"), bank)?,
                adain2: self.adain_fc(&format!("{prefix}.adain2.{i}"), bank)?,
                alpha1: self.up(&format!("{prefix}.alpha1.{i}"))?,
                alpha2: self.up(&format!("{prefix}.alpha2.{i}"))?,
            })
        })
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
        use QuantMode::Fp32;

        let bert_layer = "bert.encoder.albert_layer_groups.0.albert_layers.0";
        let type_emb_all = l.get("bert.embeddings.token_type_embeddings.weight")?;
        let bert = AlbertWeights {
            word_emb: l.up("bert.embeddings.word_embeddings.weight")?,
            pos_emb: l.up("bert.embeddings.position_embeddings.weight")?,
            type_emb0: gpu::upload(stream, &type_emb_all.data[..128])?,
            emb_ln_w: l.up("bert.embeddings.LayerNorm.weight")?,
            emb_ln_b: l.up("bert.embeddings.LayerNorm.bias")?,
            map_in: l.linear("bert.encoder.embedding_hidden_mapping_in", Fp32)?,
            q_proj: l.linear(&format!("{bert_layer}.attention.query"), Fp32)?,
            k_proj: l.linear(&format!("{bert_layer}.attention.key"), Fp32)?,
            v_proj: l.linear(&format!("{bert_layer}.attention.value"), Fp32)?,
            o_proj: l.linear(&format!("{bert_layer}.attention.dense"), Fp32)?,
            attn_ln_w: l.up(&format!("{bert_layer}.attention.LayerNorm.weight"))?,
            attn_ln_b: l.up(&format!("{bert_layer}.attention.LayerNorm.bias"))?,
            ffn: l.linear(&format!("{bert_layer}.ffn"), Fp32)?,
            ffn_out: l.linear(&format!("{bert_layer}.ffn_output"), Fp32)?,
            full_ln_w: l.up(&format!("{bert_layer}.full_layer_layer_norm.weight"))?,
            full_ln_b: l.up(&format!("{bert_layer}.full_layer_layer_norm.bias"))?,
        };

        let bert_encoder = l.linear("bert_encoder", Fp32)?;

        let text_encoder = TextEncoderWeights {
            embedding: l.up("text_encoder.embedding.weight")?,
            cnn_conv: try_array(|i| {
                l.conv1d(&format!("text_encoder.cnn.{i}.0"), 1, 2, 1, Fp32, false)
            })?,
            cnn_bias: try_array(|i| l.up(&format!("text_encoder.cnn.{i}.0.bias")))?,
            cnn_ln_gamma: try_array(|i| l.up(&format!("text_encoder.cnn.{i}.1.gamma")))?,
            cnn_ln_beta: try_array(|i| l.up(&format!("text_encoder.cnn.{i}.1.beta")))?,
            lstm: l.bilstm("text_encoder.lstm")?,
        };

        let (mut pred_bank, mut dec_bank) = (StyleBank::default(), StyleBank::default());

        let predictor = PredictorWeights {
            dur_lstms: try_array(|i| l.bilstm(&format!("predictor.text_encoder.lstms.{}", 2 * i)))?,
            dur_norms: try_array(|i| {
                l.adain_fc(
                    &format!("predictor.text_encoder.lstms.{}", 2 * i + 1),
                    &mut pred_bank,
                )
            })?,
            lstm: l.bilstm("predictor.lstm")?,
            duration_proj: l.linear("predictor.duration_proj.linear_layer", Fp32)?,
            shared: l.bilstm("predictor.shared")?,
            f0_blocks: try_array(|i| {
                l.adain_resblk1d(&format!("predictor.F0.{i}"), i == 1, Fp32, &mut pred_bank)
            })?,
            n_blocks: try_array(|i| {
                l.adain_resblk1d(&format!("predictor.N.{i}"), i == 1, Fp32, &mut pred_bank)
            })?,
            f0_proj: l.linear("predictor.F0_proj", Fp32)?,
            n_proj: l.linear("predictor.N_proj", Fp32)?,
        };

        let generator = GeneratorWeights {
            m_source_w: l.up("decoder.generator.m_source.l_linear.weight")?,
            m_source_b: l.up("decoder.generator.m_source.l_linear.bias")?,
            ups: [
                l.conv_transpose1d("decoder.generator.ups.0", 10, 5, quant)?,
                l.conv_transpose1d("decoder.generator.ups.1", 6, 3, quant)?,
            ],
            noise_convs: [
                l.conv1d("decoder.generator.noise_convs.0", 6, 3, 1, Fp32, true)?,
                l.conv1d("decoder.generator.noise_convs.1", 1, 0, 1, Fp32, true)?,
            ],
            noise_res: [
                l.adain_resblock1("decoder.generator.noise_res.0", 7, quant, &mut dec_bank)?,
                l.adain_resblock1("decoder.generator.noise_res.1", 11, quant, &mut dec_bank)?,
            ],
            resblocks: try_array(|i| {
                l.adain_resblock1(
                    &format!("decoder.generator.resblocks.{i}"),
                    [3, 7, 11][i % 3],
                    quant,
                    &mut dec_bank,
                )
            })?,
            conv_post: l.conv1d("decoder.generator.conv_post", 1, 3, 1, Fp32, true)?,
        };

        let decoder = DecoderWeights {
            encode: l.adain_resblk1d("decoder.encode", false, quant, &mut dec_bank)?,
            decode: try_array(|i| {
                l.adain_resblk1d(&format!("decoder.decode.{i}"), i == 3, quant, &mut dec_bank)
            })?,
            f0_conv: l.folded_with_bias("decoder.F0_conv")?,
            n_conv: l.folded_with_bias("decoder.N_conv")?,
            asr_res: l.conv1d("decoder.asr_res.0", 1, 0, 1, Fp32, true)?,
            generator,
        };

        let style_pred = pred_bank.finish(stream)?;
        let style_dec = dec_bank.finish(stream)?;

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
            style_pred,
            style_dec,
        })
    }
}
