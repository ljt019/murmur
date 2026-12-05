//! Pure-Rust audio normalization, silence trimming (with timestamp adjustment), and multi-format
//! streaming/full encoding (`wav`, `pcm`, `mp3`, `flac`) — zero C / zero FFI.

use crate::config::SAMPLE_RATE;
use crate::g2p::WordTimestamp;
use anyhow::{Result, bail};
use flacenc::bitsink::ByteSink;
use flacenc::component::BitRepr;
use flacenc::error::Verify;
use flacenc::source::MemSource;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioFormat {
    Mp3,
    Wav,
    Pcm,
    Flac,
}

impl AudioFormat {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "mp3" => Ok(AudioFormat::Mp3),
            "wav" => Ok(AudioFormat::Wav),
            "pcm" => Ok(AudioFormat::Pcm),
            "flac" => Ok(AudioFormat::Flac),
            other => {
                bail!("unsupported response_format {other:?} (supported: mp3, wav, pcm, flac)")
            }
        }
    }

    pub fn content_type(self) -> &'static str {
        match self {
            AudioFormat::Mp3 => "audio/mpeg",
            AudioFormat::Wav => "audio/wav",
            AudioFormat::Pcm => "audio/pcm",
            AudioFormat::Flac => "audio/flac",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            AudioFormat::Mp3 => "mp3",
            AudioFormat::Wav => "wav",
            AudioFormat::Pcm => "pcm",
            AudioFormat::Flac => "flac",
        }
    }
}

/// Converts normalized `[-1.0, 1.0]` f32 samples (scaled by `volume_multiplier`) to i16 PCM.
pub fn f32_to_i16(samples: &[f32], volume_multiplier: f32) -> Vec<i16> {
    samples
        .iter()
        .map(|&s| (s * volume_multiplier * 32767.0).clamp(-32768.0, 32767.0) as i16)
        .collect()
}

/// Trims leading/trailing silence (matching Kokoro-FastAPI's `AudioNormalizer`) and shifts
/// word timestamps by the trimmed leading duration so captions stay tightly locked to audio.
pub fn trim_silence_and_adjust_timestamps(
    pcm: &[i16],
    chunk_text: &str,
    speed: f32,
    is_last_chunk: bool,
    timestamps: &mut [WordTimestamp],
) -> Vec<i16> {
    if pcm.is_empty() {
        return Vec::new();
    }
    let samples_to_pad_start = (50 * SAMPLE_RATE / 1000) as usize; // 50 ms
    let pad_mult: f32 = match chunk_text.trim().chars().last() {
        Some('.') | Some('!') | Some('?') => 1.5,
        Some(',') | Some(';') | Some(':') => 1.0,
        _ => 1.0,
    };
    let samples_to_pad_end = if !is_last_chunk {
        (((250.0 * SAMPLE_RATE as f32 * pad_mult) / 1000.0) as usize)
            .saturating_sub(samples_to_pad_start)
    } else {
        samples_to_pad_start
    };
    // -45 dBFS threshold
    let amp_thresh = (32767.0f64 * 10.0f64.powf(-45.0 / 20.0)) as i32;

    let first = pcm.iter().position(|&s| (s as i32).abs() > amp_thresh);
    let last = pcm.iter().rposition(|&s| (s as i32).abs() > amp_thresh);
    let (Some(first), Some(last)) = (first, last) else {
        return pcm.to_vec();
    };

    let start = first.saturating_sub(samples_to_pad_start);
    let end =
        (last + ((samples_to_pad_end as f32 / speed.max(0.25)).ceil() as usize)).min(pcm.len());
    if start >= end {
        return pcm.to_vec();
    }
    let shift_s = start as f64 / SAMPLE_RATE as f64;
    for ts in timestamps.iter_mut() {
        ts.start_time = (ts.start_time - shift_s).max(0.0);
        ts.end_time = (ts.end_time - shift_s).max(ts.start_time);
    }
    pcm[start..end].to_vec()
}

pub fn wav_header(data_bytes: Option<u32>) -> [u8; 44] {
    let data_len = data_bytes.unwrap_or(0xFFFF_FFFF);
    let riff_len = data_bytes.map_or(0xFFFF_FFFF, |d| d.saturating_add(36));
    let mut hdr = [0u8; 44];
    hdr[0..4].copy_from_slice(b"RIFF");
    hdr[4..8].copy_from_slice(&riff_len.to_le_bytes());
    hdr[8..12].copy_from_slice(b"WAVE");
    hdr[12..16].copy_from_slice(b"fmt ");
    hdr[16..20].copy_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    hdr[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM format
    hdr[22..24].copy_from_slice(&1u16.to_le_bytes()); // mono
    hdr[24..28].copy_from_slice(&SAMPLE_RATE.to_le_bytes());
    hdr[28..32].copy_from_slice(&(SAMPLE_RATE * 2).to_le_bytes()); // byte rate
    hdr[32..34].copy_from_slice(&2u16.to_le_bytes()); // block align
    hdr[34..36].copy_from_slice(&16u16.to_le_bytes()); // bits per sample
    hdr[36..40].copy_from_slice(b"data");
    hdr[40..44].copy_from_slice(&data_len.to_le_bytes());
    hdr
}

pub fn encode_pcm_bytes(pcm: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pcm.len() * 2);
    for &s in pcm {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

pub fn encode_wav(pcm: &[i16]) -> Vec<u8> {
    let data_bytes = (pcm.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(&wav_header(Some(data_bytes)));
    for &s in pcm {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

pub fn encode_flac(pcm: &[i16]) -> Result<Vec<u8>> {
    let samples_i32: Vec<i32> = pcm.iter().map(|&s| s as i32).collect();
    let cfg = flacenc::config::Encoder::default()
        .into_verified()
        .map_err(|(_, e)| anyhow::anyhow!("flacenc config: {e}"))?;
    let source = MemSource::from_samples(&samples_i32, 1, 16, SAMPLE_RATE as usize);
    let stream = flacenc::encode_with_fixed_block_size(&cfg, source, cfg.block_size)
        .map_err(|e| anyhow::anyhow!("flacenc encode: {e}"))?;
    let mut sink = ByteSink::new();
    stream
        .write(&mut sink)
        .map_err(|e| anyhow::anyhow!("flacenc write: {e}"))?;
    Ok(sink.into_inner())
}

pub fn encode_mp3(pcm: &[i16]) -> Result<Vec<u8>> {
    use rusty_mp3::{Error as Mp3Error, Mp3Encoder, Mp3EncoderConfig};
    if pcm.is_empty() {
        return Ok(Vec::new());
    }
    let mut enc = Mp3Encoder::new(Mp3EncoderConfig {
        bitrate_kbps: 128,
        vbr_quality: None,
    });
    enc.push_pcm_s16(pcm, 1, SAMPLE_RATE)
        .map_err(|e| anyhow::anyhow!("rusty_mp3 push: {e:?}"))?;
    enc.finish();
    let mut out = Vec::with_capacity(pcm.len() / 2);
    loop {
        match enc.next_packet() {
            Ok(pkt) => out.extend_from_slice(&pkt),
            Err(Mp3Error::Eof | Mp3Error::Again) => break,
            Err(e) => bail!("rusty_mp3 next_packet: {e:?}"),
        }
    }
    Ok(out)
}

/// Continuous pure-Rust MP3 encoder for glitch-free HTTP streaming across chunks.
pub struct StreamingMp3Encoder {
    enc: rusty_mp3::Mp3Encoder,
}

impl StreamingMp3Encoder {
    pub fn new() -> Self {
        Self {
            enc: rusty_mp3::Mp3Encoder::new(rusty_mp3::Mp3EncoderConfig {
                bitrate_kbps: 128,
                vbr_quality: None,
            }),
        }
    }

    pub fn push(&mut self, pcm: &[i16]) -> Result<Vec<u8>> {
        use rusty_mp3::Error as Mp3Error;
        if pcm.is_empty() {
            return Ok(Vec::new());
        }
        self.enc
            .push_pcm_s16(pcm, 1, SAMPLE_RATE)
            .map_err(|e| anyhow::anyhow!("rusty_mp3 push: {e:?}"))?;
        let mut out = Vec::with_capacity(pcm.len() / 2);
        loop {
            match self.enc.next_packet() {
                Ok(pkt) => out.extend_from_slice(&pkt),
                Err(Mp3Error::Again | Mp3Error::Eof) => break,
                Err(e) => bail!("rusty_mp3 next_packet: {e:?}"),
            }
        }
        Ok(out)
    }

    pub fn finish(&mut self) -> Result<Vec<u8>> {
        use rusty_mp3::Error as Mp3Error;
        self.enc.finish();
        let mut out = Vec::new();
        loop {
            match self.enc.next_packet() {
                Ok(pkt) => out.extend_from_slice(&pkt),
                Err(Mp3Error::Eof | Mp3Error::Again) => break,
                Err(e) => bail!("rusty_mp3 finish: {e:?}"),
            }
        }
        Ok(out)
    }
}

pub fn encode_full(pcm: &[i16], fmt: AudioFormat) -> Result<Vec<u8>> {
    match fmt {
        AudioFormat::Pcm => Ok(encode_pcm_bytes(pcm)),
        AudioFormat::Wav => Ok(encode_wav(pcm)),
        AudioFormat::Flac => encode_flac(pcm),
        AudioFormat::Mp3 => encode_mp3(pcm),
    }
}
