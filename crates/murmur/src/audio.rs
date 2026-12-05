//! Pure-Rust audio normalization, silence trimming (with timestamp adjustment), and multi-format
//! streaming/full encoding (`mp3`, `opus`, `aac`, `flac`, `wav`, `pcm`) — zero C / zero FFI.

use crate::config::SAMPLE_RATE;
use crate::g2p::WordTimestamp;
use anyhow::{Result, anyhow, bail};
use flacenc::bitsink::ByteSink;
use flacenc::component::BitRepr;
use flacenc::error::Verify;
use flacenc::source::MemSource;
use ogg::{PacketWriteEndInfo, PacketWriter};
use oxideav_aac::encoder::{EncoderConfig as AacEncoderConfig, StreamEncoder as AacStreamEncoder};
use rusty_opus::{Application, OpusEncoder, SignalType};

const OPUS_FRAME_SAMPLES: usize = (SAMPLE_RATE as usize) / 50; // 20 ms at 24 kHz = 480 samples
const OPUS_GRANULE_STEP: u64 = 960; // 20 ms in RFC 7845 48 kHz granule units
const OPUS_PRE_SKIP_48K: u16 = 312; // standard 6.5 ms Opus encoder lookahead at 48 kHz
const OPUS_SERIAL: u32 = 1;
const AAC_FRAME_SAMPLES: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioFormat {
    Mp3,
    Opus,
    Aac,
    Wav,
    Pcm,
    Flac,
}

impl AudioFormat {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "mp3" => Ok(AudioFormat::Mp3),
            "opus" => Ok(AudioFormat::Opus),
            "aac" => Ok(AudioFormat::Aac),
            "wav" => Ok(AudioFormat::Wav),
            "pcm" => Ok(AudioFormat::Pcm),
            "flac" => Ok(AudioFormat::Flac),
            other => {
                bail!(
                    "unsupported response_format {other:?} (supported: mp3, opus, aac, wav, pcm, flac)"
                )
            }
        }
    }

    pub fn content_type(self) -> &'static str {
        match self {
            AudioFormat::Mp3 => "audio/mpeg",
            AudioFormat::Opus => "audio/ogg",
            AudioFormat::Aac => "audio/aac",
            AudioFormat::Wav => "audio/wav",
            AudioFormat::Pcm => "audio/pcm",
            AudioFormat::Flac => "audio/flac",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            AudioFormat::Mp3 => "mp3",
            AudioFormat::Opus => "opus",
            AudioFormat::Aac => "aac",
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
        .map_err(|(_, e)| anyhow!("flacenc config: {e}"))?;
    let source = MemSource::from_samples(&samples_i32, 1, 16, SAMPLE_RATE as usize);
    let stream = flacenc::encode_with_fixed_block_size(&cfg, source, cfg.block_size)
        .map_err(|e| anyhow!("flacenc encode: {e}"))?;
    let mut sink = ByteSink::new();
    stream
        .write(&mut sink)
        .map_err(|e| anyhow!("flacenc write: {e}"))?;
    Ok(sink.into_inner())
}

pub fn encode_mp3(pcm: &[i16]) -> Result<Vec<u8>> {
    if pcm.is_empty() {
        return Ok(Vec::new());
    }
    let mut enc = StreamingMp3Encoder::new();
    let mut out = enc.push(pcm)?;
    out.extend_from_slice(&enc.finish()?);
    Ok(out)
}

pub fn encode_opus(pcm: &[i16]) -> Result<Vec<u8>> {
    let mut enc = StreamingOpusEncoder::new()?;
    let mut out = enc.take_header();
    out.extend_from_slice(&enc.push(pcm)?);
    out.extend_from_slice(&enc.finish()?);
    Ok(out)
}

pub fn encode_aac(pcm: &[i16]) -> Result<Vec<u8>> {
    if pcm.is_empty() {
        return Ok(Vec::new());
    }
    let mut enc = StreamingAacEncoder::new()?;
    let mut out = enc.push(pcm)?;
    out.extend_from_slice(&enc.finish()?);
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
            .map_err(|e| anyhow!("rusty_mp3 push: {e:?}"))?;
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

/// Continuous pure-Rust Ogg Opus encoder (RFC 7845, native 24 kHz mono — zero resampling).
pub struct StreamingOpusEncoder {
    enc: OpusEncoder,
    ogg: PacketWriter<'static, Vec<u8>>,
    pending: Vec<f32>,
    pkt_buf: Vec<u8>,
    granule_pos: u64,
    total_samples_24k: u64,
}

impl StreamingOpusEncoder {
    pub fn new() -> Result<Self> {
        let mut enc = OpusEncoder::new(SAMPLE_RATE as i32, 1, Application::Audio)
            .map_err(|e| anyhow!("rusty_opus init: {e:?}"))?;
        enc.bitrate_bps = 64_000;
        enc.lsb_depth = 16;
        enc.signal_type = Some(SignalType::Voice);

        let mut ogg = PacketWriter::new(Vec::new());
        // RFC 7845 §5.1 ID Header (`OpusHead`), 19 bytes.
        let mut opus_head = Vec::with_capacity(19);
        opus_head.extend_from_slice(b"OpusHead");
        opus_head.push(1); // version
        opus_head.push(1); // channel count (mono)
        opus_head.extend_from_slice(&OPUS_PRE_SKIP_48K.to_le_bytes());
        opus_head.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
        opus_head.extend_from_slice(&0i16.to_le_bytes()); // output gain
        opus_head.push(0); // channel mapping family 0
        ogg.write_packet(opus_head, OPUS_SERIAL, PacketWriteEndInfo::EndPage, 0)
            .map_err(|e| anyhow!("ogg write OpusHead: {e}"))?;

        // RFC 7845 §5.2 Comment Header (`OpusTags`).
        let vendor = b"murmur";
        let mut opus_tags = Vec::with_capacity(16 + vendor.len());
        opus_tags.extend_from_slice(b"OpusTags");
        opus_tags.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
        opus_tags.extend_from_slice(vendor);
        opus_tags.extend_from_slice(&0u32.to_le_bytes()); // 0 user comments
        ogg.write_packet(opus_tags, OPUS_SERIAL, PacketWriteEndInfo::EndPage, 0)
            .map_err(|e| anyhow!("ogg write OpusTags: {e}"))?;

        Ok(Self {
            enc,
            ogg,
            pending: Vec::with_capacity(OPUS_FRAME_SAMPLES * 2),
            pkt_buf: vec![0u8; 4000],
            granule_pos: 0,
            total_samples_24k: 0,
        })
    }

    pub fn take_header(&mut self) -> Vec<u8> {
        std::mem::take(self.ogg.inner_mut())
    }

    pub fn push(&mut self, pcm: &[i16]) -> Result<Vec<u8>> {
        if pcm.is_empty() {
            return Ok(Vec::new());
        }
        self.total_samples_24k += pcm.len() as u64;
        self.pending
            .extend(pcm.iter().map(|&s| f32::from(s) / 32768.0));

        let n_frames = self.pending.len() / OPUS_FRAME_SAMPLES;
        for i in 0..n_frames {
            let start = i * OPUS_FRAME_SAMPLES;
            let frame = &self.pending[start..start + OPUS_FRAME_SAMPLES];
            let n = self
                .enc
                .encode(frame, OPUS_FRAME_SAMPLES, &mut self.pkt_buf)
                .map_err(|e| anyhow!("rusty_opus encode: {e:?}"))?;
            self.granule_pos += OPUS_GRANULE_STEP;
            let end_info = if i + 1 == n_frames {
                PacketWriteEndInfo::EndPage
            } else {
                PacketWriteEndInfo::NormalPacket
            };
            self.ogg
                .write_packet(
                    self.pkt_buf[..n].to_vec(),
                    OPUS_SERIAL,
                    end_info,
                    self.granule_pos,
                )
                .map_err(|e| anyhow!("ogg write packet: {e}"))?;
        }
        self.pending.drain(..n_frames * OPUS_FRAME_SAMPLES);
        Ok(std::mem::take(self.ogg.inner_mut()))
    }

    pub fn finish(&mut self) -> Result<Vec<u8>> {
        // Append encoder lookahead zeros so the decoder recovers the tail after skipping pre_skip.
        let lookahead_24k = (OPUS_PRE_SKIP_48K as usize) / 2;
        self.pending
            .resize(self.pending.len() + lookahead_24k, 0.0f32);
        let rem = self.pending.len() % OPUS_FRAME_SAMPLES;
        if rem != 0 || self.pending.is_empty() {
            self.pending
                .resize(self.pending.len() + (OPUS_FRAME_SAMPLES - rem), 0.0f32);
        }

        let n_frames = self.pending.len() / OPUS_FRAME_SAMPLES;
        let final_gp = self.total_samples_24k * 2 + OPUS_PRE_SKIP_48K as u64;
        for i in 0..n_frames {
            let start = i * OPUS_FRAME_SAMPLES;
            let frame = &self.pending[start..start + OPUS_FRAME_SAMPLES];
            let n = self
                .enc
                .encode(frame, OPUS_FRAME_SAMPLES, &mut self.pkt_buf)
                .map_err(|e| anyhow!("rusty_opus finish encode: {e:?}"))?;
            self.granule_pos += OPUS_GRANULE_STEP;
            let is_last = i + 1 == n_frames;
            let (end_info, gp) = if is_last {
                (
                    PacketWriteEndInfo::EndStream,
                    final_gp.min(self.granule_pos),
                )
            } else {
                (PacketWriteEndInfo::NormalPacket, self.granule_pos)
            };
            self.ogg
                .write_packet(self.pkt_buf[..n].to_vec(), OPUS_SERIAL, end_info, gp)
                .map_err(|e| anyhow!("ogg write finish packet: {e}"))?;
        }
        self.pending.clear();
        Ok(std::mem::take(self.ogg.inner_mut()))
    }
}

/// Continuous pure-Rust ADTS AAC-LC encoder (24 kHz mono).
pub struct StreamingAacEncoder {
    enc: AacStreamEncoder,
    pending: Vec<i16>,
    emitted_any: bool,
}

impl StreamingAacEncoder {
    pub fn new() -> Result<Self> {
        let enc = AacStreamEncoder::new(AacEncoderConfig {
            sample_rate: SAMPLE_RATE,
            channels: 1,
            bitrate: 128_000,
        })
        .map_err(|e| anyhow!("oxideav_aac init: {e:?}"))?;
        Ok(Self {
            enc,
            pending: Vec::with_capacity(AAC_FRAME_SAMPLES * 2),
            emitted_any: false,
        })
    }

    pub fn push(&mut self, pcm: &[i16]) -> Result<Vec<u8>> {
        if pcm.is_empty() {
            return Ok(Vec::new());
        }
        self.pending.extend_from_slice(pcm);
        let n_frames = self.pending.len() / AAC_FRAME_SAMPLES;
        let mut out = Vec::new();
        for i in 0..n_frames {
            let start = i * AAC_FRAME_SAMPLES;
            let frame = self
                .enc
                .encode_frame(&self.pending[start..start + AAC_FRAME_SAMPLES])
                .map_err(|e| anyhow!("oxideav_aac encode_frame: {e:?}"))?;
            out.extend_from_slice(&frame);
            self.emitted_any = true;
        }
        self.pending.drain(..n_frames * AAC_FRAME_SAMPLES);
        Ok(out)
    }

    pub fn finish(&mut self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        if !self.pending.is_empty() || !self.emitted_any {
            let frame = self
                .enc
                .encode_frame(&self.pending)
                .map_err(|e| anyhow!("oxideav_aac tail encode_frame: {e:?}"))?;
            out.extend_from_slice(&frame);
            self.pending.clear();
            self.emitted_any = true;
        }
        let flush = self
            .enc
            .finish()
            .map_err(|e| anyhow!("oxideav_aac finish: {e:?}"))?;
        out.extend_from_slice(&flush);
        Ok(out)
    }
}

/// Unified streaming audio encoder for HTTP chunked responses across all supported formats.
pub enum StreamingEncoder {
    Pcm,
    Wav,
    Mp3(Box<StreamingMp3Encoder>),
    Opus(Box<StreamingOpusEncoder>),
    Aac(Box<StreamingAacEncoder>),
    Flac(Vec<i16>),
}

impl StreamingEncoder {
    pub fn new(fmt: AudioFormat) -> Result<Self> {
        Ok(match fmt {
            AudioFormat::Pcm => Self::Pcm,
            AudioFormat::Wav => Self::Wav,
            AudioFormat::Mp3 => Self::Mp3(Box::new(StreamingMp3Encoder::new())),
            AudioFormat::Opus => Self::Opus(Box::new(StreamingOpusEncoder::new()?)),
            AudioFormat::Aac => Self::Aac(Box::new(StreamingAacEncoder::new()?)),
            AudioFormat::Flac => Self::Flac(Vec::new()),
        })
    }

    pub fn header(&mut self) -> Vec<u8> {
        match self {
            Self::Wav => wav_header(None).to_vec(),
            Self::Opus(enc) => enc.take_header(),
            Self::Pcm | Self::Mp3(_) | Self::Aac(_) | Self::Flac(_) => Vec::new(),
        }
    }

    pub fn push(&mut self, pcm: &[i16]) -> Result<Vec<u8>> {
        match self {
            Self::Pcm | Self::Wav => Ok(encode_pcm_bytes(pcm)),
            Self::Mp3(enc) => enc.push(pcm),
            Self::Opus(enc) => enc.push(pcm),
            Self::Aac(enc) => enc.push(pcm),
            Self::Flac(buf) => {
                buf.extend_from_slice(pcm);
                Ok(Vec::new())
            }
        }
    }

    pub fn finish(&mut self) -> Result<Vec<u8>> {
        match self {
            Self::Pcm | Self::Wav => Ok(Vec::new()),
            Self::Mp3(enc) => enc.finish(),
            Self::Opus(enc) => enc.finish(),
            Self::Aac(enc) => enc.finish(),
            Self::Flac(buf) if !buf.is_empty() => encode_flac(buf),
            Self::Flac(_) => Ok(Vec::new()),
        }
    }
}

pub fn encode_full(pcm: &[i16], fmt: AudioFormat) -> Result<Vec<u8>> {
    match fmt {
        AudioFormat::Pcm => Ok(encode_pcm_bytes(pcm)),
        AudioFormat::Wav => Ok(encode_wav(pcm)),
        AudioFormat::Flac => encode_flac(pcm),
        AudioFormat::Mp3 => encode_mp3(pcm),
        AudioFormat::Opus => encode_opus(pcm),
        AudioFormat::Aac => encode_aac(pcm),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn sine_pcm(secs: f32, freq_hz: f32) -> Vec<i16> {
        let n = (SAMPLE_RATE as f32 * secs) as usize;
        (0..n)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                ((2.0 * std::f32::consts::PI * freq_hz * t).sin() * 16000.0) as i16
            })
            .collect()
    }

    #[test]
    fn encodes_all_openai_formats_full_and_streaming() {
        let pcm = sine_pcm(0.5, 440.0);
        for fmt in [
            AudioFormat::Mp3,
            AudioFormat::Opus,
            AudioFormat::Aac,
            AudioFormat::Flac,
            AudioFormat::Wav,
            AudioFormat::Pcm,
        ] {
            let full = encode_full(&pcm, fmt).unwrap();
            assert!(!full.is_empty(), "{fmt:?} full output empty");

            let mut enc = StreamingEncoder::new(fmt).unwrap();
            let mut streamed = enc.header();
            for chunk in pcm.chunks(3200) {
                streamed.extend_from_slice(&enc.push(chunk).unwrap());
            }
            streamed.extend_from_slice(&enc.finish().unwrap());
            assert!(!streamed.is_empty(), "{fmt:?} streamed output empty");
        }
    }

    #[test]
    fn opus_ogg_round_trips_cleanly_at_24khz() {
        let pcm = sine_pcm(0.5, 440.0);
        let bytes = encode_opus(&pcm).unwrap();
        assert_eq!(&bytes[0..4], b"OggS");

        let mut reader = ogg::PacketReader::new(Cursor::new(bytes));
        let p0 = reader.read_packet().unwrap().unwrap();
        assert_eq!(&p0.data[0..8], b"OpusHead");
        assert_eq!(
            u32::from_le_bytes(p0.data[12..16].try_into().unwrap()),
            SAMPLE_RATE
        );
        let p1 = reader.read_packet().unwrap().unwrap();
        assert_eq!(&p1.data[0..8], b"OpusTags");

        let mut dec = rusty_opus::OpusDecoder::new(SAMPLE_RATE as i32, 1).unwrap();
        let mut decoded = Vec::new();
        let mut frame = vec![0.0f32; OPUS_FRAME_SAMPLES];
        while let Some(pkt) = reader.read_packet().unwrap() {
            let n = dec
                .decode(&pkt.data, OPUS_FRAME_SAMPLES, &mut frame)
                .unwrap();
            decoded.extend_from_slice(&frame[..n]);
        }
        assert!(decoded.len() >= pcm.len());
        let peak = decoded.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(peak > 0.3, "decoded opus peak too low: {peak}");
    }

    #[test]
    fn aac_adts_frames_are_valid() {
        let pcm = sine_pcm(0.5, 440.0);
        let bytes = encode_aac(&pcm).unwrap();
        // ADTS syncword 0xFFF
        assert!(bytes.len() > 100);
        assert_eq!(bytes[0], 0xFF);
        assert_eq!(bytes[1] & 0xF0, 0xF0);
        let (hdr, _) = oxideav_aac::adts::AdtsHeader::parse(&bytes).unwrap();
        assert_eq!(hdr.sample_rate(), SAMPLE_RATE);
        assert_eq!(hdr.channel_configuration, 1);
    }
}
