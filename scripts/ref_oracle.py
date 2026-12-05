# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#   "torch>=2.5",
#   "transformers>=4.45",
#   "huggingface_hub>=0.25",
#   "loguru>=0.7",
#   "attrs>=24.0",
#   "numpy>=1.26",
#   "scipy>=1.13",
# ]
# ///
"""
Ground-truth oracle generator for `murmur verify --oracle <out.json>`.

Runs `hexgrad/Kokoro-82M` through the official `KModel` (unquantized FP32) with
deterministic zero-noise SineGen so every stage (`bert_dur`, `d`, `pred_dur`,
`F0_pred`, `N_pred`, `t_en`, `audio`) can be verified numerically against murmur's
GPU kernels.

Usage:
    uv run scripts/ref_oracle.py --out oracle.json
    uv run scripts/ref_oracle.py --device cuda --bench --out oracle.json
"""

import argparse
import glob
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch


def find_kokoro_snapshot(model_dir: str | None) -> Path:
    if model_dir:
        return Path(model_dir)
    pattern = os.path.expanduser(
        "~/.cache/huggingface/hub/models--hexgrad--Kokoro-82M/snapshots/*"
    )
    matches = sorted(glob.glob(pattern))
    if matches:
        return Path(matches[-1])
    from huggingface_hub import snapshot_download

    return Path(snapshot_download("hexgrad/Kokoro-82M"))


def load_kmodel_class():
    # Stub misaki so kokoro/__init__.py imports cleanly without spacy/espeak
    if "misaki" not in sys.modules:
        m = types.ModuleType("misaki")
        m.en = types.SimpleNamespace(MToken=object, G2P=object)
        m.espeak = types.SimpleNamespace()
        sys.modules["misaki"] = m

    candidates = [
        os.environ.get("KOKORO_SRC", ""),
        "/home/lucien/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/ddae4bd7-8ffc-45e2-a6ed-82724b86a8e9/scratch/refs/kokoro",
    ]
    for c in candidates:
        if c and os.path.isdir(os.path.join(c, "kokoro")):
            if c not in sys.path:
                sys.path.insert(0, c)
            break
    from kokoro.model import KModel

    return KModel


DEFAULT_CASES = [
    {
        "name": "short_hello",
        "voice": "af_heart",
        "speed": 1.0,
        "phonemes": "həlˈO wˈɜɹld!",
    },
    {
        "name": "medium_pangram",
        "voice": "af_bella",
        "speed": 1.0,
        "phonemes": "ðə kwˈɪk bɹˈWn fˈɑks ʤˈʌmps ˈOvɚ ðə lˈAzI dˈɔɡ.",
    },
    {
        "name": "fast_british",
        "voice": "bm_george",
        "speed": 1.25,
        "phonemes": "ɡˈʊd mˈɔːnɪŋ, hˈW ɑː jˈuː tədˈA?",
    },
    {
        "name": "long_sentence",
        "voice": "am_michael",
        "speed": 0.9,
        "phonemes": "mˈɜɹmɚ ɪz ɐ dˈɛdᵻkˌAtᵻd ɹˈʌst ʤˌiːpˌiːjˈuː ˈɪnfɚɹəns ˈɛnʤən bˈɪlt ɪksklˈusɪvli fɔɹ kˈOkəɹO.",
    },
]


def run_case(model, snap: Path, case: dict, device: torch.device) -> dict:
    voice_path = snap / "voices" / f"{case['voice']}.pt"
    pack = torch.load(voice_path, map_location=device, weights_only=True)
    ps = case["phonemes"]
    speed = float(case["speed"])
    ref_s = pack[len(ps) - 1]  # [1, 256]

    input_ids_list = [model.vocab[p] for p in ps if p in model.vocab]
    input_ids = torch.LongTensor([[0, *input_ids_list, 0]]).to(device)
    input_lengths = torch.full((1,), input_ids.shape[-1], device=device, dtype=torch.long)
    text_mask = (
        torch.arange(input_lengths.max(), device=device)
        .unsqueeze(0)
        .expand(1, -1)
        + 1
        > input_lengths.unsqueeze(1)
    )

    # Deterministic hash-based Gaussian noise for SineGen matching murmur's
    # `sinegen_synth_har` with `seed = 42` (avoids artificial constant-signal
    # atan2(0, 0) phase singularities in unvoiced STFT frames).
    def hash_u32_np(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.uint32)
        x ^= x >> np.uint32(16)
        x = (x * np.uint32(0x7FEB352D)).astype(np.uint32)
        x ^= x >> np.uint32(15)
        x = (x * np.uint32(0x846CA68B)).astype(np.uint32)
        x ^= x >> np.uint32(16)
        return x

    def det_randn_like(t: torch.Tensor, **kw) -> torch.Tensor:
        if t.ndim == 3 and t.shape[0] == 1 and t.shape[2] == 9:
            t_len = t.shape[1]
            ts = np.arange(t_len, dtype=np.uint32)[:, None]
            hs = np.arange(9, dtype=np.uint32)[None, :]
            k0 = hash_u32_np(
                np.uint32(42)
                ^ (ts * np.uint32(0x9E3779B9)).astype(np.uint32)
                ^ (hs * np.uint32(0x85EBCA6B)).astype(np.uint32)
            )
            k1 = hash_u32_np(k0 ^ np.uint32(0xC2B2AE35))
            u1 = ((k0 >> np.uint32(8)).astype(np.float32) + np.float32(1.0)) * np.float32(
                1.0 / 16777217.0
            )
            u2 = (k1 >> np.uint32(8)).astype(np.float32) * np.float32(1.0 / 16777216.0)
            g = np.sqrt(np.float32(-2.0) * np.log(u1)) * np.cos(
                np.float32(2.0 * np.pi) * u2
            )
            return torch.from_numpy(g).unsqueeze(0).to(device=t.device, dtype=t.dtype)
        return torch.zeros_like(t, **kw)

    orig_rand = torch.rand
    orig_randn_like = torch.randn_like
    torch.rand = lambda *a, **kw: torch.zeros(*a, **kw)
    torch.randn_like = det_randn_like
    try:
        with torch.no_grad():
            bert_dur = model.bert(input_ids, attention_mask=(~text_mask).int())
            d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
            s = ref_s[:, 128:]
            d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
            x, _ = model.predictor.lstm(d)
            duration = model.predictor.duration_proj(x)
            duration = torch.sigmoid(duration).sum(axis=-1) / speed
            pred_dur = torch.round(duration).clamp(min=1).long().squeeze()
            indices = torch.repeat_interleave(
                torch.arange(input_ids.shape[1], device=device), pred_dur
            )
            pred_aln_trg = torch.zeros((input_ids.shape[1], indices.shape[0]), device=device)
            pred_aln_trg[indices, torch.arange(indices.shape[0], device=device)] = 1
            pred_aln_trg = pred_aln_trg.unsqueeze(0)
            en = d.transpose(-1, -2) @ pred_aln_trg
            F0_pred, N_pred = model.predictor.F0Ntrain(en, s)
            t_en = model.text_encoder(input_ids, input_lengths, text_mask)
            asr = t_en @ pred_aln_trg
            audio = model.decoder(asr, F0_pred, N_pred, ref_s[:, :128]).squeeze()
    finally:
        torch.rand = orig_rand
        torch.randn_like = orig_randn_like

    def summary(t: torch.Tensor, head: int = 16) -> dict:
        arr = t.detach().float().cpu().reshape(-1).numpy()
        return {
            "shape": list(t.shape),
            "l2": float(np.linalg.norm(arr)),
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "head": [float(v) for v in arr[:head]],
        }

    audio_np = audio.detach().float().cpu().numpy()
    return {
        "name": case["name"],
        "voice": case["voice"],
        "speed": speed,
        "phonemes": ps,
        "input_ids": [0, *input_ids_list, 0],
        "pred_dur": [int(v) for v in pred_dur.detach().cpu().tolist()],
        "stages": {
            "bert_dur": summary(bert_dur),
            "d_en": summary(d_en),
            "d": summary(d),
            "F0_pred": summary(F0_pred),
            "N_pred": summary(N_pred),
            "t_en": summary(t_en),
            "audio": summary(audio, head=32),
        },
        # Store subsampled + full audio checksum & key slices for exact waveform SNR comparison
        "audio_len": int(len(audio_np)),
        "audio_f32": [float(v) for v in audio_np[::16]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()

    snap = find_kokoro_snapshot(args.model_dir)
    KModel = load_kmodel_class()
    device = torch.device(args.device)
    # Disable TF32 for exact FP32 reference oracle
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    model = KModel(
        repo_id="hexgrad/Kokoro-82M",
        config=str(snap / "config.json"),
        model=str(snap / "kokoro-v1_0.pth"),
    ).to(device).eval()

    cases = [run_case(model, snap, c, device) for c in DEFAULT_CASES]
    out = {
        "model": "hexgrad/Kokoro-82M",
        "device": str(device),
        "cases": cases,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {len(cases)} oracle cases to {args.out}")
    for c in cases:
        print(
            f"  {c['name']:16s} L={len(c['input_ids']):3d} F={sum(c['pred_dur']):4d} "
            f"audio={c['audio_len']:6d} ({c['audio_len']/24000:.2f}s) "
            f"l2={c['stages']['audio']['l2']:.4f}"
        )

    if args.bench:
        print("\n=== PyTorch FP32 Baseline Benchmark ===")
        pack = torch.load(snap / "voices" / "af_heart.pt", map_location=device, weights_only=True)
        for label, ps in [
            ("short (14 ph)", DEFAULT_CASES[0]["phonemes"]),
            ("medium (49 ph)", DEFAULT_CASES[1]["phonemes"]),
            ("long (93 ph)", DEFAULT_CASES[3]["phonemes"]),
            ("max (450 ph)", ("ðə kwˈɪk bɹˈWn fˈɑks ʤˈʌmps ˈOvɚ ðə lˈAzI dˈɔɡ. " * 9)[:450]),
        ]:
            ref_s = pack[len(ps) - 1]
            # warmup
            for _ in range(3):
                _ = model(ps, ref_s, 1.0, return_output=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times = []
            audio_len = 0
            for _ in range(10):
                t0 = time.perf_counter()
                out_m = model(ps, ref_s, 1.0, return_output=True)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)
                audio_len = len(out_m.audio)
            times.sort()
            p50 = times[len(times) // 2]
            audio_s = audio_len / 24000.0
            print(f"  {label:18s}: p50={p50:6.2f} ms | audio={audio_s:5.2f}s | RTFx={audio_s/(p50/1000.0):6.1f}x")


if __name__ == "__main__":
    main()
