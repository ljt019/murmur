# Murmur

Inference engine for [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M) 

## Supported hardware & precisions

| Precision | Weight VRAM | Notes |
|---|---|---|
| `fp32` | 307.4 MiB | Exact IEEE FP32 |
| `bf16` | 215.4 MiB | FP32 prosody frontend + BF16 Tensor-Core vocoder |
| `int8` | 182.4 MiB | FP32 prosody frontend + W8A8 INT8 Tensor-Core vocoder (exact durations/timestamps) |

| Platform | Arch | Backend | Precisions |
|---|---|---|---|
| NVIDIA Ampere | `sm_86` | CUDA | INT8, BF16, FP32 |
| NVIDIA Ada | `sm_89` | CUDA | INT8, BF16, FP32 |
| NVIDIA Blackwell | `sm_120` | CUDA | INT8, BF16, FP32 |
| AMD Strix Halo (RDNA 3.5) | `gfx1151` | ROCm 7 | INT8, BF16, FP32 |
| CPU (`x86_64` / `aarch64`) | AVX-512 VNNI / AVX2 / portable | CPU | INT8, BF16, FP32 |

CUDA is the default backend. For ROCm, build with `--no-default-features --features rocm` (uses `amdhip64` and `rocblas` via [`rocm-rs`](https://crates.io/crates/rocm-rs)). For CPU-only builds (no GPU toolkit or Nix required), build with `--no-default-features --features cpu`.

## Benchmarks

End-to-end 24 kHz mono synthesis (`p50`, `af_heart`, `speed=1.0`):

| GPU | Arch | Mode | `short` (1.55 s) | `medium` (3.15 s) | `long` (6.00 s) | `max` (25.25 s) |
|---|---|---|---:|---:|---:|---:|
| NVIDIA RTX PRO 6000 Blackwell | `sm_120` | `int8` | **4.84 ms (320.5x)** | **6.26 ms (503.2x)** | **10.84 ms (553.7x)** | **33.22 ms (760.0x)** |
| NVIDIA L40S | `sm_89` | `int8` | **4.59 ms (337.8x)** | **6.23 ms (505.8x)** | **9.23 ms (650.1x)** | **40.11 ms (629.5x)** |
| NVIDIA RTX 3060 12 GB | `sm_86` | `int8` | **12.38 ms (125.2x)** | **20.29 ms (155.2x)** | **34.14 ms (175.7x)** | **139.49 ms (181.0x)** |
| NVIDIA RTX 3060 12 GB | `sm_86` | `bf16` | 15.51 ms (100.0x) | 28.43 ms (110.8x) | 47.73 ms (125.7x) | 187.66 ms (134.5x) |
| NVIDIA RTX 3060 12 GB | `sm_86` | `fp32` | 24.55 ms (63.1x) | 44.47 ms (70.8x) | 80.00 ms (75.0x) | 328.92 ms (76.8x) |
| NVIDIA RTX 3060 12 GB | `sm_86` | PyTorch FP32 | 67.24 ms (23.1x) | 61.22 ms (51.5x) | 139.64 ms (43.0x) | 402.40 ms (62.7x) |
| AMD Strix Halo (ROCm 7.2) | `gfx1151` | `int8` | **16.52 ms (93.8x)** | **26.45 ms (119.1x)** | **43.29 ms (138.6x)** | **185.65 ms (136.0x)** |
| AMD Ryzen 9 9950X3D | `cpu-x86_64` | `int8` | 125.45 ms (12.4x) | 213.64 ms (14.7x) | 318.90 ms (18.8x) | 1119.21 ms (22.6x) |

## Quick start

### NVIDIA (CUDA)

```bash
nix develop
cargo build --release
./target/release/murmur --quant int8 serve --host 0.0.0.0 --port 8880
```

The default build is a fatbin for `sm_86`, `sm_89`, and `sm_120`. For a faster single-arch build:

```bash
MURMUR_CUDA_ARCHS=86 cargo build --release
```

### AMD (ROCm / Strix Halo)

```bash
nix develop .#rocm
cargo build --release --no-default-features --features rocm
./target/release/murmur --quant int8 serve --host 0.0.0.0 --port 8880
```

Outside Nix, set `ROCM_PATH=/opt/rocm` (or colon-separated `ROCM_LIB_DIRS`) and `SKIP_BINDGEN=1` so `rocm-rs` uses its pre-generated bindings and `build.rs` links `amdhip64` and `rocblas` directly. Override the target GPU architecture with `MURMUR_ROCM_ARCH` (defaults to `gfx1151`).

### CPU

```bash
cargo build --release --no-default-features --features cpu
./target/release/murmur --quant int8 serve --host 0.0.0.0 --port 8880
```

### Kernel architecture

All GPU kernels live in `crates/murmur-kernels` and share model-level implementations (`elem`, `attention`, `rnn`, `conv`, `signal`) behind `src/arch/`, specializing only the Tensor-Core W8A8 INT8 GEMM per hardware target:
- **CUDA:** compiled to PTX by [cuda-oxide](https://github.com/NVIDIA/cuda-rust); `crates/murmur/build.rs` runs `cargo oxide build`, compiles cubins per arch with `ptxas`, and embeds a fatbin.
- **ROCm:** compiled directly to AMDGCN HSACO (`rustc --target amdgcn-amd-amdhsa -Z build-std=core`) with native RDNA 3.5 `v_wmma_i32_16x16x16_iu8`; `crates/murmur/build.rs` parses the emitted LLVM IR to generate typed host launch wrappers and static LDS sizing.

Both backends use Rust 1.99.1 with `rust-src`, `rustc-dev`, and `llvm-tools` (pinned in `crates/murmur-kernels/rust-toolchain.toml` and provided by `nix develop` / `nix develop .#rocm`).

## Testing and verification

```bash
cargo test --release -- --test-threads=1                                         # CUDA unit + GPU kernel tests
cargo test --release --no-default-features --features rocm -- --test-threads=1   # ROCm unit + GPU kernel tests
cargo test --release --no-default-features --features cpu -- --test-threads=1    # CPU unit + op tests
./target/release/murmur --quant int8 verify    # determinism + G2P/timestamp verification
./target/release/murmur --quant int8 bench     # short/medium/long/max throughput bench
```

To check parity against the reference PyTorch `KModel`:

```bash
uv run scripts/ref_oracle.py --device cuda --out oracle.json
./target/release/murmur --quant int8 verify --oracle oracle.json
```

## Docker deployment

Example `compose.yml` for an NVIDIA GPU:

```yaml
services:
  kokoro-murmur:
    build:
      context: .
      args:
        MURMUR_CUDA_ARCHS: "86;89;120"
    ports:
      - "8880:8880"
    volumes:
      - /path/to/hf-cache:/root/.cache/huggingface
    environment:
      - MURMUR_QUANT=int8
      - RUST_LOG=info
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```
