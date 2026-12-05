FROM nvidia/cuda:12.9.0-devel-ubuntu24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
    build-essential curl ca-certificates pkg-config libssl-dev git \
    libffi-dev libxml2-dev libzstd-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# The GPU kernels (crates/murmur-kernels) are Rust compiled to PTX by cuda-oxide, whose codegen backend is
# built against a pinned rustc (crates/murmur-kernels/rust-toolchain.toml). Keep the cuda-rust rev in step with
# crates/murmur-kernels/Cargo.toml.
ARG CUDA_RUST_REV=32b93c104dc6e6445a9884f8e16f4862f2da951f
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.99.1 \
    --profile minimal -c rust-src -c rustc-dev -c llvm-tools
ENV PATH="/root/.cargo/bin:${PATH}"
ENV RUSTC_BOOTSTRAP=1
ENV CUDA_HOME=/usr/local/cuda
RUN cargo install --locked --git https://github.com/NVIDIA/cuda-rust.git --rev ${CUDA_RUST_REV} cargo-oxide

WORKDIR /src
COPY Cargo.toml Cargo.lock* ./
COPY crates ./crates

ARG MURMUR_CUDA_ARCHS="86;89;120"
ENV MURMUR_CUDA_ARCHS=${MURMUR_CUDA_ARCHS}
ENV CUDA_PTXAS=/usr/local/cuda/bin/ptxas
ENV CUDA_FATBINARY=/usr/local/cuda/bin/fatbinary

RUN if [ -f Cargo.lock ]; then cargo build --release --locked; else cargo build --release; fi

FROM nvidia/cuda:12.9.0-runtime-ubuntu24.04

RUN apt-get update -qq && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/target/release/murmur /usr/local/bin/murmur

ENV RUST_LOG=info
EXPOSE 8880

ENTRYPOINT ["/usr/local/bin/murmur"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8880"]
