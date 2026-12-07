use std::collections::BTreeMap;
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

// Builds murmur's GPU kernels (crates/murmur-kernels):
// - `cuda` feature: Rust -> PTX via cuda-oxide, then ptxas + fatbinary into $OUT_DIR/murmur_kernels.fatbin.
// - `rocm` feature: Rust -> AMDGCN HSACO via rustc --target amdgcn-amd-amdhsa into $OUT_DIR/murmur_kernels.hsaco.
// In both cases, generates typed host launch wrappers in $OUT_DIR/kernels.rs.

fn main() {
    let cuda = env::var_os("CARGO_FEATURE_CUDA").is_some();
    let rocm = env::var_os("CARGO_FEATURE_ROCM").is_some();
    let cpu = env::var_os("CARGO_FEATURE_CPU").is_some();
    assert!(
        usize::from(cuda) + usize::from(rocm) + usize::from(cpu) == 1,
        "exactly one of features `cuda`, `rocm`, or `cpu` must be enabled"
    );
    if cpu {
        println!("cargo:rerun-if-changed=build.rs");
        return;
    }

    for p in [
        "build.rs",
        "../murmur-kernels/src",
        "../murmur-kernels/Cargo.toml",
        "../murmur-kernels/Cargo.lock",
        "../murmur-kernels/rust-toolchain.toml",
    ] {
        println!("cargo:rerun-if-changed={p}");
    }

    let kernels_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("../murmur-kernels");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    if cuda {
        for v in [
            "MURMUR_CUDA_ARCHS",
            "CARGO_OXIDE",
            "CUDA_HOME",
            "CUDA_PTXAS",
            "CUDA_FATBINARY",
        ] {
            println!("cargo:rerun-if-env-changed={v}");
        }
        // The CUDA driver and cuBLAS are loaded at run time by cudarc; nothing to link.
        build_cuda_kernels(&kernels_dir, &out_dir);
    } else {
        for v in ["MURMUR_ROCM_ARCH", "ROCM_PATH", "ROCM_LIB_DIRS"] {
            println!("cargo:rerun-if-env-changed={v}");
        }
        link_rocm_libs();
        build_rocm_kernels(&kernels_dir, &out_dir);
    }
}

fn run(cmd: &mut Command, what: &str) {
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to run {what}: {e}"));
    assert!(status.success(), "{what} failed");
}

fn sanitize_inner_cargo_env(cmd: &mut Command) {
    for (k, _) in env::vars_os() {
        let k = k.to_string_lossy();
        let keep = k == "CARGO_HOME" || k.starts_with("CARGO_NET") || k.starts_with("CARGO_HTTP");
        let cargo_set = k.starts_with("CARGO")
            || k.starts_with("RUSTC")
            || k.starts_with("RUSTDOC")
            || k.starts_with("DEP_")
            || matches!(
                &*k,
                "RUSTFLAGS"
                    | "OUT_DIR"
                    | "TARGET"
                    | "HOST"
                    | "NUM_JOBS"
                    | "OPT_LEVEL"
                    | "DEBUG"
                    | "PROFILE"
                    | "RUSTUP_TOOLCHAIN"
            );
        if cargo_set && !keep {
            cmd.env_remove(&*k);
        }
    }
}

fn build_cuda_kernels(kernels_dir: &Path, out_dir: &Path) {
    let archs: Vec<u32> = env::var("MURMUR_CUDA_ARCHS")
        .unwrap_or_else(|_| "86;89;120".to_string())
        .split([';', ',', ' '])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.trim_start_matches("sm_")
                .parse()
                .expect("MURMUR_CUDA_ARCHS: bad arch")
        })
        .collect();
    assert!(
        !archs.is_empty(),
        "MURMUR_CUDA_ARCHS must name at least one arch"
    );

    // One PTX built at sm_86 works across sm_86, sm_89, and sm_120 (all use Ampere+ mma.sync m16n8k32 s8).
    let ptx_dir = out_dir.join("ptx_sm86");
    std::fs::create_dir_all(&ptx_dir).unwrap();
    let mut cmd = Command::new(env::var("CARGO_OXIDE").unwrap_or_else(|_| "cargo".into()));
    if env::var("CARGO_OXIDE").is_err() {
        cmd.arg("oxide");
    }
    cmd.args(["build", "--arch", "sm_86"]);
    cmd.current_dir(kernels_dir);
    sanitize_inner_cargo_env(&mut cmd);
    cmd.env("CARGO_TARGET_DIR", out_dir.join("kernels-target-sm86"));
    cmd.env("CUDA_OXIDE_PTX_DIR", &ptx_dir);
    run(&mut cmd, "cargo oxide build (sm_86; see flake.nix)");
    let ptx = ptx_dir.join("murmur_kernels.ptx");
    assert!(ptx.exists(), "cargo oxide produced no {}", ptx.display());

    let tool = |var: &str, name: &str| -> String {
        env::var(var).unwrap_or_else(|_| {
            env::var("CUDA_HOME")
                .ok()
                .map(|home| Path::new(&home).join("bin").join(name))
                .filter(|p| p.exists())
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| name.to_string())
        })
    };
    let ptxas = tool("CUDA_PTXAS", "ptxas");
    let fatbinary = tool("CUDA_FATBINARY", "fatbinary");

    let mut images = Vec::new();
    for &arch in &archs {
        let cubin = out_dir.join(format!("murmur_kernels_sm{arch}.cubin"));
        run(
            Command::new(&ptxas)
                .arg(format!("-arch=sm_{arch}"))
                .arg("-O3")
                .arg(&ptx)
                .arg("-o")
                .arg(&cubin),
            &format!("ptxas ({ptxas}) for sm_{arch}"),
        );
        images.push(format!(
            "--image3=kind=elf,sm={arch},file={}",
            cubin.display()
        ));
    }
    images.push(format!("--image3=kind=ptx,sm=86,file={}", ptx.display()));

    let fatbin = out_dir.join("murmur_kernels.fatbin");
    run(
        Command::new(&fatbinary)
            .arg("-64")
            .arg(format!("--create={}", fatbin.display()))
            .args(&images),
        &format!("fatbinary ({fatbinary})"),
    );

    let entries = parse_ptx_entries(&ptx);
    generate_kernel_stubs(&entries, &BTreeMap::new(), &out_dir.join("kernels.rs"));
}

fn link_rocm_libs() {
    if let Ok(dirs) = env::var("ROCM_LIB_DIRS") {
        for d in dirs.split(':').filter(|s| !s.is_empty()) {
            println!("cargo:rustc-link-search=native={d}");
        }
    } else {
        let rocm_path = env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".to_string());
        println!("cargo:rustc-link-search=native={rocm_path}/lib");
    }
    println!("cargo:rustc-link-lib=amdhip64");
    println!("cargo:rustc-link-lib=rocblas");
}

fn build_rocm_kernels(kernels_dir: &Path, out_dir: &Path) {
    let arch = env::var("MURMUR_ROCM_ARCH").unwrap_or_else(|_| "gfx1151".to_string());
    let target_dir = out_dir.join(format!("kernels-target-rocm-{arch}"));

    let mut cmd = Command::new("cargo");
    cmd.args([
        "build",
        "--lib",
        "--release",
        "--no-default-features",
        "--features",
        "rocm",
        "--target",
        "amdgcn-amd-amdhsa",
        "-Z",
        "build-std=core",
    ]);
    cmd.current_dir(kernels_dir);
    sanitize_inner_cargo_env(&mut cmd);
    cmd.env("RUSTC_BOOTSTRAP", "1");
    cmd.env("CARGO_TARGET_DIR", &target_dir);
    cmd.env(
        "RUSTFLAGS",
        format!("-C target-cpu={arch} --emit=llvm-ir,link"),
    );

    run(&mut cmd, &format!("murmur-kernels ROCm build for {arch}"));

    let release_dir = target_dir.join("amdgcn-amd-amdhsa/release");
    let elf = release_dir.join("murmur_kernels.elf");
    assert!(
        elf.exists(),
        "ROCm kernel build produced no {}",
        elf.display()
    );
    std::fs::copy(&elf, out_dir.join("murmur_kernels.hsaco")).unwrap();

    let ll = release_dir.join("deps/murmur_kernels.ll");
    let (entries, lds) = parse_amdgpu_llvm_ir(&ll);
    generate_kernel_stubs(&entries, &lds, &out_dir.join("kernels.rs"));
}

type Entries = BTreeMap<String, Vec<&'static str>>;

/// Splits `name(p0, p1, ...)` starting at `name`, tracking nested parens so LLVM IR
/// parameter attributes like `align(16)` don't terminate or split the list prematurely.
fn split_signature<'a>(s: &'a str, what: &str) -> (&'a str, Vec<&'a str>, &'a str) {
    let lparen = s.find('(').unwrap_or_else(|| panic!("{what} missing '('"));
    let name = s[..lparen].trim();
    let after = &s[lparen + 1..];
    let (mut depth, mut start) = (1usize, 0usize);
    let mut params = Vec::new();
    for (idx, ch) in after.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' if depth > 1 => depth -= 1,
            ',' | ')' if depth == 1 => {
                let p = after[start..idx].trim();
                if !p.is_empty() {
                    params.push(p);
                }
                if ch == ')' {
                    return (name, params, &after[idx + 1..]);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    panic!("{what} {name} missing ')'");
}

fn parse_ptx_entries(ptx: &Path) -> Entries {
    let text = std::fs::read_to_string(ptx).unwrap();
    let mut entries = Entries::new();
    let mut rest = text.as_str();
    while let Some(pos) = rest.find(".visible .entry ") {
        let (name, raw_params, tail) =
            split_signature(&rest[pos + ".visible .entry ".len()..], "PTX entry");
        let params = raw_params
            .into_iter()
            .map(|raw| {
                let tokens: Vec<&str> = raw.split_whitespace().collect();
                assert!(
                    tokens.len() >= 3 && tokens[0] == ".param",
                    "unexpected PTX param in {name}: {raw:?}"
                );
                let decl = &tokens[1..tokens.len() - 1];
                match (decl[0], decl.contains(&".ptr")) {
                    (".u64" | ".b64", true) => "DevPtr",
                    (".u64" | ".s64" | ".b64", false) => "i64",
                    (".u32" | ".s32" | ".b32", false) => "i32",
                    (".f32", false) => "f32",
                    _ => panic!("unsupported PTX param type in {name}: {raw:?}"),
                }
            })
            .collect();
        entries.insert(name.to_string(), params);
        rest = tail;
    }
    entries
}

fn parse_amdgpu_llvm_ir(ll: &Path) -> (Entries, BTreeMap<String, u32>) {
    let text = std::fs::read_to_string(ll).unwrap();
    let mut entries = Entries::new();
    let mut lds = BTreeMap::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("define ")
            && let Some(pos) = trimmed.find("amdgpu_kernel void @")
        {
            let (name, raw_params, _) = split_signature(
                &trimmed[pos + "amdgpu_kernel void @".len()..],
                "LLVM IR kernel",
            );
            let params = raw_params
                .into_iter()
                .map(|raw| match raw.split_whitespace().next().unwrap_or("") {
                    "ptr" => "DevPtr",
                    "i64" => "i64",
                    "i32" => "i32",
                    "float" => "f32",
                    other => {
                        panic!("unsupported LLVM IR param type {other:?} in {name}: {raw:?}")
                    }
                })
                .collect();
            entries.insert(name.to_string(), params);
        } else if let Some(rest) = trimmed.strip_prefix("@__murmur_lds_") {
            let (kname, rhs) = rest.split_once(" = ").expect("__murmur_lds missing '='");
            let lit = rhs
                .split_once("c\"")
                .and_then(|(_, s)| s.split_once('"'))
                .unwrap_or_else(|| panic!("unexpected __murmur_lds for {kname}: {trimmed}"))
                .0;
            lds.insert(
                kname.trim().to_string(),
                u32::from_le_bytes(parse_llvm_c_bytes(lit, kname.trim())),
            );
        }
    }
    (entries, lds)
}

fn parse_llvm_c_bytes(s: &str, kname: &str) -> [u8; 4] {
    let mut out = Vec::with_capacity(4);
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' {
            let hex = std::str::from_utf8(&b[i + 1..i + 3]).expect("hex escape");
            out.push(u8::from_str_radix(hex, 16).expect("valid hex byte"));
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    out.try_into()
        .unwrap_or_else(|v| panic!("expected 4-byte u32 in __murmur_lds_{kname}, got {v:?}"))
}

fn generate_kernel_stubs(entries: &Entries, static_lds: &BTreeMap<String, u32>, out: &Path) {
    use std::fmt::Write as _;
    assert!(!entries.is_empty(), "no GPU kernel entries found");

    let mut code = String::with_capacity(entries.len() * 512);
    code.push_str("// Auto-generated by build.rs from compiled GPU entry points. Do not edit.\n");
    for (name, params) in entries {
        let extra_lds = static_lds.get(name).copied().unwrap_or(0) as usize;
        let _ = writeln!(code, "\npub(crate) fn {name}(");
        code.push_str("    launch: Launch,\n    stream: &Stream,\n");
        for (i, ty) in params.iter().enumerate() {
            let _ = writeln!(code, "    mut p{i}: {ty},");
        }
        let _ = writeln!(
            code,
            ") -> anyhow::Result<()> {{\n    static K: OnceLock<Kernel> = OnceLock::new();\n    let k = Kernel::cached(&K, {name:?})?;\n    let mut args = ["
        );
        for i in 0..params.len() {
            let _ = writeln!(
                code,
                "        std::ptr::from_mut(&mut p{i}).cast::<c_void>(),"
            );
        }
        let launch_expr = if extra_lds == 0 {
            "launch".to_string()
        } else {
            format!("Launch {{ smem: launch.smem + {extra_lds}, ..launch }}")
        };
        let _ = writeln!(
            code,
            "    ];\n    // SAFETY: parameter count and ABI types match the compiled GPU entry (`DevPtr` is `repr(transparent)`).\n    unsafe {{ k.launch({launch_expr}, stream, &mut args) }}\n}}"
        );
    }
    std::fs::write(out, code).unwrap();
}
