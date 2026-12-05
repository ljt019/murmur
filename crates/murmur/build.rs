use std::collections::BTreeMap;
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

// Builds murmur's GPU kernels (crates/murmur-kernels):
// - `cuda` feature: Rust -> PTX via cuda-oxide, then ptxas + fatbinary into $OUT_DIR/murmur_kernels.fatbin.
// - `rocm` feature: Rust -> AMDGCN HSACO via rustc --target amdgcn-amd-amdhsa into $OUT_DIR/murmur_kernels.hsaco.
// In both cases, generates typed host launch wrappers in $OUT_DIR/kernels.rs.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../murmur-kernels/src");
    println!("cargo:rerun-if-changed=../murmur-kernels/Cargo.toml");
    println!("cargo:rerun-if-changed=../murmur-kernels/Cargo.lock");

    let cuda = env::var_os("CARGO_FEATURE_CUDA").is_some();
    let rocm = env::var_os("CARGO_FEATURE_ROCM").is_some();
    assert!(
        cuda ^ rocm,
        "exactly one of features `cuda` or `rocm` must be enabled"
    );

    if cuda {
        println!("cargo:rerun-if-env-changed=MURMUR_CUDA_ARCHS");
        println!("cargo:rerun-if-env-changed=CUDA_PTXAS");
        println!("cargo:rerun-if-env-changed=CUDA_FATBINARY");
        // The CUDA driver and cuBLAS are loaded at run time by cudarc; nothing to link.
        build_cuda_kernels();
    } else {
        println!("cargo:rerun-if-env-changed=MURMUR_ROCM_ARCH");
        println!("cargo:rerun-if-env-changed=ROCM_PATH");
        println!("cargo:rerun-if-env-changed=ROCM_LIB_DIRS");
        link_rocm_libs();
        build_rocm_kernels();
    }
}

fn sanitize_inner_cargo_env(cmd: &mut Command) {
    for (k, _) in env::vars_os() {
        let k = k.to_string_lossy();
        let keep = k == "CARGO_HOME" || k.starts_with("CARGO_NET") || k.starts_with("CARGO_HTTP");
        let cargo_set = k.starts_with("CARGO")
            || k.starts_with("RUSTC")
            || k.starts_with("RUSTDOC")
            || k.starts_with("DEP_")
            || k == "RUSTFLAGS"
            || k == "OUT_DIR"
            || k == "TARGET"
            || k == "HOST"
            || k == "NUM_JOBS"
            || k == "OPT_LEVEL"
            || k == "DEBUG"
            || k == "PROFILE"
            || k == "RUSTUP_TOOLCHAIN";
        if cargo_set && !keep {
            cmd.env_remove(&*k);
        }
    }
}

fn build_cuda_kernels() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let kernels_dir = manifest_dir.join("../murmur-kernels");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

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
    cmd.arg("build").arg("--arch").arg("sm_86");
    cmd.current_dir(&kernels_dir);
    sanitize_inner_cargo_env(&mut cmd);
    cmd.env("CARGO_TARGET_DIR", out_dir.join("kernels-target-sm86"));
    cmd.env("CUDA_OXIDE_PTX_DIR", &ptx_dir);
    let status = cmd.status().unwrap_or_else(|e| {
        panic!("failed to run `cargo oxide` ({e}); the Rust kernels need cuda-oxide's cargo-oxide, see flake.nix")
    });
    assert!(status.success(), "cargo oxide build failed for sm_86");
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
        let status = Command::new(&ptxas)
            .arg(format!("-arch=sm_{arch}"))
            .arg("-O3")
            .arg(&ptx)
            .arg("-o")
            .arg(&cubin)
            .status()
            .unwrap_or_else(|e| panic!("failed to run ptxas ({ptxas}): {e}"));
        assert!(status.success(), "ptxas failed for sm_{arch}");
        images.push(format!(
            "--image3=kind=elf,sm={arch},file={}",
            cubin.display()
        ));
    }
    images.push(format!("--image3=kind=ptx,sm=86,file={}", ptx.display()));

    let fatbin = out_dir.join("murmur_kernels.fatbin");
    let status = Command::new(&fatbinary)
        .arg("-64")
        .arg(format!("--create={}", fatbin.display()))
        .args(&images)
        .status()
        .unwrap_or_else(|e| panic!("failed to run fatbinary ({fatbinary}): {e}"));
    assert!(status.success(), "fatbinary failed");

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

fn build_rocm_kernels() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let kernels_dir = manifest_dir.join("../murmur-kernels");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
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
    cmd.current_dir(&kernels_dir);
    sanitize_inner_cargo_env(&mut cmd);
    cmd.env("RUSTC_BOOTSTRAP", "1");
    cmd.env("CARGO_TARGET_DIR", &target_dir);
    cmd.env(
        "RUSTFLAGS",
        format!("-C target-cpu={arch} --emit=llvm-ir,link"),
    );

    let status = cmd.status().unwrap_or_else(|e| {
        panic!("failed to run cargo build for amdgcn-amd-amdhsa ({e}); see flake.nix .#rocm")
    });
    assert!(
        status.success(),
        "murmur-kernels ROCm build failed for {arch}"
    );

    let release_dir = target_dir.join("amdgcn-amd-amdhsa/release");
    let elf = release_dir.join("murmur_kernels.elf");
    assert!(
        elf.exists(),
        "ROCm kernel build produced no {}",
        elf.display()
    );
    std::fs::copy(&elf, out_dir.join("murmur_kernels.hsaco")).unwrap();

    let deps_dir = release_dir.join("deps");
    let mut ll_files: Vec<PathBuf> = std::fs::read_dir(&deps_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().is_some_and(|e| e == "ll")
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("murmur_kernels"))
        })
        .collect();
    ll_files.sort_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
    let ll = ll_files
        .pop()
        .unwrap_or_else(|| panic!("no murmur_kernels*.ll found in {}", deps_dir.display()));

    let (entries, lds) = parse_amdgpu_llvm_ir(&ll);
    generate_kernel_stubs(&entries, &lds, &out_dir.join("kernels.rs"));
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ParamTy {
    Ptr,
    I64,
    I32,
    F32,
}

impl ParamTy {
    fn rust_ty(self) -> &'static str {
        match self {
            ParamTy::Ptr => "DevPtr",
            ParamTy::I64 => "i64",
            ParamTy::I32 => "i32",
            ParamTy::F32 => "f32",
        }
    }
}

fn parse_ptx_entries(ptx: &Path) -> BTreeMap<String, Vec<ParamTy>> {
    let text = std::fs::read_to_string(ptx).unwrap();
    let mut entries = BTreeMap::new();
    let mut rest = text.as_str();
    while let Some(pos) = rest.find(".visible .entry ") {
        rest = &rest[pos + ".visible .entry ".len()..];
        let lparen = rest.find('(').expect("PTX entry missing '('");
        let name = rest[..lparen].trim();
        let after_lparen = &rest[lparen + 1..];
        let rparen = after_lparen.find(')').expect("PTX entry missing ')'");
        let param_block = &after_lparen[..rparen];
        let mut params = Vec::new();
        for raw in param_block.split(',') {
            let raw = raw.trim();
            if raw.is_empty() {
                continue;
            }
            let tokens: Vec<&str> = raw.split_whitespace().collect();
            assert!(
                tokens.len() >= 3 && tokens[0] == ".param",
                "unexpected PTX param in {name}: {raw:?}"
            );
            let decl = &tokens[1..tokens.len() - 1];
            let ty = if decl.contains(&".ptr") {
                assert!(
                    decl.contains(&".u64") || decl.contains(&".b64"),
                    "non-64-bit PTX pointer param in {name}: {raw:?}"
                );
                ParamTy::Ptr
            } else if decl.contains(&".u64") || decl.contains(&".s64") || decl.contains(&".b64") {
                ParamTy::I64
            } else if decl.contains(&".u32") || decl.contains(&".s32") || decl.contains(&".b32") {
                ParamTy::I32
            } else if decl.contains(&".f32") {
                ParamTy::F32
            } else {
                panic!("unsupported PTX param type in {name}: {raw:?}");
            };
            params.push(ty);
        }
        let prev = entries.insert(name.to_string(), params);
        assert!(prev.is_none(), "duplicate PTX entry {name}");
        rest = &after_lparen[rparen + 1..];
    }
    assert!(
        !entries.is_empty(),
        "no PTX entries found in {}",
        ptx.display()
    );
    entries
}

fn parse_amdgpu_llvm_ir(ll: &Path) -> (BTreeMap<String, Vec<ParamTy>>, BTreeMap<String, u32>) {
    let text = std::fs::read_to_string(ll).unwrap();
    let mut entries = BTreeMap::new();
    let mut lds = BTreeMap::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("define ")
            && let Some(pos) = trimmed.find("amdgpu_kernel void @")
        {
            let rest = &trimmed[pos + "amdgpu_kernel void @".len()..];
            let lparen = rest.find('(').expect("LLVM IR kernel missing '('");
            let name = rest[..lparen].trim();
            let after_lparen = &rest[lparen + 1..];
            let mut depth = 1usize;
            let mut rparen = None;
            for (idx, ch) in after_lparen.char_indices() {
                match ch {
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 {
                            rparen = Some(idx);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let rparen = rparen.unwrap_or_else(|| panic!("LLVM IR kernel {name} missing ')'"));
            let param_block = &after_lparen[..rparen];
            let mut params = Vec::new();
            let mut start = 0usize;
            let mut pdepth = 0usize;
            for (idx, ch) in param_block.char_indices() {
                match ch {
                    '(' => pdepth += 1,
                    ')' => pdepth = pdepth.saturating_sub(1),
                    ',' if pdepth == 0 => {
                        if let Some(ty) = parse_llvm_param(&param_block[start..idx], name) {
                            params.push(ty);
                        }
                        start = idx + 1;
                    }
                    _ => {}
                }
            }
            if let Some(ty) = parse_llvm_param(&param_block[start..], name) {
                params.push(ty);
            }
            let prev = entries.insert(name.to_string(), params);
            assert!(prev.is_none(), "duplicate AMDGPU kernel {name}");
        } else if let Some(rest) = trimmed.strip_prefix("@__murmur_lds_") {
            let eq = rest.find(" = ").expect("__murmur_lds symbol missing '='");
            let kname = rest[..eq].trim();
            let bytes = if rest.contains("zeroinitializer") {
                [0u8; 4]
            } else {
                let cstart = rest.find("c\"").unwrap_or_else(|| {
                    panic!("unexpected __murmur_lds initializer for {kname}: {trimmed}")
                });
                let after = &rest[cstart + 2..];
                let cend = after
                    .find('"')
                    .expect("unterminated c\"...\" in __murmur_lds");
                parse_llvm_c_bytes(&after[..cend], kname)
            };
            lds.insert(kname.to_string(), u32::from_le_bytes(bytes));
        }
    }
    assert!(
        !entries.is_empty(),
        "no amdgpu_kernel entries found in {}",
        ll.display()
    );
    (entries, lds)
}

fn parse_llvm_param(raw: &str, kname: &str) -> Option<ParamTy> {
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    let first = raw.split_whitespace().next()?;
    let ty = match first {
        "ptr" => ParamTy::Ptr,
        "i64" => ParamTy::I64,
        "i32" => ParamTy::I32,
        "float" => ParamTy::F32,
        other => panic!("unsupported LLVM IR param type {other:?} in {kname}: {raw:?}"),
    };
    Some(ty)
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
    assert_eq!(
        out.len(),
        4,
        "expected 4-byte u32 in __murmur_lds_{kname}, got {out:?}"
    );
    [out[0], out[1], out[2], out[3]]
}

fn generate_kernel_stubs(
    entries: &BTreeMap<String, Vec<ParamTy>>,
    static_lds: &BTreeMap<String, u32>,
    out: &Path,
) {
    use std::fmt::Write as _;

    let mut code = String::with_capacity(entries.len() * 512);
    code.push_str("// Auto-generated by build.rs from compiled GPU entry points. Do not edit.\n");
    for (name, params) in entries {
        let extra_lds = static_lds.get(name).copied().unwrap_or(0) as usize;
        let _ = writeln!(code, "\npub(crate) fn {name}(");
        code.push_str("    grid: impl Into<Dim3>,\n");
        code.push_str("    block: impl Into<Dim3>,\n");
        code.push_str("    smem: usize,\n");
        code.push_str("    stream: &Stream,\n");
        for (i, ty) in params.iter().enumerate() {
            let _ = writeln!(code, "    p{i}: {},", ty.rust_ty());
        }
        code.push_str(") -> anyhow::Result<()> {\n");
        code.push_str("    static K: OnceLock<Kernel> = OnceLock::new();\n");
        let _ = writeln!(code, "    let k = Kernel::cached(&K, {name:?})?;");
        for (i, ty) in params.iter().enumerate() {
            match ty {
                ParamTy::Ptr => {
                    let _ = writeln!(code, "    let mut a{i} = p{i}.0;");
                }
                ParamTy::I64 | ParamTy::I32 | ParamTy::F32 => {
                    let _ = writeln!(code, "    let mut a{i} = p{i};");
                }
            }
        }
        code.push_str("    let mut args = [\n");
        for i in 0..params.len() {
            let _ = writeln!(
                code,
                "        std::ptr::from_mut(&mut a{i}).cast::<c_void>(),"
            );
        }
        code.push_str("    ];\n");
        code.push_str(
            "    // SAFETY: parameter count and ABI types match the compiled GPU entry.\n",
        );
        if extra_lds > 0 {
            let _ = writeln!(
                code,
                "    unsafe {{ k.launch(grid, block, smem + {extra_lds}, stream, &mut args) }}"
            );
        } else {
            code.push_str("    unsafe { k.launch(grid, block, smem, stream, &mut args) }\n");
        }
        code.push_str("}\n");
    }
    std::fs::write(out, code).unwrap();
}
