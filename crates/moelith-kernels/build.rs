use std::env;
use std::path::PathBuf;
use std::process::Command;

fn cuda_fail(require_cuda: bool, msg: &str) {
    println!("cargo:warning=moelith-kernels CUDA build skipped: {msg}");
    assert!(!require_cuda, "MOELITH_REQUIRE_CUDA=1: {msg}");
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(moelith_has_cuda)");
    println!("cargo:rerun-if-changed=kernels/iq3s_grid.h");
    println!("cargo:rerun-if-changed=kernels/cpu/moelith_cpu_kernels.c");
    println!("cargo:rerun-if-changed=kernels/cuda/moelith_cuda_kernels.cu");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=MOELITH_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=MOELITH_REQUIRE_CUDA");

    // 1. Always compile portable C11 CPU micro-kernels.
    let mut c_build = cc::Build::new();
    c_build
        .file("kernels/cpu/moelith_cpu_kernels.c")
        .opt_level(3)
        .warnings(true);
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_env != "msvc" {
        c_build.flag("-std=c11");
    }
    c_build.compile("moelith_cpu_kernels");

    let require_cuda =
        env::var("MOELITH_REQUIRE_CUDA").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

    // 2. Optionally compile native CUDA C++ kernels if `nvcc` is available on Linux.
    compile_cuda_kernels(require_cuda);
}

fn compile_cuda_kernels(require_cuda: bool) {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "linux" {
        if require_cuda {
            cuda_fail(
                true,
                &format!("CUDA not supported on target_os={target_os}"),
            );
        }
        return;
    }

    let nvcc_candidates = [
        env::var("NVCC").ok(),
        Some("/opt/cuda/bin/nvcc".to_owned()),
        Some("/usr/local/cuda/bin/nvcc".to_owned()),
        Some("nvcc".to_owned()),
    ];

    let nvcc_path = nvcc_candidates.into_iter().flatten().find(|bin| {
        Command::new(bin)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    });

    let Some(nvcc) = nvcc_path else {
        if require_cuda {
            cuda_fail(true, "nvcc not found in NVCC/PATH/standard CUDA paths");
        }
        return;
    };

    let cuda_arch = env::var("MOELITH_CUDA_ARCH")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "89".to_owned());
    let gencode_sm = format!("-gencode=arch=compute_{cuda_arch},code=sm_{cuda_arch}");
    let gencode_ptx = format!("-gencode=arch=compute_{cuda_arch},code=compute_{cuda_arch}");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let obj_path = out_dir.join("moelith_cuda_kernels.o");
    let lib_path = out_dir.join("libmoelith_cuda_kernels.a");

    let status = Command::new(&nvcc)
        .args([
            "-O3",
            "-c",
            "kernels/cuda/moelith_cuda_kernels.cu",
            "-o",
            obj_path.to_str().expect("utf8 path"),
            "--compiler-options",
            "-fPIC",
            &gencode_sm,
            &gencode_ptx,
        ])
        .status();

    match status {
        Ok(st) if st.success() => {}
        Ok(st) => {
            cuda_fail(
                require_cuda,
                &format!("nvcc ({nvcc}) exited with status {st} for arch sm_{cuda_arch}"),
            );
            return;
        }
        Err(err) => {
            cuda_fail(
                require_cuda,
                &format!("failed to spawn nvcc ({nvcc}): {err}"),
            );
            return;
        }
    }

    let ar_status = Command::new("ar")
        .args([
            "rcs",
            lib_path.to_str().expect("utf8 path"),
            obj_path.to_str().expect("utf8 path"),
        ])
        .status();
    if !ar_status.is_ok_and(|s| s.success()) {
        cuda_fail(
            require_cuda,
            "ar rcs failed to archive libmoelith_cuda_kernels.a",
        );
        return;
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=moelith_cuda_kernels");
    for lib_dir in ["/opt/cuda/lib64", "/usr/local/cuda/lib64"] {
        if std::path::Path::new(lib_dir).exists() {
            println!("cargo:rustc-link-search=native={lib_dir}");
        }
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-cfg=moelith_has_cuda");
}
