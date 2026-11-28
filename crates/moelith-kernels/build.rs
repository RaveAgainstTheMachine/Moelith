use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(moelith_has_cuda)");
    println!("cargo:rerun-if-changed=kernels/cpu/moelith_cpu_kernels.c");
    println!("cargo:rerun-if-changed=kernels/cuda/moelith_cuda_kernels.cu");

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

    // 2. Optionally compile native CUDA C++ kernels if `nvcc` is available on Linux.
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "linux" {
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
        return;
    };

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
            "-gencode=arch=compute_89,code=sm_89",
            "-gencode=arch=compute_89,code=compute_89",
        ])
        .status();

    let Ok(st) = status else {
        return;
    };
    if !st.success() {
        return;
    }

    let ar_status = Command::new("ar")
        .args([
            "rcs",
            lib_path.to_str().expect("utf8 path"),
            obj_path.to_str().expect("utf8 path"),
        ])
        .status();
    if !ar_status.is_ok_and(|s| s.success()) {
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
