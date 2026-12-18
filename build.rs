fn main() {
    if std::env::var_os("CARGO_FEATURE_KANDINSKY").is_some() {
        println!("cargo:rerun-if-env-changed=LIBTORCH");
        println!("cargo:rerun-if-changed=native");
        println!("cargo:rerun-if-changed=ui/main.slint");
        println!("cargo:rerun-if-changed=app.ico");
        let root = std::path::PathBuf::from(
            std::env::var_os("LIBTORCH").expect("Set LIBTORCH to CUDA LibTorch root"),
        );
        cc::Build::new()
            .cpp(true)
            .cargo_metadata(false)
            .include(root.join("include"))
            .flag("/std:c++20")
            .flag("/EHsc")
            .flag("/bigobj")
            .flag("/utf-8")
            .warnings(false)
            .opt_level(2)
            .file("native/sr.cpp")
            .compile("sr");
        let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
        println!("cargo:rerun-if-env-changed=CUDA_PATH");
        let cuda = std::path::PathBuf::from(std::env::var_os("CUDA_PATH").expect("Set CUDA_PATH"));
        // Compile the single CUDA object directly so cc doesn't probe nvcc as a host compiler.
        println!("cargo:rerun-if-env-changed=NVCC");
        let nvcc = std::env::var_os("NVCC")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| cuda.join("bin/nvcc.exe"));
        let status = std::process::Command::new(nvcc)
            .args([
                "-c",
                "native/fused.cu",
                "-arch=sm_120",
                "-O3",
                "-Xcompiler=/MD,/utf-8",
                "-o",
            ])
            .arg(out.join("fused.obj"))
            .status()
            .expect("Run nvcc from CUDA_PATH or set NVCC");
        assert!(status.success(), "CUDA compilation failed");

        // Only the optional backend DLL imports Torch. Both executables stay independent.
        let status = std::process::Command::new("link.exe")
            .current_dir(out)
            .args([
                "/DLL",
                "/OUT:kandinsky_backend.dll",
                "/EXPORT:sr_new",
                "/EXPORT:sr_load",
                "/EXPORT:sr_run",
                "/EXPORT:sr_free",
                "sr.lib",
                "fused.obj",
            ])
            .arg(cuda.join("lib/x64/cudart_static.lib"))
            .args(
                ["torch_cpu", "torch_cuda", "c10", "c10_cuda"]
                    .map(|name| root.join("lib").join(format!("{name}.lib"))),
            )
            .args([
                "kernel32.lib",
                "user32.lib",
                "advapi32.lib",
                "shell32.lib",
                "ole32.lib",
            ])
            .status()
            .expect("Run link.exe from a VS x64 developer prompt");
        assert!(status.success(), "Kandinsky backend linking failed");
    }
    if std::env::var("CARGO_CFG_TARGET_OS").unwrap() == "windows" {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("app.ico");
        res.compile().unwrap();
    }
    slint_build::compile("ui/main.slint").unwrap();
}
