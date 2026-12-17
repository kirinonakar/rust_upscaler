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
            .include(root.join("include"))
            .flag("/std:c++20")
            .flag("/EHsc")
            .flag("/bigobj")
            .flag("/utf-8")
            .warnings(false)
            .opt_level(2)
            .file("native/sr.cpp")
            .compile("sr");
        cc::Build::new()
            .cuda(true)
            .cudart("static")
            .flag("-arch=sm_120")
            .warnings(false)
            .opt_level(3)
            .file("native/fused.cu")
            .compile("fused");
        println!(
            "cargo:rustc-link-search=native={}",
            root.join("lib").display()
        );
        for lib in ["torch_cpu", "torch_cuda", "c10", "c10_cuda"] {
            println!("cargo:rustc-link-lib={lib}");
        }
    }
    if std::env::var("CARGO_CFG_TARGET_OS").unwrap() == "windows" {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("app.ico");
        res.compile().unwrap();
    }
    slint_build::compile("ui/main.slint").unwrap();
}
