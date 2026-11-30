use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=src/torch_runtime.cc");
    // ROCm registers its device backend when this library is loaded.
    println!("cargo:rustc-link-arg=-Wl,--no-as-needed,-ltorch_hip,--as-needed");
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    println!("cargo:rerun-if-env-changed=LIBTORCH_INCLUDE");
    println!("cargo:rerun-if-env-changed=LIBTORCH_CXX11_ABI");
    let include = env::var_os("LIBTORCH_INCLUDE")
        .or_else(|| env::var_os("LIBTORCH"))
        .map(PathBuf::from)
        .expect("set LIBTORCH to a ROCm LibTorch installation or use nix develop");
    let abi = env::var("LIBTORCH_CXX11_ABI").unwrap_or_else(|_| "1".into());
    cc::Build::new()
        .cpp(true)
        .warnings(false)
        .std("c++17")
        .include(include.join("include"))
        .define("_GLIBCXX_USE_CXX11_ABI", Some(abi.as_str()))
        .file("src/torch_runtime.cc")
        .compile("diffmath_torch_runtime");
}
