fn main() {
    println!("cargo:rerun-if-changed=src/quartz.m");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    cc::Build::new()
        .file("src/quartz.m")
        .flag("-fobjc-arc")
        .compile("note_quartz");
    for framework in ["Foundation", "CoreGraphics", "CoreText", "ImageIO"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}
