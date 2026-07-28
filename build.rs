//! Build the whisper.cpp FFI bindings with bindgen from the real `whisper.h`,
//! then link the prebuilt `libwhisper.so` (Vulkan + CPU build from the
//! `whisper-asr` tree).
//!
//! We use bindgen instead of hand-written bindings because
//! `whisper_full_params` / `whisper_context_params` are large, version-sensitive
//! structs passed by value across the FFI boundary. Hand-reproducing their
//! field order would silently corrupt memory if upstream reorders a field.
//! bindgen reads the actual header (including ggml.h / ggml-cpu.h) and emits a
//! `#[repr(C)]` mirror with exact layout, so `whisper_full_default_params()`
//! returns a correctly-shaped struct we can safely mutate.

use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR set by cargo"),
    );

    // Resolve the whisper-asr tree that holds the prebuilt library + headers.
    let asr_dir = match std::env::var("WHISPER_ASR_DIR") {
        Ok(v) => PathBuf::from(v),
        Err(_) => manifest
            .parent()
            .expect("plugin under a parent")
            .join("whisper-asr"),
    };

    let include_dir = asr_dir.join("include");
    let ggml_include = asr_dir.join("ggml").join("include");
    let bin_dir = asr_dir.join("build-holo").join("bin");
    let lib = bin_dir.join("libwhisper.so");

    if !lib.exists() {
        panic!(
            "whisper.cpp libwhisper.so not found at {}\n\
             Build whisper.cpp first (see whisper-asr/build-holo.sh) or set \
             WHISPER_ASR_DIR to a tree containing build-holo/bin/libwhisper.so",
            lib.display()
        );
    }

    // Generate the FFI bindings from the real header.
    let bindings = bindgen::Builder::default()
        .header(include_dir.join("whisper.h").to_str().unwrap())
        .clang_arg(format!("-I{}", include_dir.display()))
        .clang_arg(format!("-I{}", ggml_include.display()))
        // Only the whisper_* surface — skip the giant ggml internals to keep
        // the generated file small and avoid pulling ggml type names we don't use.
        .allowlist_function("whisper_.*")
        .allowlist_type("whisper_.*")
        .allowlist_var("WHISPER_.*")
        .generate_comments(false)
        .prepend_enum_name(false)
        .generate()
        .expect("bindgen failed to generate whisper.cpp bindings");

    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    bindings
        .write_to_file(out.join("whisper_bindings.rs"))
        .expect("couldn't write whisper_bindings.rs");

    // Link the prebuilt shared library.
    println!("cargo:rustc-link-search=native={}", bin_dir.display());
    println!("cargo:rustc-link-lib=dylib=whisper");
    println!("cargo:rerun-if-changed={}", lib.display());
    println!("cargo:rerun-if-env-changed=WHISPER_ASR_DIR");
    println!("cargo:rerun-if-changed={}", include_dir.join("whisper.h").display());
}
