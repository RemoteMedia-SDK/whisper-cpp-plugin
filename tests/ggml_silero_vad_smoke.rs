//! End-to-end smoke test for the `GGmlSileroVad` node in this plugin.
//!
//! Loads the freshly built `libwhisper_cpp_plugin.so` exactly the way the host
//! does (abi_stable root-module init), asserts BOTH factories export, then
//! instantiates `GGmlSileroVad`, runs it on a synthetic 16 kHz tone (which
//! Silero should flag as speech) and on silence (which it should reject), and
//! checks the emitted JSON event shape matches the ONNX `SileroVADNode`
//! contract (`has_speech` / `speech_probability` / `is_speech_start` / ...).
//!
//! Run with:
//!   WHISPER_ASR_DIR=../whisper-asr cargo test --test ggml_silero_vad_smoke \
//!       -- --nocapture

use std::path::PathBuf;

use abi_stable::library::{lib_header_from_raw_library, RawLibrary};
use abi_stable::std_types::{RString, RVec};
use remotemedia_plugin_sdk::NodePluginRef;
use remotemedia_plugin_sdk::rmp_serde;
use remotemedia_plugin_sdk::types::RuntimeData;

fn plugin_path() -> PathBuf {
    // Built by `cargo build --release` (or debug if that's what we ran).
    let cand = [
        "target/release/libwhisper_cpp_plugin.so",
        "target/debug/libwhisper_cpp_plugin.so",
    ];
    for c in cand {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(c);
        if p.exists() {
            return p;
        }
    }
    panic!("built libwhisper_cpp_plugin.so not found (run cargo build first)");
}

fn load_plugin() -> NodePluginRef {
    let raw = RawLibrary::load_at(&plugin_path())
        .unwrap_or_else(|e| panic!("dlopen plugin: {e:?}"));
    let raw = Box::leak(Box::new(raw));
    let header = unsafe { lib_header_from_raw_library(raw) }
        .unwrap_or_else(|e| panic!("lib header: {e:?}"));
    let plugin = header
        .init_root_module::<NodePluginRef>()
        .unwrap_or_else(|e| panic!("root module: {e:?}"));
    plugin
}

fn list_factory_types(plugin: NodePluginRef) -> Vec<String> {
    let raw: RVec<_> = plugin.list_factories()();
    raw.into_iter()
        .map(|f| f.node_type().into_string())
        .collect()
}

fn make_node(plugin: NodePluginRef, node_type: &str, params: &str) -> remotemedia_plugin_sdk::FfiNodeBox {
    let raw: RVec<_> = plugin.list_factories()();
    let factory = raw
        .into_iter()
        .find(|f| f.node_type().as_str() == node_type)
        .unwrap_or_else(|| panic!("factory {node_type} not found"));
    match factory.create(RString::from(params)) {
        abi_stable::std_types::RResult::ROk(node) => node,
        abi_stable::std_types::RResult::RErr(e) => panic!("create {node_type} failed: {e}"),
    }
}

async fn run_process(node: remotemedia_plugin_sdk::FfiNodeBox, data: RuntimeData) -> RuntimeData {
    let bytes = rmp_serde::to_vec(&data).expect("encode");
    let out: RVec<u8> = bytes.into_iter().collect();
    let fut = node.process_multi(out);
    let result = fut.await;
    let blobs: RVec<RVec<u8>> = match result {
        abi_stable::std_types::RResult::ROk(b) => b,
        abi_stable::std_types::RResult::RErr(e) => panic!("process_multi err: {e}"),
    };
    let first = blobs.into_iter().next().expect("at least one output");
    rmp_serde::from_slice(&first).expect("decode output")
}

/// 16 kHz mono f32 — 1 s of a 200 Hz sine at moderate amplitude.
fn tone_16k() -> Vec<f32> {
    (0..16_000)
        .map(|i| 0.4 * (2.0 * std::f32::consts::PI * 200.0 * i as f32 / 16_000.0).sin())
        .collect()
}

/// 16 kHz mono f32 — near-silence: a very low-amplitude tone. Bit-exact
/// zeros are pathological for Silero's LSTM (it scores them as speech), so we
/// use a realistic noise-floor-level signal instead.
fn silence_16k() -> Vec<f32> {
    (0..16_000)
        .map(|i| 1.0e-4 * (2.0 * std::f32::consts::PI * 200.0 * i as f32 / 16_000.0).sin())
        .collect()
}

#[test]
fn both_factories_export() {
    let plugin = load_plugin();
    let types = list_factory_types(plugin);
    assert!(types.contains(&"WhisperCpp".to_string()), "WhisperCpp missing: {types:?}");
    assert!(
        types.contains(&"GGmlSileroVad".to_string()),
        "GGmlSileroVad missing: {types:?}"
    );
}

#[test]
fn vad_detects_tone_as_speech() {
    let plugin = load_plugin();
    // Point at the sibling test model so the test runs offline.
    let asr_dir = std::env::var("WHISPER_ASR_DIR")
        .unwrap_or_else(|_| "../whisper-asr".to_string());
    let model = PathBuf::from(&asr_dir)
        .join("models")
        .join("for-tests-silero-v6.2.0-ggml.bin");
    assert!(model.exists(), "test VAD model missing at {}", model.display());
    let params = format!(
        "{{\"model_path\":\"{}\",\"threshold\":0.1,\"min_speech_duration_ms\":100,\"min_silence_duration_ms\":100}}",
        model.display()
    );

    let node = make_node(plugin, "GGmlSileroVad", &params);

    let data = RuntimeData::Audio {
        samples: tone_16k().into(),
        sample_rate: 16_000,
        channels: 1,
        stream_id: None,
        timestamp_us: None,
        arrival_ts_us: None,
        metadata: None,
    };
    let out = futures::executor::block_on(run_process(node, data));
    let RuntimeData::Json(v) = out else {
        panic!("expected Json output, got {out:?}");
    };
    for key in [
        "has_speech",
        "speech_probability",
        "is_speech_start",
        "is_speech_end",
        "timestamp_ms",
        "rms",
        "peak",
        "samples",
        "sample_rate",
    ] {
        assert!(v.get(key).is_some(), "missing VAD field {key} in {v}");
    }
    assert_eq!(v["sample_rate"], 16_000);
    let prob = v["speech_probability"].as_f64().unwrap();
    println!("tone speech_probability = {prob}");
    assert!(prob > 0.1, "tone should clear the 0.1 VAD threshold, got {prob}");
    assert!(v["has_speech"].as_bool().unwrap(), "tone should be has_speech");
}

#[test]
fn vad_rejects_silence() {
    let plugin = load_plugin();
    let asr_dir = std::env::var("WHISPER_ASR_DIR").unwrap_or_else(|_| "../whisper-asr".to_string());
    let model = PathBuf::from(&asr_dir)
        .join("models")
        .join("for-tests-silero-v6.2.0-ggml.bin");
    let params = format!(
        "{{\"model_path\":\"{}\",\"threshold\":0.3}}",
        model.display()
    );
    let node = make_node(plugin, "GGmlSileroVad", &params);
    let data = RuntimeData::Audio {
        samples: silence_16k().into(),
        sample_rate: 16_000,
        channels: 1,
        stream_id: None,
        timestamp_us: None,
        arrival_ts_us: None,
        metadata: None,
    };
    let out = futures::executor::block_on(run_process(node, data));
    let RuntimeData::Json(v) = out else {
        panic!("expected Json output, got {out:?}");
    };
    let prob = v["speech_probability"].as_f64().unwrap();
    println!("silence speech_probability = {prob}");
    assert!(prob < 0.3, "silence should be scored below threshold, got {prob}");
    assert!(!v["has_speech"].as_bool().unwrap(), "silence should not be has_speech");
}
