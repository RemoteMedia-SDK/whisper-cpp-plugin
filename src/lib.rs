//! whisper.cpp RemoteMedia SDK plugin (dependency-isolated, Path 3).
//!
//! Wraps ggerganov/whisper.cpp (built separately in `../whisper-asr` with
//! Vulkan + CPU) as a loadable `AsyncStreamingNode` that also implements the
//! shared [`remotemedia_plugin_sdk::traits::stt::Whisper`] STT contract. The
//! plugin FFI-links the prebuilt `libwhisper.so` — the ggml/Vulkan C++
//! toolchain is deliberately kept out of this crate's cargo graph (see
//! `Cargo.toml` / `build.rs`).
//!
//! # Wire contract
//! * **input**:  `RuntimeData::Audio` — f32 PCM. Whisper needs 16 kHz mono, so
//!   we downmix multi-channel to mono and linearly resample to 16 kHz if the
//!   incoming rate differs.
//! * **streaming input**: feed audio chunks; send `RuntimeData::Json { "type":
//!   "flush" }` to finalize.
//! * **output (single-shot `process`)**: `RuntimeData::Json` —
//!   `{ "text": <full>, "language": <code>, "segments": [ { "text", "start",
//!   "end" } ] }` (times in seconds).
//! * **output (streaming `process_streaming`)**: one `RuntimeData::Json` per
//!   `TranscriptEvent` (`type` = partial/correction/final) — byte-for-byte the
//!   same shape the Candle `WhisperNode` emits, so downstream consumers cannot
//!   tell the backends apart.
//!
//! # Backend selection
//! `use_gpu` (default true) lets ggml pick the best backend. On the Steam Deck
//! that resolves to Vulkan (RADV VANGOGH); CPU is the portable fallback. Set
//! `"use_gpu": false` in params to force CPU.

use std::ffi::CString;
use std::sync::Arc;

use async_trait::async_trait;
use parking_lot::Mutex;
use remotemedia_plugin_sdk::abi_stable::sabi_trait::TD_Opaque;
use remotemedia_plugin_sdk::abi_stable::std_types::{RErr, ROk, RResult, RString};
use remotemedia_plugin_sdk::adapter::StreamingNodeFfiAdapter;
use remotemedia_plugin_sdk::traits::runtime_context::InitializeContextRead;
use remotemedia_plugin_sdk::traits::stt::{
    DecodedSegment, Whisper, WhisperConfig, WhisperStreamingState,
};
use remotemedia_plugin_sdk::traits::streaming::AsyncStreamingNode;
use remotemedia_plugin_sdk::types::{Error, RuntimeData};
use remotemedia_plugin_sdk::{FfiNodeBox, FfiNodeFactory, FfiNode_TO};

use crate::whisper_bind::*;

mod silero_vad_node;
mod whisper_bind;

pub use silero_vad_node::{GGmlSileroVadConfig, GGmlSileroVadFactory, GGmlSileroVadNode};

// ---------------------------------------------------------------------------
// Raw-context holder. whisper_context is a C opaque pointer that is neither
// Send nor Sync, and concurrent whisper_full() on one context is unsafe. We
// wrap it in a Mutex (serialize access) and assert Send+Sync for the adapter,
// which requires N: Send + Sync.
// ---------------------------------------------------------------------------
struct CtxHolder(Mutex<Option<*mut whisper_context>>);

// Safety: access is serialized by the Mutex; whisper.cpp is internally
// threadsafe for the operations we perform as long as only one thread drives
// a given context at a time.
unsafe impl Send for CtxHolder {}
unsafe impl Sync for CtxHolder {}

impl CtxHolder {
    fn new() -> Self {
        CtxHolder(Mutex::new(None))
    }

    /// Load the model. Idempotent — returns early if already loaded.
    fn load(&self, model_path: &str, use_gpu: bool) -> Result<(), String> {
        {
            let g = self.0.lock();
            if g.is_some() {
                return Ok(());
            }
        }
        let c_path = CString::new(model_path)
            .map_err(|_| "model_path contained a NUL byte".to_string())?;
        let mut cparams = unsafe { whisper_context_default_params() };
        cparams.use_gpu = use_gpu;
        let ctx = unsafe { whisper_init_from_file_with_params(c_path.as_ptr(), cparams) };
        if ctx.is_null() {
            return Err(format!("whisper_init failed for '{model_path}'"));
        }
        *self.0.lock() = Some(ctx);
        Ok(())
    }

    /// Run full transcription over mono 16 kHz f32 PCM. Returns
    /// (concatenated text, language code, per-segment [text,start,end]).
    fn transcribe(
        &self,
        pcm: &[f32],
        language: Option<&str>,
        translate: bool,
        threads: i32,
        initial_prompt: Option<&str>,
    ) -> Result<(String, String, Vec<(String, f64, f64)>), String> {
        let ctx = {
            let g = self.0.lock();
            match *g {
                Some(c) => c,
                None => return Err("whisper context not loaded".to_string()),
            }
        };

        let mut params = unsafe { whisper_full_default_params(WHISPER_SAMPLING_GREEDY) };
        params.n_threads = threads;
        params.translate = translate;
        params.print_progress = false;
        params.print_realtime = false;
        params.print_timestamps = false;
        // language: nullptr/""/"auto" => auto-detect.
        let lang_cstr;
        params.language = match language {
            Some(l) if !l.is_empty() && l != "auto" => {
                lang_cstr = CString::new(l).map_err(|_| "language had NUL".to_string())?;
                lang_cstr.as_ptr()
            }
            _ => std::ptr::null(),
        };
        // initial_prompt: bias the decoder toward known vocabulary (e.g. the
        // user's Steam library / friend names) so search and name
        // transcriptions resolve correctly. Empty/None => no bias (nullptr).
        let prompt_cstr;
        params.initial_prompt = match initial_prompt {
            Some(p) if !p.is_empty() => {
                prompt_cstr = CString::new(p).map_err(|_| "initial_prompt had NUL".to_string())?;
                prompt_cstr.as_ptr()
            }
            _ => std::ptr::null(),
        };

        // VAD backstop: never decode (near-)silent input. Speech RMS is
        // typically 1e-2..1e-1; this only trips on true silence, so it cannot
        // clip real speech but guarantees no blank audio reaches the model.
        if is_silence(&pcm, 1e-3) {
            return Ok((String::new(), String::new(), Vec::new()));
        }

        let ret = unsafe { whisper_full(ctx, params, pcm.as_ptr(), pcm.len() as i32) };
        if ret != 0 {
            return Err(format!("whisper_full returned {ret}"));
        }

        let n_seg = unsafe { whisper_full_n_segments(ctx) };
        let mut full = String::new();
        let mut segments = Vec::with_capacity(n_seg.max(0) as usize);
        for i in 0..n_seg {
            // whisper timestamps are in centiseconds (1/100 s).
            let t0 = unsafe { whisper_full_get_segment_t0(ctx, i) };
            let t1 = unsafe { whisper_full_get_segment_t1(ctx, i) };
            let text_ptr = unsafe { whisper_full_get_segment_text(ctx, i) };
            let raw = if text_ptr.is_null() {
                String::new()
            } else {
                unsafe { std::ffi::CStr::from_ptr(text_ptr) }
                    .to_string_lossy()
                    .into_owned()
            };
            let text = raw.trim();
            // Drop whisper.cpp's non-speech sentinels ([BLANK_AUDIO] etc.) and
            // empty segments so they never become transcript text.
            if is_whisper_sentinel(text) {
                continue;
            }
            let start = t0 as f64 / 100.0;
            let end = t1 as f64 / 100.0;
            if !full.is_empty() {
                full.push(' ');
            }
            full.push_str(text);
            segments.push((text.to_string(), start, end));
        }

        let lang_id = unsafe { whisper_full_lang_id(ctx) };
        let lang_ptr = unsafe { whisper_lang_str(lang_id) };
        let lang = if lang_ptr.is_null() {
            "unknown".to_string()
        } else {
            unsafe { std::ffi::CStr::from_ptr(lang_ptr) }
                .to_string_lossy()
                .into_owned()
        };

        Ok((full, lang, segments))
    }

    /// Run one inference pass over a normalized 16 kHz mono window and return
    /// the raw decoded segments (times relative to the window start, in ms).
    /// Backend-specific half of the [`Whisper`] contract.
    fn decode_window_segments(
        &self,
        pcm: &[f32],
        language: Option<&str>,
        translate: bool,
        threads: i32,
        initial_prompt: Option<&str>,
    ) -> Result<Vec<DecodedSegment>, String> {
        let (_text, _lang, segments) = self.transcribe(
            pcm,
            language,
            translate,
            threads,
            initial_prompt,
        )?;
        Ok(segments
            .into_iter()
            .map(|(text, start_sec, end_sec)| DecodedSegment {
                text,
                start_ms: (start_sec * 1000.0).round() as u64,
                end_ms: (end_sec * 1000.0).round() as u64,
            })
            .collect())
    }
}

impl Drop for CtxHolder {
    fn drop(&mut self) {
        if let Some(ctx) = self.0.get_mut().take() {
            unsafe { whisper_free(ctx) };
        }
    }
}

// ---------------------------------------------------------------------------
// WhisperCpp node
// ---------------------------------------------------------------------------

pub struct WhisperCpp {
    model_path: String,
    language: Option<String>,
    use_gpu: bool,
    threads: i32,
    translate: bool,
    initial_prompt: Option<String>,
    streaming_cfg: WhisperConfig,
    ctx: Arc<CtxHolder>,
    /// Partial-result accumulator shared with the `Whisper` trait impl.
    state: Mutex<WhisperStreamingState>,
}

impl WhisperCpp {
    pub fn new(
        model_path: String,
        language: Option<String>,
        use_gpu: bool,
        threads: i32,
        translate: bool,
        initial_prompt: Option<String>,
        streaming_cfg: WhisperConfig,
    ) -> Self {
        Self {
            model_path,
            language,
            use_gpu,
            threads,
            translate,
            initial_prompt,
            streaming_cfg,
            ctx: Arc::new(CtxHolder::new()),
            state: Mutex::new(WhisperStreamingState::default()),
        }
    }
}

#[async_trait]
impl AsyncStreamingNode for WhisperCpp {
    fn node_type(&self) -> &str {
        "WhisperCpp"
    }

    async fn initialize(&self, _ctx: &dyn InitializeContextRead) -> Result<(), Error> {
        self.ctx
            .load(&self.model_path, self.use_gpu)
            .map_err(Error::Execution)
    }

    async fn process(&self, data: RuntimeData) -> Result<RuntimeData, Error> {
        let (samples, sample_rate, channels) = match data {
            RuntimeData::Audio {
                samples,
                sample_rate,
                channels,
                ..
            } => (samples.into_vec(), sample_rate, channels),
            other => {
                return Err(Error::InvalidData(format!(
                    "WhisperCpp expects RuntimeData::Audio, got {}",
                    runtime_data_kind(&other)
                )));
            }
        };

        if samples.is_empty() {
            return Err(Error::InvalidData("WhisperCpp got empty audio".to_string()));
        }

        let pcm16k = normalize_to_16k_mono(&samples, sample_rate, channels);

        let (text, lang, segments) = self
            .ctx
            .transcribe(
                &pcm16k,
                self.language.as_deref(),
                self.translate,
                self.threads,
                self.initial_prompt.as_deref(),
            )
            .map_err(Error::Execution)?;

        let seg_json: Vec<serde_json::Value> = segments
            .into_iter()
            .map(|(t, s, e)| serde_json::json!({ "text": t, "start": s, "end": e }))
            .collect();

        Ok(RuntimeData::Json(serde_json::json!({
            "text": text,
            "language": lang,
            "segments": seg_json,
        })))
    }

    async fn process_streaming<F>(
        &self,
        data: RuntimeData,
        _session_id: Option<String>,
        mut callback: F,
    ) -> Result<usize, Error>
    where
        F: FnMut(RuntimeData) -> Result<(), Error> + Send,
    {
        // Flush sentinel: finalize the current hypothesis.
        if let RuntimeData::Json(value) = &data {
            let is_flush = value
                .get("type")
                .or_else(|| value.get("command"))
                .and_then(|v| v.as_str())
                == Some("flush");
            if is_flush {
                let final_event = {
                    let mut st = self.state.lock();
                    self.finalize(&mut st)?
                };
                if let Some(event) = final_event {
                    callback(RuntimeData::Json(serde_json::to_value(event).map_err(|e| {
                        Error::Execution(format!("serialize transcript event: {e}"))
                    })?))?;
                    return Ok(1);
                }
                return Ok(0);
            }
        }

        let (samples, sample_rate, channels) = match data {
            RuntimeData::Audio {
                samples,
                sample_rate,
                channels,
                ..
            } => (samples.into_vec(), sample_rate, channels),
            // Pass through unexpected data types (e.g. control messages).
            other => {
                callback(other)?;
                return Ok(1);
            }
        };

        let events = {
            let mut st = self.state.lock();
            self.stream_audio(&mut st, &samples, sample_rate, channels)?
        };

        let mut count = 0;
        for event in events {
            callback(RuntimeData::Json(serde_json::to_value(event).map_err(|e| {
                Error::Execution(format!("serialize transcript event: {e}"))
            })?))?;
            count += 1;
        }
        Ok(count)
    }
}

/// [`Whisper`] STT contract — shares the exact partial-result state machine
/// with the Candle `WhisperNode`. Only `decode_window` is backend-specific.
impl Whisper for WhisperCpp {
    fn config(&self) -> WhisperConfig {
        self.streaming_cfg.clone()
    }

    fn decode_window(&self, samples: &[f32]) -> Result<Vec<DecodedSegment>, Error> {
        self.ctx
            .decode_window_segments(
                samples,
                self.language.as_deref(),
                self.translate,
                self.threads,
                self.initial_prompt.as_deref(),
            )
            .map_err(Error::Execution)
    }
}

/// Downmix interleaved multi-channel f32 PCM to mono by averaging channels,
/// then resample to 16 kHz if needed.
pub(crate) fn normalize_to_16k_mono(samples: &[f32], sample_rate: u32, channels: u32) -> Vec<f32> {
    let ch = channels as usize;
    let mono = if ch <= 1 {
        samples.to_vec()
    } else {
        samples
            .chunks(ch)
            .map(|frame| {
                let n = frame.len();
                frame.iter().sum::<f32>() / n as f32
            })
            .collect()
    };
    if sample_rate == 16_000 {
        mono
    } else {
        resample_linear(&mono, sample_rate as f64, 16_000.0)
    }
}

/// Linear-interpolation resample of mono f32 PCM between arbitrary rates.
fn resample_linear(input: &[f32], from_hz: f64, to_hz: f64) -> Vec<f32> {
    if from_hz <= 0.0 || to_hz <= 0.0 || input.len() < 2 {
        return input.to_vec();
    }
    let ratio = from_hz / to_hz;
    let out_len = ((input.len() as f64) / ratio).ceil() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let i0 = src_pos.floor() as usize;
        let i1 = (i0 + 1).min(input.len() - 1);
        let frac = src_pos - i0 as f64;
        let a = input[i0];
        let b = input[i1];
        out.push(a + (b - a) * frac as f32);
    }
    out
}

pub(crate) fn runtime_data_kind(d: &RuntimeData) -> &'static str {
    match d {
        RuntimeData::Audio { .. } => "Audio",
        RuntimeData::Video { .. } => "Video",
        RuntimeData::Image { .. } => "Image",
        RuntimeData::Json(_) => "Json",
        RuntimeData::Binary(_) => "Binary",
        RuntimeData::Text(_) => "Text",
        _ => "Other",
    }
}

/// whisper.cpp labels non-speech segments with bracketed sentinel tokens
/// (e.g. `[BLANK_AUDIO]`, `[_BEG_]`, `[_END_]`). These are not real transcript
/// text and must never be forwarded to the UI.
fn is_whisper_sentinel(text: &str) -> bool {
    let t = text.trim();
    t.is_empty() || (t.starts_with('[') && t.ends_with(']'))
}

/// Minimal energy gate so (near-)silent windows are never handed to the
/// decoder. The upstream service already VAD-gates capture; this is a cheap
/// backstop that guarantees no blank audio reaches whisper.cpp (and therefore
/// no `[BLANK_AUDIO]` flash in the UI).
fn is_silence(pcm: &[f32], threshold: f32) -> bool {
    if pcm.is_empty() {
        return true;
    }
    let rms = (pcm.iter().map(|s| s * s).sum::<f32>() / pcm.len() as f32).sqrt();
    rms < threshold
}

// ---------------------------------------------------------------------------
// Factory
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct WhisperCppFactory;

impl FfiNodeFactory for WhisperCppFactory {
    fn node_type(&self) -> RString {
        RString::from("WhisperCpp")
    }

    fn create(&self, params: RString) -> RResult<FfiNodeBox, RString> {
        let params: serde_json::Value =
            serde_json::from_str(params.as_str()).unwrap_or(serde_json::json!({}));

        let model_path = match params.get("model_path").and_then(|v| v.as_str()) {
            Some(p) => p.to_string(),
            None => return RErr(RString::from("WhisperCpp params missing 'model_path'")),
        };

        let language = params
            .get("language")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let use_gpu = params
            .get("use_gpu")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let threads = params
            .get("threads")
            .and_then(|v| v.as_i64())
            .unwrap_or(4) as i32;
        let translate = params
            .get("translate")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let initial_prompt = params
            .get("initial_prompt")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        // Streaming knobs. The shared WhisperConfig::validate() rejects the
        // same malformed values the Candle node does.
        let mut streaming_cfg = WhisperConfig {
            language: language.clone().unwrap_or_else(|| "auto".to_string()),
            task: if translate { "translate" } else { "transcribe" }.to_string(),
            ..Default::default()
        };
        if let Some(v) = params.get("streaming").and_then(|v| v.as_bool()) {
            streaming_cfg.streaming = v;
        }
        if let Some(v) = params.get("streaming_decode_interval_ms").and_then(|v| v.as_u64()) {
            streaming_cfg.streaming_decode_interval_ms = v as u32;
        }
        if let Some(v) = params.get("streaming_overlap_ms").and_then(|v| v.as_u64()) {
            streaming_cfg.streaming_overlap_ms = v as u32;
        }
        if let Some(v) = params.get("streaming_max_window_ms").and_then(|v| v.as_u64()) {
            streaming_cfg.streaming_max_window_ms = v as u32;
        }
        if let Some(v) = params
            .get("streaming_agreement_updates")
            .and_then(|v| v.as_u64())
        {
            streaming_cfg.streaming_agreement_updates = v as usize;
        }
        if let Some(v) = params
            .get("streaming_trailing_guard_words")
            .and_then(|v| v.as_u64())
        {
            streaming_cfg.streaming_trailing_guard_words = v as usize;
        }
        if let Err(e) = streaming_cfg.validate() {
            return RErr(RString::from(format!("WhisperCpp config invalid: {e}")));
        }

        ROk(FfiNode_TO::from_value(
            StreamingNodeFfiAdapter::new(WhisperCpp::new(
                model_path,
                language,
                use_gpu,
                threads,
                translate,
                initial_prompt,
                streaming_cfg,
            )),
            TD_Opaque,
        ))
    }
}

remotemedia_plugin_sdk::plugin_export!(WhisperCppFactory, GGmlSileroVadFactory);
