//! ggml-silero-bin VAD node — whisper.cpp's native Silero VAD, paired with
//! [`crate::WhisperCpp`].
//!
//! whisper.cpp ships its own Silero VAD model (`ggml-silero-vad.bin`) and a
//! `whisper_vad_*` C API baked into the *same* `libwhisper.so` that the
//! `WhisperCpp` ASR node links. This node drives that API directly — so it
//! needs no `ort`, no second `.so`, and no extra model runtime. A pipeline
//! that already dlopen's `libwhisper_cpp_plugin.so` for `WhisperCpp` gets VAD
//! "for free" from the same artifact.
//!
//! # Wire contract (byte-for-byte the ONNX `SileroVADNode` shape)
//! * **input**:  `RuntimeData::Audio` — f32 PCM, any sample rate / channels.
//!   We downmix to mono and resample to 16 kHz (the VAD model's native rate).
//! * **output (single-shot `process`)**: `RuntimeData::Json` — the VAD event
//!   `{ "has_speech", "speech_probability", "is_speech_start",
//!   "is_speech_end", "timestamp_ms", "rms", "peak", "samples",
//!   "sample_rate" }`.
//! * **output (streaming `process_streaming`)**: `RuntimeData::Json` (event)
//!   THEN `RuntimeData::Audio` (original passthrough) — identical to the ONNX
//!   node, so the downstream audio-buffer accumulator behaves the same.
//!
//! # Streaming LSTM state
//! `whisper_vad_detect_speech_no_reset` keeps the LSTM hidden/cell state
//! across calls (per whisper.cpp's header: "Use for streaming: call
//! `whisper_vad_reset_state()` between utterances"). We hold state per
//! session and reset it on `reset_buffers`, so each new utterance starts cold
//! but a long streaming utterance keeps its VAD memory.

use std::ffi::CString;
use std::sync::Arc;

use async_trait::async_trait;
use parking_lot::Mutex;
use remotemedia_plugin_sdk::abi_stable::sabi_trait::TD_Opaque;
use remotemedia_plugin_sdk::abi_stable::std_types::{ROk, RResult, RString};
use remotemedia_plugin_sdk::adapter::StreamingNodeFfiAdapter;
use remotemedia_plugin_sdk::traits::runtime_context::InitializeContextRead;
use remotemedia_plugin_sdk::traits::streaming::AsyncStreamingNode;
use remotemedia_plugin_sdk::traits::VoiceActivityDetectorBackend;
use remotemedia_plugin_sdk::types::{Error, RuntimeData};
use remotemedia_plugin_sdk::{FfiNodeBox, FfiNodeFactory, FfiNode_TO};
use serde::{Deserialize, Serialize};

use crate::whisper_bind::*;

// ---------------------------------------------------------------------------
// Raw-context holder. whisper_vad_context is a C opaque pointer that is
// neither Send nor Sync. We serialize all access with a Mutex and assert
// Send+Sync for the adapter (which requires N: Send + Sync).
// ---------------------------------------------------------------------------
struct VadCtxHolder(Mutex<Option<*mut whisper_vad_context>>);

// Safety: access is serialized by the Mutex; whisper.cpp's VAD context is
// internally threadsafe as long as only one thread drives a given context at
// a time.
unsafe impl Send for VadCtxHolder {}
unsafe impl Sync for VadCtxHolder {}

impl VadCtxHolder {
    fn new() -> Self {
        VadCtxHolder(Mutex::new(None))
    }

    /// Load the Silero VAD ggml model. Idempotent — returns early if loaded.
    fn load(&self, model_path: &str, use_gpu: bool, threads: i32) -> Result<(), String> {
        {
            let g = self.0.lock();
            if g.is_some() {
                return Ok(());
            }
        }
        let c_path =
            CString::new(model_path).map_err(|_| "model_path contained a NUL byte".to_string())?;
        let mut cparams = unsafe { whisper_vad_default_context_params() };
        cparams.use_gpu = use_gpu;
        cparams.n_threads = threads;
        let ctx = unsafe { whisper_vad_init_from_file_with_params(c_path.as_ptr(), cparams) };
        if ctx.is_null() {
            return Err(format!("whisper_vad_init failed for '{model_path}'"));
        }
        *self.0.lock() = Some(ctx);
        Ok(())
    }

    /// Lazily load the model on first use if `initialize()` was not called
    /// (e.g. a test drives `process` directly). No-op if already loaded or if
    /// no `model_path` is configured.
    fn ensure_loaded(
        &self,
        model_path: Option<&str>,
        use_gpu: bool,
        threads: i32,
    ) -> Result<(), String> {
        if self.0.lock().is_some() {
            return Ok(());
        }
        match model_path {
            Some(p) => self.load(p, use_gpu, threads),
            None => Err("vad model_path not configured".to_string()),
        }
    }

    /// Run one VAD pass over a 16 kHz mono window WITHOUT resetting the LSTM
    /// state, returning the speech probability of the final window. Streaming
    /// callers feed successive chunks and reset explicitly between
    /// utterances.
    fn detect_window_prob(&self, pcm16k: &[f32]) -> Result<f32, String> {
        let ctx = {
            let g = self.0.lock();
            match *g {
                Some(c) => c,
                None => return Err("vad context not loaded".to_string()),
            }
        };
        if pcm16k.is_empty() {
            return Ok(0.0);
        }
        let ok = unsafe {
            whisper_vad_detect_speech_no_reset(ctx, pcm16k.as_ptr(), pcm16k.len() as i32)
        };
        if !ok {
            return Err("whisper_vad_detect_speech_no_reset failed".to_string());
        }
        // `probs` holds one probability per 512-sample window; the most
        // recent window's value is what the current chunk "decided".
        let n = unsafe { whisper_vad_n_probs(ctx) };
        if n <= 0 {
            return Ok(0.0);
        }
        let probs = unsafe { whisper_vad_probs(ctx) };
        if probs.is_null() {
            return Ok(0.0);
        }
        Ok(unsafe { *probs.offset((n - 1) as isize) })
    }

    fn reset_state(&self) {
        let ctx = {
            let g = self.0.lock();
            match *g {
                Some(c) => c,
                None => return,
            }
        };
        unsafe { whisper_vad_reset_state(ctx) };
    }
}

impl Drop for VadCtxHolder {
    fn drop(&mut self) {
        if let Some(ctx) = self.0.get_mut().take() {
            unsafe { whisper_vad_free(ctx) };
        }
    }
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GGmlSileroVadConfig {
    /// Path to the ggml Silero VAD model (`ggml-silero-vad.bin`).
    #[serde(alias = "modelPath", alias = "model")]
    pub model_path: Option<String>,
    /// Probability threshold to consider a window as speech.
    pub threshold: f32,
    /// Negative threshold (hysteresis) to end speech. Defaults to
    /// `threshold - 0.15` clamped to >= 0.0.
    #[serde(alias = "negThreshold")]
    pub neg_threshold: Option<f32>,
    #[serde(alias = "minSpeechDurationMs")]
    pub min_speech_duration_ms: u32,
    #[serde(alias = "minSilenceDurationMs")]
    pub min_silence_duration_ms: u32,
    #[serde(alias = "speechPadMs")]
    pub speech_pad_ms: u32,
    pub use_gpu: bool,
    pub threads: i32,
}

impl Default for GGmlSileroVadConfig {
    fn default() -> Self {
        Self {
            model_path: None,
            threshold: 0.5,
            neg_threshold: None,
            min_speech_duration_ms: 250,
            min_silence_duration_ms: 100,
            speech_pad_ms: 30,
            use_gpu: false,
            threads: 4,
        }
    }
}

// ---------------------------------------------------------------------------
// Per-session VAD rolling state (mirrors the ONNX node's `VADState`).
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct RollingState {
    triggered: bool,
    temp_start_samples: usize,
    temp_end_samples: usize,
    current_sample: usize,
}

impl Default for RollingState {
    fn default() -> Self {
        Self {
            triggered: false,
            temp_start_samples: 0,
            temp_end_samples: 0,
            current_sample: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// GGmlSileroVadNode
// ---------------------------------------------------------------------------

pub struct GGmlSileroVadNode {
    config: GGmlSileroVadConfig,
    ctx: Arc<VadCtxHolder>,
    /// Per-session rolling state (keyed by session id; "default" otherwise).
    sessions: Mutex<std::collections::HashMap<String, RollingState>>,
    /// The ggml Silero context contains recurrent model state. Reset it when
    /// the input stream changes so an utterance cannot inherit the preceding
    /// PTT session's hidden state.
    active_session: Mutex<Option<String>>,
}

impl GGmlSileroVadNode {
    pub fn new(config: GGmlSileroVadConfig) -> Self {
        Self {
            config,
            ctx: Arc::new(VadCtxHolder::new()),
            sessions: Mutex::new(std::collections::HashMap::new()),
            active_session: Mutex::new(None),
        }
    }

    fn begin_session(&self, session_key: &str) {
        let mut active = self.active_session.lock();
        if active.as_deref() == Some(session_key) {
            return;
        }
        self.ctx.reset_state();
        self.sessions
            .lock()
            .insert(session_key.to_string(), RollingState::default());
        *active = Some(session_key.to_string());
    }

    fn effective_neg_threshold(&self) -> f32 {
        self.config
            .neg_threshold
            .unwrap_or((self.config.threshold - 0.15).max(0.0))
            .min(self.config.threshold)
    }

    /// Run VAD over a 16 kHz mono window and update/return the rolling state
    /// for the given session.
    fn evaluate(&self, mono16k: Vec<f32>, session_key: &str) -> Result<serde_json::Value, Error> {
        let sr = 16_000u32;
        self.ctx
            .ensure_loaded(
                self.config.model_path.as_deref(),
                self.config.use_gpu,
                self.config.threads,
            )
            .map_err(Error::Execution)?;
        self.begin_session(session_key);

        let (rms, peak) = if mono16k.is_empty() {
            (0.0_f32, 0.0_f32)
        } else {
            let mut sum_sq = 0.0_f64;
            let mut pk = 0.0_f32;
            for &s in &mono16k {
                sum_sq += (s as f64) * (s as f64);
                let a = s.abs();
                if a > pk {
                    pk = a;
                }
            }
            ((sum_sq / mono16k.len() as f64).sqrt() as f32, pk)
        };

        let speech_prob = self
            .ctx
            .detect_window_prob(&mono16k)
            .map_err(Error::Execution)?;
        let neg_threshold = self.effective_neg_threshold();

        let mut is_speech_start = false;
        let mut is_speech_end = false;
        let timestamp_ms;
        {
            let mut map = self.sessions.lock();
            let state = map
                .entry(session_key.to_string())
                .or_insert_with(RollingState::default);

            if speech_prob >= self.config.threshold {
                if !state.triggered {
                    state.temp_start_samples += mono16k.len();
                    let speech_ms = (state.temp_start_samples as f32 / sr as f32 * 1000.0) as u32;
                    if speech_ms >= self.config.min_speech_duration_ms {
                        is_speech_start = true;
                        state.triggered = true;
                        state.temp_start_samples = 0;
                    }
                }
                state.temp_end_samples = 0;
            } else if state.triggered {
                state.temp_start_samples = 0;
                if speech_prob >= neg_threshold {
                    state.temp_end_samples = 0;
                } else {
                    state.temp_end_samples += mono16k.len();
                    let silence_ms = (state.temp_end_samples as f32 / sr as f32 * 1000.0) as u32;
                    if silence_ms >= self.config.min_silence_duration_ms {
                        is_speech_end = true;
                        state.triggered = false;
                        state.temp_end_samples = 0;
                    }
                }
            } else {
                // Speech must be continuous for `min_speech_duration_ms`; a
                // below-threshold window resets a speculative start.
                state.temp_start_samples = 0;
            }

            state.current_sample += mono16k.len();
            timestamp_ms = (state.current_sample as f32 / sr as f32 * 1000.0) as u64;
        }

        Ok(serde_json::json!({
            "has_speech": speech_prob >= self.config.threshold,
            "speech_probability": speech_prob,
            "is_speech_start": is_speech_start,
            "is_speech_end": is_speech_end,
            "timestamp_ms": timestamp_ms,
            "rms": rms,
            "peak": peak,
            "samples": mono16k.len(),
            "sample_rate": sr,
        }))
    }

    /// Downmix + resample to 16 kHz mono. Reuses the ASR node's helper so the
    /// two nodes agree on audio normalization.
    fn to_16k_mono(&self, samples: &[f32], sample_rate: u32, channels: u32) -> Vec<f32> {
        crate::normalize_to_16k_mono(samples, sample_rate, channels)
    }
}

#[async_trait]
impl AsyncStreamingNode for GGmlSileroVadNode {
    fn node_type(&self) -> &str {
        "GGmlSileroVad"
    }

    async fn initialize(&self, _ctx: &dyn InitializeContextRead) -> Result<(), Error> {
        let model_path = self
            .config
            .model_path
            .clone()
            .unwrap_or_else(|| "ggml-silero-vad.bin".to_string());
        self.ctx
            .load(&model_path, self.config.use_gpu, self.config.threads)
            .map_err(Error::Execution)
    }

    async fn process(&self, data: RuntimeData) -> Result<RuntimeData, Error> {
        let (samples, sample_rate, channels, session_key) = match &data {
            RuntimeData::Audio {
                samples,
                sample_rate,
                channels,
                stream_id,
                ..
            } => (
                samples.as_slice(),
                *sample_rate,
                *channels,
                stream_id.as_deref().unwrap_or("default"),
            ),
            other => {
                return Err(Error::InvalidData(format!(
                    "GGmlSileroVad expects RuntimeData::Audio, got {}",
                    crate::runtime_data_kind(other)
                )));
            }
        };
        let mono16k = self.to_16k_mono(samples, sample_rate, channels);
        let event = self.evaluate(mono16k, session_key)?;
        Ok(RuntimeData::Json(event))
    }

    async fn process_streaming<F>(
        &self,
        data: RuntimeData,
        session_id: Option<String>,
        mut callback: F,
    ) -> Result<usize, Error>
    where
        F: FnMut(RuntimeData) -> Result<(), Error> + Send,
    {
        let (samples, sample_rate, channels, stream_id) = match &data {
            RuntimeData::Audio {
                samples,
                sample_rate,
                channels,
                stream_id,
                ..
            } => (samples.clone(), *sample_rate, *channels, stream_id.clone()),
            // Pass through unexpected data types (control messages, etc.).
            other => {
                callback(other.clone())?;
                return Ok(1);
            }
        };

        let session_key = stream_id
            .clone()
            .or(session_id)
            .unwrap_or_else(|| "default".to_string());

        let mono16k = self.to_16k_mono(&samples, sample_rate, channels);
        let event = self.evaluate(mono16k, &session_key)?;

        callback(RuntimeData::Json(event))?;
        // Original audio passthrough (identical to the ONNX SileroVADNode so
        // the downstream audio-buffer accumulator behaves the same).
        callback(RuntimeData::Audio {
            samples,
            sample_rate,
            channels,
            stream_id,
            timestamp_us: None,
            arrival_ts_us: None,
            metadata: None,
        })?;
        Ok(2)
    }
}

/// `VoiceActivityDetectorBackend` — parity with the ONNX `SileroVADNode` so
/// the same in-process/runtime downcast (e.g. `as_any().downcast_ref()`)
/// works for either VAD backend. The ggml VAD is fully synchronous, so no
/// tokio runtime dance is needed.
impl VoiceActivityDetectorBackend for GGmlSileroVadNode {
    fn reset_buffers(&self, session_id: &str) {
        {
            let mut map = self.sessions.lock();
            map.insert(session_id.to_string(), RollingState::default());
        }
        *self.active_session.lock() = None;
        self.ctx.reset_state();
    }

    fn evaluate_veto(&self, session_id: &str, audio_samples: &[f32]) -> Result<bool, Error> {
        let mono16k = self.to_16k_mono(audio_samples, 16_000, 1);
        let event = self.evaluate(mono16k, session_id)?;
        Ok(event
            .get("has_speech")
            .and_then(|v| v.as_bool())
            .unwrap_or(false))
    }
}

// ---------------------------------------------------------------------------
// Factory
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct GGmlSileroVadFactory;

impl FfiNodeFactory for GGmlSileroVadFactory {
    fn node_type(&self) -> RString {
        RString::from("GGmlSileroVad")
    }

    fn create(&self, params: RString) -> RResult<FfiNodeBox, RString> {
        let cfg: GGmlSileroVadConfig = serde_json::from_str(params.as_str()).unwrap_or_default();

        ROk(FfiNode_TO::from_value(
            StreamingNodeFfiAdapter::new(GGmlSileroVadNode::new(cfg)),
            TD_Opaque,
        ))
    }
}
