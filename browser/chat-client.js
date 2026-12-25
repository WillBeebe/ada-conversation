// Minimal ES module browser client binding Go WASM capture/handshake/latch core
// with Web Audio (AudioWorklet + ScriptProcessor fallback), F1, F2, Ada 07
// speculative preview/local-revoke/final, isolated D3/E3/A1/A4/B4 switches,
// and redacted monotonic telemetry export.
//
// Zero DSP logic is duplicated here: trimming, Blackman-windowed sinc resampling,
// canonical 16 kHz mono PCM16 WAV encoding, and 20 ms frame-cursor detection run
// directly inside Go WASM (ada-conversation/capture via browser/wasm).

import { createScriptProcessorCapture } from "./scriptproc-fallback.js";
import { createBrowserPlaybackSink } from "./playback-sink.js";
import {
  FROZEN_VOICE_WORKER_SHA256,
  IsolatedSilentVoiceWorker,
  MAX_SILENT_BUFFER_BYTES,
  TOTAL_SPECIALISTS,
} from "./speculative-voice-worker.js";

export { createBrowserPlaybackSink };

export const PROTOCOL_VERSION = "ada07/v1";
export const SPECULATION_CONSENT_NOTICE =
  "Experiment mode: microphone audio may be sent to the configured private local server during a pause to prepare a draft. Drafts are never shown or spoken and are discarded immediately if you keep speaking.";

const PRIVATE_MODELS = new Set(["local", "private", "qwen3-1.7b"]);
const LOCKED_FEATURES = new Set(["A3", "A3_ADAPTIVE", "E4", "E4_LEARNING"]);

function callAsync(fn) {
  try {
    return Promise.resolve(fn());
  } catch (err) {
    return Promise.reject(err);
  }
}

function monotonicNowNs() {
  if (typeof performance !== "undefined" && typeof performance.now === "function") {
    return Math.round(performance.now() * 1e6);
  }
  return Date.now() * 1e6;
}

function generateUUID() {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  const bytes = new Uint8Array(16);
  if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
    crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < 16; i += 1) {
      bytes[i] = Math.floor(Math.random() * 256);
    }
  }
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

export async function loadAdaCaptureWASM(wasmUrl = "./ada_capture.wasm") {
  if (globalThis.AdaCaptureWASM) {
    return globalThis.AdaCaptureWASM;
  }
  if (typeof globalThis.Go !== "function") {
    throw new Error("Go wasm_exec.js runtime not loaded before ada_capture.wasm");
  }
  const go = new globalThis.Go();
  const resp = await fetch(wasmUrl, { cache: "no-store" });
  if (!resp.ok) {
    throw new Error(`failed to fetch WASM module (${resp.status})`);
  }
  let instance;
  if (typeof WebAssembly.instantiateStreaming === "function") {
    try {
      const streamed = await WebAssembly.instantiateStreaming(resp.clone(), go.importObject);
      instance = streamed.instance;
    } catch (_) {
      const bytes = await resp.arrayBuffer();
      instance = (await WebAssembly.instantiate(bytes, go.importObject)).instance;
    }
  } else {
    const bytes = await resp.arrayBuffer();
    instance = (await WebAssembly.instantiate(bytes, go.importObject)).instance;
  }
  // Start Go WASM runtime (runs until page unload).
  go.run(instance);
  if (!globalThis.AdaCaptureWASM) {
    throw new Error("AdaCaptureWASM global failed to register");
  }
  return globalThis.AdaCaptureWASM;
}

export class AdaBrowserClient {
  constructor(options = {}) {
    this.apiBase = (options.apiBase || "").replace(/\/+$/, "");
    this.wasm = options.wasm || globalThis.AdaCaptureWASM || null;
    this.fetchImpl = options.fetchImpl || (typeof fetch === "function" ? fetch.bind(globalThis) : null);
    this.onStateChange = options.onStateChange || (() => {});
    this.onTranscript = options.onTranscript || (() => {});
    this.startupTimeoutMs =
      typeof options.startupTimeoutMs === "number" && options.startupTimeoutMs > 0
        ? options.startupTimeoutMs
        : 3000;
    this.permissionPromptDelayMs =
      typeof options.permissionPromptDelayMs === "number" && options.permissionPromptDelayMs >= 0
        ? options.permissionPromptDelayMs
        : 250;
    this.turnLimitMs =
      typeof options.turnLimitMs === "number" && options.turnLimitMs > 0
        ? options.turnLimitMs
        : 20000;
    this.navigatorImpl = options.navigatorImpl || null;
    this.audioContextClass = options.audioContextClass || null;
    this.audioWorkletNodeClass = options.audioWorkletNodeClass || null;
    const sinkOpts = { getAudioContext: () => this.audioContext };
    if (Object.prototype.hasOwnProperty.call(options, "speechSynthesis")) {
      sinkOpts.speechSynthesis = options.speechSynthesis;
    }
    if (Object.prototype.hasOwnProperty.call(options, "SpeechSynthesisUtterance")) {
      sinkOpts.SpeechSynthesisUtterance = options.SpeechSynthesisUtterance;
    }
    this.playbackSink = options.playbackSink || createBrowserPlaybackSink(sinkOpts);
    this._activePlayback = null;

    this.sessionId = generateUUID();
    this.epoch = 1;
    this.generation = 1;
    this.arm = "S0"; // Frozen default baseline.
    this.model = ""; // Fail closed until /health explicitly reports a supported private model.
    this.consented = false;
    this.backendCompatible = false;
    this._healthCheckEpoch = 0;
    this.ackPending = false;
    this.continuousMode = false;
    this.continuousConsent = false;

    // F2 ready tone defaults to visual-only / muted.
    this.readyToneEnabled = false;
    this.readyToneMuted = true;

    // Default-off isolated switches (A1, D3, E3, A4, B4); A3 (560 ms) & E4 (off) locked.
    this.switches = {
      a1: false,
      d3: false,
      e3: false,
      a4: false,
      b4: false,
      a3_adaptive: false,
      e4_learning: false,
    };

    // Separate AbortControllers: preview never shares cancellation with final /ask.
    this.previewAbortController = null;
    this.finalAbortController = null;

    // Active audio / WASM handles.
    this.audioContext = null;
    this.registeredWorkletContexts = new WeakSet();
    this.mediaStream = null;
    this.sourceNode = null;
    this.workletNode = null;
    this.scriptFallback = null;
    this.handshakeHandle = null;
    this.detectorHandle = null;
    this.schedulerHandle = null;
    this._lastMonotonicNs = 0;
    this._activeCaptureEpoch = 0;
    this._lastCaptureEpoch = 0;
    this._epochStreams = new Map();
    this._abortedEpochs = new Set();
    this.currentTurnId = null;
    this.activePreviewRevision = null;
    this.currentRevision = 0;
    this.previewAttempts = 0;
    this.previewRevoked = 0;
    this.startupTimer = null;
    this._startupTimerEpoch = 0;
    this.permissionTimer = null;
    this._permissionTimerEpoch = 0;
    this.turnLimitTimer = null;
    this._turnLimitTimerEpoch = 0;
    this.lastFinalWavBytes = 0;

    // Isolated D3 worker (outside foundation comparison, 64-specialist contract preserved).
    this.d3Worker = new IsolatedSilentVoiceWorker({ maxBufferBytes: MAX_SILENT_BUFFER_BYTES });

    // B4 audible-prefix ledger (default off).
    this.b4PlayedClauses = 0;
    this.b4StopFenced = false;

    // F1 local presentation latch fallback mirror (primary lives in WASM).
    this.localLatches = new Map();

    // Redacted monotonic telemetry state (null/omitted when unavailable, never 0).
    this.telemetry = this._blankTelemetry();
    this.status = "";
    this.cancelUsable = false;
    this.liveMeterActive = false;
    this.lastMeterRms = 0;
    this.activeMicIndicator = false;
    this.playbackActive = false;

    this._installLifecycleListeners();
  }

  _blankTelemetry() {
    return {
      schema_version: "ada-browser-telemetry/v1",
      protocol_version: PROTOCOL_VERSION,
      session_id: this.sessionId,
      turn_id: this.currentTurnId || "",
      epoch: this.epoch,
      arm: this.arm,
      capture_mode: "audio_worklet",
      speculation_enabled: this.canSpeculate(),
      consented: this.consented,
      a3_endpoint_ms: 560,
      e4_learning_enabled: false,
      active_features: this.enabledFoundationFeatures(),
      f2_trace: {
        category: "already_granted",
        mode: "f2",
        processor: "audio_worklet",
        sample_rate: 48000,
        epoch: this.epoch,
        turn_id: 0,
      },
      preview_attempts: 0,
      preview_revoked: 0,
      presented_latched: false,
      input_wav_bytes: 0,
      dropped_frames: 0,
      audio_gaps: 0,
    };
  }

  enabledFoundationFeatures() {
    const out = [];
    if (this.switches.a1) out.push("A1");
    if (this.switches.a4) out.push("A4");
    if (this.switches.b4) out.push("B4");
    if (this.switches.e3) out.push("E3");
    // D3 is intentionally excluded from foundation comparison features.
    return out;
  }

  needsConsentNotice() {
    return this.arm !== "S0";
  }

  isPrivateRoute() {
    return typeof this.model === "string" && PRIVATE_MODELS.has(this.model.trim().toLowerCase());
  }

  canSpeculate() {
    return (
      this.arm !== "S0" &&
      this.consented &&
      this.backendCompatible &&
      this.isPrivateRoute() &&
      !this.ackPending
    );
  }

  setArm(arm) {
    const valid = new Set(["S0", "R300", "R400", "P300", "P400"]);
    if (!valid.has(arm)) {
      throw new Error(`unsupported arm: ${arm}`);
    }
    this.arm = arm;
    if (arm === "S0") {
      this.consented = false;
    }
    this._emitState();
  }

  setConsented(consented) {
    this.consented = Boolean(consented);
    this._emitState();
  }

  _nextMonotonicNs() {
    const now = monotonicNowNs();
    this._lastMonotonicNs = now > this._lastMonotonicNs ? now : this._lastMonotonicNs + 1;
    return this._lastMonotonicNs;
  }

  _markEpochAborted(epoch) {
    if (!epoch) {
      return;
    }
    this._abortedEpochs.add(epoch);
    if (this._abortedEpochs.size > 128) {
      const oldest = this._abortedEpochs.values().next().value;
      this._abortedEpochs.delete(oldest);
    }
  }

  _isEpochActive(epoch) {
    return Boolean(epoch) && this._activeCaptureEpoch === epoch && !this._abortedEpochs.has(epoch);
  }

  _stopStreamTracks(stream) {
    if (!stream || typeof stream.getTracks !== "function") {
      return;
    }
    for (const track of stream.getTracks()) {
      try {
        if (track && typeof track.stop === "function") {
          track.stop();
        }
      } catch (_) {}
    }
  }

  _stopEpochStream(epoch, explicitStream = null) {
    const mapped = epoch ? this._epochStreams.get(epoch) : null;
    if (epoch) {
      this._epochStreams.delete(epoch);
    }
    if (explicitStream && explicitStream !== mapped) {
      this._stopStreamTracks(explicitStream);
    }
    if (mapped) {
      this._stopStreamTracks(mapped);
    }
    if (
      this.mediaStream &&
      ((explicitStream && this.mediaStream === explicitStream) ||
        (mapped && this.mediaStream === mapped))
    ) {
      this.mediaStream = null;
      this.activeMicIndicator = false;
    }
  }

  _clearTimer(timerProp, epochProp, expectedEpoch = null) {
    if (expectedEpoch !== null && this[epochProp] !== expectedEpoch) {
      return;
    }
    if (this[timerProp] !== null) {
      clearTimeout(this[timerProp]);
      this[timerProp] = null;
    }
    this[epochProp] = 0;
  }

  _clearAllTimers(expectedEpoch = null) {
    this._clearTimer("permissionTimer", "_permissionTimerEpoch", expectedEpoch);
    this._clearTimer("startupTimer", "_startupTimerEpoch", expectedEpoch);
    this._clearTimer("turnLimitTimer", "_turnLimitTimerEpoch", expectedEpoch);
  }

  setReadyTone(enabled, muted) {
    this.readyToneEnabled = Boolean(enabled);
    this.readyToneMuted = Boolean(muted);
    if (this.handshakeHandle != null && this.wasm && typeof this.wasm.handshakeSetReadyTone === "function") {
      this.wasm.handshakeSetReadyTone(this.handshakeHandle, this.readyToneEnabled, this.readyToneMuted);
    }
    this._emitState();
  }

  setSwitch(id, enabled) {
    const key = String(id || "").toUpperCase().replace(/-/g, "_");
    if (LOCKED_FEATURES.has(key)) {
      if (enabled) {
        throw new Error(`feature ${key} is locked off (A3 fixed 560 ms / E4 learning retired)`);
      }
      return { ...this.switches };
    }
    if (this.wasm && typeof this.wasm.setSwitch === "function") {
      const res = this.wasm.setSwitch(key, Boolean(enabled));
      if (!res || !res.ok) {
        throw new Error((res && res.error) || `failed to toggle ${key}`);
      }
    }
    switch (key) {
      case "A1":
        this.switches.a1 = Boolean(enabled);
        break;
      case "D3":
        this.switches.d3 = Boolean(enabled);
        this.d3Worker.setEnabled(this.switches.d3);
        break;
      case "E3":
        this.switches.e3 = Boolean(enabled);
        break;
      case "A4":
        this.switches.a4 = Boolean(enabled);
        break;
      case "B4":
        this.switches.b4 = Boolean(enabled);
        break;
      default:
        throw new Error(`unknown browser switch: ${id}`);
    }
    this._emitState();
    return { ...this.switches };
  }

  _abortPreview() {
    if (this.previewAbortController) {
      this.previewAbortController.abort();
      this.previewAbortController = null;
    }
  }

  async checkHealth() {
    const reqEpoch = ++this._healthCheckEpoch;
    // Fail closed immediately before fetching so stale private/compatible state can never persist.
    this.backendCompatible = false;
    this.model = "";
    this._abortPreview();
    this._emitState();

    let resp;
    try {
      resp = await this.fetchImpl(`${this.apiBase}/health`, { method: "GET", cache: "no-store" });
    } catch (_) {
      return null;
    }
    if (reqEpoch !== this._healthCheckEpoch || !resp || !resp.ok) {
      return null;
    }
    let health;
    try {
      health = await resp.json();
    } catch (_) {
      return null;
    }
    if (reqEpoch !== this._healthCheckEpoch) {
      return null;
    }
    const protocolOk = Boolean(health && health.status === "ok" && health.protocol_version === PROTOCOL_VERSION);
    const reportedModel = health && typeof health.model === "string" ? health.model.trim() : "";
    this.backendCompatible = protocolOk;
    this.model = protocolOk ? reportedModel : "";
    if (!protocolOk || !this.isPrivateRoute()) {
      this._abortPreview();
    }
    this._emitState();
    return health;
  }

  // F2 user-gesture entry point: synchronous "Starting microphone…" + Cancel usable,
  // concurrent AudioContext.resume + getUserMedia + module prep, zero pre-click capture.
  async startListening() {
    if (!this.wasm) {
      throw new Error("AdaCaptureWASM is not loaded");
    }
    if (this.needsConsentNotice() && !this.consented) {
      throw new Error("explicit consent required before speculative microphone capture");
    }

    // Fence and stop any prior in-flight capture epoch or active playback before starting a new turn.
    if (this._activeCaptureEpoch !== 0) {
      this._teardownCapture("cancel", undefined, this._activeCaptureEpoch);
    }
    this._interruptActiveTurnForNewTurn();

    const tapNs = this._nextMonotonicNs();
    this.currentTurnId = generateUUID();
    this.currentRevision = 0;
    this.activePreviewRevision = null;
    this.previewAttempts = 0;
    this.previewRevoked = 0;
    this.b4PlayedClauses = 0;
    this.b4StopFenced = false;

    // 1. Synchronous UI feedback before any await.
    this.status = "Starting microphone…";
    this.cancelUsable = true;
    this.liveMeterActive = false;
    this.lastMeterRms = 0;
    this.telemetry = this._blankTelemetry();
    this.telemetry.tap_ns = tapNs;
    this.telemetry.f2_trace.user_gesture_ns = tapNs;
    this.telemetry.f2_trace.tap_feedback_ns = tapNs;
    this.telemetry.f2_trace.permission_requested_ns = tapNs;
    this._emitState();

    // Flush any previously lost F1 /presented latches for this session epoch.
    this._flushUnsyncedPresented().catch(() => {});

    // Reuse persistent WASM F2 handshake handle so epochs increase monotonically across turns.
    if (this.handshakeHandle == null) {
      const hsRes = this.wasm.createHandshake(
        JSON.stringify({
          category: this.continuousMode && this.mediaStream ? "continuous_reopen" : "already_granted",
          processor: "audio_worklet",
          sample_rate: 48000,
          confirm_frames: 2,
          prolonged_zero_frames: 10,
          startup_timeout_ms: this.startupTimeoutMs,
          turn_limit_ms: this.turnLimitMs,
          continuous_mode: this.continuousMode,
          continuous_consent: this.continuousConsent,
          ready_tone_enabled: this.readyToneEnabled,
          ready_tone_muted: this.readyToneMuted,
        }),
      );
      if (!hsRes.ok) {
        throw new Error(hsRes.error || "createHandshake failed");
      }
      this.handshakeHandle = hsRes.id;
    } else if (typeof this.wasm.handshakeSetReadyTone === "function") {
      this.wasm.handshakeSetReadyTone(this.handshakeHandle, this.readyToneEnabled, this.readyToneMuted);
    }
    const tapSnapRes = this.wasm.handshakeTap(this.handshakeHandle, tapNs);
    const tapSnap = JSON.parse(tapSnapRes.snapshot_json);
    const turnEpoch = tapSnap.epoch;
    this.telemetry.f2_trace.turn_id = tapSnap.turn_id || 0;
    this._activeCaptureEpoch = turnEpoch;
    this._lastCaptureEpoch = turnEpoch;

    // Bounded startup timeout (default 3 s) strictly scoped to turnEpoch.
    this._clearTimer("startupTimer", "_startupTimerEpoch");
    this._startupTimerEpoch = turnEpoch;
    this.startupTimer = setTimeout(() => {
      if (this._isEpochActive(turnEpoch) && this.status !== "Listening — speak now") {
        this._teardownCapture("cancel", "Microphone did not start in time — tap to retry", turnEpoch);
      }
    }, this.startupTimeoutMs);

    // 2. Start AudioContext.resume, getUserMedia, and AudioWorklet module prep concurrently
    // synchronously inside the user-gesture call stack.
    const AudioCtx = this.audioContextClass || globalThis.AudioContext || globalThis.webkitAudioContext;
    if (!this.audioContext) {
      try {
        this.audioContext = new AudioCtx();
      } catch (ctxErr) {
        this._teardownCapture("device_error", "Microphone unavailable", turnEpoch);
        throw ctxErr;
      }
    }
    const rawResumePromise = this.audioContext.state === "running"
      ? Promise.resolve()
      : callAsync(() => this.audioContext.resume());
    const resumePromise = rawResumePromise.then(() => {
      if (this._isEpochActive(turnEpoch) && !this.telemetry.f2_trace.audio_context_running_ns) {
        this.telemetry.f2_trace.audio_context_running_ns = this._nextMonotonicNs();
      }
    });

    this._clearTimer("permissionTimer", "_permissionTimerEpoch");
    this._permissionTimerEpoch = turnEpoch;
    this.permissionTimer = setTimeout(() => {
      if (this._isEpochActive(turnEpoch) && this.status === "Starting microphone…") {
        this.status = "Waiting for microphone permission — check the browser prompt";
        if (this.wasm && typeof this.wasm.handshakePermissionPending === "function") {
          this.wasm.handshakePermissionPending(this.handshakeHandle, this._nextMonotonicNs(), turnEpoch);
        }
        this._emitState();
      }
    }, this.permissionPromptDelayMs);

    const nav = this.navigatorImpl || globalThis.navigator;
    let ownedStream = null;
    let firstTrack = null;
    let acquiredNs = 0;

    const rawGumPromise = callAsync(() =>
      nav.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: false,
          autoGainControl: false,
        },
        video: false,
      }),
    );

    // Register stream ownership IMMEDIATELY when getUserMedia resolves (never wait for Promise.all).
    // If resume/addModule rejects before or after permission resolves, or hangs while Cancel/timeout
    // fires, or a newer turn epoch supersedes turnEpoch, every track is stopped immediately.
    const ownedGumPromise = rawGumPromise.then((stream) => {
      this._clearTimer("permissionTimer", "_permissionTimerEpoch", turnEpoch);
      if (!stream) {
        throw new Error("getUserMedia resolved without a MediaStream");
      }
      const nowNs = this._nextMonotonicNs();
      const audioTracks = typeof stream.getAudioTracks === "function" ? stream.getAudioTracks() : [];
      const track0 = audioTracks[0] || null;

      let stopLate = !this._isEpochActive(turnEpoch);
      if (!stopLate && this.wasm && typeof this.wasm.handshakeTrackAcquired === "function") {
        const trkRes = this.wasm.handshakeTrackAcquired(
          this.handshakeHandle,
          nowNs,
          turnEpoch,
          (track0 && track0.id) || "mic-track-0",
        );
        if (trkRes && trkRes.ok) {
          const parsed = JSON.parse(trkRes.result_json);
          if (parsed.stop_immediately) {
            stopLate = true;
          }
        }
      }
      if (stopLate) {
        this._stopStreamTracks(stream);
        return null;
      }

      if (this.mediaStream && this.mediaStream !== stream) {
        this._stopStreamTracks(this.mediaStream);
      }
      ownedStream = stream;
      firstTrack = track0;
      acquiredNs = nowNs;
      this._epochStreams.set(turnEpoch, stream);
      this.mediaStream = stream;
      this.activeMicIndicator = true;
      this.telemetry.f2_trace.permission_resolved_ns = nowNs;
      this.telemetry.f2_trace.track_unmuted_ns = nowNs;
      return stream;
    });

    const useWorklet =
      this.audioContext.audioWorklet &&
      typeof this.audioContext.audioWorklet.addModule === "function";

    const workletPrepPromise = useWorklet && !this.registeredWorkletContexts.has(this.audioContext)
      ? callAsync(() => this.audioContext.audioWorklet.addModule(new URL("./capture-worklet.js", import.meta.url)))
          .then(() => {
            this.registeredWorkletContexts.add(this.audioContext);
            if (this._isEpochActive(turnEpoch)) {
              this.telemetry.f2_trace.input_module_ready_ns = this._nextMonotonicNs();
            }
          })
      : Promise.resolve().then(() => {
          if (this._isEpochActive(turnEpoch)) {
            this.telemetry.f2_trace.input_module_ready_ns = this._nextMonotonicNs();
          }
        });

    try {
      await Promise.all([resumePromise, ownedGumPromise, workletPrepPromise]);
    } catch (err) {
      this._markEpochAborted(turnEpoch);
      this._clearTimer("permissionTimer", "_permissionTimerEpoch", turnEpoch);
      this._stopEpochStream(turnEpoch, ownedStream);
      // Scope failure teardown & startupTimer cleanup strictly to the initiating turnEpoch.
      if (this._activeCaptureEpoch !== turnEpoch) {
        return;
      }
      const denied = err && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError");
      if (denied && this.wasm && typeof this.wasm.handshakePermissionDenied === "function") {
        this.wasm.handshakePermissionDenied(this.handshakeHandle, this._nextMonotonicNs(), turnEpoch);
      }
      this._teardownCapture(
        "permission_loss",
        denied ? "Microphone access denied" : "Microphone unavailable",
        turnEpoch,
      );
      return;
    }

    this._clearTimer("permissionTimer", "_permissionTimerEpoch", turnEpoch);

    // If turnEpoch was canceled, timed out, or superseded while awaiting setup, stop its stream and exit.
    if (!this._isEpochActive(turnEpoch) || !ownedStream) {
      this._stopEpochStream(turnEpoch, ownedStream);
      return;
    }

    if (!this.telemetry.f2_trace.audio_context_running_ns) {
      this.telemetry.f2_trace.audio_context_running_ns = acquiredNs || this._nextMonotonicNs();
    }

    const stream = ownedStream;
    const track = firstTrack;
    if (track) {
      track.onended = () => {
        if (this._isEpochActive(turnEpoch)) {
          this._teardownCapture("permission_loss", "Microphone unavailable", turnEpoch);
        }
      };
      track.onmute = () => {
        if (this._isEpochActive(turnEpoch) && this.status === "Starting microphone…") {
          this._emitState();
        }
      };
    }

    const sampleRate = this.audioContext.sampleRate || 48000;
    const captureMode = useWorklet ? "audio_worklet" : "script_processor";
    this.telemetry.capture_mode = captureMode;
    this.telemetry.f2_trace.processor = captureMode;
    this.telemetry.f2_trace.sample_rate = sampleRate;

    // Create WASM Ada 07 20 ms frame-cursor detector (reusing ada-conversation/capture).
    const privateRoute = this.backendCompatible && this.isPrivateRoute();
    const detRes = this.wasm.createDetector(
      JSON.stringify({
        sample_rate: sampleRate,
        arm: this.arm,
        mode: captureMode,
        enabled: this.canSpeculate(),
        consented: this.consented,
        source_mic: true,
        private_route: privateRoute,
        ack_pending: this.ackPending,
        backend_compatible: this.backendCompatible,
        a1_enabled: this.switches.a1,
      }),
    );
    if (!detRes.ok) {
      this._teardownCapture("device_error", "Microphone unavailable", turnEpoch);
      throw new Error(detRes.error || "createDetector failed");
    }
    this.detectorHandle = detRes.id;

    try {
      this.sourceNode = this.audioContext.createMediaStreamSource(stream);
      const onFrame = (frame) => this._handleCapturedFrame(frame, turnEpoch, track);

      if (useWorklet) {
        const WorkletNodeCtor = this.audioWorkletNodeClass || globalThis.AudioWorkletNode;
        this.workletNode = new WorkletNodeCtor(this.audioContext, "ada-capture-processor", {
          numberOfInputs: 1,
          numberOfOutputs: 0,
          channelCount: 1,
          processorOptions: { epoch: turnEpoch, turnId: this.currentTurnId },
        });
        this.workletNode.port.onmessage = (event) => onFrame(event.data);
        this.sourceNode.connect(this.workletNode);
      } else {
        this.scriptFallback = createScriptProcessorCapture({
          audioContext: this.audioContext,
          sourceNode: this.sourceNode,
          bufferSize: sampleRate === 44100 ? 4096 : 2048,
          epoch: turnEpoch,
          turnId: this.currentTurnId,
          onFrame,
          onError: () => {
            if (this._isEpochActive(turnEpoch)) {
              this._teardownCapture("device_error", "Microphone unavailable", turnEpoch);
            }
          },
        });
      }
    } catch (graphErr) {
      this._teardownCapture("device_error", "Microphone unavailable", turnEpoch);
      throw graphErr;
    }

    if (this.wasm && typeof this.wasm.createScheduler === "function") {
      const quantumFrames = useWorklet ? 128 : (sampleRate === 44100 ? 4096 : 2048);
      const schRes = this.wasm.createScheduler(captureMode, sampleRate, quantumFrames);
      if (schRes.ok) {
        this.schedulerHandle = schRes.id;
      }
    }

    this.telemetry.f2_trace.graph_connected_ns = this._nextMonotonicNs();
    this.activeMicIndicator = true;
    this._emitState();
  }

  _handleCapturedFrame(frame, captureEpoch, track) {
    if (!frame || frame.type !== "frame" || !this._isEpochActive(captureEpoch)) {
      return;
    }
    const nowNs = this._nextMonotonicNs();
    if (!this.telemetry.f2_trace.first_input_callback_ns) {
      this.telemetry.f2_trace.first_input_callback_ns = nowNs;
    }

    const trackLive = !track || track.readyState === "live";
    const trackEnabled = !track || track.enabled;
    const trackUnmuted = !track || !track.muted;
    const contextRunning = !this.audioContext || this.audioContext.state === "running";

    // 1. Advance F2 first-frame handshake in Go WASM (2x20ms frames before Listening).
    const stepRes = this.wasm.handshakeFrame(
      this.handshakeHandle,
      nowNs,
      captureEpoch,
      frame.samples,
      trackLive,
      trackEnabled,
      trackUnmuted,
      contextRunning,
    );
    if (!stepRes.ok) {
      return;
    }
    const step = JSON.parse(stepRes.step_json);
    if (step.timed_out) {
      this._teardownCapture("cancel", "Microphone did not start in time — tap to retry", captureEpoch);
      return;
    }
    if (step.became_ready) {
      this._clearTimer("startupTimer", "_startupTimerEpoch", captureEpoch);
      this.status = "Listening — speak now";
      this.liveMeterActive = true;
      this.telemetry.usable_frame_ns = nowNs;
      this.telemetry.f2_trace.first_verified_frame_ns = nowNs;
      this.telemetry.f2_trace.visual_ready_cue_ns = nowNs;
      // Start 20 s active turn limit ONLY after confirmed readiness (silent startup kept separate).
      this._clearTimer("turnLimitTimer", "_turnLimitTimerEpoch");
      this._turnLimitTimerEpoch = captureEpoch;
      this.turnLimitTimer = setTimeout(() => {
        if (this._isEpochActive(captureEpoch)) {
          this.sendNow().catch(() => {});
        }
      }, this.turnLimitMs);
      if (step.play_ready_tone) {
        this._playGentleReadyTone(nowNs);
      }
    }
    if (this.liveMeterActive) {
      this.lastMeterRms = frame.rms || 0;
    }

    // Opt-in A4 full-duplex barge-in check while assistant playback is active.
    if (this.switches.a4 && this.playbackActive && this.wasm.evaluateBargeIn) {
      const bargeRes = this.wasm.evaluateBargeIn(
        JSON.stringify({
          a4_enabled: this.switches.a4,
          full_duplex_consent: this.continuousConsent,
          active_mic_indicator: this.activeMicIndicator,
          playback_active: this.playbackActive,
          echo_only: false,
          speech_rms: frame.rms || 0,
          confirmed_frames: step.snapshot ? step.snapshot.confirmed_frames : 0,
        }),
      );
      if (bargeRes.ok) {
        const dec = JSON.parse(bargeRes.decision_json);
        if (dec.stop_playback) {
          this.stopTurn("a4_barge_in").catch(() => {});
        }
      }
    }

    // 2. Feed copied samples into Go WASM Ada 07 20 ms frame-cursor detector.
    if (this.detectorHandle != null) {
      const detRes = this.wasm.processDetectorChunk(this.detectorHandle, frame.samples);
      if (detRes.ok) {
        const events = JSON.parse(detRes.events_json);
        for (const ev of events) {
          this._handleDetectorEvent(ev, captureEpoch);
        }
      }
    }
    this._emitState();
  }

  _playGentleReadyTone(nowNs) {
    if (!this.readyToneEnabled || this.readyToneMuted || !this.audioContext) {
      return;
    }
    const pcmRes = this.wasm.handshakeReadyTonePCM(
      this.handshakeHandle,
      this.audioContext.sampleRate || 48000,
    );
    if (!pcmRes.ok || !pcmRes.pcm || pcmRes.pcm.length === 0) {
      return;
    }
    const buf = this.audioContext.createBuffer(1, pcmRes.pcm.length, this.audioContext.sampleRate || 48000);
    buf.getChannelData(0).set(pcmRes.pcm);
    const src = this.audioContext.createBufferSource();
    src.buffer = buf;
    src.connect(this.audioContext.destination);
    src.start();
    this.telemetry.f2_trace.audible_cue_onset_ns = nowNs;
  }

  _handleDetectorEvent(ev, captureEpoch) {
    if (captureEpoch !== this._activeCaptureEpoch) {
      return;
    }
    if (ev.kind === "preview") {
      if (!this.canSpeculate()) {
        return;
      }
      this.previewAttempts = ev.attempt || this.previewAttempts + 1;
      this.activePreviewRevision = ev.revision;
      this.telemetry.preview_attempts = this.previewAttempts;
      if (!this.telemetry.speculative_trigger_ns) {
        this.telemetry.speculative_trigger_ns = this._nextMonotonicNs();
      }
      this._sendPreview(ev).catch(() => {});
    } else if (ev.kind === "revoke") {
      // Local-first revoke BEFORE network notification!
      this.activePreviewRevision = null;
      this.currentRevision = ev.next_revision;
      this.previewRevoked += 1;
      this.telemetry.preview_revoked = this.previewRevoked;
      this.telemetry.resume_ns = this._nextMonotonicNs();
      this._abortPreview();
      this.d3Worker.stopTurn(this.currentTurnId);
      this._sendRevoke(ev.revision).catch(() => {});
    } else if (ev.kind === "final") {
      this.lastFinalWavBytes = ev.wav_bytes || 0;
      this.telemetry.input_wav_bytes = this.lastFinalWavBytes;
      const eligible = ev.eligible_revision !== undefined ? ev.eligible_revision : null;
      this._teardownCapture("end", "", captureEpoch);
      this._sendFinalAsk(ev.wav_base64, eligible).catch(() => {});
    }
  }

  async _sendPreview(ev) {
    if (!this.canSpeculate()) {
      return;
    }
    this._abortPreview();
    const ctrl = new AbortController();
    this.previewAbortController = ctrl;
    const sentAtNs = this._nextMonotonicNs();

    await this.fetchImpl(`${this.apiBase}/preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: ctrl.signal,
      body: JSON.stringify({
        version: PROTOCOL_VERSION,
        session: this.sessionId,
        id: this.currentTurnId,
        revision: ev.revision,
        arm: this.arm,
        model: this.model,
        source: "mic",
        wav: ev.wav_base64,
        sent_at_ns: sentAtNs,
      }),
    });
  }

  async _sendRevoke(revision) {
    this.telemetry.revoke_sent_ns = this._nextMonotonicNs();
    await this.fetchImpl(`${this.apiBase}/revoke`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        version: PROTOCOL_VERSION,
        session: this.sessionId,
        id: this.currentTurnId,
        revision,
      }),
    });
  }

  _hasUnsyncedLatches() {
    for (const ent of this.localLatches.values()) {
      if (!ent.synced && ent.payload.session === this.sessionId && ent.payload.epoch === this.epoch) {
        return true;
      }
    }
    return false;
  }

  _cancelActivePlayback(reason = "cancelled") {
    const active = this._activePlayback;
    this._activePlayback = null;
    this.playbackActive = false;
    if (active && active.handle && typeof active.handle.cancel === "function") {
      active.handle.cancel(reason);
    }
    if (this.playbackSink && typeof this.playbackSink.cancel === "function") {
      this.playbackSink.cancel(active ? active.turnId : null, reason);
    }
  }

  _interruptActiveTurnForNewTurn() {
    const prevPlayback = this._activePlayback;
    const hadFinalCtrl = this.finalAbortController !== null;
    const prevTurnId = prevPlayback ? prevPlayback.turnId : this.currentTurnId;
    const prevSessionId = prevPlayback ? prevPlayback.sessionId : this.sessionId;
    const prevEpoch = prevPlayback ? prevPlayback.epoch : this.epoch;
    if (prevPlayback) {
      this._cancelActivePlayback("new_turn");
    }
    if (this.finalAbortController) {
      this.finalAbortController.abort();
      this.finalAbortController = null;
    }
    if (prevPlayback || hadFinalCtrl) {
      if (!this._hasUnsyncedLatches()) {
        this.ackPending = false;
      }
      if (prevTurnId && this.fetchImpl) {
        this.fetchImpl(`${this.apiBase}/stop`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            version: PROTOCOL_VERSION,
            session: prevSessionId,
            id: prevTurnId,
            epoch: prevEpoch,
          }),
        }).catch(() => {});
      }
    }
  }

  async _sendFinalAsk(wavBase64, eligibleRevision) {
    if (this._activePlayback) {
      this._cancelActivePlayback("superseded");
    }
    if (this.finalAbortController) {
      this.finalAbortController.abort();
    }
    const ctrl = new AbortController();
    this.finalAbortController = ctrl;
    const turnSessionId = this.sessionId;
    const turnId = this.currentTurnId;
    const turnEpoch = this.epoch;
    const state = {
      presented: false,
      acked: false,
      negativeAcked: false,
      sawEnd: false,
      hasPlayableContent: false,
      playbackCompleted: false,
    };
    this.ackPending = true;
    this.playbackActive = false;
    this.telemetry.final_send_ns = this._nextMonotonicNs();
    this._emitState();

    const ownsTurn = () =>
      this.finalAbortController === ctrl &&
      !ctrl.signal.aborted &&
      !this.b4StopFenced &&
      this.sessionId === turnSessionId &&
      this.epoch === turnEpoch &&
      this.currentTurnId === turnId;

    let playbackHandle = null;
    const ensurePlaybackHandle = () => {
      if (playbackHandle) {
        return playbackHandle;
      }
      playbackHandle = this.playbackSink.beginTurn({
        sessionId: turnSessionId,
        epoch: turnEpoch,
        turnId,
        onAudioReceipt: () => {
          if (!ownsTurn()) {
            return;
          }
          if (!this.telemetry.audio_receipt_ns) {
            this.telemetry.audio_receipt_ns = this._nextMonotonicNs();
          }
        },
        onAudioScheduled: () => {
          if (!ownsTurn()) {
            return;
          }
          if (!this.telemetry.scheduled_start_ns) {
            this.telemetry.scheduled_start_ns = this._nextMonotonicNs();
          }
        },
        onClauseStarted: () => {
          if (!ownsTurn()) {
            return;
          }
          this.playbackActive = true;
          if (!this.telemetry.detected_onset_ns) {
            this.telemetry.detected_onset_ns = this._nextMonotonicNs();
          }
          this._emitState();
        },
        onClausePlayed: () => {
          if (!ownsTurn()) {
            return;
          }
          this.b4PlayedClauses += 1;
          this._emitState();
        },
        onError: () => {
          if (!ownsTurn()) {
            return;
          }
          this.playbackActive = false;
          this._emitState();
        },
      });
      this._activePlayback = {
        ctrl,
        sessionId: turnSessionId,
        epoch: turnEpoch,
        turnId,
        handle: playbackHandle,
      };
      return playbackHandle;
    };

    try {
      const resp = await this.fetchImpl(`${this.apiBase}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: ctrl.signal,
        body: JSON.stringify({
          version: PROTOCOL_VERSION,
          session: turnSessionId,
          id: turnId,
          revision: eligibleRevision,
          arm: this.arm,
          model: this.model,
          source: "mic",
          wav: wavBase64,
        }),
      });
      if (!ownsTurn() || !resp || !resp.ok || !resp.body) {
        return;
      }

      await this._consumeFinalNDJSON(
        resp.body,
        turnId,
        turnEpoch,
        turnSessionId,
        ctrl,
        state,
        ownsTurn,
        ensurePlaybackHandle,
      );

      if (!ownsTurn()) {
        if (playbackHandle) {
          playbackHandle.cancel("turn_superseded");
        }
        return;
      }
      if (!state.sawEnd) {
        // Stream dropped or errored before explicit end: never ACK or stamp playback_end_ns.
        if (playbackHandle) {
          playbackHandle.cancel("stream_incomplete");
        }
        return;
      }
      if (!state.hasPlayableContent || !playbackHandle) {
        // Empty or whitespace-only assistant stream: never ACK or stamp playback_end_ns.
        if (playbackHandle) {
          playbackHandle.cancel("empty_utterance");
        }
        this.playbackActive = false;
        return;
      }

      // Gate playback_end_ns and positive POST /ack strictly on actual playback drain.
      playbackHandle.markStreamEnd();
      const drain = await playbackHandle.waitForDrain();
      if (this._activePlayback && this._activePlayback.handle === playbackHandle) {
        this._activePlayback = null;
      }

      if (!ownsTurn() || (drain && drain.cancelled)) {
        return;
      }

      if (drain && drain.ok && drain.playedClauses > 0 && drain.playedChars > 0) {
        state.playbackCompleted = true;
        this.playbackActive = false;
        this.telemetry.playback_end_ns = this._nextMonotonicNs();
        this._emitState();
        state.acked = await this._sendAck(turnId, turnEpoch, true, ctrl, turnSessionId);
      } else {
        // Playback failed or output sink unavailable: suppress positive ACK & playback_end_ns,
        // and send negative playback_ok=false so turn.Server discards the pending exchange.
        this.playbackActive = false;
        this._emitState();
        state.negativeAcked = await this._sendNegativeAck(turnId, turnEpoch, ctrl, turnSessionId);
      }
    } finally {
      if (this._activePlayback && this._activePlayback.ctrl === ctrl) {
        this._cancelActivePlayback("final_cleanup");
      }
      // Scope cleanup strictly to the owning controller so a stale rejection or EOF
      // from an earlier /ask never clears a newer request's ackPending/controller.
      // Only clear ackPending when failure/EOF/empty occurred before presentation,
      // or after server-confirmed negative ACK discard, and no unsynced F1 latches exist.
      if (this.finalAbortController === ctrl) {
        this.finalAbortController = null;
        this.playbackActive = false;
        if ((!state.presented || state.negativeAcked) && !state.acked && !this._hasUnsyncedLatches()) {
          this.ackPending = false;
        }
        this._emitState();
      }
    }
  }

  async _consumeFinalNDJSON(
    readableStream,
    turnId,
    turnEpoch,
    turnSessionId,
    ctrl,
    state,
    ownsTurn,
    ensurePlaybackHandle,
  ) {
    const reader = readableStream.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let expectedSeq = 1; // Server StreamEvent.Seq is strictly 1-based (1, 2, 3, ...).
    let streamRevision = null;
    let sawTerminal = false;
    let deltaText = "";
    let phraseText = "";
    let hasDeltaText = false;
    let enqueuedPhrases = 0;
    const currentVisibleText = () => (hasDeltaText ? deltaText : phraseText);

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done || !ownsTurn()) {
          break;
        }
        buf += decoder.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line) {
            continue;
          }
          const ev = JSON.parse(line);
          if (!ownsTurn()) {
            return;
          }
          // Strict 1-based ordering, session/turn/revision ownership, and post-end rejection.
          if (streamRevision === null && typeof ev.revision === "number") {
            streamRevision = ev.revision;
          }
          if (
            sawTerminal ||
            ev.session !== turnSessionId ||
            ev.id !== turnId ||
            ev.seq !== expectedSeq ||
            (streamRevision !== null && ev.revision !== streamRevision)
          ) {
            this.b4StopFenced = true;
            return;
          }
          expectedSeq += 1;

          if (ev.type === "heard") {
            if (!this.telemetry.first_heard_ns) {
              this.telemetry.first_heard_ns = this._nextMonotonicNs();
            }
            this.onTranscript({ role: "user", turnId, text: ev.text || "" });
          } else if (ev.type === "delta" || ev.type === "phrase") {
            if (!this.telemetry.first_text_ns) {
              this.telemetry.first_text_ns = this._nextMonotonicNs();
            }
            if (ev.type === "phrase" && !this.telemetry.first_clause_ns) {
              this.telemetry.first_clause_ns = this._nextMonotonicNs();
            }
            const chunkText = ev.text || "";
            if (ev.type === "delta") {
              deltaText += chunkText;
              if (deltaText.trim() !== "") {
                hasDeltaText = true;
              }
            } else {
              if (phraseText && chunkText && !/\s$/.test(phraseText) && !/^\s/.test(chunkText)) {
                phraseText += ` ${chunkText}`;
              } else {
                phraseText += chunkText;
              }
            }
            if (!this.b4StopFenced && ownsTurn()) {
              // Accumulated deltas are authoritative visible text when present;
              // phrase events are reserved for audio playback unless no deltas exist.
              if (ev.type === "delta" || !hasDeltaText) {
                const visibleText = currentVisibleText();
                if (visibleText.trim() !== "") {
                  state.presented = true;
                  this.onTranscript({ role: "assistant", turnId, text: visibleText, final: false });
                  this._observePresentedFinal(turnId, turnEpoch, visibleText);
                }
              }
              if (ev.type === "phrase" || ev.pcm || ev.audioBuffer) {
                const handle = ensurePlaybackHandle();
                const queued = handle.enqueueClause({
                  text: chunkText,
                  pcm: ev.pcm || null,
                  audioBuffer: ev.audioBuffer || null,
                  sampleRate: ev.sample_rate || ev.sampleRate || 48000,
                });
                if (queued) {
                  enqueuedPhrases += 1;
                  state.hasPlayableContent = true;
                  if (!handle.isSettled()) {
                    this.playbackActive = true;
                  }
                  this._emitState();
                }
              }
            }
          } else if (ev.type === "end") {
            sawTerminal = true;
            state.sawEnd = true;
            if (!this.b4StopFenced && ownsTurn()) {
              const visibleText = currentVisibleText();
              if (visibleText.trim() !== "") {
                state.presented = true;
                this.onTranscript({ role: "assistant", turnId, text: visibleText, final: true });
                this._observePresentedFinal(turnId, turnEpoch, visibleText);
              }
              if (enqueuedPhrases === 0 && deltaText.trim() !== "") {
                const handle = ensurePlaybackHandle();
                if (handle.enqueueClause({ text: deltaText.trim() })) {
                  enqueuedPhrases += 1;
                  state.hasPlayableContent = true;
                  if (!handle.isSettled()) {
                    this.playbackActive = true;
                  }
                  this._emitState();
                }
              }
            }
          } else if (ev.type === "error") {
            sawTerminal = true;
            return;
          }
        }
      }
    } finally {
      reader.releaseLock();
    }
  }

  _observePresentedFinal(turnId, turnEpoch, visibleFinalText) {
    if (!this.wasm || !visibleFinalText) {
      return;
    }
    const res = this.wasm.observeFinalPresented(
      this.sessionId,
      turnId,
      turnEpoch,
      visibleFinalText,
      false, // Strictly final-only; drafts can NEVER call /presented.
    );
    if (!res.ok) {
      return;
    }
    const parsed = JSON.parse(res.result_json);
    if (parsed.matched && parsed.payload) {
      const key = `${this.sessionId}:${turnEpoch}:${parsed.payload.intent}`;
      if (!this.localLatches.has(key)) {
        this.localLatches.set(key, { payload: parsed.payload, synced: false });
        this.telemetry.presented_latched = true;
        this._postPresented(parsed.payload, key).catch(() => {});
      }
    }
  }

  async _postPresented(payload, key) {
    const resp = await this.fetchImpl(`${this.apiBase}/presented`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (resp.ok) {
      const ent = this.localLatches.get(key);
      if (ent) {
        ent.synced = true;
      }
      if (this.wasm) {
        this.wasm.markPresentedSynced(payload.session, payload.epoch, payload.intent);
      }
    }
  }

  async _flushUnsyncedPresented() {
    for (const [key, ent] of this.localLatches.entries()) {
      if (!ent.synced && ent.payload.session === this.sessionId && ent.payload.epoch === this.epoch) {
        await this._postPresented(ent.payload, key);
      }
    }
  }

  async _sendAck(turnId, turnEpoch, playbackOk, ctrl = null, expectedSessionId = null) {
    const sid = expectedSessionId !== null ? expectedSessionId : this.sessionId;
    const validOwner = () =>
      (ctrl === null || (this.finalAbortController === ctrl && !ctrl.signal.aborted)) &&
      !this.b4StopFenced &&
      this.sessionId === sid &&
      this.epoch === turnEpoch &&
      this.currentTurnId === turnId;
    if (playbackOk && !validOwner()) {
      return false;
    }
    let resp;
    try {
      resp = await this.fetchImpl(`${this.apiBase}/ack`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          version: PROTOCOL_VERSION,
          session: sid,
          id: turnId,
          epoch: turnEpoch,
          playback_ok: Boolean(playbackOk),
        }),
      });
    } catch (_) {
      return false;
    }
    if (resp && resp.ok && validOwner()) {
      this.ackPending = false;
      this.telemetry.ack_ns = this._nextMonotonicNs();
      return true;
    }
    return false;
  }

  async _sendNegativeAck(turnId, turnEpoch, ctrl, turnSessionId) {
    if (
      !this.fetchImpl ||
      this.finalAbortController !== ctrl ||
      ctrl.signal.aborted ||
      this.b4StopFenced ||
      this.sessionId !== turnSessionId ||
      this.epoch !== turnEpoch ||
      this.currentTurnId !== turnId
    ) {
      return false;
    }
    try {
      const resp = await this.fetchImpl(`${this.apiBase}/ack`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          version: PROTOCOL_VERSION,
          session: turnSessionId,
          id: turnId,
          epoch: turnEpoch,
          playback_ok: false,
        }),
      });
      // turn.Server discards pending exchange on playback_ok=false and returns HTTP 409 (or 200 in mocks).
      return Boolean(resp && (resp.ok || resp.status === 409));
    } catch (_) {
      return false;
    }
  }

  // Manual Send Now: immediately invalidate any active preview locally and send
  // canonical final WAV directly via Go WASM without waiting on preview responses.
  async sendNow() {
    if (!this._activeCaptureEpoch || !this.wasm || this.handshakeHandle == null) {
      return;
    }
    if (this.activePreviewRevision !== null) {
      const revokedRev = this.activePreviewRevision;
      this.activePreviewRevision = null;
      this.previewRevoked += 1;
      this.telemetry.preview_revoked = this.previewRevoked;
      this._abortPreview();
      this.d3Worker.stopTurn(this.currentTurnId);
      this._sendRevoke(revokedRev).catch(() => {});
    }
    const captureEpoch = this._activeCaptureEpoch;
    const sampleRate = (this.audioContext && this.audioContext.sampleRate) || 48000;
    const wavRes = this.wasm.handshakeRetainedWAV(this.handshakeHandle, sampleRate);
    this._teardownCapture("end", "", captureEpoch);
    if (!wavRes.ok) {
      return;
    }
    const parsed = JSON.parse(wavRes.wav_json);
    this.lastFinalWavBytes = parsed.byte_length || 0;
    this.telemetry.input_wav_bytes = this.lastFinalWavBytes;
    await this._sendFinalAsk(parsed.wav_base64, null);
  }

  cancelListening() {
    this._abortPreview();
    const epoch = this._activeCaptureEpoch || null;
    this._teardownCapture("cancel", "Canceled", epoch);
  }

  async stopTurn(reason = "user_stop") {
    this.b4StopFenced = true;
    this._cancelActivePlayback(reason);
    this.playbackActive = false;
    this.ackPending = false;
    this._abortPreview();
    if (this.finalAbortController) {
      this.finalAbortController.abort();
      this.finalAbortController = null;
    }
    const turnId = this.currentTurnId;
    if (turnId) {
      this.d3Worker.stopTurn(turnId);
    }
    // Tear down capture tracks & frame processing BEFORE awaiting /stop so mic
    // capture stops synchronously even if the network /stop request stalls.
    this._teardownCapture("cancel", "");
    if (turnId && this.fetchImpl) {
      await this.fetchImpl(`${this.apiBase}/stop`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          version: PROTOCOL_VERSION,
          session: this.sessionId,
          id: turnId,
          epoch: this.epoch,
        }),
      }).catch(() => {});
    }
    return reason;
  }

  async clearSession() {
    await this.stopTurn("clear");
    const prevSession = this.sessionId;
    let clearedMeta = null;
    try {
      const resp = await this.fetchImpl(`${this.apiBase}/clear`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          version: PROTOCOL_VERSION,
          session: prevSession,
        }),
      });
      if (resp && resp.ok && typeof resp.json === "function") {
        clearedMeta = await resp.json().catch(() => null);
      }
    } catch (_) {
      clearedMeta = null;
    }

    if (this.wasm) {
      this.wasm.clearPresentedSession(prevSession);
    }
    this.localLatches.clear();
    this.d3Worker.evictAll("session_clear");
    this.currentTurnId = null;
    this.activePreviewRevision = null;
    if (clearedMeta && typeof clearedMeta.epoch === "number" && clearedMeta.epoch >= 1) {
      // Preserve sessionId and adopt the server's cleared epoch/generation so
      // subsequent /presented and /ack match curEpoch without 409 Conflict.
      this.sessionId = prevSession;
      this.epoch = clearedMeta.epoch;
      this.generation =
        typeof clearedMeta.generation === "number" && clearedMeta.generation >= 1
          ? clearedMeta.generation
          : this.generation + 1;
    } else {
      // Offline / rejected /clear: rotate to a fresh session whose first server
      // session initialization starts cleanly at epoch=1, generation=1.
      this.sessionId = generateUUID();
      this.epoch = 1;
      this.generation = 1;
    }
    this.ackPending = false;
    this.telemetry = this._blankTelemetry();
    this._emitState();
  }

  exportRedactedTelemetry() {
    const payload = {
      ...this.telemetry,
      active_features: this.enabledFoundationFeatures(),
      a3_endpoint_ms: 560,
      e4_learning_enabled: false,
    };
    if (this.switches.d3) {
      const iso = this.d3Worker.getIsolatedTelemetry();
      payload.d3_isolated = {
        enabled: iso.enabled,
        admitted_buffers: iso.admittedBuffers,
        promoted_buffers: iso.promotedBuffers,
        mismatch_discards: iso.mismatchDiscards,
        stopped_discards: iso.stoppedDiscards,
        peak_pcm_bytes_per_turn: iso.peakPcmBytesPerTurn,
        worker_wall_ms: iso.workerWallMs,
      };
    }
    if (this.wasm && typeof this.wasm.exportRedactedTelemetry === "function") {
      const res = this.wasm.exportRedactedTelemetry(JSON.stringify(payload));
      if (!res.ok) {
        throw new Error(res.error || "telemetry export validation failed");
      }
      return JSON.parse(res.telemetry_json);
    }
    return payload;
  }

  _teardownCapture(lifecycleEvent, nextStatus, expectedEpoch = null) {
    if (expectedEpoch !== null && this._activeCaptureEpoch !== expectedEpoch) {
      this._markEpochAborted(expectedEpoch);
      this._stopEpochStream(expectedEpoch);
      this._clearAllTimers(expectedEpoch);
      return;
    }

    const epoch = this._activeCaptureEpoch || expectedEpoch || 0;
    this._markEpochAborted(epoch);
    this._clearAllTimers();
    this._activeCaptureEpoch = 0;

    if (this.workletNode) {
      try {
        this.workletNode.port.postMessage({ type: "stop" });
        this.workletNode.disconnect();
      } catch (_) {}
      this.workletNode = null;
    }
    if (this.scriptFallback) {
      this.scriptFallback.stop();
      this.scriptFallback = null;
    }
    if (this.sourceNode) {
      try {
        this.sourceNode.disconnect();
      } catch (_) {}
      this.sourceNode = null;
    }
    if (this.detectorHandle != null && this.wasm) {
      this.wasm.destroyDetector(this.detectorHandle);
      this.detectorHandle = null;
    }
    const lifecycleEpoch = epoch || this._lastCaptureEpoch || 0;
    if (this.handshakeHandle != null && this.wasm && (epoch > 0 || (this.mediaStream && (lifecycleEvent === "navigation" || lifecycleEvent === "tab_hidden")))) {
      this.wasm.handshakeLifecycle(this.handshakeHandle, this._nextMonotonicNs(), lifecycleEpoch, lifecycleEvent);
    }

    const epochStream = epoch ? this._epochStreams.get(epoch) : null;
    if (epoch) {
      this._epochStreams.delete(epoch);
    }
    const activeStream = this.mediaStream || epochStream;

    const keepReusableTrack =
      lifecycleEvent === "end" &&
      this.continuousMode &&
      this.continuousConsent &&
      activeStream;

    if (!keepReusableTrack) {
      if (epochStream && epochStream !== this.mediaStream) {
        this._stopStreamTracks(epochStream);
      }
      if (this.mediaStream) {
        this._stopStreamTracks(this.mediaStream);
      }
      this.mediaStream = null;
      this.activeMicIndicator = false;
    }

    this.cancelUsable = false;
    this.liveMeterActive = false;
    this.lastMeterRms = 0;
    if (nextStatus !== undefined) {
      this.status = nextStatus;
    }
    this._emitState();
  }

  _installLifecycleListeners() {
    if (typeof document !== "undefined") {
      document.addEventListener("visibilitychange", () => {
        if (document.hidden && this._activeCaptureEpoch) {
          this._teardownCapture("tab_hidden", "");
        }
      });
    }
    if (typeof window !== "undefined") {
      window.addEventListener("pagehide", () => {
        this._teardownCapture("navigation", "");
      });
    }
    if (typeof navigator !== "undefined" && navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
      navigator.mediaDevices.addEventListener("devicechange", () => {
        if (this._activeCaptureEpoch) {
          this._teardownCapture("route_change", "Microphone unavailable");
        }
      });
    }
  }

  _emitState() {
    this.onStateChange({
      sessionId: this.sessionId,
      epoch: this.epoch,
      arm: this.arm,
      model: this.model,
      status: this.status,
      cancelUsable: this.cancelUsable,
      liveMeterActive: this.liveMeterActive,
      lastMeterRms: this.lastMeterRms,
      activeMicIndicator: this.activeMicIndicator,
      backendCompatible: this.backendCompatible,
      ackPending: this.ackPending,
      playbackActive: this.playbackActive,
      playedClauses: this.b4PlayedClauses,
      needsConsentNotice: this.needsConsentNotice(),
      consented: this.consented,
      readyToneEnabled: this.readyToneEnabled,
      readyToneMuted: this.readyToneMuted,
      switches: { ...this.switches },
      voiceContract: {
        totalSpecialists: TOTAL_SPECIALISTS,
        frozenWorkerSha256: FROZEN_VOICE_WORKER_SHA256,
        maxSilentBufferBytes: MAX_SILENT_BUFFER_BYTES,
      },
    });
  }
}

// Upsert one transcript card per (turnId, role) so cumulative delta/phrase/end updates never duplicate UI cards.
export function renderTranscriptCard(transcriptEl, cardMap, item) {
  if (!transcriptEl || !item) {
    return null;
  }
  const key = `${item.turnId || ""}:${item.role || ""}`;
  let entry = cardMap.get(key);
  if (!entry) {
    const doc = transcriptEl.ownerDocument || globalThis.document;
    const card = doc.createElement("div");
    card.className = "ada-turn";
    const role = doc.createElement("div");
    role.className = "ada-turn-role";
    role.textContent = item.role || "";
    const body = doc.createElement("div");
    card.append(role, body);
    transcriptEl.append(card);
    entry = { card, role, body };
    cardMap.set(key, entry);
  }
  entry.body.textContent = item.text || "";
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
  return entry.card;
}

// Progressive DOM binding when loaded in browser index.html.
export async function bootBrowserHarness(options = {}) {
  const doc = options.document || (typeof document !== "undefined" ? document : null);
  if (!doc) {
    return null;
  }
  const root = doc.getElementById("ada-app");
  if (!root) {
    return null;
  }

  const wasmUrl = (root.dataset && root.dataset.wasmUrl) || "./ada_capture.wasm";
  const statusEl = doc.getElementById("ada-status-text");
  const statusBar = doc.getElementById("ada-status-bar");
  const meterFill = doc.getElementById("ada-meter-fill");
  const micIndicator = doc.getElementById("ada-mic-indicator");
  const consentBox = doc.getElementById("ada-consent-box");
  const consentCheckbox = doc.getElementById("ada-consent-check");
  const armSelect = doc.getElementById("ada-arm-select");
  const endpointInput = doc.getElementById("ada-endpoint-input");
  const btnMic = doc.getElementById("ada-btn-mic");
  const btnSendNow = doc.getElementById("ada-btn-send-now");
  const btnCancel = doc.getElementById("ada-btn-cancel");
  const btnStop = doc.getElementById("ada-btn-stop");
  const btnClear = doc.getElementById("ada-btn-clear");
  const btnToneMute = doc.getElementById("ada-btn-tone-mute");
  const btnExportTelemetry = doc.getElementById("ada-btn-telemetry");
  const telemetryPre = doc.getElementById("ada-telemetry-pre");
  const transcriptEl = doc.getElementById("ada-transcript");
  const healthBadge = doc.getElementById("ada-badge-health");

  let wasm = options.wasm !== undefined ? options.wasm : null;
  if (!wasm && options.wasm === undefined) {
    try {
      wasm = await loadAdaCaptureWASM(wasmUrl);
    } catch (err) {
      if (statusEl) {
        statusEl.textContent = `WASM capture unavailable: ${err.message}`;
      }
    }
  }

  const turnCards = new Map();
  let client = null;
  const playbackSink =
    options.playbackSink ||
    createBrowserPlaybackSink({
      getAudioContext: () => (client ? client.audioContext : null),
      ...(Object.prototype.hasOwnProperty.call(options, "speechSynthesis")
        ? { speechSynthesis: options.speechSynthesis }
        : {}),
      ...(Object.prototype.hasOwnProperty.call(options, "SpeechSynthesisUtterance")
        ? { SpeechSynthesisUtterance: options.SpeechSynthesisUtterance }
        : {}),
    });

  client = new AdaBrowserClient({
    ...options,
    apiBase: options.apiBase !== undefined ? options.apiBase : (endpointInput ? endpointInput.value : ""),
    wasm,
    playbackSink,
    onStateChange(st) {
      if (statusEl) {
        statusEl.textContent =
          st.status || (st.playbackActive ? "Speaking…" : "Idle — tap Start Microphone to speak");
      }
      if (statusBar) {
        let barState = "idle";
        if (st.status === "Listening — speak now") barState = "listening";
        else if (st.playbackActive) barState = "speaking";
        else if (st.status.startsWith("Starting") || st.status.startsWith("Waiting")) barState = "starting";
        else if (st.status.includes("denied") || st.status.includes("unavailable") || st.status.includes("not start")) barState = "error";
        statusBar.dataset.state = barState;
      }
      if (meterFill) {
        const pct = st.liveMeterActive ? Math.min(100, Math.round(st.lastMeterRms * 400)) : 0;
        meterFill.style.width = `${pct}%`;
      }
      if (micIndicator) {
        micIndicator.classList.toggle("is-live", st.activeMicIndicator);
      }
      if (btnCancel) {
        btnCancel.disabled = !st.cancelUsable;
      }
      if (btnSendNow) {
        btnSendNow.disabled = !st.liveMeterActive;
      }
      if (consentBox) {
        consentBox.hidden = !st.needsConsentNotice;
      }
      if (btnToneMute) {
        btnToneMute.textContent = st.readyToneMuted ? "Ready Tone: Muted" : "Ready Tone: Quiet On";
      }
      if (healthBadge) {
        healthBadge.textContent = st.backendCompatible ? `Backend: ${PROTOCOL_VERSION}` : "Backend: Unverified";
        healthBadge.classList.toggle("is-ok", st.backendCompatible);
      }
      if (typeof options.onStateChange === "function") {
        options.onStateChange(st);
      }
    },
    onTranscript(item) {
      renderTranscriptCard(transcriptEl, turnCards, item);
      if (typeof options.onTranscript === "function") {
        options.onTranscript(item);
      }
    },
  });

  if (endpointInput) {
    endpointInput.addEventListener("change", () => {
      client.apiBase = endpointInput.value.replace(/\/+$/, "");
      client.checkHealth().catch(() => {});
    });
  }
  if (armSelect) {
    armSelect.addEventListener("change", () => client.setArm(armSelect.value));
  }
  if (consentCheckbox) {
    consentCheckbox.addEventListener("change", () => client.setConsented(consentCheckbox.checked));
  }
  if (btnMic) {
    btnMic.addEventListener("click", () => {
      client.startListening().catch((err) => {
        if (statusEl) statusEl.textContent = err.message;
      });
    });
  }
  if (btnSendNow) {
    btnSendNow.addEventListener("click", () => {
      client.sendNow().catch((err) => {
        if (statusEl) statusEl.textContent = err.message;
      });
    });
  }
  if (btnCancel) {
    btnCancel.addEventListener("click", () => client.cancelListening());
  }
  if (btnStop) {
    btnStop.addEventListener("click", () => client.stopTurn("user_stop"));
  }
  if (btnClear) {
    btnClear.addEventListener("click", () => {
      turnCards.clear();
      if (transcriptEl) transcriptEl.innerHTML = "";
      client.clearSession();
    });
  }
  if (btnToneMute) {
    btnToneMute.addEventListener("click", () => {
      const nextMuted = !client.readyToneMuted;
      client.setReadyTone(!nextMuted, nextMuted);
    });
  }
  if (btnExportTelemetry && telemetryPre) {
    btnExportTelemetry.addEventListener("click", () => {
      const scrubbed = client.exportRedactedTelemetry();
      telemetryPre.textContent = JSON.stringify(scrubbed, null, 2);
    });
  }

  for (const swId of ["a1", "d3", "e3", "a4", "b4"]) {
    const el = doc.getElementById(`ada-switch-${swId}`);
    if (el) {
      el.checked = false;
      el.addEventListener("change", () => client.setSwitch(swId, el.checked));
    }
  }

  client.checkHealth().catch(() => {});
  client._emitState();
  return client;
}

if (typeof document !== "undefined") {
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootBrowserHarness);
  } else {
    bootBrowserHarness();
  }
}
