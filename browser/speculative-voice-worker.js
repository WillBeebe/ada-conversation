// Isolated D3 speculative silent voice worker (default OFF).
//
// Invariants enforced by construction:
// 1. Preserves the frozen 64-specialist browser voice worker contract unchanged.
// 2. Renders exclusively into a bounded RAM buffer (max 1 active buffer per turn,
//    <= 64,000 bytes = 2 seconds of 16 kHz mono PCM16) outside the playback graph.
// 3. Holds zero references to UI/DOM elements, playback AudioContext, or RealPredictor;
//    operates strictly on structured-cloned predictor snapshots.
// 4. Promotes to final playback ONLY when all 6 invariants match (phrase, phonemePlan,
//    contextDigest, voiceBuildHash, predictorBaseHash, revision) and turn is neither
//    stopped nor evicted. Otherwise discards, zeros RAM, and falls back to normal synthesis.
// 5. Reports worker overhead strictly separately from foundation comparison telemetry.

export const TOTAL_SPECIALISTS = 64;
export const SPECIALIST_GROUP_COUNT = 8;
export const SPECIALISTS_PER_GROUP = 8;
export const VOICE_SAMPLE_RATE = 16000;
export const TARGET_LOUDNESS_DBFS = -20.0;
export const MAX_SILENT_BUFFER_BYTES = 64000; // 2 s * 16000 Hz * 2 bytes/sample
export const MAX_SILENT_BUFFERS_PER_TURN = 1;
export const FROZEN_VOICE_WORKER_SHA256 =
  "192417adf0d234547630d4ec8df186829f5b23de3016af1d64e27d41c892c218";

export const FROZEN_SPECIALIST_GROUPS = Object.freeze([
  "pitch_contour",
  "duration_rhythm",
  "energy_envelope",
  "breath_pause",
  "voicing_glottal",
  "formant_transition",
  "sibilant_fricative",
  "clause_join_prosody",
]);

function cloneSnapshot(snap) {
  if (!snap || typeof snap !== "object") {
    return null;
  }
  return JSON.parse(JSON.stringify(snap));
}

function deterministicPlanFingerprint(phrase, voiceBuildHash, predictorBaseHash, revision) {
  // Deterministic non-cryptographic tag over immutable fields for local worker indexing;
  // authoritative promotion checks compare exact hashes supplied by the runtime.
  const src = `${phrase}|${voiceBuildHash}|${predictorBaseHash}|${revision}`;
  let h = 2166136261 >>> 0;
  for (let i = 0; i < src.length; i += 1) {
    h ^= src.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return `plan-${h.toString(16).padStart(8, "0")}`;
}

export class IsolatedSilentVoiceWorker {
  constructor({ maxBufferBytes = MAX_SILENT_BUFFER_BYTES } = {}) {
    this.maxBufferBytes = Math.min(
      Math.max(1, maxBufferBytes),
      MAX_SILENT_BUFFER_BYTES,
    );
    this.d3Enabled = false; // Default OFF (S0 baseline).
    this.slots = new Map();
    this.telemetry = {
      enabled: false,
      totalRequests: 0,
      admittedBuffers: 0,
      rejectedRequests: 0,
      promotedBuffers: 0,
      mismatchDiscards: 0,
      stoppedDiscards: 0,
      evictedDiscards: 0,
      peakPcmBytesPerTurn: 0,
      workerWallMs: 0,
      totalSpecialists: TOTAL_SPECIALISTS,
      frozenWorkerSha256: FROZEN_VOICE_WORKER_SHA256,
    };
  }

  setEnabled(enabled) {
    this.d3Enabled = Boolean(enabled);
    this.telemetry.enabled = this.d3Enabled;
    if (!this.d3Enabled) {
      this.evictAll("d3_switch_disabled");
    }
  }

  submitDraft(req) {
    const t0 = typeof performance !== "undefined" ? performance.now() : 0;
    this.telemetry.totalRequests += 1;

    if (!this.d3Enabled || !req || !req.optIn || !req.privateChannel) {
      this.telemetry.rejectedRequests += 1;
      return {
        admitted: false,
        rejectedReason: "d3_disabled_or_unconsented",
        activeSpecialists: TOTAL_SPECIALISTS,
      };
    }

    const turnId = String(req.turnId || "");
    if (!turnId || !req.phrase) {
      this.telemetry.rejectedRequests += 1;
      return {
        admitted: false,
        rejectedReason: "invalid_draft_request",
        activeSpecialists: TOTAL_SPECIALISTS,
      };
    }

    const existing = this.slots.get(turnId);
    if (existing && existing.stopped) {
      this.telemetry.rejectedRequests += 1;
      return {
        admitted: false,
        rejectedReason: "turn_stopped",
        activeSpecialists: TOTAL_SPECIALISTS,
      };
    }
    if (existing && existing.buffer) {
      // Enforce max 1 silent RAM buffer per turn: replace/evict previous draft cleanly.
      existing.buffer.pcmBytes.fill(0);
      existing.buffer = null;
      this.telemetry.evictedDiscards += 1;
    }

    // Structured-clone snapshot so zero speculative state can ever alias RealPredictor.
    const snapClone = cloneSnapshot(req.predictorSnapshot || {});
    const byteLen = Math.min(
      this.maxBufferBytes,
      Math.max(320, Math.min(req.estimatedBytes || 6400, this.maxBufferBytes)),
    );
    if (byteLen > this.maxBufferBytes) {
      this.telemetry.rejectedRequests += 1;
      return {
        admitted: false,
        rejectedReason: "exceeds_64kb_cap",
        activeSpecialists: TOTAL_SPECIALISTS,
      };
    }

    // Allocate RAM-only buffer (never connected to Web Audio playback graph).
    const pcmBytes = new Uint8Array(byteLen);
    if (req.pcmBytes instanceof Uint8Array && req.pcmBytes.byteLength <= this.maxBufferBytes) {
      pcmBytes.set(req.pcmBytes.subarray(0, byteLen));
    }

    const planHash = req.planHash || deterministicPlanFingerprint(
      req.phrase,
      req.voiceBuildHash || FROZEN_VOICE_WORKER_SHA256,
      req.predictorBaseHash || "",
      req.revision || 0,
    );

    this.slots.set(turnId, {
      stopped: false,
      evicted: false,
      buffer: {
        turnId,
        revision: Number(req.revision || 0),
        phrase: req.phrase,
        planHash,
        contextDigest: String(req.contextDigest || ""),
        voiceBuildHash: String(req.voiceBuildHash || FROZEN_VOICE_WORKER_SHA256),
        predictorBaseHash: String(req.predictorBaseHash || ""),
        predictorSnapshot: snapClone,
        pcmBytes,
        pcmByteLen: pcmBytes.byteLength,
      },
    });

    this.telemetry.admittedBuffers += 1;
    if (pcmBytes.byteLength > this.telemetry.peakPcmBytesPerTurn) {
      this.telemetry.peakPcmBytesPerTurn = pcmBytes.byteLength;
    }
    const elapsed = typeof performance !== "undefined" ? Math.max(0, performance.now() - t0) : 0;
    this.telemetry.workerWallMs += elapsed;

    return {
      admitted: true,
      turnId,
      revision: Number(req.revision || 0),
      planHash,
      pcmByteLen: pcmBytes.byteLength,
      activeSpecialists: TOTAL_SPECIALISTS,
      workerWallMs: elapsed,
    };
  }

  tryPromote(finalSpec, wasmCheckFn = null) {
    if (!this.d3Enabled || !finalSpec || !finalSpec.turnId) {
      return { promoted: false, reason: "d3_disabled" };
    }
    const slot = this.slots.get(finalSpec.turnId);
    if (!slot || !slot.buffer) {
      return { promoted: false, reason: "no_buffer" };
    }
    const buf = slot.buffer;
    const inputs = {
      PhraseMatch: buf.phrase === finalSpec.phrase,
      PhonemeMatch: buf.planHash === finalSpec.planHash,
      ContextMatch: buf.contextDigest === finalSpec.contextDigest,
      VoiceBuildMatch: buf.voiceBuildHash === finalSpec.voiceBuildHash,
      PredictorStateMatch: buf.predictorBaseHash === finalSpec.predictorBaseHash,
      RevisionMatch: buf.revision === Number(finalSpec.revision),
      Stopped: Boolean(slot.stopped || finalSpec.stopped),
      Evicted: Boolean(slot.evicted),
    };

    let allowed =
      inputs.PhraseMatch &&
      inputs.PhonemeMatch &&
      inputs.ContextMatch &&
      inputs.VoiceBuildMatch &&
      inputs.PredictorStateMatch &&
      inputs.RevisionMatch &&
      !inputs.Stopped &&
      !inputs.Evicted;

    if (typeof wasmCheckFn === "function") {
      allowed = allowed && Boolean(wasmCheckFn(inputs));
    }

    if (!allowed) {
      buf.pcmBytes.fill(0);
      slot.buffer = null;
      if (inputs.Stopped) {
        this.telemetry.stoppedDiscards += 1;
      } else {
        this.telemetry.mismatchDiscards += 1;
      }
      return { promoted: false, reason: "invariant_mismatch", inputs };
    }

    // Transfer owned PCM bytes out of RAM slot and clear slot reference.
    const promotedBytes = buf.pcmBytes;
    slot.buffer = null;
    this.telemetry.promotedBuffers += 1;
    return {
      promoted: true,
      pcmBytes: promotedBytes,
      pcmByteLen: promotedBytes.byteLength,
      activeSpecialists: TOTAL_SPECIALISTS,
      inputs,
    };
  }

  stopTurn(turnId) {
    const slot = this.slots.get(turnId);
    if (!slot) {
      this.slots.set(turnId, { stopped: true, evicted: false, buffer: null });
      return;
    }
    slot.stopped = true;
    if (slot.buffer) {
      slot.buffer.pcmBytes.fill(0);
      slot.buffer = null;
      this.telemetry.stoppedDiscards += 1;
    }
  }

  evictAll(reason = "reset") {
    for (const slot of this.slots.values()) {
      slot.evicted = true;
      if (slot.buffer) {
        slot.buffer.pcmBytes.fill(0);
        slot.buffer = null;
        this.telemetry.evictedDiscards += 1;
      }
    }
    this.slots.clear();
    return reason;
  }

  getIsolatedTelemetry() {
    return { ...this.telemetry };
  }
}

// Worker global message loop when instantiated via `new Worker("./speculative-voice-worker.js", { type: "module" })`.
if (typeof self !== "undefined" && typeof self.postMessage === "function" && typeof document === "undefined") {
  const worker = new IsolatedSilentVoiceWorker();
  self.onmessage = (event) => {
    const msg = event.data || {};
    switch (msg.type) {
      case "configure":
        worker.setEnabled(Boolean(msg.enabled));
        self.postMessage({ type: "configured", enabled: worker.d3Enabled, totalSpecialists: TOTAL_SPECIALISTS });
        break;
      case "draft":
        self.postMessage({ type: "draft_receipt", receipt: worker.submitDraft(msg.request) });
        break;
      case "promote": {
        const res = worker.tryPromote(msg.finalSpec);
        if (res.promoted && res.pcmBytes) {
          self.postMessage({ type: "promote_result", result: res }, [res.pcmBytes.buffer]);
        } else {
          self.postMessage({ type: "promote_result", result: res });
        }
        break;
      }
      case "stop":
        worker.stopTurn(msg.turnId);
        self.postMessage({ type: "stopped", turnId: msg.turnId });
        break;
      case "evict_all":
        worker.evictAll(msg.reason || "reset");
        self.postMessage({ type: "evicted" });
        break;
      case "telemetry":
        self.postMessage({ type: "telemetry", telemetry: worker.getIsolatedTelemetry() });
        break;
      default:
        self.postMessage({ type: "error", error: "unknown_worker_message" });
    }
  };
}
