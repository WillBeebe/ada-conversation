// Automated deferred-promise lifecycle tests for AdaBrowserClient (browser/chat-client.js).
// Verifies immediate getUserMedia stream ownership, leaked-track cleanup on rejected or
// hanging setup, late permission resolution after Cancel/timeout, and strict turn-epoch
// scoping of startupTimer, permissionTimer, and failure teardown across cancel -> restart.
//
// Runs standalone under Node (`node browser/chat_client_lifecycle_test.mjs`) or against
// the compiled Go WASM runtime when ADA_WASM_PATH and GO_WASM_EXEC_JS are set.

import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";

import {
  AdaBrowserClient,
  bootBrowserHarness,
  createBrowserPlaybackSink,
  renderTranscriptCard,
} from "./chat-client.js";

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function createFakeTrack(id) {
  const track = {
    id,
    kind: "audio",
    readyState: "live",
    enabled: true,
    muted: false,
    stopCalls: 0,
    onended: null,
    onmute: null,
    stop() {
      this.stopCalls += 1;
      this.readyState = "ended";
    },
  };
  return track;
}

function createFakeStream(prefix, count = 2) {
  const tracks = [];
  for (let i = 0; i < count; i += 1) {
    tracks.push(createFakeTrack(`${prefix}-track-${i}`));
  }
  return {
    id: `${prefix}-stream`,
    tracks,
    getTracks() {
      return tracks;
    },
    getAudioTracks() {
      return tracks;
    },
    allStopped() {
      return tracks.every((t) => t.stopCalls >= 1 && t.readyState === "ended");
    },
    anyLive() {
      return tracks.some((t) => t.readyState === "live");
    },
  };
}

async function flushMicrotasks(rounds = 8) {
  for (let i = 0; i < rounds; i += 1) {
    await Promise.resolve();
  }
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// Faithful F2 handshake mock for standalone runs without compiled WASM.
function createMockWasm() {
  let nextId = 1;
  const handshakes = new Map();
  const detectors = new Map();

  return {
    createHandshake(cfgJson) {
      const id = nextId++;
      const cfg = JSON.parse(cfgJson || "{}");
      handshakes.set(id, {
        epoch: 0,
        active: false,
        canceled: false,
        denied: false,
        ready: false,
        confirmedFrames: 0,
        confirmFrames: cfg.confirm_frames || 2,
        activeTracks: new Set(),
      });
      return { ok: true, id };
    },
    handshakeSetReadyTone() {
      return { ok: true };
    },
    handshakeTap(id) {
      const h = handshakes.get(id);
      h.epoch += 1;
      h.active = true;
      h.canceled = false;
      h.denied = false;
      h.ready = false;
      h.confirmedFrames = 0;
      return {
        ok: true,
        snapshot_json: JSON.stringify({ epoch: h.epoch, turn_id: h.epoch, active: true, ready_confirmed: false }),
      };
    },
    handshakePermissionPending() {
      return { ok: true, snapshot_json: JSON.stringify({}) };
    },
    handshakePermissionDenied(id, _nowNs, epoch) {
      const h = handshakes.get(id);
      if (epoch === h.epoch) {
        h.denied = true;
        h.active = false;
        h.ready = false;
        h.activeTracks.clear();
      }
      return { ok: true, snapshot_json: JSON.stringify({ epoch: h.epoch, permission_denied: h.denied }) };
    },
    handshakeTrackAcquired(id, _nowNs, epoch, trackId) {
      const h = handshakes.get(id);
      const stopImmediately = h.canceled || epoch !== h.epoch || !h.active;
      if (!stopImmediately && trackId) {
        h.activeTracks.add(trackId);
      }
      return {
        ok: true,
        result_json: JSON.stringify({
          stop_immediately: stopImmediately,
          snapshot: { epoch: h.epoch, active: h.active, active_track_count: h.activeTracks.size },
        }),
      };
    },
    handshakeFrame(id, _nowNs, epoch, samples, trackLive, trackEnabled, trackUnmuted, contextRunning) {
      const h = handshakes.get(id);
      if (epoch !== h.epoch || !h.active || h.canceled || h.denied) {
        return { ok: true, step_json: JSON.stringify({ accepted: false, became_ready: false, timed_out: false }) };
      }
      let hasNonZero = false;
      for (let i = 0; i < samples.length; i += 1) {
        if (samples[i] !== 0) {
          hasNonZero = true;
          break;
        }
      }
      if (trackLive && trackEnabled && trackUnmuted && contextRunning && hasNonZero) {
        h.confirmedFrames += 1;
      }
      let becameReady = false;
      if (!h.ready && h.confirmedFrames >= h.confirmFrames) {
        h.ready = true;
        becameReady = true;
      }
      return {
        ok: true,
        step_json: JSON.stringify({
          accepted: true,
          became_ready: becameReady,
          play_ready_tone: false,
          timed_out: false,
          snapshot: { epoch: h.epoch, confirmed_frames: h.confirmedFrames, ready_confirmed: h.ready },
        }),
      };
    },
    handshakeLifecycle(id, _nowNs, epoch, ev) {
      const h = handshakes.get(id);
      if (
        epoch !== h.epoch &&
        ev !== "tab_hidden" &&
        ev !== "navigation" &&
        ev !== "route_change" &&
        ev !== "permission_loss" &&
        ev !== "device_error"
      ) {
        return { ok: true, result_json: JSON.stringify({ tracks_released: 0 }) };
      }
      const released = h.activeTracks.size;
      h.activeTracks.clear();
      h.active = false;
      h.ready = false;
      if (ev === "cancel") {
        h.canceled = true;
      }
      return { ok: true, result_json: JSON.stringify({ tracks_released: released }) };
    },
    handshakeSnapshot(id) {
      const h = handshakes.get(id);
      return {
        ok: true,
        snapshot_json: JSON.stringify({
          epoch: h.epoch,
          active: h.active,
          ready_confirmed: h.ready,
          canceled: h.canceled,
          permission_denied: h.denied,
          active_track_count: h.activeTracks.size,
        }),
      };
    },
    createDetector(cfgJson) {
      const id = nextId++;
      const cfg = JSON.parse(cfgJson || "{}");
      detectors.set(id, { cfg, frames: 0, sawVoice: false, silenceFrames: 0, previewed: false, finalized: false });
      return { ok: true, id };
    },
    processDetectorChunk(id, samples) {
      const det = detectors.get(id);
      if (!det || det.finalized) {
        return { ok: true, events_json: "[]" };
      }
      let sumSq = 0;
      for (let i = 0; i < samples.length; i += 1) {
        sumSq += samples[i] * samples[i];
      }
      const rms = Math.sqrt(sumSq / Math.max(1, samples.length));
      det.frames += 1;
      const evs = [];
      if (rms >= 0.015) {
        det.sawVoice = true;
        det.silenceFrames = 0;
      } else if (det.sawVoice) {
        det.silenceFrames += 1;
        const canPreview = Boolean(
          det.cfg.enabled &&
          det.cfg.consented &&
          det.cfg.private_route &&
          det.cfg.backend_compatible &&
          det.cfg.arm &&
          det.cfg.arm !== "S0",
        );
        if (canPreview && !det.previewed && det.silenceFrames >= 15) {
          det.previewed = true;
          evs.push({ kind: "preview", revision: 0, attempt: 1, wav_base64: "UklGRg==", wav_bytes: 4 });
        }
        if (det.silenceFrames >= 28) {
          det.finalized = true;
          evs.push({
            kind: "final",
            revision: 0,
            eligible_revision: det.previewed ? 0 : null,
            wav_base64: "UklGRg==",
            wav_bytes: 4,
          });
        }
      }
      return { ok: true, events_json: JSON.stringify(evs) };
    },
    destroyDetector(id) {
      detectors.delete(id);
      return { ok: true };
    },
    createScheduler() {
      return { ok: true, id: nextId++ };
    },
    unsyncedPresented() {
      return { ok: true, pending_json: "[]" };
    },
    observeFinalPresented(session, turnId, epoch, text, isDraft) {
      if (isDraft) {
        return { ok: false, error: "drafts cannot latch" };
      }
      const matched = typeof text === "string" && text.toLowerCase().includes("what's on your mind");
      return {
        ok: true,
        result_json: JSON.stringify(
          matched
            ? {
                matched: true,
                payload: { version: "ada07/v1", session, id: turnId, epoch, intent: "open_topic" },
              }
            : { matched: false },
        ),
      };
    },
    markPresentedSynced() {
      return { ok: true };
    },
    clearPresentedSession() {
      return { ok: true };
    },
    evaluateBargeIn(reqJson) {
      const req = JSON.parse(reqJson || "{}");
      if (!req.a4_enabled || !req.full_duplex_consent || !req.active_mic_indicator || !req.playback_active) {
        return {
          ok: true,
          decision_json: JSON.stringify({ action: "manual_only", duck_gain: 1.0, stop_playback: false, suppress_ack: false }),
        };
      }
      const thresh = req.echo_guard_threshold > 0 ? req.echo_guard_threshold : 0.035;
      if (req.echo_only || (req.speech_rms || 0) < thresh || (req.confirmed_frames || 0) < 2) {
        return {
          ok: true,
          decision_json: JSON.stringify({ action: "ignore_echo", duck_gain: 1.0, stop_playback: false, suppress_ack: false }),
        };
      }
      return {
        ok: true,
        decision_json: JSON.stringify({ action: "duck_then_stop", duck_gain: 0.15, stop_playback: true, suppress_ack: true }),
      };
    },
  };
}

function createFakeSpeechSynthesis({ autoComplete = true } = {}) {
  const utterances = [];
  let cancelCount = 0;

  class FakeSpeechSynthesisUtterance {
    constructor(text) {
      this.text = String(text || "");
      this.onstart = null;
      this.onend = null;
      this.onerror = null;
      this.started = false;
      this.ended = false;
      this.failed = false;
      this._capturedOnStart = null;
      this._capturedOnEnd = null;
      this._capturedOnError = null;
    }
    start() {
      this.started = true;
      if (typeof this.onstart === "function") {
        this.onstart();
      }
    }
    end() {
      this.ended = true;
      if (typeof this.onend === "function") {
        this.onend();
      }
    }
    fail(error = "audio-hardware") {
      this.failed = true;
      if (typeof this.onerror === "function") {
        this.onerror({ error });
      }
    }
    fireStaleEnd() {
      if (typeof this._capturedOnEnd === "function") {
        this._capturedOnEnd();
      }
    }
  }

  const synth = {
    speak(utt) {
      utt._capturedOnStart = utt.onstart;
      utt._capturedOnEnd = utt.onend;
      utt._capturedOnError = utt.onerror;
      utterances.push(utt);
      const gen = cancelCount;
      if (autoComplete) {
        Promise.resolve()
          .then(() => {
            if (cancelCount !== gen || utt.failed) {
              return;
            }
            utt.start();
          })
          .then(() => {
            if (cancelCount !== gen || utt.failed) {
              return;
            }
            utt.end();
          });
      }
    },
    cancel() {
      cancelCount += 1;
    },
  };

  return {
    synth,
    Utterance: FakeSpeechSynthesisUtterance,
    utterances,
    getCancelCount: () => cancelCount,
  };
}

async function loadOptionalCompiledWasm() {
  const wasmPath = process.env.ADA_WASM_PATH;
  const wasmExecPath = process.env.GO_WASM_EXEC_JS;
  if (!wasmPath || !wasmExecPath) {
    return { wasm: null, mode: "mock" };
  }
  const execCode = fs.readFileSync(wasmExecPath, "utf8");
  vm.runInThisContext(execCode, { filename: wasmExecPath });
  const go = new globalThis.Go();
  const wasmBytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(wasmBytes, go.importObject);
  go.run(instance);
  // Allow Go WASM main() to register globalThis.AdaCaptureWASM.
  for (let i = 0; i < 50 && !globalThis.AdaCaptureWASM; i += 1) {
    await sleep(5);
  }
  assert.ok(globalThis.AdaCaptureWASM, "compiled Go WASM failed to register AdaCaptureWASM");
  return { wasm: globalThis.AdaCaptureWASM, mode: "compiled_wasm" };
}

function makeHarness({
  wasm,
  fetchImpl = null,
  startupTimeoutMs = 3000,
  permissionPromptDelayMs = 250,
  workletCtorThrows = false,
  autoCompletePlayback = true,
  playbackSink = undefined,
  speechSynthesis = undefined,
  SpeechSynthesisUtterance = undefined,
}) {
  const gumQueue = [];
  const resumeQueue = [];
  const addModuleQueue = [];
  const createdWorklets = [];
  const createdAudioSources = [];
  const detectorConfigs = [];
  const fetchCalls = [];
  let audioCtxInstance = null;
  const fakeSpeech =
    speechSynthesis === undefined && playbackSink === undefined
      ? createFakeSpeechSynthesis({ autoComplete: autoCompletePlayback })
      : null;

  const wrappedWasm = new Proxy(wasm, {
    get(target, prop, receiver) {
      if (prop === "createDetector") {
        return (cfgJson) => {
          detectorConfigs.push(JSON.parse(cfgJson || "{}"));
          return target.createDetector(cfgJson);
        };
      }
      return Reflect.get(target, prop, receiver);
    },
  });

  const recordingFetch = async (url, init = {}) => {
    fetchCalls.push({ url: String(url), method: init.method || "GET", body: init.body || null });
    if (fetchImpl) {
      return fetchImpl(url, init);
    }
    return { ok: true, json: async () => ({ status: "ok" }), body: null };
  };

  class FakeAudioWorkletNode {
    constructor(ctx, name, opts) {
      if (workletCtorThrows) {
        throw new Error("AudioWorkletNode construction failed");
      }
      this.ctx = ctx;
      this.name = name;
      this.opts = opts;
      this.disconnected = false;
      this.postedMessages = [];
      this.port = {
        onmessage: null,
        postMessage: (msg) => {
          this.postedMessages.push(msg);
        },
      };
      createdWorklets.push(this);
    }
    disconnect() {
      this.disconnected = true;
    }
    emitFrame(samples) {
      if (this.port.onmessage) {
        this.port.onmessage({
          data: {
            type: "frame",
            processor: "audio_worklet",
            epoch: this.opts.processorOptions.epoch,
            turnId: this.opts.processorOptions.turnId,
            frameIndex: 0,
            sampleRate: 48000,
            rms: 0.25,
            allZero: false,
            samples,
          },
        });
      }
    }
  }

  class FakeAudioContext {
    constructor() {
      this.state = "suspended";
      this.sampleRate = 48000;
      this.destination = {};
      this.audioWorklet = {
        addModule: () => {
          const item = addModuleQueue.shift();
          if (!item) {
            return Promise.resolve();
          }
          return item.promise;
        },
      };
      audioCtxInstance = this;
    }
    resume() {
      const item = resumeQueue.shift();
      if (!item) {
        this.state = "running";
        return Promise.resolve();
      }
      return item.promise.then((val) => {
        this.state = "running";
        return val;
      });
    }
    createMediaStreamSource(stream) {
      return {
        stream,
        connected: [],
        disconnected: false,
        connect(node) {
          this.connected.push(node);
        },
        disconnect() {
          this.disconnected = true;
        },
      };
    }
    createBuffer(channels, length, sampleRate) {
      const data = new Float32Array(length);
      return {
        numberOfChannels: channels,
        length,
        sampleRate,
        getChannelData() {
          return data;
        },
      };
    }
    createBufferSource() {
      const src = {
        buffer: null,
        connected: [],
        started: false,
        stopped: false,
        disconnected: false,
        onended: null,
        _capturedOnEnded: null,
        connect(dest) {
          this.connected.push(dest);
        },
        start() {
          this.started = true;
          this._capturedOnEnded = this.onended;
          if (autoCompletePlayback) {
            Promise.resolve().then(() => {
              if (!this.stopped && typeof this.onended === "function") {
                this.onended();
              }
            });
          }
        },
        stop() {
          this.stopped = true;
        },
        disconnect() {
          this.disconnected = true;
        },
        finish() {
          if (typeof this.onended === "function") {
            this.onended();
          }
        },
        fireStaleEnded() {
          if (typeof this._capturedOnEnded === "function") {
            this._capturedOnEnded();
          }
        },
      };
      createdAudioSources.push(src);
      return src;
    }
  }

  const navigatorImpl = {
    mediaDevices: {
      getUserMedia: () => {
        const item = gumQueue.shift();
        if (!item) {
          return Promise.resolve(createFakeStream("default"));
        }
        return item.promise;
      },
    },
  };

  const clientOpts = {
    wasm: wrappedWasm,
    fetchImpl: recordingFetch,
    startupTimeoutMs,
    permissionPromptDelayMs,
    navigatorImpl,
    audioContextClass: FakeAudioContext,
    audioWorkletNodeClass: FakeAudioWorkletNode,
  };
  if (playbackSink !== undefined) {
    clientOpts.playbackSink = playbackSink;
  } else if (fakeSpeech) {
    clientOpts.speechSynthesis = fakeSpeech.synth;
    clientOpts.SpeechSynthesisUtterance = fakeSpeech.Utterance;
  } else {
    clientOpts.speechSynthesis = speechSynthesis;
    clientOpts.SpeechSynthesisUtterance = SpeechSynthesisUtterance || null;
  }

  const client = new AdaBrowserClient(clientOpts);

  return {
    client,
    gumQueue,
    resumeQueue,
    addModuleQueue,
    createdWorklets,
    createdAudioSources,
    fakeSpeech,
    detectorConfigs,
    fetchCalls,
    getAudioContext: () => audioCtxInstance,
  };
}

function driveSpeechAndPauseFrames(workletNode, sampleRate = 48000) {
  const frameSamples = Math.round((sampleRate * 20) / 1000);
  // 20 frames (400 ms) of voiced 440 Hz tone + 35 frames (700 ms) of silence.
  for (let f = 0; f < 20; f += 1) {
    const pcm = new Float32Array(frameSamples);
    const base = f * frameSamples;
    for (let i = 0; i < frameSamples; i += 1) {
      pcm[i] = 0.25 * Math.sin((2 * Math.PI * 440 * (base + i)) / sampleRate);
    }
    workletNode.emitFrame(pcm);
  }
  const silence = new Float32Array(frameSamples);
  for (let f = 0; f < 35; f += 1) {
    workletNode.emitFrame(silence);
  }
}

function makeNDJSONStream(events) {
  const encoder = new TextEncoder();
  const payload = events.map((ev) => `${JSON.stringify(ev)}\n`).join("");
  return new ReadableStream({
    start(controller) {
      if (payload.length > 0) {
        controller.enqueue(encoder.encode(payload));
      }
      controller.close();
    },
  });
}

function driveResumedSpeechFrames(workletNode, sampleRate = 48000) {
  const frameSamples = Math.round((sampleRate * 20) / 1000);
  const pushTone = (freqHz, count, offsetFrames) => {
    for (let f = 0; f < count; f += 1) {
      const pcm = new Float32Array(frameSamples);
      const base = (offsetFrames + f) * frameSamples;
      for (let i = 0; i < frameSamples; i += 1) {
        pcm[i] = 0.25 * Math.sin((2 * Math.PI * freqHz * (base + i)) / sampleRate);
      }
      workletNode.emitFrame(pcm);
    }
  };
  const silence = new Float32Array(frameSamples);
  const pushSilence = (count) => {
    for (let f = 0; f < count; f += 1) {
      workletNode.emitFrame(silence);
    }
  };
  pushTone(440, 20, 0);   // 400 ms speech
  pushSilence(21);         // 420 ms pause (>300ms -> preview 0)
  pushTone(660, 20, 41);  // 400 ms resumed speech (-> revoke 0)
  pushSilence(35);         // 700 ms pause (-> preview 1 + final)
}

async function runCompleteSpeechTurn(h) {
  const startIdx = h.createdWorklets.length;
  await h.client.startListening();
  assert.equal(h.createdWorklets.length, startIdx + 1, "turn must create worklet node");
  driveSpeechAndPauseFrames(h.createdWorklets[startIdx]);
  await flushMicrotasks(24);
}

function assertNoUnhandledRejections(fn) {
  return async () => {
    const unhandled = [];
    const onUnhandled = (reason) => unhandled.push(reason);
    process.on("unhandledRejection", onUnhandled);
    try {
      await fn();
      await flushMicrotasks(12);
      assert.equal(unhandled.length, 0, `unexpected unhandled promise rejections: ${unhandled.join(", ")}`);
    } finally {
      process.off("unhandledRejection", onUnhandled);
    }
  };
}

async function runSuite() {
  const { wasm: compiledWasm, mode } = await loadOptionalCompiledWasm();
  const makeWasm = () => compiledWasm || createMockWasm();

  const tests = [
    [
      "resume_rejects_before_gum_resolves_stops_late_stream",
      assertNoUnhandledRejections(async () => {
        const h = makeHarness({ wasm: makeWasm() });
        const resumeDef = createDeferred();
        const gumDef = createDeferred();
        const modDef = createDeferred();
        h.resumeQueue.push(resumeDef);
        h.gumQueue.push(gumDef);
        h.addModuleQueue.push(modDef);

        const startP = h.client.startListening();
        assert.equal(h.client.status, "Starting microphone…");

        // Reject resume() BEFORE getUserMedia resolves.
        resumeDef.reject(new Error("AudioContext resume failed"));
        await startP;
        assert.equal(h.client.status, "Microphone unavailable");
        assert.equal(h.client.mediaStream, null);
        assert.equal(h.client.activeMicIndicator, false);

        // Now getUserMedia resolves late — every track MUST be stopped immediately.
        const lateStream = createFakeStream("late-after-resume-reject");
        gumDef.resolve(lateStream);
        modDef.resolve();
        await flushMicrotasks();

        assert.equal(lateStream.allStopped(), true, "late stream tracks must all be stopped immediately");
        assert.equal(lateStream.anyLive(), false);
        assert.equal(h.client.mediaStream, null);
        assert.equal(h.client.activeMicIndicator, false);
        assert.equal(h.createdWorklets.length, 0);
      }),
    ],

    [
      "addModule_rejects_before_gum_resolves_stops_late_stream",
      assertNoUnhandledRejections(async () => {
        const h = makeHarness({ wasm: makeWasm() });
        const resumeDef = createDeferred();
        const gumDef = createDeferred();
        const modDef = createDeferred();
        h.resumeQueue.push(resumeDef);
        h.gumQueue.push(gumDef);
        h.addModuleQueue.push(modDef);

        const startP = h.client.startListening();

        // Reject addModule() BEFORE getUserMedia resolves.
        modDef.reject(new Error("worklet module load error"));
        await startP;
        assert.equal(h.client.status, "Microphone unavailable");
        assert.equal(h.client.mediaStream, null);

        // Late getUserMedia resolution MUST stop all tracks immediately.
        const lateStream = createFakeStream("late-after-addModule-reject");
        gumDef.resolve(lateStream);
        resumeDef.resolve();
        await flushMicrotasks();

        assert.equal(lateStream.allStopped(), true, "late stream tracks must be stopped when addModule rejected first");
        assert.equal(h.client.mediaStream, null);
        assert.equal(h.createdWorklets.length, 0);
      }),
    ],

    [
      "addModule_rejects_after_gum_resolves_stops_acquired_stream",
      assertNoUnhandledRejections(async () => {
        const h = makeHarness({ wasm: makeWasm() });
        const resumeDef = createDeferred();
        const gumDef = createDeferred();
        const modDef = createDeferred();
        h.resumeQueue.push(resumeDef);
        h.gumQueue.push(gumDef);
        h.addModuleQueue.push(modDef);

        const startP = h.client.startListening();

        // getUserMedia resolves FIRST while resume/addModule are still pending.
        const stream = createFakeStream("owned-before-addModule-reject");
        gumDef.resolve(stream);
        await flushMicrotasks();

        // Ownership MUST be registered immediately without waiting for Promise.all.
        assert.equal(h.client.mediaStream, stream, "stream ownership must register immediately on getUserMedia resolution");
        assert.equal(stream.anyLive(), true);

        // Now addModule rejects — acquired stream MUST be stopped immediately.
        modDef.reject(new Error("addModule rejected after permission"));
        await startP;

        assert.equal(stream.allStopped(), true, "acquired stream must be stopped when addModule rejects");
        assert.equal(h.client.mediaStream, null);
        assert.equal(h.client.activeMicIndicator, false);
        assert.equal(h.client.status, "Microphone unavailable");
        resumeDef.resolve();
        await flushMicrotasks();
      }),
    ],

    [
      "resume_rejects_after_gum_resolves_stops_acquired_stream",
      assertNoUnhandledRejections(async () => {
        const h = makeHarness({ wasm: makeWasm() });
        const resumeDef = createDeferred();
        const gumDef = createDeferred();
        const modDef = createDeferred();
        h.resumeQueue.push(resumeDef);
        h.gumQueue.push(gumDef);
        h.addModuleQueue.push(modDef);

        const startP = h.client.startListening();
        const stream = createFakeStream("owned-before-resume-reject");
        gumDef.resolve(stream);
        await flushMicrotasks();
        assert.equal(h.client.mediaStream, stream);

        resumeDef.reject(new Error("resume rejected after permission"));
        await startP;

        assert.equal(stream.allStopped(), true, "acquired stream must be stopped when resume rejects");
        assert.equal(h.client.mediaStream, null);
        assert.equal(h.client.status, "Microphone unavailable");
        modDef.resolve();
        await flushMicrotasks();
      }),
    ],

    [
      "hanging_addModule_and_resume_cancel_stops_acquired_stream_immediately",
      assertNoUnhandledRejections(async () => {
        const h = makeHarness({ wasm: makeWasm() });
        const hangingResume = createDeferred();
        const gumDef = createDeferred();
        const hangingMod = createDeferred();
        h.resumeQueue.push(hangingResume);
        h.gumQueue.push(gumDef);
        h.addModuleQueue.push(hangingMod);

        const startP = h.client.startListening();

        // getUserMedia resolves while resume & addModule hang indefinitely.
        const stream = createFakeStream("owned-during-hang");
        gumDef.resolve(stream);
        await flushMicrotasks();

        assert.equal(h.client.mediaStream, stream, "stream must be registered immediately even while resume/addModule hang");
        assert.equal(stream.anyLive(), true);

        // User taps Cancel while Promise.all is still blocked on hanging setup.
        h.client.cancelListening();
        assert.equal(stream.allStopped(), true, "Cancel must immediately stop acquired stream even when setup hangs");
        assert.equal(h.client.mediaStream, null);
        assert.equal(h.client.activeMicIndicator, false);
        assert.equal(h.client.status, "Canceled");

        // Even if the hanging promises later settle, zero graph wiring or state corruption occurs.
        hangingResume.resolve();
        hangingMod.resolve();
        await startP;
        assert.equal(h.client.status, "Canceled");
        assert.equal(h.client.mediaStream, null);
        assert.equal(h.createdWorklets.length, 0);
      }),
    ],

    [
      "hanging_setup_startup_timeout_stops_acquired_stream",
      assertNoUnhandledRejections(async () => {
        const h = makeHarness({ wasm: makeWasm(), startupTimeoutMs: 45, permissionPromptDelayMs: 15 });
        const hangingResume = createDeferred();
        const gumDef = createDeferred();
        const hangingMod = createDeferred();
        h.resumeQueue.push(hangingResume);
        h.gumQueue.push(gumDef);
        h.addModuleQueue.push(hangingMod);

        const startP = h.client.startListening();
        const stream = createFakeStream("owned-during-timeout");
        gumDef.resolve(stream);
        await flushMicrotasks();
        assert.equal(h.client.mediaStream, stream);

        // Wait for startupTimer to fire while resume/addModule stay hung.
        await sleep(80);
        assert.equal(stream.allStopped(), true, "startup timeout must stop acquired stream while setup hangs");
        assert.equal(h.client.mediaStream, null);
        assert.equal(h.client.status, "Microphone did not start in time — tap to retry");

        // Late rejection after timeout must be a harmless no-op.
        hangingResume.reject(new Error("late resume failure after timeout"));
        hangingMod.resolve();
        await startP;
        assert.equal(h.client.status, "Microphone did not start in time — tap to retry");
        assert.equal(h.client.mediaStream, null);
      }),
    ],

    [
      "late_permission_after_cancel_and_timeout_stops_tracks",
      assertNoUnhandledRejections(async () => {
        // Subcase A: Cancel before getUserMedia resolves.
        const h1 = makeHarness({ wasm: makeWasm() });
        const gum1 = createDeferred();
        h1.gumQueue.push(gum1);
        const p1 = h1.client.startListening();
        h1.client.cancelListening();
        assert.equal(h1.client.status, "Canceled");

        const late1 = createFakeStream("late-after-cancel");
        gum1.resolve(late1);
        await p1;
        assert.equal(late1.allStopped(), true, "late permission after Cancel must stop all tracks immediately");
        assert.equal(h1.client.mediaStream, null);
        assert.equal(h1.client.status, "Canceled");
        assert.equal(h1.createdWorklets.length, 0);

        // Subcase B: Startup timeout before getUserMedia resolves.
        const h2 = makeHarness({ wasm: makeWasm(), startupTimeoutMs: 40, permissionPromptDelayMs: 10 });
        const gum2 = createDeferred();
        h2.gumQueue.push(gum2);
        const p2 = h2.client.startListening();
        await sleep(75);
        assert.equal(h2.client.status, "Microphone did not start in time — tap to retry");

        const late2 = createFakeStream("late-after-timeout");
        gum2.resolve(late2);
        await p2;
        assert.equal(late2.allStopped(), true, "late permission after timeout must stop all tracks immediately");
        assert.equal(h2.client.mediaStream, null);
        assert.equal(h2.client.status, "Microphone did not start in time — tap to retry");
      }),
    ],

    [
      "cancel_then_restart_stale_rejection_does_not_clear_new_turn_timer_or_teardown",
      assertNoUnhandledRejections(async () => {
        const h = makeHarness({ wasm: makeWasm(), startupTimeoutMs: 120, permissionPromptDelayMs: 40 });
        const resume1 = createDeferred();
        const gum1 = createDeferred();
        const mod1 = createDeferred();
        const resume2 = createDeferred();
        const gum2 = createDeferred();
        const mod2 = createDeferred();
        h.resumeQueue.push(resume1, resume2);
        h.gumQueue.push(gum1, gum2);
        h.addModuleQueue.push(mod1, mod2);

        // Turn 1 starts, then user cancels and immediately restarts Turn 2.
        const p1 = h.client.startListening();
        const epoch1 = h.client._activeCaptureEpoch;
        h.client.cancelListening();

        const p2 = h.client.startListening();
        const epoch2 = h.client._activeCaptureEpoch;
        assert.notEqual(epoch2, epoch1, "restart must advance capture epoch");
        const turn2Timer = h.client.startupTimer;
        assert.ok(turn2Timer, "turn 2 must arm its own startupTimer");

        // Stale Turn 1 rejections arrive while Turn 2 is still starting.
        const deniedErr = new Error("NotAllowedError from stale turn 1");
        deniedErr.name = "NotAllowedError";
        gum1.reject(deniedErr);
        resume1.reject(new Error("stale resume1 failure"));
        mod1.reject(new Error("stale mod1 failure"));
        await p1;
        await flushMicrotasks();

        // Turn 2 MUST remain completely intact (timer, epoch, status, WASM handshake).
        assert.equal(h.client._activeCaptureEpoch, epoch2, "stale rejection must not alter active epoch");
        assert.equal(h.client.startupTimer, turn2Timer, "stale rejection must NOT clear turn 2 startupTimer");
        assert.equal(h.client.status, "Starting microphone…", "stale rejection must NOT overwrite turn 2 status");

        // Now Turn 2 completes setup and receives 2 confirmed non-zero 20ms frames -> Listening!
        const stream2 = createFakeStream("turn2-active");
        gum2.resolve(stream2);
        resume2.resolve();
        mod2.resolve();
        await p2;

        assert.equal(h.client.mediaStream, stream2);
        assert.equal(stream2.anyLive(), true);
        assert.equal(h.createdWorklets.length, 1);

        const nonZeroFrame = new Float32Array(960);
        nonZeroFrame.fill(0.2);
        h.createdWorklets[0].emitFrame(nonZeroFrame);
        assert.equal(h.client.status, "Starting microphone…", "single frame must not confirm Listening prematurely");
        h.createdWorklets[0].emitFrame(nonZeroFrame);
        assert.equal(h.client.status, "Listening — speak now", "turn 2 must reach Listening cleanly");
        assert.equal(h.client.liveMeterActive, true);

        // Cleanly stop Turn 2 so no lingering turnLimitTimer keeps Node alive.
        h.client.cancelListening();
        assert.equal(stream2.allStopped(), true);
      }),
    ],

    [
      "cancel_then_restart_turn2_startup_timer_still_fires_after_turn1_stale_rejection",
      assertNoUnhandledRejections(async () => {
        const h = makeHarness({ wasm: makeWasm(), startupTimeoutMs: 65, permissionPromptDelayMs: 20 });
        const resume1 = createDeferred();
        const gum1 = createDeferred();
        const mod1 = createDeferred();
        const hangingResume2 = createDeferred();
        const gum2 = createDeferred();
        const hangingMod2 = createDeferred();
        h.resumeQueue.push(resume1, hangingResume2);
        h.gumQueue.push(gum1, gum2);
        h.addModuleQueue.push(mod1, hangingMod2);

        const p1 = h.client.startListening();
        h.client.cancelListening();

        const p2 = h.client.startListening();
        const stream2 = createFakeStream("turn2-timeout-victim");
        gum2.resolve(stream2);
        await flushMicrotasks();
        assert.equal(h.client.mediaStream, stream2);

        // Fire Turn 1 stale rejections immediately; Turn 2's startupTimer MUST remain armed!
        gum1.reject(new Error("stale turn1 gum rejection"));
        resume1.reject(new Error("stale turn1 resume rejection"));
        mod1.reject(new Error("stale turn1 mod rejection"));
        await p1;
        await flushMicrotasks();

        assert.equal(h.client.mediaStream, stream2, "turn 2 stream must stay live before turn 2 timeout");
        assert.equal(stream2.anyLive(), true);
        assert.ok(h.client.startupTimer, "turn 2 startupTimer must still be armed after turn 1 stale rejection");

        // Wait for Turn 2's own startupTimer to fire — proves it was NOT cleared by Turn 1!
        await sleep(95);
        assert.equal(stream2.allStopped(), true, "turn 2 startupTimer must fire and stop stream2");
        assert.equal(h.client.mediaStream, null);
        assert.equal(h.client.status, "Microphone did not start in time — tap to retry");

        hangingResume2.resolve();
        hangingMod2.resolve();
        await p2;
      }),
    ],

    [
      "cancel_then_restart_late_turn1_stream_stopped_without_touching_turn2_stream",
      assertNoUnhandledRejections(async () => {
        const h = makeHarness({ wasm: makeWasm() });
        const gum1 = createDeferred();
        const gum2 = createDeferred();
        h.gumQueue.push(gum1, gum2);

        const p1 = h.client.startListening();
        h.client.cancelListening();

        const p2 = h.client.startListening();
        const stream2 = createFakeStream("turn2-owner");
        gum2.resolve(stream2);
        await p2;
        assert.equal(h.client.mediaStream, stream2);
        assert.equal(stream2.anyLive(), true);

        // Late Turn 1 getUserMedia resolves while Turn 2 owns stream2.
        const lateStream1 = createFakeStream("turn1-late-stream");
        gum1.resolve(lateStream1);
        await p1;
        await flushMicrotasks();

        assert.equal(lateStream1.allStopped(), true, "late Turn 1 stream must be stopped immediately");
        assert.equal(h.client.mediaStream, stream2, "Turn 2 stream must remain owned");
        assert.equal(stream2.anyLive(), true, "Turn 2 stream must remain live");

        // Even if a stale track1.onended fires, Turn 2 must remain unaffected.
        if (typeof lateStream1.tracks[0].onended === "function") {
          lateStream1.tracks[0].onended();
        }
        assert.equal(h.client.mediaStream, stream2);
        assert.equal(stream2.anyLive(), true);

        h.client.cancelListening();
        assert.equal(stream2.allStopped(), true);
      }),
    ],

    [
      "cancel_then_restart_after_turn1_stream_owned_then_turn1_resume_rejects",
      assertNoUnhandledRejections(async () => {
        const h = makeHarness({ wasm: makeWasm(), startupTimeoutMs: 120, permissionPromptDelayMs: 40 });
        const resume1 = createDeferred();
        const gum1 = createDeferred();
        const mod1 = createDeferred();
        const resume2 = createDeferred();
        const gum2 = createDeferred();
        const mod2 = createDeferred();
        h.resumeQueue.push(resume1, resume2);
        h.gumQueue.push(gum1, gum2);
        h.addModuleQueue.push(mod1, mod2);

        const p1 = h.client.startListening();
        const stream1 = createFakeStream("turn1-owned-before-cancel");
        gum1.resolve(stream1);
        await flushMicrotasks();
        assert.equal(h.client.mediaStream, stream1);

        // Cancel Turn 1 while resume1/mod1 hang, then immediately start Turn 2.
        h.client.cancelListening();
        assert.equal(stream1.allStopped(), true);

        const p2 = h.client.startListening();
        const turn2Timer = h.client.startupTimer;
        const stream2 = createFakeStream("turn2-survives-turn1-reject");
        gum2.resolve(stream2);
        await flushMicrotasks();
        assert.equal(h.client.mediaStream, stream2);

        // Now Turn 1's hanging resume1 & mod1 reject.
        resume1.reject(new Error("late turn1 resume reject"));
        mod1.reject(new Error("late turn1 mod reject"));
        await p1;
        await flushMicrotasks();

        // Turn 2 must remain completely undisturbed.
        assert.equal(h.client.mediaStream, stream2);
        assert.equal(stream2.anyLive(), true);
        assert.equal(h.client.startupTimer, turn2Timer);
        assert.equal(h.client.status, "Starting microphone…");

        resume2.resolve();
        mod2.resolve();
        await p2;
        assert.equal(h.client.mediaStream, stream2);
        assert.equal(stream2.anyLive(), true);

        h.client.cancelListening();
        assert.equal(stream2.allStopped(), true);
      }),
    ],

    [
      "second_startListening_supersedes_inflight_turn_and_stops_old_stream",
      assertNoUnhandledRejections(async () => {
        const h = makeHarness({ wasm: makeWasm() });
        const resume1 = createDeferred();
        const gum1 = createDeferred();
        const resume2 = createDeferred();
        const gum2 = createDeferred();
        h.resumeQueue.push(resume1, resume2);
        h.gumQueue.push(gum1, gum2);

        const p1 = h.client.startListening();
        const stream1 = createFakeStream("superseded-turn1");
        gum1.resolve(stream1);
        await flushMicrotasks();
        assert.equal(h.client.mediaStream, stream1);

        // Start Turn 2 directly without explicit Cancel: Turn 1 must be fenced & stopped.
        const p2 = h.client.startListening();
        assert.equal(stream1.allStopped(), true, "superseded turn 1 stream must be stopped immediately");

        const stream2 = createFakeStream("superseding-turn2");
        gum2.resolve(stream2);
        resume2.resolve();
        await p2;

        resume1.reject(new Error("stale superseded turn1 failure"));
        await p1;
        await flushMicrotasks();

        assert.equal(h.client.mediaStream, stream2);
        assert.equal(stream2.anyLive(), true);

        h.client.cancelListening();
        assert.equal(stream2.allStopped(), true);
      }),
    ],

    [
      "worklet_node_ctor_error_after_setup_stops_owned_stream",
      assertNoUnhandledRejections(async () => {
        const h = makeHarness({ wasm: makeWasm(), workletCtorThrows: true });
        const stream = createFakeStream("graph-error-stream");
        const gumDef = createDeferred();
        h.gumQueue.push(gumDef);

        const startP = h.client.startListening();
        gumDef.resolve(stream);

        await assert.rejects(startP, /AudioWorkletNode construction failed/);
        assert.equal(stream.allStopped(), true, "graph wiring failure must stop owned stream");
        assert.equal(h.client.mediaStream, null);
        assert.equal(h.client.status, "Microphone unavailable");
      }),
    ],

    [
      "privacy_gate_default_unverified_blocks_preview_and_private_health_enables_preview",
      assertNoUnhandledRejections(async () => {
        let nextHealth = { ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "qwen3-1.7b" }) };
        const h = makeHarness({
          wasm: makeWasm(),
          fetchImpl: async (url) => {
            if (String(url).endsWith("/health")) {
              return nextHealth;
            }
            return { ok: true, json: async () => ({ status: "ok" }), body: null };
          },
        });
        h.client.setArm("P300");
        h.client.setConsented(true);

        // Before /health, client MUST fail closed (empty model, incompatible, zero /preview POSTs).
        assert.equal(h.client.model, "");
        assert.equal(h.client.backendCompatible, false);
        assert.equal(h.client.isPrivateRoute(), false);
        assert.equal(h.client.canSpeculate(), false);

        await runCompleteSpeechTurn(h);
        assert.equal(h.detectorConfigs[0].private_route, false);
        assert.equal(h.detectorConfigs[0].enabled, false);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/preview")).length, 0);

        // Positive control: explicit private /health enables speculation and sends /preview.
        await h.client.checkHealth();
        assert.equal(h.client.backendCompatible, true);
        assert.equal(h.client.model, "qwen3-1.7b");
        assert.equal(h.client.isPrivateRoute(), true);
        assert.equal(h.client.canSpeculate(), true);

        await runCompleteSpeechTurn(h);
        assert.equal(h.detectorConfigs[1].private_route, true);
        assert.equal(h.detectorConfigs[1].enabled, true);
        const previews = h.fetchCalls.filter((c) => c.url.endsWith("/preview"));
        assert.equal(previews.length, 1, "private health + P300 + consent must emit exactly 1 /preview POST");
        assert.equal(JSON.parse(previews[0].body).model, "qwen3-1.7b");
      }),
    ],

    [
      "privacy_gate_remote_health_after_prior_private_success_zero_preview_posts",
      assertNoUnhandledRejections(async () => {
        const healthResponses = [
          { ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "local" }) },
          { ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "remote" }) },
        ];
        const h = makeHarness({
          wasm: makeWasm(),
          fetchImpl: async (url) => {
            if (String(url).endsWith("/health")) {
              return healthResponses.shift();
            }
            return { ok: true, json: async () => ({ status: "ok" }), body: null };
          },
        });
        h.client.setArm("P300");
        h.client.setConsented(true);

        // 1. Prior private health succeeds.
        await h.client.checkHealth();
        assert.equal(h.client.model, "local");
        assert.equal(h.client.canSpeculate(), true);

        // 2. Subsequent /health reports non-private model "remote" — MUST NOT retain "local"!
        await h.client.checkHealth();
        assert.equal(h.client.model, "remote");
        assert.equal(h.client.isPrivateRoute(), false);
        assert.equal(h.client.canSpeculate(), false);

        await runCompleteSpeechTurn(h);
        assert.equal(h.detectorConfigs[0].private_route, false);
        assert.equal(h.detectorConfigs[0].enabled, false);
        // Direct _sendPreview defense-in-depth check must also send zero POSTs.
        await h.client._sendPreview({ revision: 0, wav_base64: "UklGRg==" });
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/preview")).length, 0, "remote health must produce zero /preview POSTs");
      }),
    ],

    [
      "privacy_gate_missing_model_health_after_prior_private_success_zero_preview_posts",
      assertNoUnhandledRejections(async () => {
        const healthResponses = [
          { ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "qwen3-1.7b" }) },
          { ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1" }) },
        ];
        const h = makeHarness({
          wasm: makeWasm(),
          fetchImpl: async (url) => {
            if (String(url).endsWith("/health")) {
              return healthResponses.shift();
            }
            return { ok: true, json: async () => ({ status: "ok" }), body: null };
          },
        });
        h.client.setArm("P300");
        h.client.setConsented(true);

        await h.client.checkHealth();
        assert.equal(h.client.canSpeculate(), true);

        // Missing model field in /health MUST clear prior private model and fail closed.
        await h.client.checkHealth();
        assert.equal(h.client.model, "");
        assert.equal(h.client.isPrivateRoute(), false);
        assert.equal(h.client.canSpeculate(), false);

        await runCompleteSpeechTurn(h);
        assert.equal(h.detectorConfigs[0].private_route, false);
        assert.equal(h.detectorConfigs[0].enabled, false);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/preview")).length, 0, "missing model health must produce zero /preview POSTs");
      }),
    ],

    [
      "privacy_gate_failed_http_and_network_health_after_prior_private_success_zero_preview_posts",
      assertNoUnhandledRejections(async () => {
        const healthHandlers = [
          async () => ({ ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "private" }) }),
          async () => ({ ok: false, status: 503, json: async () => ({ status: "error" }) }),
          async () => ({ ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "local" }) }),
          async () => {
            throw new Error("ECONNREFUSED");
          },
        ];
        const h = makeHarness({
          wasm: makeWasm(),
          fetchImpl: async (url) => {
            if (String(url).endsWith("/health")) {
              return healthHandlers.shift()();
            }
            return { ok: true, json: async () => ({ status: "ok" }), body: null };
          },
        });
        h.client.setArm("P300");
        h.client.setConsented(true);

        // Subcase A: HTTP 503 after prior private success.
        await h.client.checkHealth();
        assert.equal(h.client.canSpeculate(), true);
        const res503 = await h.client.checkHealth();
        assert.equal(res503, null);
        assert.equal(h.client.backendCompatible, false);
        assert.equal(h.client.model, "");
        assert.equal(h.client.canSpeculate(), false);
        await runCompleteSpeechTurn(h);
        assert.equal(h.detectorConfigs[0].private_route, false);
        assert.equal(h.detectorConfigs[0].enabled, false);

        // Subcase B: Network rejection after prior private success.
        await h.client.checkHealth();
        assert.equal(h.client.canSpeculate(), true);
        const resNetErr = await h.client.checkHealth();
        assert.equal(resNetErr, null);
        assert.equal(h.client.backendCompatible, false);
        assert.equal(h.client.model, "");
        assert.equal(h.client.canSpeculate(), false);
        await runCompleteSpeechTurn(h);
        assert.equal(h.detectorConfigs[1].private_route, false);
        assert.equal(h.detectorConfigs[1].enabled, false);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/preview")).length, 0, "failed health must produce zero /preview POSTs");
      }),
    ],

    [
      "privacy_gate_resets_before_fetch_and_ignores_stale_private_health_response",
      assertNoUnhandledRejections(async () => {
        const healthDeferred1 = createDeferred();
        const healthDeferred2 = createDeferred();
        let healthCall = 0;
        const h = makeHarness({
          wasm: makeWasm(),
          fetchImpl: async (url) => {
            if (String(url).endsWith("/health")) {
              healthCall += 1;
              if (healthCall === 1) {
                return { ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "local" }) };
              }
              if (healthCall === 2) {
                return healthDeferred1.promise;
              }
              return healthDeferred2.promise;
            }
            return { ok: true, json: async () => ({ status: "ok" }), body: null };
          },
        });
        h.client.setArm("P300");
        h.client.setConsented(true);

        // Initial private health succeeds.
        await h.client.checkHealth();
        assert.equal(h.client.canSpeculate(), true);

        // Start checkHealth #2 (pending) — MUST fail closed IMMEDIATELY before fetch resolves!
        const pOld = h.client.checkHealth();
        assert.equal(h.client.backendCompatible, false, "checkHealth must reset backendCompatible before fetch");
        assert.equal(h.client.model, "", "checkHealth must reset model before fetch");
        assert.equal(h.client.canSpeculate(), false, "canSpeculate must be false while health re-check is in flight");

        // Start checkHealth #3 returning remote model and settle #3 first.
        const pNew = h.client.checkHealth();
        healthDeferred2.resolve({
          ok: true,
          json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "remote" }),
        });
        await pNew;
        assert.equal(h.client.model, "remote");
        assert.equal(h.client.canSpeculate(), false);

        // Now stale checkHealth #2 resolves late with model:"local" — MUST be ignored!
        healthDeferred1.resolve({
          ok: true,
          json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "local" }),
        });
        await pOld;
        assert.equal(h.client.model, "remote", "stale private health must never overwrite newer remote health");
        assert.equal(h.client.canSpeculate(), false);

        await runCompleteSpeechTurn(h);
        assert.equal(h.detectorConfigs[0].private_route, false);
        assert.equal(h.detectorConfigs[0].enabled, false);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/preview")).length, 0);
      }),
    ],

    [
      "final_ask_rejected_fetch_clears_ackPending_and_restores_speculation",
      assertNoUnhandledRejections(async () => {
        let askAttempts = 0;
        const h = makeHarness({
          wasm: makeWasm(),
          fetchImpl: async (url) => {
            const u = String(url);
            if (u.endsWith("/health")) {
              return { ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "qwen3-1.7b" }) };
            }
            if (u.endsWith("/ask")) {
              askAttempts += 1;
              if (askAttempts === 1) {
                throw new Error("network offline");
              }
              return { ok: true, body: null };
            }
            return { ok: true, json: async () => ({ status: "ok" }), body: null };
          },
        });
        h.client.setArm("P300");
        h.client.setConsented(true);
        await h.client.checkHealth();
        assert.equal(h.client.canSpeculate(), true);

        // Turn 1: /preview succeeds, /ask rejects offline -> ackPending MUST clear cleanly!
        await runCompleteSpeechTurn(h);
        assert.equal(askAttempts, 1);
        assert.equal(h.client.ackPending, false, "rejected /ask fetch must clear ackPending");
        assert.equal(h.client.finalAbortController, null, "finalAbortController must clear in finally");
        assert.equal(h.client.canSpeculate(), true, "canSpeculate must recover after rejected /ask");

        // Turn 2: subsequent turn must still speculate and send a second /preview POST!
        await runCompleteSpeechTurn(h);
        assert.equal(h.detectorConfigs[1].ack_pending, false);
        assert.equal(h.detectorConfigs[1].enabled, true);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/preview")).length, 2, "subsequent turn must send /preview after rejected /ask");
      }),
    ],

    [
      "final_ask_empty_stream_and_heard_only_eof_clear_ackPending_and_restore_speculation",
      assertNoUnhandledRejections(async () => {
        let askAttempts = 0;
        const h = makeHarness({
          wasm: makeWasm(),
          fetchImpl: async (url, init) => {
            const u = String(url);
            if (u.endsWith("/health")) {
              return { ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "local" }) };
            }
            if (u.endsWith("/ask")) {
              askAttempts += 1;
              const req = JSON.parse(init.body);
              if (askAttempts === 1) {
                // Empty stream: EOF immediately before any event.
                return { ok: true, body: makeNDJSONStream([]) };
              }
              if (askAttempts === 2) {
                // Heard-only stream: EOF before any assistant presentation.
                return {
                  ok: true,
                  body: makeNDJSONStream([
                    { session: req.session, id: req.id, seq: 1, revision: 0, type: "heard", text: "hello" },
                  ]),
                };
              }
              return { ok: true, body: null };
            }
            return { ok: true, json: async () => ({ status: "ok" }), body: null };
          },
        });
        h.client.setArm("P300");
        h.client.setConsented(true);
        await h.client.checkHealth();

        // Turn 1: empty stream EOF before any event -> clears ackPending.
        await runCompleteSpeechTurn(h);
        assert.equal(h.client.ackPending, false, "empty /ask stream EOF must clear ackPending");
        assert.equal(h.client.canSpeculate(), true);

        // Turn 2: heard-only EOF before assistant presentation -> clears ackPending & sent preview #2.
        await runCompleteSpeechTurn(h);
        assert.equal(h.client.ackPending, false, "heard-only EOF before presentation must clear ackPending");
        assert.equal(h.client.canSpeculate(), true);

        // Turn 3: confirms speculation still active after both pre-presentation EOF failures.
        await runCompleteSpeechTurn(h);
        assert.equal(h.detectorConfigs[2].ack_pending, false);
        assert.equal(h.detectorConfigs[2].enabled, true);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/preview")).length, 3);
      }),
    ],

    [
      "final_ask_stale_rejection_and_empty_eof_after_new_request_do_not_clear_new_ackPending",
      assertNoUnhandledRejections(async () => {
        const askDefs = [createDeferred(), createDeferred(), createDeferred()];
        let idx = 0;
        const h = makeHarness({
          wasm: makeWasm(),
          fetchImpl: async (url) => {
            const u = String(url);
            if (u.endsWith("/health")) {
              return { ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "local" }) };
            }
            if (u.endsWith("/ask")) {
              return askDefs[idx++].promise;
            }
            return { ok: true, json: async () => ({ status: "ok" }), body: null };
          },
        });
        h.client.setArm("P300");
        h.client.setConsented(true);
        await h.client.checkHealth();

        // Start /ask #1.
        h.client.currentTurnId = "turn-1";
        const p1 = h.client._sendFinalAsk("UklGRg==", null).catch(() => {});
        const ctrl1 = h.client.finalAbortController;
        assert.ok(ctrl1);
        assert.equal(h.client.ackPending, true);

        // Start /ask #2 before #1 settles.
        h.client.currentTurnId = "turn-2";
        const p2 = h.client._sendFinalAsk("UklGRg==", null).catch(() => {});
        const ctrl2 = h.client.finalAbortController;
        assert.equal(ctrl1.signal.aborted, true, "new /ask must abort prior finalAbortController");
        assert.notEqual(ctrl2, ctrl1);
        assert.equal(h.client.ackPending, true);

        // Stale /ask #1 rejects AFTER #2 started — MUST NOT clear #2's ackPending or controller!
        askDefs[0].reject(new Error("stale /ask #1 offline error"));
        await p1;
        await flushMicrotasks();
        assert.equal(h.client.finalAbortController, ctrl2, "stale rejection must not clear newer finalAbortController");
        assert.equal(h.client.ackPending, true, "stale rejection must not clear newer request ackPending");

        // Start /ask #3 before #2 settles, then resolve stale #2 with empty stream EOF.
        h.client.currentTurnId = "turn-3";
        const p3 = h.client._sendFinalAsk("UklGRg==", null).catch(() => {});
        const ctrl3 = h.client.finalAbortController;
        askDefs[1].resolve({ ok: true, body: makeNDJSONStream([]) });
        await p2;
        await flushMicrotasks();
        assert.equal(h.client.finalAbortController, ctrl3, "stale empty stream must not clear newer finalAbortController");
        assert.equal(h.client.ackPending, true, "stale empty stream must not clear newer request ackPending");

        // Now current /ask #3 rejects -> its own finally MUST clear ackPending & controller.
        askDefs[2].reject(new Error("current /ask #3 offline error"));
        await p3;
        await flushMicrotasks();
        assert.equal(h.client.finalAbortController, null);
        assert.equal(h.client.ackPending, false);
        assert.equal(h.client.canSpeculate(), true);
      }),
    ],

    [
      "final_ask_preserves_ackPending_and_unsynced_f1_latch_after_presentation_drop",
      assertNoUnhandledRejections(async () => {
        let askCalls = 0;
        const h = makeHarness({
          wasm: makeWasm(),
          fetchImpl: async (url, init) => {
            const u = String(url);
            if (u.endsWith("/health")) {
              return { ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "qwen3-1.7b" }) };
            }
            if (u.endsWith("/presented")) {
              // Fail /presented so F1 local latch remains unsynced!
              return { ok: false, status: 503 };
            }
            if (u.endsWith("/ask")) {
              askCalls += 1;
              const req = JSON.parse(init.body);
              if (askCalls === 1) {
                // Assistant presents F1-matched phrase, then stream drops before end/ack!
                return {
                  ok: true,
                  body: makeNDJSONStream([
                    { session: req.session, id: req.id, seq: 1, revision: 0, type: "phrase", text: "What's on your mind?" },
                  ]),
                };
              }
              throw new Error("offline on subsequent ask");
            }
            return { ok: true, json: async () => ({ status: "ok" }), body: null };
          },
        });
        h.client.setArm("P300");
        h.client.setConsented(true);
        await h.client.checkHealth();

        // Turn 1 presents F1 cue then drops stream before end -> latch & ackPending MUST persist!
        await runCompleteSpeechTurn(h);
        assert.equal(h.client.localLatches.size, 1, "F1 presentation latch must be recorded");
        const [latchEntry] = h.client.localLatches.values();
        assert.equal(latchEntry.synced, false, "failed /presented must preserve unsynced latch");
        assert.equal(h.client.ackPending, true, "post-presentation drop without ACK must preserve ackPending");
        assert.equal(h.client.canSpeculate(), false, "canSpeculate must stay false while presented turn is unacked");

        // Even if a subsequent /ask rejects offline before presentation, unsynced latch & ackPending persist!
        h.client.currentTurnId = "turn-after-latch";
        await h.client._sendFinalAsk("UklGRg==", null).catch(() => {});
        await flushMicrotasks();
        assert.equal(h.client.localLatches.size, 1, "unsynced F1 latch must survive subsequent offline /ask");
        assert.equal(latchEntry.synced, false);
        assert.equal(h.client.ackPending, true, "ackPending must stay true while unsynced F1 latch exists");
      }),
    ],

    [
      "telemetry_quantized_perf_now_full_revoke_final_exports_valid_monotonic",
      assertNoUnhandledRejections(async () => {
        const origPerf = globalThis.performance;
        const origNowDesc = origPerf ? Object.getOwnPropertyDescriptor(origPerf, "now") : null;
        // Quantized 1 ms constant clock simulates coarse browser performance.now() granularity
        // where synchronous frames & final_send_ns would otherwise invert against _lastMonotonicNs.
        if (origPerf) {
          Object.defineProperty(origPerf, "now", {
            configurable: true,
            value: () => 5000.0,
          });
        }
        try {
          const h = makeHarness({
            wasm: makeWasm(),
            fetchImpl: async (url, init) => {
              const u = String(url);
              if (u.endsWith("/health")) {
                return { ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "qwen3-1.7b" }) };
              }
              if (u.endsWith("/ask")) {
                const req = JSON.parse(init.body);
                return {
                  ok: true,
                  body: makeNDJSONStream([
                    { session: req.session, id: req.id, seq: 1, revision: 0, type: "heard", text: "Play something" },
                    { session: req.session, id: req.id, seq: 2, revision: 0, type: "delta", text: "So, " },
                    { session: req.session, id: req.id, seq: 3, revision: 0, type: "phrase", text: "what's on your mind?" },
                    { session: req.session, id: req.id, seq: 4, revision: 0, type: "end" },
                  ]),
                };
              }
              return { ok: true, json: async () => ({ status: "ok" }), body: null };
            },
          });
          h.client.setArm("P300");
          h.client.setConsented(true);
          await h.client.checkHealth();

          await h.client.startListening();
          driveResumedSpeechFrames(h.createdWorklets[0]);
          await flushMicrotasks(24);

          assert.equal(h.client.ackPending, false);
          assert.ok(h.client.telemetry.f2_trace.turn_id >= 1, "f2_trace.turn_id must reflect real turn_id");

          // In compiled_wasm mode this calls REAL Go WASM ValidateAndExportJSON!
          const exported = h.client.exportRedactedTelemetry();
          assert.ok(exported.tap_ns > 0);
          assert.ok(exported.usable_frame_ns > exported.tap_ns);
          if (exported.speculative_trigger_ns !== undefined) {
            assert.ok(exported.speculative_trigger_ns > exported.usable_frame_ns);
          }
          if (exported.resume_ns !== undefined) {
            assert.ok(exported.resume_ns > exported.speculative_trigger_ns);
            assert.ok(exported.revoke_sent_ns > exported.resume_ns);
            assert.ok(exported.final_send_ns > exported.revoke_sent_ns);
          } else {
            assert.ok(exported.final_send_ns > exported.usable_frame_ns);
          }
          assert.ok(exported.first_heard_ns > exported.final_send_ns);
          assert.ok(exported.first_text_ns > exported.first_heard_ns);
          assert.ok(exported.first_clause_ns > exported.first_text_ns);
          assert.ok(exported.playback_end_ns > exported.first_clause_ns);
          assert.ok(exported.ack_ns > exported.playback_end_ns);
          assert.equal(exported.f2_trace.turn_id >= 1, true);
        } finally {
          if (origPerf) {
            if (origNowDesc) {
              Object.defineProperty(origPerf, "now", origNowDesc);
            } else {
              delete origPerf.now;
            }
          }
        }
      }),
    ],

    [
      "stopTurn_tears_down_mic_synchronously_while_stop_fetch_stalls",
      assertNoUnhandledRejections(async () => {
        const stopDeferred = createDeferred();
        const h = makeHarness({
          wasm: makeWasm(),
          fetchImpl: async (url) => {
            if (String(url).endsWith("/stop")) {
              return stopDeferred.promise;
            }
            return { ok: true, json: async () => ({ status: "ok" }), body: null };
          },
        });
        const stream = createFakeStream("stop-sync-stream");
        const gumDef = createDeferred();
        gumDef.resolve(stream);
        h.gumQueue.push(gumDef);
        await h.client.startListening();
        assert.equal(h.client.mediaStream, stream);
        assert.equal(stream.anyLive(), true);

        // Initiate stopTurn() — mic tracks & active epoch MUST stop SYNCHRONOUSLY before /stop resolves!
        const stopPromise = h.client.stopTurn("user_stop");
        assert.equal(stream.allStopped(), true, "mic tracks must stop before /stop HTTP fetch completes");
        assert.equal(h.client.mediaStream, null);
        assert.equal(h.client.activeMicIndicator, false);
        assert.equal(h.client._activeCaptureEpoch, 0);

        stopDeferred.resolve({ ok: true });
        await stopPromise;
      }),
    ],

    [
      "clearSession_syncs_epoch_online_and_resets_to_epoch_1_offline",
      assertNoUnhandledRejections(async () => {
        let serverSessionId = null;
        let serverEpoch = 1;
        let onlineClear = true;
        const h = makeHarness({
          wasm: makeWasm(),
          fetchImpl: async (url, init) => {
            const u = String(url);
            if (u.endsWith("/health")) {
              return { ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "local" }) };
            }
            if (u.endsWith("/clear")) {
              if (!onlineClear) {
                return { ok: false, status: 503 };
              }
              const body = JSON.parse(init.body);
              serverSessionId = body.session;
              serverEpoch += 1;
              return { ok: true, json: async () => ({ epoch: serverEpoch, generation: 2 }) };
            }
            if (u.endsWith("/presented") || u.endsWith("/ack")) {
              const body = JSON.parse(init.body);
              if (serverSessionId !== body.session) {
                serverSessionId = body.session;
                serverEpoch = 1;
              }
              if (body.epoch !== serverEpoch) {
                return { ok: false, status: 409, json: async () => ({ code: "stale_epoch" }) };
              }
              return { ok: true, json: async () => ({ committed: true }) };
            }
            if (u.endsWith("/ask")) {
              const body = JSON.parse(init.body);
              if (serverSessionId !== body.session) {
                serverSessionId = body.session;
                serverEpoch = 1;
              }
              return {
                ok: true,
                body: makeNDJSONStream([
                  { session: body.session, id: body.id, seq: 1, revision: 0, type: "phrase", text: "What's on your mind?" },
                  { session: body.session, id: body.id, seq: 2, revision: 0, type: "end" },
                ]),
              };
            }
            return { ok: true, json: async () => ({ status: "ok" }), body: null };
          },
        });
        h.client.setArm("P300");
        h.client.setConsented(true);
        await h.client.checkHealth();
        const initialSid = h.client.sessionId;
        serverSessionId = initialSid;

        // 1. Online /clear preserves sessionId and adopts server epoch 2.
        await h.client.clearSession();
        assert.equal(h.client.sessionId, initialSid);
        assert.equal(h.client.epoch, 2);

        await runCompleteSpeechTurn(h);
        assert.equal(h.client.ackPending, false, "post-online-clear /ack must match epoch 2 and not 409");
        assert.equal(h.client.canSpeculate(), true);

        // 2. Offline /clear rotates sessionId and resets epoch=1, generation=1.
        onlineClear = false;
        await h.client.clearSession();
        assert.notEqual(h.client.sessionId, initialSid);
        assert.equal(h.client.epoch, 1);
        assert.equal(h.client.generation, 1);

        await runCompleteSpeechTurn(h);
        assert.equal(h.client.ackPending, false, "post-offline-clear /ack must match fresh server epoch 1");
        assert.equal(h.client.canSpeculate(), true);
      }),
    ],

    [
      "renderTranscriptCard_upserts_single_card_per_turn_and_role_without_duplicates",
      assertNoUnhandledRejections(async () => {
        const makeFakeEl = (tag) => {
          const el = {
            tagName: tag,
            className: "",
            textContent: "",
            children: [],
            scrollTop: 0,
            scrollHeight: 120,
            ownerDocument: null,
            append(...nodes) {
              this.children.push(...nodes);
            },
          };
          return el;
        };
        const fakeDoc = { createElement: (tag) => makeFakeEl(tag) };
        const transcriptEl = makeFakeEl("div");
        transcriptEl.ownerDocument = fakeDoc;
        const cardMap = new Map();

        renderTranscriptCard(transcriptEl, cardMap, { turnId: "t1", role: "user", text: "Hello Ada" });
        renderTranscriptCard(transcriptEl, cardMap, { turnId: "t1", role: "assistant", text: "So, ", final: false });
        renderTranscriptCard(transcriptEl, cardMap, { turnId: "t1", role: "assistant", text: "So, what's on your mind?", final: false });
        renderTranscriptCard(transcriptEl, cardMap, { turnId: "t1", role: "assistant", text: "So, what's on your mind?", final: true });

        assert.equal(transcriptEl.children.length, 2, "must create only 1 user card + 1 assistant card");
        assert.equal(transcriptEl.children[0].children[0].textContent, "user");
        assert.equal(transcriptEl.children[0].children[1].textContent, "Hello Ada");
        assert.equal(transcriptEl.children[1].children[0].textContent, "assistant");
        assert.equal(transcriptEl.children[1].children[1].textContent, "So, what's on your mind?");
      }),
    ],

    [
      "deferred_playback_no_ack_or_end_telemetry_before_drain_then_commits_once",
      assertNoUnhandledRejections(async () => {
        const h = makeHarness({
          wasm: makeWasm(),
          autoCompletePlayback: false,
          fetchImpl: async (url, init) => {
            const u = String(url);
            if (u.endsWith("/health")) {
              return { ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "qwen3-1.7b" }) };
            }
            if (u.endsWith("/ask")) {
              const req = JSON.parse(init.body);
              return {
                ok: true,
                body: makeNDJSONStream([
                  { session: req.session, id: req.id, seq: 1, revision: 0, type: "heard", text: "Hello Ada" },
                  { session: req.session, id: req.id, seq: 2, revision: 0, type: "delta", text: "First clause. " },
                  { session: req.session, id: req.id, seq: 3, revision: 0, type: "phrase", text: "First clause." },
                  { session: req.session, id: req.id, seq: 4, revision: 0, type: "delta", text: "Second clause." },
                  { session: req.session, id: req.id, seq: 5, revision: 0, type: "phrase", text: "Second clause." },
                  { session: req.session, id: req.id, seq: 6, revision: 0, type: "end" },
                ]),
              };
            }
            return { ok: true, json: async () => ({ status: "ok", committed: true }), body: null };
          },
        });
        h.client.setArm("P300");
        h.client.setConsented(true);
        await h.client.checkHealth();

        await runCompleteSpeechTurn(h);

        // NDJSON stream has already delivered BOTH phrases and `end`, but playback has NOT drained yet!
        assert.equal(h.fakeSpeech.utterances.length, 1, "serial playback queues clause 1 first");
        assert.equal(h.fakeSpeech.utterances[0].text, "First clause.");
        assert.equal(h.client.playbackActive, true, "playbackActive must stay true until drain");
        assert.equal(h.client.ackPending, true, "ackPending must stay true until actual playback drain");
        assert.equal(h.client.b4PlayedClauses, 0, "b4PlayedClauses must NOT increment on NDJSON phrase receipt");
        assert.equal(h.client.telemetry.playback_end_ns, undefined, "playback_end_ns must NOT stamp on stream end");
        assert.equal(h.client.telemetry.ack_ns, undefined, "ack_ns must NOT stamp before drain");
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0, "zero /ack POSTs before playback drain");

        // Clause 1 starts and ends -> b4PlayedClauses becomes 1, clause 2 starts, STILL zero /ack!
        h.fakeSpeech.utterances[0].start();
        assert.ok(h.client.telemetry.detected_onset_ns > 0, "detected_onset_ns stamps on actual playback onset");
        h.fakeSpeech.utterances[0].end();
        await flushMicrotasks(12);
        assert.equal(h.client.b4PlayedClauses, 1, "b4PlayedClauses increments strictly on clause 1 onend");
        assert.equal(h.fakeSpeech.utterances.length, 2, "clause 2 starts after clause 1 completes");
        assert.equal(h.fakeSpeech.utterances[1].text, "Second clause.");
        assert.equal(h.client.playbackActive, true);
        assert.equal(h.client.telemetry.playback_end_ns, undefined, "no playback_end_ns until final clause drains");
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0, "no /ack until final clause drains");

        // Clause 2 finishes -> playback drains -> stamps playback_end_ns and sends ONE positive /ack!
        h.fakeSpeech.utterances[1].start();
        h.fakeSpeech.utterances[1].end();
        await flushMicrotasks(24);
        assert.equal(h.client.b4PlayedClauses, 2);
        assert.equal(h.client.playbackActive, false);
        assert.equal(h.client.ackPending, false);
        assert.ok(h.client.telemetry.playback_end_ns > h.client.telemetry.detected_onset_ns);
        assert.ok(h.client.telemetry.ack_ns > h.client.telemetry.playback_end_ns);
        const ackCalls = h.fetchCalls.filter((c) => c.url.endsWith("/ack"));
        assert.equal(ackCalls.length, 1, "must send exactly one positive /ack after full drain");
        const ackBody = JSON.parse(ackCalls[0].body);
        assert.equal(ackBody.playback_ok, true);
        assert.equal(ackBody.id, h.client.currentTurnId);
        assert.equal(ackBody.epoch, h.client.epoch);

        // Duplicate late onend must be completely ignored.
        const savedEndNs = h.client.telemetry.playback_end_ns;
        h.fakeSpeech.utterances[1].fireStaleEnd();
        await flushMicrotasks(12);
        assert.equal(h.client.b4PlayedClauses, 2);
        assert.equal(h.client.telemetry.playback_end_ns, savedEndNs);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 1);
      }),
    ],

    [
      "deferred_playback_stopTurn_before_drain_suppresses_ack_and_ignores_late_onend",
      assertNoUnhandledRejections(async () => {
        const h = makeHarness({
          wasm: makeWasm(),
          autoCompletePlayback: false,
          fetchImpl: async (url, init) => {
            const u = String(url);
            if (u.endsWith("/ask")) {
              const req = JSON.parse(init.body);
              return {
                ok: true,
                body: makeNDJSONStream([
                  { session: req.session, id: req.id, seq: 1, revision: 0, type: "phrase", text: "Hold on." },
                  { session: req.session, id: req.id, seq: 2, revision: 0, type: "phrase", text: "Second half." },
                  { session: req.session, id: req.id, seq: 3, revision: 0, type: "end" },
                ]),
              };
            }
            return { ok: true, json: async () => ({ status: "ok" }), body: null };
          },
        });

        await runCompleteSpeechTurn(h);
        assert.equal(h.fakeSpeech.utterances.length, 1);
        assert.equal(h.client.playbackActive, true);

        await h.client.stopTurn("user_stop");
        await flushMicrotasks(24);
        assert.equal(h.fakeSpeech.getCancelCount() >= 1, true, "stopTurn must cancel SpeechSynthesis");
        assert.equal(h.client.playbackActive, false);
        assert.equal(h.client.ackPending, false);
        assert.equal(h.client.b4PlayedClauses, 0);
        assert.equal(h.client.telemetry.playback_end_ns, undefined);
        assert.equal(h.client.telemetry.ack_ns, undefined);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0, "stopTurn before drain must suppress /ack");
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/stop")).length, 1, "stopTurn must POST /stop");

        // Late/stale onend firing after stopTurn must NOT increment clauses, stamp telemetry, or POST /ack.
        h.fakeSpeech.utterances[0].fireStaleEnd();
        await flushMicrotasks(24);
        assert.equal(h.fakeSpeech.utterances.length, 1, "queued clause 2 must never start after stopTurn");
        assert.equal(h.client.b4PlayedClauses, 0);
        assert.equal(h.client.telemetry.playback_end_ns, undefined);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0);
      }),
    ],

    [
      "deferred_playback_clearSession_before_drain_suppresses_ack_and_ignores_late_onend",
      assertNoUnhandledRejections(async () => {
        const h = makeHarness({
          wasm: makeWasm(),
          autoCompletePlayback: false,
          fetchImpl: async (url, init) => {
            const u = String(url);
            if (u.endsWith("/clear")) {
              return { ok: true, json: async () => ({ epoch: 2, generation: 2 }) };
            }
            if (u.endsWith("/ask")) {
              const req = JSON.parse(init.body);
              return {
                ok: true,
                body: makeNDJSONStream([
                  { session: req.session, id: req.id, seq: 1, revision: 0, type: "phrase", text: "About to clear." },
                  { session: req.session, id: req.id, seq: 2, revision: 0, type: "end" },
                ]),
              };
            }
            return { ok: true, json: async () => ({ status: "ok" }), body: null };
          },
        });

        await runCompleteSpeechTurn(h);
        assert.equal(h.fakeSpeech.utterances.length, 1);
        assert.equal(h.client.playbackActive, true);

        await h.client.clearSession();
        await flushMicrotasks(24);
        assert.equal(h.client.epoch, 2);
        assert.equal(h.client.playbackActive, false);
        assert.equal(h.client.ackPending, false);
        assert.equal(h.client.telemetry.playback_end_ns, undefined);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0);

        // Late onend from pre-clear utterance must be ignored completely.
        h.fakeSpeech.utterances[0].fireStaleEnd();
        await flushMicrotasks(24);
        assert.equal(h.client.telemetry.playback_end_ns, undefined);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0);
      }),
    ],

    [
      "deferred_playback_a4_barge_in_before_drain_suppresses_ack",
      assertNoUnhandledRejections(async () => {
        const h = makeHarness({
          wasm: makeWasm(),
          autoCompletePlayback: false,
          fetchImpl: async (url, init) => {
            const u = String(url);
            if (u.endsWith("/ask")) {
              const req = JSON.parse(init.body);
              return {
                ok: true,
                body: makeNDJSONStream([
                  { session: req.session, id: req.id, seq: 1, revision: 0, type: "phrase", text: "Interruptible reply." },
                  { session: req.session, id: req.id, seq: 2, revision: 0, type: "end" },
                ]),
              };
            }
            return { ok: true, json: async () => ({ status: "ok" }), body: null };
          },
        });
        h.client.setSwitch("A4", true);
        h.client.continuousConsent = true;

        // Open active mic capture first so F2 handshake has >=2 confirmed frames & activeMicIndicator=true.
        await h.client.startListening();
        const worklet = h.createdWorklets[0];
        const voiced = new Float32Array(960).fill(0.25);
        worklet.emitFrame(voiced);
        worklet.emitFrame(voiced);
        assert.equal(h.client.activeMicIndicator, true);

        // Start final response playback while full-duplex mic remains active (A4 barge-in scenario).
        const askPromise = h.client._sendFinalAsk("UklGRg==", null);
        await flushMicrotasks(16);
        assert.equal(h.fakeSpeech.utterances.length, 1);
        assert.equal(h.client.playbackActive, true);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0);

        // Voiced user frame triggers WASM EvaluateBargeIn -> stopTurn("a4_barge_in")!
        worklet.emitFrame(voiced);
        await askPromise;
        await flushMicrotasks(24);

        assert.equal(h.fakeSpeech.getCancelCount() >= 1, true, "A4 barge-in must cancel playback");
        assert.equal(h.client.playbackActive, false);
        assert.equal(h.client.telemetry.playback_end_ns, undefined);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0, "A4 barge-in must suppress positive /ack");
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/stop")).length, 1, "A4 barge-in must POST /stop");

        // Stale onend must still be ignored.
        h.fakeSpeech.utterances[0].fireStaleEnd();
        await flushMicrotasks(12);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0);
      }),
    ],

    [
      "deferred_playback_new_turn_before_drain_cancels_prior_and_isolates_ack",
      assertNoUnhandledRejections(async () => {
        let askNum = 0;
        const h = makeHarness({
          wasm: makeWasm(),
          autoCompletePlayback: false,
          fetchImpl: async (url, init) => {
            const u = String(url);
            if (u.endsWith("/health")) {
              return { ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "local" }) };
            }
            if (u.endsWith("/ask")) {
              askNum += 1;
              const req = JSON.parse(init.body);
              return {
                ok: true,
                body: makeNDJSONStream([
                  { session: req.session, id: req.id, seq: 1, revision: 0, type: "phrase", text: `Answer ${askNum}.` },
                  { session: req.session, id: req.id, seq: 2, revision: 0, type: "end" },
                ]),
              };
            }
            return { ok: true, json: async () => ({ status: "ok" }), body: null };
          },
        });
        h.client.setArm("P300");
        h.client.setConsented(true);
        await h.client.checkHealth();

        // Turn 1: NDJSON end arrives, utterance 0 pending (not drained yet).
        await runCompleteSpeechTurn(h);
        const turn1Id = h.client.currentTurnId;
        assert.equal(h.fakeSpeech.utterances.length, 1);
        assert.equal(h.client.playbackActive, true);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0);

        // User immediately starts Turn 2 before Turn 1 finishes playing!
        await runCompleteSpeechTurn(h);
        const turn2Id = h.client.currentTurnId;
        assert.notEqual(turn2Id, turn1Id);
        assert.equal(h.fakeSpeech.getCancelCount() >= 1, true, "starting Turn 2 must cancel Turn 1 playback");
        const stopCalls = h.fetchCalls.filter((c) => c.url.endsWith("/stop"));
        assert.equal(stopCalls.length, 1, "starting Turn 2 must POST /stop for superseded Turn 1");
        assert.equal(JSON.parse(stopCalls[0].body).id, turn1Id);
        assert.equal(h.fakeSpeech.utterances.length, 2);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0);

        // Stale Turn 1 onend must NOT commit Turn 1 or Turn 2!
        h.fakeSpeech.utterances[0].fireStaleEnd();
        await flushMicrotasks(12);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0);

        // Turn 2 completes playback -> ONLY Turn 2 receives positive /ack!
        h.fakeSpeech.utterances[1].start();
        h.fakeSpeech.utterances[1].end();
        await flushMicrotasks(24);
        const ackCalls = h.fetchCalls.filter((c) => c.url.endsWith("/ack"));
        assert.equal(ackCalls.length, 1);
        const ackBody = JSON.parse(ackCalls[0].body);
        assert.equal(ackBody.id, turn2Id);
        assert.equal(ackBody.playback_ok, true);
        assert.equal(h.client.ackPending, false);
        assert.equal(h.client.canSpeculate(), true);
      }),
    ],

    [
      "deferred_playback_failure_and_unavailable_sink_send_negative_ack_never_positive",
      assertNoUnhandledRejections(async () => {
        // Subcase A: SpeechSynthesis utterance emits onerror mid-playback.
        const hErr = makeHarness({
          wasm: makeWasm(),
          autoCompletePlayback: false,
          fetchImpl: async (url, init) => {
            const u = String(url);
            if (u.endsWith("/ask")) {
              const req = JSON.parse(init.body);
              return {
                ok: true,
                body: makeNDJSONStream([
                  { session: req.session, id: req.id, seq: 1, revision: 0, type: "phrase", text: "Broken audio." },
                  { session: req.session, id: req.id, seq: 2, revision: 0, type: "end" },
                ]),
              };
            }
            if (u.endsWith("/ack")) {
              const body = JSON.parse(init.body);
              // Mirror real turn.Server contract: playback_ok=false discards pending & returns 409.
              return body.playback_ok
                ? { ok: true, status: 200, json: async () => ({ committed: true }) }
                : { ok: false, status: 409, json: async () => ({ code: "ack_rejected" }) };
            }
            return { ok: true, json: async () => ({ status: "ok" }), body: null };
          },
        });
        await runCompleteSpeechTurn(hErr);
        assert.equal(hErr.fakeSpeech.utterances.length, 1);
        hErr.fakeSpeech.utterances[0].fail("audio-hardware");
        await flushMicrotasks(24);

        const errAcks = hErr.fetchCalls.filter((c) => c.url.endsWith("/ack"));
        assert.equal(errAcks.length, 1, "playback failure must send one negative /ack");
        assert.equal(JSON.parse(errAcks[0].body).playback_ok, false, "failed playback must NEVER send playback_ok=true");
        assert.equal(hErr.client.playbackActive, false);
        assert.equal(hErr.client.b4PlayedClauses, 0);
        assert.equal(hErr.client.telemetry.playback_end_ns, undefined, "failed playback must not stamp playback_end_ns");
        assert.equal(hErr.client.telemetry.ack_ns, undefined, "negative /ack must not stamp positive ack_ns");
        assert.equal(hErr.client.ackPending, false, "409-confirmed negative /ack discard clears ackPending");

        // Subcase B: No SpeechSynthesis and no PCM audio -> sink fails closed (playback_unavailable).
        const hNoSink = makeHarness({
          wasm: makeWasm(),
          speechSynthesis: null,
          SpeechSynthesisUtterance: null,
          fetchImpl: async (url, init) => {
            const u = String(url);
            if (u.endsWith("/ask")) {
              const req = JSON.parse(init.body);
              return {
                ok: true,
                body: makeNDJSONStream([
                  { session: req.session, id: req.id, seq: 1, revision: 0, type: "phrase", text: "Unplayable reply." },
                  { session: req.session, id: req.id, seq: 2, revision: 0, type: "end" },
                ]),
              };
            }
            if (u.endsWith("/ack")) {
              const body = JSON.parse(init.body);
              return body.playback_ok
                ? { ok: true, status: 200, json: async () => ({ committed: true }) }
                : { ok: false, status: 409, json: async () => ({ code: "ack_rejected" }) };
            }
            return { ok: true, json: async () => ({ status: "ok" }), body: null };
          },
        });
        await runCompleteSpeechTurn(hNoSink);
        const unavailAcks = hNoSink.fetchCalls.filter((c) => c.url.endsWith("/ack"));
        assert.equal(unavailAcks.length, 1);
        assert.equal(JSON.parse(unavailAcks[0].body).playback_ok, false, "unavailable sink must fail closed with playback_ok=false");
        assert.equal(hNoSink.client.telemetry.playback_end_ns, undefined);
        assert.equal(hNoSink.client.telemetry.ack_ns, undefined);
        assert.equal(hNoSink.client.ackPending, false);
      }),
    ],

    [
      "empty_and_whitespace_only_stream_end_never_stamps_playback_end_or_acks",
      assertNoUnhandledRejections(async () => {
        let askIdx = 0;
        const h = makeHarness({
          wasm: makeWasm(),
          autoCompletePlayback: true,
          fetchImpl: async (url, init) => {
            const u = String(url);
            if (u.endsWith("/ask")) {
              askIdx += 1;
              const req = JSON.parse(init.body);
              if (askIdx === 1) {
                return {
                  ok: true,
                  body: makeNDJSONStream([
                    { session: req.session, id: req.id, seq: 1, revision: 0, type: "heard", text: "hello" },
                    { session: req.session, id: req.id, seq: 2, revision: 0, type: "end" },
                  ]),
                };
              }
              return {
                ok: true,
                body: makeNDJSONStream([
                  { session: req.session, id: req.id, seq: 1, revision: 0, type: "phrase", text: "   \n\t  " },
                  { session: req.session, id: req.id, seq: 2, revision: 0, type: "end" },
                ]),
              };
            }
            return { ok: true, json: async () => ({ status: "ok" }), body: null };
          },
        });

        // Turn 1: heard + end with zero assistant phrases.
        await runCompleteSpeechTurn(h);
        assert.equal(h.fakeSpeech.utterances.length, 0);
        assert.equal(h.client.b4PlayedClauses, 0);
        assert.equal(h.client.playbackActive, false);
        assert.equal(h.client.ackPending, false);
        assert.equal(h.client.telemetry.playback_end_ns, undefined);
        assert.equal(h.client.telemetry.ack_ns, undefined);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0);

        // Turn 2: whitespace-only phrase + end.
        await runCompleteSpeechTurn(h);
        assert.equal(h.fakeSpeech.utterances.length, 0);
        assert.equal(h.client.b4PlayedClauses, 0);
        assert.equal(h.client.playbackActive, false);
        assert.equal(h.client.ackPending, false);
        assert.equal(h.client.telemetry.playback_end_ns, undefined);
        assert.equal(h.client.telemetry.ack_ns, undefined);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0);
      }),
    ],

    [
      "webaudio_pcm_playback_gates_ack_on_source_onended_and_stops_on_interrupt",
      assertNoUnhandledRejections(async () => {
        let askNum = 0;
        const h = makeHarness({
          wasm: makeWasm(),
          autoCompletePlayback: false,
          fetchImpl: async (url, init) => {
            const u = String(url);
            if (u.endsWith("/ask")) {
              askNum += 1;
              const req = JSON.parse(init.body);
              return {
                ok: true,
                body: makeNDJSONStream([
                  {
                    session: req.session,
                    id: req.id,
                    seq: 1,
                    revision: 0,
                    type: "phrase",
                    text: `Audio reply ${askNum}.`,
                    pcm: [0.1, -0.1, 0.2, -0.2],
                    sample_rate: 16000,
                  },
                  { session: req.session, id: req.id, seq: 2, revision: 0, type: "end" },
                ]),
              };
            }
            return { ok: true, json: async () => ({ status: "ok", committed: true }), body: null };
          },
        });

        // Turn 1: Web Audio PCM playback waits on AudioBufferSourceNode.onended before ACK.
        await runCompleteSpeechTurn(h);
        assert.equal(h.createdAudioSources.length, 1);
        const src1 = h.createdAudioSources[0];
        assert.equal(src1.started, true);
        assert.equal(h.client.playbackActive, true);
        assert.equal(h.client.b4PlayedClauses, 0);
        assert.equal(h.client.telemetry.playback_end_ns, undefined);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0);

        src1.finish();
        await flushMicrotasks(24);
        assert.equal(h.client.b4PlayedClauses, 1);
        assert.equal(h.client.playbackActive, false);
        assert.equal(h.client.ackPending, false);
        assert.ok(h.client.telemetry.audio_receipt_ns > 0);
        assert.ok(h.client.telemetry.scheduled_start_ns > h.client.telemetry.audio_receipt_ns);
        assert.ok(h.client.telemetry.detected_onset_ns > h.client.telemetry.scheduled_start_ns);
        assert.ok(h.client.telemetry.playback_end_ns > h.client.telemetry.detected_onset_ns);
        assert.ok(h.client.telemetry.ack_ns > h.client.telemetry.playback_end_ns);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 1);

        // Turn 2: stopTurn stops & disconnects AudioBufferSourceNode and suppresses /ack.
        await runCompleteSpeechTurn(h);
        assert.equal(h.createdAudioSources.length, 2);
        const src2 = h.createdAudioSources[1];
        assert.equal(src2.started, true);
        await h.client.stopTurn("user_stop");
        assert.equal(src2.stopped, true, "stopTurn must call AudioBufferSourceNode.stop()");
        assert.equal(src2.disconnected, true, "stopTurn must disconnect AudioBufferSourceNode");
        src2.fireStaleEnded();
        await flushMicrotasks(24);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 1, "interrupted Web Audio turn must not send /ack");
      }),
    ],

    [
      "bootBrowserHarness_wires_real_deferred_playback_sink_and_ui_state",
      assertNoUnhandledRejections(async () => {
        const fakeSpeech = createFakeSpeechSynthesis({ autoComplete: false });
        const fetchCalls = [];
        const makeEl = (id, tag = "div") => ({
          id,
          tagName: tag,
          dataset: {},
          style: {},
          textContent: "",
          innerHTML: "",
          value: "",
          checked: false,
          disabled: false,
          hidden: false,
          children: [],
          scrollTop: 0,
          scrollHeight: 80,
          ownerDocument: null,
          listeners: new Map(),
          classes: new Set(),
          classList: {
            toggle(cls, on) {
              if (on) this._set.add(cls);
              else this._set.delete(cls);
            },
            _set: null,
          },
          addEventListener(ev, fn) {
            this.listeners.set(ev, fn);
          },
          append(...nodes) {
            this.children.push(...nodes);
          },
        });
        const ids = [
          "ada-app",
          "ada-status-text",
          "ada-status-bar",
          "ada-meter-fill",
          "ada-mic-indicator",
          "ada-consent-box",
          "ada-consent-check",
          "ada-arm-select",
          "ada-endpoint-input",
          "ada-btn-mic",
          "ada-btn-send-now",
          "ada-btn-cancel",
          "ada-btn-stop",
          "ada-btn-clear",
          "ada-btn-tone-mute",
          "ada-btn-telemetry",
          "ada-telemetry-pre",
          "ada-transcript",
          "ada-badge-health",
          "ada-switch-a1",
          "ada-switch-d3",
          "ada-switch-e3",
          "ada-switch-a4",
          "ada-switch-b4",
        ];
        const els = new Map();
        const fakeDoc = {
          getElementById(id) {
            return els.get(id) || null;
          },
          createElement(tag) {
            const el = makeEl("", tag);
            el.classList._set = el.classes;
            el.ownerDocument = fakeDoc;
            return el;
          },
        };
        for (const id of ids) {
          const el = makeEl(id);
          el.classList._set = el.classes;
          el.ownerDocument = fakeDoc;
          els.set(id, el);
        }

        const client = await bootBrowserHarness({
          document: fakeDoc,
          wasm: makeWasm(),
          speechSynthesis: fakeSpeech.synth,
          SpeechSynthesisUtterance: fakeSpeech.Utterance,
          fetchImpl: async (url, init = {}) => {
            fetchCalls.push({ url: String(url), method: init.method || "GET", body: init.body || null });
            const u = String(url);
            if (u.endsWith("/health")) {
              return { ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "local" }) };
            }
            if (u.endsWith("/ask")) {
              const req = JSON.parse(init.body);
              return {
                ok: true,
                body: makeNDJSONStream([
                  { session: req.session, id: req.id, seq: 1, revision: 0, type: "phrase", text: "Spoken via harness." },
                  { session: req.session, id: req.id, seq: 2, revision: 0, type: "end" },
                ]),
              };
            }
            return { ok: true, json: async () => ({ status: "ok", committed: true }), body: null };
          },
        });
        assert.ok(client, "bootBrowserHarness must return AdaBrowserClient instance");
        assert.equal(typeof createBrowserPlaybackSink, "function");
        await flushMicrotasks(12);

        client.currentTurnId = "harness-turn-1";
        const askP = client._sendFinalAsk("UklGRg==", null);
        await flushMicrotasks(16);

        // Before playback drains: status bar shows speaking, transcript card rendered, zero /ack!
        assert.equal(fakeSpeech.utterances.length, 1);
        assert.equal(els.get("ada-status-text").textContent, "Speaking…");
        assert.equal(els.get("ada-status-bar").dataset.state, "speaking");
        assert.equal(els.get("ada-transcript").children.length, 1);
        assert.equal(fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0);

        // Complete playback -> UI returns to idle & sends exactly one positive /ack.
        fakeSpeech.utterances[0].start();
        fakeSpeech.utterances[0].end();
        await askP;
        await flushMicrotasks(24);
        assert.equal(els.get("ada-status-bar").dataset.state, "idle");
        const acks = fetchCalls.filter((c) => c.url.endsWith("/ack"));
        assert.equal(acks.length, 1);
        assert.equal(JSON.parse(acks[0].body).playback_ok, true);
      }),
    ],

    [
      "mixed_delta_and_phrase_stream_never_duplicates_transcript_latch_or_playback",
      assertNoUnhandledRejections(async () => {
        const makeFakeDoc = () => {
          const makeEl = (tag) => ({
            tagName: tag,
            className: "",
            textContent: "",
            children: [],
            scrollTop: 0,
            scrollHeight: 120,
            ownerDocument: null,
            append(...nodes) {
              this.children.push(...nodes);
            },
          });
          const doc = {
            createElement(tag) {
              const el = makeEl(tag);
              el.ownerDocument = doc;
              return el;
            },
          };
          const transcriptEl = makeEl("div");
          transcriptEl.ownerDocument = doc;
          return transcriptEl;
        };

        // Case 1: Single delta "Hello." + matching phrase "Hello." -> card MUST say "Hello.", NEVER "Hello.Hello.".
        let caseIndex = 0;
        const observedTexts = [];
        const h = makeHarness({
          wasm: makeWasm(),
          autoCompletePlayback: false,
          fetchImpl: async (url, init) => {
            const u = String(url);
            if (u.endsWith("/health")) {
              return { ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "qwen3-1.7b" }) };
            }
            if (u.endsWith("/ask")) {
              caseIndex += 1;
              const req = JSON.parse(init.body);
              if (caseIndex === 1) {
                return {
                  ok: true,
                  body: makeNDJSONStream([
                    { session: req.session, id: req.id, seq: 1, revision: 0, type: "heard", text: "Hi" },
                    { session: req.session, id: req.id, seq: 2, revision: 0, type: "delta", text: "Hello." },
                    { session: req.session, id: req.id, seq: 3, revision: 0, type: "phrase", text: "Hello." },
                    { session: req.session, id: req.id, seq: 4, revision: 0, type: "end" },
                  ]),
                };
              }
              return {
                ok: true,
                body: makeNDJSONStream([
                  { session: req.session, id: req.id, seq: 1, revision: 0, type: "heard", text: "Continue" },
                  { session: req.session, id: req.id, seq: 2, revision: 0, type: "delta", text: "Hello. " },
                  { session: req.session, id: req.id, seq: 3, revision: 0, type: "phrase", text: "Hello." },
                  { session: req.session, id: req.id, seq: 4, revision: 0, type: "delta", text: "What's on " },
                  { session: req.session, id: req.id, seq: 5, revision: 0, type: "delta", text: "your mind?" },
                  { session: req.session, id: req.id, seq: 6, revision: 0, type: "phrase", text: "What's on your mind?" },
                  { session: req.session, id: req.id, seq: 7, revision: 0, type: "end" },
                ]),
              };
            }
            return { ok: true, json: async () => ({ status: "ok", committed: true }), body: null };
          },
        });
        const transcriptEl = makeFakeDoc();
        const cardMap = new Map();
        h.client.onTranscript = (item) => {
          renderTranscriptCard(transcriptEl, cardMap, item);
          if (item && item.role === "assistant") {
            observedTexts.push({ turnId: item.turnId, text: item.text, final: Boolean(item.final) });
          }
        };
        h.client.setArm("P300");
        h.client.setConsented(true);
        await h.client.checkHealth();

        // Turn 1 ("Hello." delta + "Hello." phrase).
        await runCompleteSpeechTurn(h);
        const turn1Id = h.client.currentTurnId;
        assert.equal(transcriptEl.children.length, 2, "turn 1 must have 1 user card + 1 assistant card");
        const turn1Card = cardMap.get(`${turn1Id}:assistant`);
        assert.equal(turn1Card.body.textContent, "Hello.", "card text must NOT duplicate delta+phrase");
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0);
        h.fakeSpeech.utterances[0].start();
        h.fakeSpeech.utterances[0].end();
        await flushMicrotasks(24);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 1);

        // Turn 2 (multi-clause mixed delta + phrase stream with F1 cue).
        observedTexts.length = 0;
        await runCompleteSpeechTurn(h);
        const turn2Id = h.client.currentTurnId;
        const turn2Card = cardMap.get(`${turn2Id}:assistant`);
        assert.equal(
          turn2Card.body.textContent,
          "Hello. What's on your mind?",
          "multi-clause mixed stream must match accumulated deltas exactly",
        );
        for (const ev of observedTexts) {
          assert.equal(ev.text.includes("Hello.Hello."), false, `live transcript duplicated: ${ev.text}`);
          assert.equal(ev.text.includes("your mind?What's"), false, `live transcript duplicated phrase: ${ev.text}`);
        }
        assert.equal(h.client.localLatches.size, 1, "single F1 presentation latch for mixed stream");
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/presented")).length, 1, "single /presented POST");
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 1, "turn 2 must not ack before drain");

        // Clause 1 plays, then Clause 2 plays, then ONE positive /ack fires.
        h.fakeSpeech.utterances[1].start();
        h.fakeSpeech.utterances[1].end();
        await flushMicrotasks(12);
        assert.equal(h.fakeSpeech.utterances.length, 3);
        assert.equal(h.fakeSpeech.utterances[1].text, "Hello.");
        assert.equal(h.fakeSpeech.utterances[2].text, "What's on your mind?");
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 1);
        h.fakeSpeech.utterances[2].start();
        h.fakeSpeech.utterances[2].end();
        await flushMicrotasks(24);
        assert.equal(h.client.b4PlayedClauses, 2);
        const acks = h.fetchCalls.filter((c) => c.url.endsWith("/ack"));
        assert.equal(acks.length, 2);
        assert.equal(JSON.parse(acks[1].body).playback_ok, true);
      }),
    ],

    [
      "delta_only_stream_renders_deltas_and_plays_accumulated_fallback_once",
      assertNoUnhandledRejections(async () => {
        const h = makeHarness({
          wasm: makeWasm(),
          autoCompletePlayback: false,
          fetchImpl: async (url, init) => {
            const u = String(url);
            if (u.endsWith("/health")) {
              return { ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "local" }) };
            }
            if (u.endsWith("/ask")) {
              const req = JSON.parse(init.body);
              return {
                ok: true,
                body: makeNDJSONStream([
                  { session: req.session, id: req.id, seq: 1, revision: 0, type: "heard", text: "Ping" },
                  { session: req.session, id: req.id, seq: 2, revision: 0, type: "delta", text: "Hello. " },
                  { session: req.session, id: req.id, seq: 3, revision: 0, type: "delta", text: "What's on your mind?" },
                  { session: req.session, id: req.id, seq: 4, revision: 0, type: "end" },
                ]),
              };
            }
            return { ok: true, json: async () => ({ status: "ok", committed: true }), body: null };
          },
        });
        let finalText = "";
        h.client.onTranscript = (item) => {
          if (item && item.role === "assistant" && item.final) {
            finalText = item.text;
          }
        };
        h.client.setArm("P300");
        h.client.setConsented(true);
        await h.client.checkHealth();

        await runCompleteSpeechTurn(h);
        assert.equal(finalText, "Hello. What's on your mind?");
        assert.equal(h.client.localLatches.size, 1);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/presented")).length, 1);
        assert.equal(h.fakeSpeech.utterances.length, 1, "delta-only fallback speaks once on end");
        assert.equal(h.fakeSpeech.utterances[0].text, "Hello. What's on your mind?");
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0);

        h.fakeSpeech.utterances[0].start();
        h.fakeSpeech.utterances[0].end();
        await flushMicrotasks(24);
        const acks = h.fetchCalls.filter((c) => c.url.endsWith("/ack"));
        assert.equal(acks.length, 1);
        assert.equal(JSON.parse(acks[0].body).playback_ok, true);
      }),
    ],

    [
      "phrase_only_stream_falls_back_to_phrases_for_transcript_and_plays_once",
      assertNoUnhandledRejections(async () => {
        const h = makeHarness({
          wasm: makeWasm(),
          autoCompletePlayback: false,
          fetchImpl: async (url, init) => {
            const u = String(url);
            if (u.endsWith("/health")) {
              return { ok: true, json: async () => ({ status: "ok", protocol_version: "ada07/v1", model: "local" }) };
            }
            if (u.endsWith("/ask")) {
              const req = JSON.parse(init.body);
              return {
                ok: true,
                body: makeNDJSONStream([
                  { session: req.session, id: req.id, seq: 1, revision: 0, type: "heard", text: "Ping" },
                  { session: req.session, id: req.id, seq: 2, revision: 0, type: "phrase", text: "Hello." },
                  { session: req.session, id: req.id, seq: 3, revision: 0, type: "phrase", text: "What's on your mind?" },
                  { session: req.session, id: req.id, seq: 4, revision: 0, type: "end" },
                ]),
              };
            }
            return { ok: true, json: async () => ({ status: "ok", committed: true }), body: null };
          },
        });
        let finalText = "";
        h.client.onTranscript = (item) => {
          if (item && item.role === "assistant" && item.final) {
            finalText = item.text;
          }
        };
        h.client.setArm("P300");
        h.client.setConsented(true);
        await h.client.checkHealth();

        await runCompleteSpeechTurn(h);
        assert.equal(finalText, "Hello. What's on your mind?");
        assert.equal(h.client.localLatches.size, 1);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/presented")).length, 1);
        assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0);

        h.fakeSpeech.utterances[0].start();
        h.fakeSpeech.utterances[0].end();
        await flushMicrotasks(12);
        assert.equal(h.fakeSpeech.utterances.length, 2);
        h.fakeSpeech.utterances[1].start();
        h.fakeSpeech.utterances[1].end();
        await flushMicrotasks(24);
        assert.equal(h.client.b4PlayedClauses, 2);
        const acks = h.fetchCalls.filter((c) => c.url.endsWith("/ack"));
        assert.equal(acks.length, 1);
        assert.equal(JSON.parse(acks[0].body).playback_ok, true);
      }),
    ],
  ];

  let passed = 0;
  for (const [name, fn] of tests) {
    await fn();
    passed += 1;
    console.log(`PASS [${mode}] ${name}`);
  }
  console.log(`ALL ${passed}/${tests.length} lifecycle tests passed (mode=${mode})`);
}

async function runRealServerE2E(serverUrl) {
  const { wasm } = await loadOptionalCompiledWasm();
  assert.ok(wasm, "ADA_WASM_PATH and GO_WASM_EXEC_JS required for E2E server test");

  const waitForFinalTurnDone = async (client, doneFlagFn) => {
    for (let i = 0; i < 200; i += 1) {
      await flushMicrotasks(8);
      if (doneFlagFn() && !client.ackPending && !client._hasUnsyncedLatches()) {
        return;
      }
      await sleep(10);
    }
    throw new Error(
      `timed out waiting for E2E turn completion: done=${doneFlagFn()} ackPending=${client.ackPending} unsynced=${client._hasUnsyncedLatches()}`,
    );
  };

  let finalTranscriptCount = 0;
  let lastTranscript = "";
  const origPerf = globalThis.performance;
  const origNowDesc = origPerf ? Object.getOwnPropertyDescriptor(origPerf, "now") : null;
  if (origPerf) {
    Object.defineProperty(origPerf, "now", {
      configurable: true,
      value: () => 9000.0,
    });
  }

  try {
    const makeFakeEl = (tag) => ({
      tagName: tag,
      className: "",
      textContent: "",
      children: [],
      scrollTop: 0,
      scrollHeight: 120,
      ownerDocument: null,
      append(...nodes) {
        this.children.push(...nodes);
      },
    });
    const fakeDoc = {
      createElement(tag) {
        const el = makeFakeEl(tag);
        el.ownerDocument = fakeDoc;
        return el;
      },
    };
    const transcriptEl = makeFakeEl("div");
    transcriptEl.ownerDocument = fakeDoc;
    const cardMap = new Map();

    const h = makeHarness({ wasm, fetchImpl: globalThis.fetch.bind(globalThis) });
    h.client.apiBase = serverUrl.replace(/\/+$/, "");
    h.client.onTranscript = (item) => {
      renderTranscriptCard(transcriptEl, cardMap, item);
      if (item && item.role === "assistant" && item.final) {
        finalTranscriptCount += 1;
        lastTranscript = item.text;
      }
    };
    h.client.setArm("P300");
    h.client.setConsented(true);

    // 1. Live GET /health.
    const health = await h.client.checkHealth();
    assert.equal(health.status, "ok");
    assert.equal(h.client.backendCompatible, true);
    assert.equal(h.client.model, "qwen3-1.7b");
    assert.equal(h.client.canSpeculate(), true);

    const pushTone = (workletNode, freqHz, count, offsetFrames, sampleRate = 48000) => {
      const frameSamples = Math.round((sampleRate * 20) / 1000);
      for (let f = 0; f < count; f += 1) {
        const pcm = new Float32Array(frameSamples);
        const base = (offsetFrames + f) * frameSamples;
        for (let i = 0; i < frameSamples; i += 1) {
          pcm[i] = 0.25 * Math.sin((2 * Math.PI * freqHz * (base + i)) / sampleRate);
        }
        workletNode.emitFrame(pcm);
      }
    };
    const pushSilence = (workletNode, count, sampleRate = 48000) => {
      const silence = new Float32Array(Math.round((sampleRate * 20) / 1000));
      for (let f = 0; f < count; f += 1) {
        workletNode.emitFrame(silence);
      }
    };

    // 2. Turn 1 (resumed speech -> preview(0) [202] -> revoke(0) [204] -> preview(1) [202] -> final -> /presented [204] -> /ack [200])
    //    with quantized performance.now() AND live compiled Go WASM exportRedactedTelemetry().
    await h.client.startListening();
    pushTone(h.createdWorklets[0], 440, 20, 0);   // 400 ms speech
    pushSilence(h.createdWorklets[0], 16);         // 320 ms pause -> preview(0)
    await sleep(20);
    pushSilence(h.createdWorklets[0], 5);          // total 420 ms pause
    pushTone(h.createdWorklets[0], 660, 20, 41);   // 400 ms resumed -> revoke(0)
    await sleep(15);
    pushSilence(h.createdWorklets[0], 16);         // 320 ms pause -> preview(1)
    await sleep(20);
    pushSilence(h.createdWorklets[0], 19);         // total 700 ms pause -> final
    await waitForFinalTurnDone(h.client, () => finalTranscriptCount === 1);
    assert.equal(
      lastTranscript,
      "So, what's on your mind?",
      `mixed delta+phrase stream must render exact accumulated deltas without duplication: got ${JSON.stringify(lastTranscript)}`,
    );
    const turn1Card = cardMap.get(`${h.client.currentTurnId}:assistant`);
    assert.ok(turn1Card, "turn 1 assistant card must exist");
    assert.equal(turn1Card.body.textContent, "So, what's on your mind?");
    assert.equal(h.client.localLatches.size, 1, "single F1 latch on mixed stream");
    assert.equal(h.client.telemetry.presented_latched, true);
    assert.equal(h.client.ackPending, false);
    assert.equal(h.client.canSpeculate(), true);

    const tel = h.client.exportRedactedTelemetry();
    assert.ok(tel.tap_ns < tel.usable_frame_ns);
    assert.ok(tel.speculative_trigger_ns < tel.resume_ns);
    assert.ok(tel.resume_ns < tel.revoke_sent_ns);
    assert.ok(tel.revoke_sent_ns < tel.final_send_ns);
    assert.ok(tel.final_send_ns < tel.first_heard_ns);
    assert.ok(tel.first_heard_ns < tel.playback_end_ns);
    assert.ok(tel.playback_end_ns < tel.ack_ns);
    assert.ok(tel.f2_trace.turn_id >= 1);

    // 3. Online clearSession() against REAL Go turn.Server /clear -> Turn 2 MUST get 204 on /presented & 200 on /ack!
    const sidBeforeOnlineClear = h.client.sessionId;
    await h.client.clearSession();
    assert.equal(h.client.sessionId, sidBeforeOnlineClear, "online /clear preserves sessionId synced with server");
    assert.equal(h.client.epoch, 2, "online /clear adopts server ClearResponse epoch=2");
    assert.equal(h.client.ackPending, false);
    assert.equal(h.client.canSpeculate(), true);

    await h.client.startListening();
    pushTone(h.createdWorklets[1], 440, 20, 0);
    pushSilence(h.createdWorklets[1], 16);
    await sleep(20);
    pushSilence(h.createdWorklets[1], 19);
    await waitForFinalTurnDone(h.client, () => finalTranscriptCount === 2);
    assert.equal(h.client.ackPending, false, "post-online-clear turn must commit /ack cleanly without 409");
    assert.equal(h.client.canSpeculate(), true);

    // 4. Offline /clear (server returns 503 for 2nd /clear) -> fresh UUID with epoch=1 -> Turn 3 succeeds!
    const sidBeforeOfflineClear = h.client.sessionId;
    await h.client.clearSession();
    assert.notEqual(h.client.sessionId, sidBeforeOfflineClear, "failed /clear must rotate sessionId");
    assert.equal(h.client.epoch, 1, "failed /clear must reset epoch=1 for new session");
    assert.equal(h.client.generation, 1);

    await h.client.startListening();
    pushTone(h.createdWorklets[2], 440, 20, 0);
    pushSilence(h.createdWorklets[2], 16);
    await sleep(20);
    pushSilence(h.createdWorklets[2], 19);
    await waitForFinalTurnDone(h.client, () => finalTranscriptCount === 3);
    assert.equal(lastTranscript, "So, what's on your mind?");
    assert.equal(cardMap.get(`${h.client.currentTurnId}:assistant`).body.textContent, "So, what's on your mind?");
    assert.equal(h.client.ackPending, false, "post-offline-clear turn must commit /ack cleanly on new session epoch=1");
    assert.equal(h.client.canSpeculate(), true);

    const cardTextB64 = Buffer.from(lastTranscript, "utf8").toString("base64");
    console.log(
      `E2E_REAL_SERVER_PASS turns=${finalTranscriptCount} online_session=${sidBeforeOnlineClear} offline_rotated_session=${h.client.sessionId} card_text_b64=${cardTextB64}`,
    );
  } finally {
    if (origPerf) {
      if (origNowDesc) {
        Object.defineProperty(origPerf, "now", origNowDesc);
      } else {
        delete origPerf.now;
      }
    }
  }
}

async function runRealServerDeferredPlaybackE2E(serverUrl) {
  const { wasm } = await loadOptionalCompiledWasm();
  assert.ok(wasm, "ADA_WASM_PATH and GO_WASM_EXEC_JS required for deferred playback E2E test");

  const waitUntil = async (pred, label) => {
    for (let i = 0; i < 200; i += 1) {
      await flushMicrotasks(8);
      if (pred()) {
        return;
      }
      await sleep(10);
    }
    throw new Error(`timed out waiting for ${label}`);
  };

  let finalAssistantText = "";
  const h = makeHarness({
    wasm,
    autoCompletePlayback: false,
    fetchImpl: globalThis.fetch.bind(globalThis),
  });
  h.client.apiBase = serverUrl.replace(/\/+$/, "");
  h.client.onTranscript = (item) => {
    if (item && item.role === "assistant" && item.final) {
      finalAssistantText = item.text;
    }
  };
  h.client.setArm("P300");
  h.client.setConsented(true);

  const health = await h.client.checkHealth();
  assert.equal(health.status, "ok");

  const driveTurn = async (idx) => {
    await h.client.startListening();
    driveSpeechAndPauseFrames(h.createdWorklets[idx]);
  };

  // Turn 1: Server streams full response + end, but user calls stopTurn() BEFORE playback completes.
  // Result: /stop sent, ZERO /ack sent, late onend ignored, server history MUST remain 0.
  await driveTurn(0);
  await waitUntil(() => h.fakeSpeech.utterances.length === 1, "turn 1 utterance queued");
  assert.equal(h.client.playbackActive, true);
  assert.equal(h.client.telemetry.playback_end_ns, undefined);
  assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0);
  await h.client.stopTurn("user_stop");
  await flushMicrotasks(24);
  h.fakeSpeech.utterances[0].fireStaleEnd();
  await flushMicrotasks(24);
  assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0);

  // Turn 2: Server streams full response + end, then playback fails via onerror.
  // Result: negative POST /ack (playback_ok=false) -> 409 discard, server history MUST remain 0.
  await driveTurn(1);
  await waitUntil(() => h.fakeSpeech.utterances.length === 2, "turn 2 utterance queued");
  assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 0);
  h.fakeSpeech.utterances[1].fail("audio-hardware");
  await waitUntil(
    () => h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length === 1 && !h.client.ackPending,
    "turn 2 negative ack discard",
  );
  assert.equal(JSON.parse(h.fetchCalls.filter((c) => c.url.endsWith("/ack"))[0].body).playback_ok, false);
  assert.equal(h.client.telemetry.playback_end_ns, undefined);

  // Turn 3: Server streams full response + end, playback actually drains -> positive POST /ack -> 200 OK.
  // Result: ONLY Turn 3 commits to server history!
  await driveTurn(2);
  await waitUntil(() => h.fakeSpeech.utterances.length === 3, "turn 3 utterance queued");
  assert.equal(h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length, 1, "turn 3 must not ack before onend");
  h.fakeSpeech.utterances[2].start();
  h.fakeSpeech.utterances[2].end();
  await waitUntil(
    () => h.fetchCalls.filter((c) => c.url.endsWith("/ack")).length === 2 && !h.client.ackPending,
    "turn 3 positive ack commit",
  );
  const acks = h.fetchCalls.filter((c) => c.url.endsWith("/ack"));
  assert.equal(JSON.parse(acks[1].body).playback_ok, true);
  assert.equal(finalAssistantText, "Completed turn three reply.", "final card text must not duplicate delta+phrase");
  assert.ok(h.client.telemetry.playback_end_ns > 0);
  assert.ok(h.client.telemetry.ack_ns > h.client.telemetry.playback_end_ns);

  const cardTextB64 = Buffer.from(finalAssistantText, "utf8").toString("base64");
  console.log(
    `E2E_DEFERRED_PLAYBACK_PASS session=${h.client.sessionId} committed_turn=${h.client.currentTurnId} card_text_b64=${cardTextB64}`,
  );
}

const entry = process.env.ADA_E2E_SERVER_URL
  ? process.env.ADA_E2E_MODE === "playback_interrupt"
    ? runRealServerDeferredPlaybackE2E(process.env.ADA_E2E_SERVER_URL)
    : runRealServerE2E(process.env.ADA_E2E_SERVER_URL)
  : runSuite();

entry
  .then(() => {
    // Exit cleanly so the compiled Go WASM `select {}` runtime does not keep Node open.
    process.exit(0);
  })
  .catch((err) => {
    console.error("FAIL:", err);
    process.exit(1);
  });
