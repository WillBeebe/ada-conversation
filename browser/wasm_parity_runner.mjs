// Cross-language JS packetization + compiled Go WASM parity runner.
// Executed by `browser/parity_test.go` via Node + Go's wasm_exec.js to prove that
// real JS packetizers (`FrameAccumulator` in capture-worklet.js and
// `createScriptProcessorCapture` in scriptproc-fallback.js) feeding the compiled
// Go WASM exports (`globalThis.AdaCaptureWASM`) emit bit-for-bit identical 16 kHz
// mono PCM16 WAV bytes and Ada 07 preview/revoke/final timelines compared to native Go.

import fs from "node:fs";
import vm from "node:vm";

import { FRAME_DURATION_MS, FrameAccumulator } from "./capture-worklet.js";
import { createScriptProcessorCapture } from "./scriptproc-fallback.js";

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function decodeBase64Float32LE(b64) {
  const buf = Buffer.from(b64, "base64");
  if (buf.byteLength % 4 !== 0) {
    throw new Error(`invalid float32 PCM byte length: ${buf.byteLength}`);
  }
  const out = new Float32Array(buf.byteLength / 4);
  for (let i = 0; i < out.length; i += 1) {
    out[i] = buf.readFloatLE(i * 4);
  }
  return out;
}

async function loadCompiledWasm() {
  const wasmPath = process.env.ADA_WASM_PATH;
  const wasmExecPath = process.env.GO_WASM_EXEC_JS;
  if (!wasmPath || !wasmExecPath) {
    throw new Error("ADA_WASM_PATH and GO_WASM_EXEC_JS must be set");
  }
  const execCode = fs.readFileSync(wasmExecPath, "utf8");
  vm.runInThisContext(execCode, { filename: wasmExecPath });
  const go = new globalThis.Go();
  const wasmBytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(wasmBytes, go.importObject);
  go.run(instance);
  for (let i = 0; i < 100 && !globalThis.AdaCaptureWASM; i += 1) {
    await sleep(5);
  }
  if (!globalThis.AdaCaptureWASM) {
    throw new Error("AdaCaptureWASM did not register after instantiating compiled WASM");
  }
  return globalThis.AdaCaptureWASM;
}

function runFixtureThroughJSAndWasm(wasm, fixture) {
  const pcm = decodeBase64Float32LE(fixture.pcm_f32_base64);
  const sampleRate = fixture.sample_rate;
  const expectedFrameSamples = Math.round((sampleRate * FRAME_DURATION_MS) / 1000);
  const chunkSamples = fixture.chunk_samples > 0 ? fixture.chunk_samples : expectedFrameSamples;

  const detRes = wasm.createDetector(
    JSON.stringify({
      sample_rate: sampleRate,
      arm: fixture.arm,
      mode: fixture.mode,
      enabled: fixture.arm !== "S0",
      consented: true,
      source_mic: true,
      private_route: true,
      backend_compatible: true,
    }),
  );
  if (!detRes || !detRes.ok) {
    throw new Error(`createDetector(${fixture.id}) failed: ${detRes && detRes.error}`);
  }
  const detId = detRes.id;

  const allEvents = [];
  let emittedFrames = 0;
  let lastTimestampNs = -1;
  let lastFrameIndex = -1;

  const handleFrame = (frame) => {
    if (!frame || frame.type !== "frame") {
      throw new Error(`fixture ${fixture.id}: unexpected frame packet`);
    }
    if (frame.samples.length !== expectedFrameSamples) {
      throw new Error(
        `fixture ${fixture.id}: expected ${expectedFrameSamples} samples per 20ms frame, got ${frame.samples.length}`,
      );
    }
    if (frame.frameIndex !== lastFrameIndex + 1) {
      throw new Error(
        `fixture ${fixture.id}: non-monotonic frameIndex ${frame.frameIndex} after ${lastFrameIndex}`,
      );
    }
    if (frame.timestampNs <= lastTimestampNs) {
      throw new Error(
        `fixture ${fixture.id}: non-monotonic timestampNs ${frame.timestampNs} after ${lastTimestampNs}`,
      );
    }
    lastFrameIndex = frame.frameIndex;
    lastTimestampNs = frame.timestampNs;
    emittedFrames += 1;

    const stepRes = wasm.processDetectorChunk(detId, frame.samples);
    if (!stepRes || !stepRes.ok) {
      throw new Error(`processDetectorChunk(${fixture.id}) failed: ${stepRes && stepRes.error}`);
    }
    const evs = JSON.parse(stepRes.events_json);
    for (const ev of evs) {
      allEvents.push(ev);
    }
  };

  try {
    if (fixture.mode === "audio_worklet") {
      const acc = new FrameAccumulator(sampleRate, 1, fixture.id);
      for (let off = 0; off < pcm.length; off += chunkSamples) {
        const end = Math.min(off + chunkSamples, pcm.length);
        const slice = pcm.subarray(off, end);
        const frames = acc.push(slice, off / sampleRate);
        for (const frame of frames) {
          if (frame.processor !== "audio_worklet") {
            throw new Error(`fixture ${fixture.id}: expected processor audio_worklet, got ${frame.processor}`);
          }
          handleFrame(frame);
        }
      }
      acc.stop();
    } else if (fixture.mode === "script_processor") {
      let processorNode = null;
      let callbackErr = null;
      const fakeAudioContext = {
        sampleRate,
        currentTime: 0,
        destination: { kind: "destination" },
        createScriptProcessor(bufSize) {
          processorNode = {
            bufferSize: bufSize,
            onaudioprocess: null,
            connect() {},
            disconnect() {},
          };
          return processorNode;
        },
        createGain() {
          return {
            gain: { value: 1 },
            connect() {},
            disconnect() {},
          };
        },
      };
      const fakeSource = {
        connect() {},
        disconnect() {},
      };
      const cap = createScriptProcessorCapture({
        audioContext: fakeAudioContext,
        sourceNode: fakeSource,
        bufferSize: chunkSamples,
        epoch: 1,
        turnId: fixture.id,
        onFrame: (frame) => {
          if (frame.processor !== "script_processor") {
            throw new Error(`fixture ${fixture.id}: expected processor script_processor, got ${frame.processor}`);
          }
          handleFrame(frame);
        },
        onError: (err) => {
          callbackErr = err;
        },
      });
      if (!processorNode || typeof processorNode.onaudioprocess !== "function") {
        throw new Error(`fixture ${fixture.id}: ScriptProcessor callback not attached`);
      }
      for (let off = 0; off < pcm.length; off += chunkSamples) {
        const end = Math.min(off + chunkSamples, pcm.length);
        const slice = pcm.subarray(off, end);
        fakeAudioContext.currentTime = off / sampleRate;
        processorNode.onaudioprocess({
          inputBuffer: {
            getChannelData(ch) {
              if (ch !== 0) {
                throw new Error(`unexpected channel ${ch}`);
              }
              return slice;
            },
          },
        });
        if (callbackErr) {
          throw callbackErr;
        }
      }
      cap.stop();
    } else {
      throw new Error(`unsupported capture mode ${fixture.mode}`);
    }

    // Also exercise direct WASM buildCanonicalWAV + equalPCM16WAV export on the same PCM.
    const directWavRes = wasm.buildCanonicalWAV(pcm, sampleRate);
    if (!directWavRes || !directWavRes.ok || !directWavRes.wav) {
      throw new Error(`buildCanonicalWAV(${fixture.id}) failed: ${directWavRes && directWavRes.error}`);
    }
    const selfEq = wasm.equalPCM16WAV(directWavRes.wav, directWavRes.wav);
    if (!selfEq) {
      throw new Error(`equalPCM16WAV self-check failed for ${fixture.id}`);
    }
    const directWavBase64 = Buffer.from(directWavRes.wav).toString("base64");

    return {
      id: fixture.id,
      mode: fixture.mode,
      sample_rate: sampleRate,
      emitted_frames: emittedFrames,
      events: allEvents,
      direct_canonical_wav_base64: directWavBase64,
    };
  } finally {
    wasm.destroyDetector(detId);
  }
}

async function main() {
  const inputRaw = fs.readFileSync(0, "utf8");
  const req = JSON.parse(inputRaw);
  const wasm = await loadCompiledWasm();
  const results = [];
  for (const fixture of req.fixtures) {
    results.push(runFixtureThroughJSAndWasm(wasm, fixture));
  }
  const payload = JSON.stringify({ protocol_version: wasm.protocolVersion, results });
  await new Promise((resolve, reject) => {
    process.stdout.write(payload, (err) => (err ? reject(err) : resolve()));
  });
}

main()
  .then(() => {
    process.exit(0);
  })
  .catch((err) => {
    console.error(err && err.stack ? err.stack : String(err));
    process.exit(1);
  });
