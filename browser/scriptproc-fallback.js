// Minimal ScriptProcessorNode fallback binding when AudioWorklet is unavailable.
// Slices oversized callbacks (2048 or 4096 samples) strictly into sequential
// 20 ms frame packets so decision timing relies exclusively on the 20 ms frame
// cursor in Go WASM and never peeks ahead at future samples in the same callback.

import { FRAME_DURATION_MS } from "./capture-worklet.js";

export function createScriptProcessorCapture({
  audioContext,
  sourceNode,
  bufferSize = 2048,
  epoch = 0,
  turnId = "",
  onFrame,
  onError,
}) {
  if (!audioContext || typeof audioContext.createScriptProcessor !== "function") {
    throw new Error("ScriptProcessorNode fallback unavailable in this AudioContext");
  }
  const sampleRate = audioContext.sampleRate || 48000;
  const frameSamples = Math.round((sampleRate * FRAME_DURATION_MS) / 1000);
  const processor = audioContext.createScriptProcessor(bufferSize, 1, 1);
  // Silent sink gain node keeps ScriptProcessor ticking without playing mic audio out.
  const silentGain = audioContext.createGain();
  silentGain.gain.value = 0;

  let active = true;
  let frameIndex = 0;
  let pending = new Float32Array(frameSamples);
  let filled = 0;
  let totalEmittedSamples = 0;

  processor.onaudioprocess = (event) => {
    if (!active) {
      return;
    }
    try {
      const ch0 = event.inputBuffer.getChannelData(0);
      const callbackStartSec = typeof audioContext.currentTime === "number"
        ? audioContext.currentTime
        : totalEmittedSamples / sampleRate;

      let offset = 0;
      while (offset < ch0.length) {
        const need = frameSamples - filled;
        const take = Math.min(need, ch0.length - offset);
        pending.set(ch0.subarray(offset, offset + take), filled);
        filled += take;
        offset += take;

        if (filled === frameSamples) {
          const samples = new Float32Array(pending);
          let sumSq = 0;
          let allZero = true;
          for (let i = 0; i < samples.length; i += 1) {
            const s = samples[i];
            if (s !== 0) {
              allZero = false;
            }
            sumSq += s * s;
          }
          const rms = Math.sqrt(sumSq / samples.length);
          totalEmittedSamples += frameSamples;
          const frameTimeNs = Math.round((totalEmittedSamples / sampleRate) * 1e9);
          if (typeof onFrame === "function") {
            onFrame({
              type: "frame",
              processor: "script_processor",
              epoch,
              turnId,
              frameIndex,
              sampleRate,
              timestampNs: frameTimeNs,
              contextTimeSec: callbackStartSec,
              rms,
              allZero,
              samples,
            });
          }
          frameIndex += 1;
          filled = 0;
        }
      }
    } catch (err) {
      if (typeof onError === "function") {
        onError(err);
      }
    }
  };

  sourceNode.connect(processor);
  processor.connect(silentGain);
  silentGain.connect(audioContext.destination);

  return {
    processorKind: "script_processor",
    frameSamples,
    stop() {
      if (!active) {
        return;
      }
      active = false;
      processor.onaudioprocess = null;
      pending.fill(0);
      filled = 0;
      try {
        sourceNode.disconnect(processor);
      } catch (_) {}
      try {
        processor.disconnect();
      } catch (_) {}
      try {
        silentGain.disconnect();
      } catch (_) {}
    },
  };
}
