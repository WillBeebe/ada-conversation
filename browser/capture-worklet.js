// Minimal Web Audio AudioWorkletProcessor binding for Ada capture.
// Accumulates render quanta into exact 20 ms frames using monotonic worklet
// sample/frame counters (never callback array length) and forwards copied PCM
// frames to the main thread for Go WASM capture processing and F2 handshake.

export const FRAME_DURATION_MS = 20;

export class FrameAccumulator {
  constructor(sampleRate, epoch = 0, turnId = "") {
    this.sampleRate = sampleRate > 0 ? sampleRate : 48000;
    this.frameSamples = Math.round((this.sampleRate * FRAME_DURATION_MS) / 1000);
    this.epoch = epoch;
    this.turnId = turnId;
    this.buffer = new Float32Array(this.frameSamples);
    this.filled = 0;
    this.frameIndex = 0;
    this.totalSamples = 0;
    this.active = true;
  }

  reset(epoch = this.epoch, turnId = this.turnId) {
    this.epoch = epoch;
    this.turnId = turnId;
    this.buffer.fill(0);
    this.filled = 0;
    this.frameIndex = 0;
    this.totalSamples = 0;
    this.active = true;
  }

  stop() {
    this.active = false;
    this.buffer.fill(0);
    this.filled = 0;
  }

  push(channelData, baseTimeSec = 0) {
    if (!this.active || !channelData || channelData.length === 0) {
      return [];
    }
    const frames = [];
    let offset = 0;
    while (offset < channelData.length) {
      const need = this.frameSamples - this.filled;
      const take = Math.min(need, channelData.length - offset);
      this.buffer.set(channelData.subarray(offset, offset + take), this.filled);
      this.filled += take;
      offset += take;
      this.totalSamples += take;

      if (this.filled === this.frameSamples) {
        const samples = new Float32Array(this.buffer);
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
        // Strictly monotonic sample-derived cursor time (never callback array length).
        const cursorTimeSec = this.totalSamples / this.sampleRate;
        frames.push({
          type: "frame",
          processor: "audio_worklet",
          epoch: this.epoch,
          turnId: this.turnId,
          frameIndex: this.frameIndex,
          sampleRate: this.sampleRate,
          timestampNs: Math.round(cursorTimeSec * 1e9),
          contextTimeSec: baseTimeSec,
          rms,
          allZero,
          samples,
        });
        this.frameIndex += 1;
        this.filled = 0;
      }
    }
    return frames;
  }
}

if (typeof AudioWorkletProcessor !== "undefined" && typeof registerProcessor === "function") {
  class AdaCaptureWorkletProcessor extends AudioWorkletProcessor {
    constructor(options) {
      super();
      const opts = (options && options.processorOptions) || {};
      const rate = typeof sampleRate === "number" ? sampleRate : 48000;
      this.acc = new FrameAccumulator(rate, opts.epoch || 0, opts.turnId || "");
      this.port.onmessage = (event) => {
        const msg = event.data || {};
        if (msg.type === "reset") {
          this.acc.reset(msg.epoch || 0, msg.turnId || "");
        } else if (msg.type === "stop") {
          this.acc.stop();
        }
      };
    }

    process(inputs) {
      if (!this.acc.active) {
        return false;
      }
      const input = inputs && inputs[0];
      const ch0 = input && input[0];
      if (!ch0 || ch0.length === 0) {
        return true;
      }
      const nowSec = typeof currentTime === "number" ? currentTime : 0;
      const frames = this.acc.push(ch0, nowSec);
      for (const frame of frames) {
        this.port.postMessage(frame, [frame.samples.buffer]);
      }
      return true;
    }
  }

  registerProcessor("ada-capture-processor", AdaCaptureWorkletProcessor);
}
