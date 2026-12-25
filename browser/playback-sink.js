// Pluggable browser playback sink with real Web Audio (AudioBufferSourceNode)
// and SpeechSynthesis completion contracts.
//
// Positive playback completion (onClausePlayed / waitForDrain ok=true) fires
// strictly when queued audio/utterance playback actually drains without
// cancellation or error. When no playback backend is available, the sink fails
// closed (playback_unavailable) and never synthesizes a false completion.

function createDeferred() {
  let resolve;
  const promise = new Promise((res) => {
    resolve = res;
  });
  return { promise, resolve };
}

export function createBrowserPlaybackSink(options = {}) {
  const getAudioContext =
    typeof options.getAudioContext === "function" ? options.getAudioContext : () => null;
  const hasExplicitSynth = Object.prototype.hasOwnProperty.call(options, "speechSynthesis");
  const hasExplicitUtt = Object.prototype.hasOwnProperty.call(options, "SpeechSynthesisUtterance");

  const getSpeechSynthesis = () =>
    hasExplicitSynth ? options.speechSynthesis : (globalThis.speechSynthesis || null);
  const getUtteranceClass = () =>
    hasExplicitUtt ? options.SpeechSynthesisUtterance : (globalThis.SpeechSynthesisUtterance || null);

  let activeTurn = null;

  function beginTurn(ctx = {}) {
    if (activeTurn && !activeTurn.isSettled()) {
      activeTurn.cancel("superseded");
    }

    const drainDeferred = createDeferred();
    const queue = [];
    let inFlight = null;
    let enqueuedCount = 0;
    let playedClauses = 0;
    let playedChars = 0;
    let streamEnded = false;
    let cancelled = false;
    let failed = false;
    let settled = false;
    let usedSpeech = false;

    const isActive = () => !cancelled && !failed && !settled;

    const settle = (result) => {
      if (settled) {
        return;
      }
      settled = true;
      if (activeTurn === handle) {
        activeTurn = null;
      }
      drainDeferred.resolve(result);
    };

    const stopInFlight = (shouldCancelSynth) => {
      const flight = inFlight;
      inFlight = null;
      if (flight && flight.kind === "webaudio" && flight.source) {
        flight.source.onended = null;
        try {
          if (typeof flight.source.stop === "function") {
            flight.source.stop();
          }
        } catch (_) {}
        try {
          if (typeof flight.source.disconnect === "function") {
            flight.source.disconnect();
          }
        } catch (_) {}
      } else if (flight && flight.kind === "speech" && flight.utterance) {
        flight.utterance.onstart = null;
        flight.utterance.onend = null;
        flight.utterance.onerror = null;
      }
      if (shouldCancelSynth && usedSpeech) {
        const synth = getSpeechSynthesis();
        try {
          if (synth && typeof synth.cancel === "function") {
            synth.cancel();
          }
        } catch (_) {}
      }
    };

    const fail = (reason) => {
      if (!isActive()) {
        return;
      }
      failed = true;
      queue.length = 0;
      stopInFlight(true);
      if (typeof ctx.onError === "function") {
        ctx.onError(reason);
      }
      settle({
        ok: false,
        cancelled: false,
        error: reason,
        playedClauses,
        playedChars,
      });
    };

    const pump = () => {
      if (!isActive() || inFlight) {
        return;
      }
      if (queue.length === 0) {
        if (streamEnded) {
          if (playedClauses > 0 && playedChars > 0) {
            settle({
              ok: true,
              cancelled: false,
              playedClauses,
              playedChars,
            });
          } else {
            settle({
              ok: false,
              cancelled: false,
              empty: true,
              playedClauses,
              playedChars,
            });
          }
        }
        return;
      }

      const item = queue.shift();

      // Path 1: Web Audio PCM / AudioBuffer playback.
      if (item.audioBuffer || item.pcm) {
        const audioCtx = getAudioContext();
        if (
          !audioCtx ||
          typeof audioCtx.createBufferSource !== "function" ||
          (!item.audioBuffer && typeof audioCtx.createBuffer !== "function")
        ) {
          fail("web_audio_unavailable");
          return;
        }
        if (typeof ctx.onAudioReceipt === "function") {
          ctx.onAudioReceipt({ index: item.index, text: item.text });
        }
        let buffer = item.audioBuffer;
        if (!buffer) {
          const sr = item.sampleRate > 0 ? item.sampleRate : (audioCtx.sampleRate || 48000);
          buffer = audioCtx.createBuffer(1, item.pcm.length, sr);
          buffer.getChannelData(0).set(item.pcm);
        }
        const source = audioCtx.createBufferSource();
        source.buffer = buffer;
        if (typeof source.connect === "function" && audioCtx.destination) {
          source.connect(audioCtx.destination);
        }

        const flight = { kind: "webaudio", source, item, started: false };
        inFlight = flight;

        const emitStarted = () => {
          if (flight.started || !isActive() || inFlight !== flight) {
            return;
          }
          flight.started = true;
          if (typeof ctx.onClauseStarted === "function") {
            ctx.onClauseStarted({ index: item.index, text: item.text });
          }
        };

        source.onended = () => {
          if (!isActive() || inFlight !== flight) {
            return;
          }
          emitStarted();
          inFlight = null;
          playedClauses += 1;
          const weight =
            item.text.length > 0
              ? item.text.length
              : (item.pcm ? item.pcm.length : (item.audioBuffer && item.audioBuffer.length ? item.audioBuffer.length : 1));
          playedChars += weight;
          if (typeof ctx.onClausePlayed === "function") {
            ctx.onClausePlayed({ index: item.index, text: item.text, playedClauses });
          }
          pump();
        };

        if (typeof ctx.onAudioScheduled === "function") {
          ctx.onAudioScheduled({ index: item.index, text: item.text });
        }
        try {
          source.start();
        } catch (err) {
          fail((err && err.message) || "web_audio_start_failed");
          return;
        }
        emitStarted();
        return;
      }

      // Path 2: Browser SpeechSynthesis utterance playback.
      const synth = getSpeechSynthesis();
      const UttCtor = getUtteranceClass();
      if (!synth || typeof synth.speak !== "function" || typeof UttCtor !== "function") {
        // Fail closed: never synthesize false completion when no output sink exists.
        fail("playback_unavailable");
        return;
      }

      const utterance = new UttCtor(item.text);
      const flight = { kind: "speech", utterance, item, started: false };
      inFlight = flight;
      usedSpeech = true;

      const emitStarted = () => {
        if (flight.started || !isActive() || inFlight !== flight) {
          return;
        }
        flight.started = true;
        if (typeof ctx.onClauseStarted === "function") {
          ctx.onClauseStarted({ index: item.index, text: item.text });
        }
      };

      utterance.onstart = () => {
        emitStarted();
      };
      utterance.onend = () => {
        if (!isActive() || inFlight !== flight) {
          return;
        }
        inFlight = null;
        playedClauses += 1;
        playedChars += item.text.length;
        if (typeof ctx.onClausePlayed === "function") {
          ctx.onClausePlayed({ index: item.index, text: item.text, playedClauses });
        }
        pump();
      };
      utterance.onerror = (ev) => {
        if (!isActive() || inFlight !== flight) {
          return;
        }
        const reason =
          (ev && typeof ev.error === "string" && ev.error) ||
          (ev && typeof ev.message === "string" && ev.message) ||
          "speech_synthesis_error";
        fail(reason);
      };

      try {
        synth.speak(utterance);
      } catch (err) {
        fail((err && err.message) || "speech_synthesis_speak_failed");
      }
    };

    const handle = {
      turnId: ctx.turnId || null,
      sessionId: ctx.sessionId || null,
      epoch: ctx.epoch || 0,
      enqueueClause(clause) {
        if (!isActive() || streamEnded || !clause) {
          return false;
        }
        const text = typeof clause.text === "string" ? clause.text.trim() : "";
        const audioBuffer = clause.audioBuffer || null;
        const pcm = clause.pcm && clause.pcm.length > 0 ? clause.pcm : null;
        const sampleRate =
          typeof clause.sampleRate === "number" && clause.sampleRate > 0 ? clause.sampleRate : 48000;
        if (!text && !audioBuffer && !pcm) {
          return false;
        }
        enqueuedCount += 1;
        queue.push({ index: enqueuedCount, text, audioBuffer, pcm, sampleRate });
        pump();
        return true;
      },
      markStreamEnd() {
        if (!isActive() || streamEnded) {
          return;
        }
        streamEnded = true;
        pump();
      },
      cancel(reason = "cancelled") {
        if (settled) {
          return;
        }
        cancelled = true;
        queue.length = 0;
        stopInFlight(true);
        settle({
          ok: false,
          cancelled: true,
          reason,
          playedClauses,
          playedChars,
        });
      },
      hasPlayableContent() {
        return enqueuedCount > 0;
      },
      isSettled() {
        return settled;
      },
      waitForDrain() {
        return drainDeferred.promise;
      },
    };

    activeTurn = handle;
    return handle;
  }

  function cancel(turnId = null, reason = "cancelled") {
    if (!activeTurn) {
      return;
    }
    if (turnId && activeTurn.turnId && activeTurn.turnId !== turnId) {
      return;
    }
    activeTurn.cancel(reason);
  }

  return {
    beginTurn,
    cancel,
  };
}
