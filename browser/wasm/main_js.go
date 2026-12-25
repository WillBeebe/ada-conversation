//go:build js && wasm

package main

import (
	"encoding/binary"
	"math"
	"syscall/js"

	"github.com/WillBeebe/ada-conversation/browser"
	"github.com/WillBeebe/ada-conversation/capture"
)

func float32SliceFromJS(v js.Value) []float32 {
	if v.IsUndefined() || v.IsNull() {
		return nil
	}
	byteLen := v.Get("byteLength").Int()
	if byteLen > 0 && byteLen%4 == 0 && v.Get("BYTES_PER_ELEMENT").Int() == 4 {
		// Copy Float32Array backing bytes directly in one bridge transfer.
		uint8Ctor := js.Global().Get("Uint8Array")
		srcBytes := uint8Ctor.New(v.Get("buffer"), v.Get("byteOffset"), byteLen)
		raw := make([]byte, byteLen)
		js.CopyBytesToGo(raw, srcBytes)
		out := make([]float32, byteLen/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4 : i*4+4]))
		}
		return out
	}
	n := v.Length()
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = float32(v.Index(i).Float())
	}
	return out
}

func jsFloat32ArrayFromSlice(s []float32) js.Value {
	f32Ctor := js.Global().Get("Float32Array")
	if len(s) == 0 {
		return f32Ctor.New(0)
	}
	raw := make([]byte, len(s)*4)
	for i, v := range s {
		binary.LittleEndian.PutUint32(raw[i*4:i*4+4], math.Float32bits(v))
	}
	u8 := js.Global().Get("Uint8Array").New(len(raw))
	js.CopyBytesToJS(u8, raw)
	return f32Ctor.New(u8.Get("buffer"), 0, len(s))
}

func bytesFromJS(v js.Value) []byte {
	if v.IsUndefined() || v.IsNull() {
		return nil
	}
	n := v.Get("byteLength").Int()
	if n <= 0 {
		return nil
	}
	buf := make([]byte, n)
	js.CopyBytesToGo(buf, v)
	return buf
}

func jsUint8ArrayFromBytes(b []byte) js.Value {
	u8 := js.Global().Get("Uint8Array").New(len(b))
	if len(b) > 0 {
		js.CopyBytesToJS(u8, b)
	}
	return u8
}

func jsErrorResult(err error) map[string]any {
	return map[string]any{"ok": false, "error": err.Error()}
}

func main() {
	bridge := NewWasmBridge()

	api := map[string]any{
		"protocolVersion":     browser.ProtocolVersion,
		"canonicalSampleRate": capture.CanonicalSampleRate,
		"frameMS":             capture.FrameMS,
		"endpointGateMS":      capture.EndpointGateMS,
		"onsetMarginMS":       capture.OnsetMarginMS,
		"releaseTailMS":       capture.ReleaseTailMS,
		"frozenVoiceSHA256":   browser.FrozenVoiceWorkerSHA256,

		"trimSlice": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 4 {
				return jsErrorResult(errArgCount("trimSlice", 4))
			}
			out := bridge.TrimSlice(float32SliceFromJS(args[0]), args[1].Int(), args[2].Int(), args[3].Int())
			return jsFloat32ArrayFromSlice(out)
		}),
		"resampleSinc": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 3 {
				return jsErrorResult(errArgCount("resampleSinc", 3))
			}
			out := bridge.ResampleSinc(float32SliceFromJS(args[0]), args[1].Int(), args[2].Int())
			return jsFloat32ArrayFromSlice(out)
		}),
		"encodeWAVPCM16": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 2 {
				return jsErrorResult(errArgCount("encodeWAVPCM16", 2))
			}
			wav, err := bridge.EncodeWAVPCM16(float32SliceFromJS(args[0]), args[1].Int())
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "wav": jsUint8ArrayFromBytes(wav)}
		}),
		"buildCanonicalWAV": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 2 {
				return jsErrorResult(errArgCount("buildCanonicalWAV", 2))
			}
			wav, err := bridge.BuildCanonicalWAV(float32SliceFromJS(args[0]), args[1].Int())
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "wav": jsUint8ArrayFromBytes(wav)}
		}),
		"equalPCM16WAV": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 2 {
				return false
			}
			return bridge.EqualPCM16WAV(bytesFromJS(args[0]), bytesFromJS(args[1]))
		}),
		"createDetector": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 1 {
				return jsErrorResult(errArgCount("createDetector", 1))
			}
			id, err := bridge.CreateDetector(args[0].String())
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "id": id}
		}),
		"processDetectorChunk": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 2 {
				return jsErrorResult(errArgCount("processDetectorChunk", 2))
			}
			outJSON, err := bridge.ProcessDetectorChunk(args[0].Int(), float32SliceFromJS(args[1]))
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "events_json": outJSON}
		}),
		"setDetectorAckPending": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 2 {
				return jsErrorResult(errArgCount("setDetectorAckPending", 2))
			}
			if err := bridge.SetDetectorAckPending(args[0].Int(), args[1].Bool()); err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true}
		}),
		"detectorState": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 1 {
				return jsErrorResult(errArgCount("detectorState", 1))
			}
			stateJSON, err := bridge.DetectorStateJSON(args[0].Int())
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "state_json": stateJSON}
		}),
		"destroyDetector": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) >= 1 {
				bridge.DestroyDetector(args[0].Int())
			}
			return map[string]any{"ok": true}
		}),
		"createHandshake": js.FuncOf(func(_ js.Value, args []js.Value) any {
			cfgJSON := ""
			if len(args) >= 1 && !args[0].IsUndefined() && !args[0].IsNull() {
				cfgJSON = args[0].String()
			}
			id, err := bridge.CreateHandshake(cfgJSON)
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "id": id}
		}),
		"handshakeTap": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 2 {
				return jsErrorResult(errArgCount("handshakeTap", 2))
			}
			out, err := bridge.HandshakeTap(args[0].Int(), int64(args[1].Float()))
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "snapshot_json": out}
		}),
		"handshakePermissionPending": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 3 {
				return jsErrorResult(errArgCount("handshakePermissionPending", 3))
			}
			out, err := bridge.HandshakePermissionPending(args[0].Int(), int64(args[1].Float()), uint64(args[2].Float()))
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "snapshot_json": out}
		}),
		"handshakePermissionDenied": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 3 {
				return jsErrorResult(errArgCount("handshakePermissionDenied", 3))
			}
			out, err := bridge.HandshakePermissionDenied(args[0].Int(), int64(args[1].Float()), uint64(args[2].Float()))
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "snapshot_json": out}
		}),
		"handshakeTrackAcquired": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 4 {
				return jsErrorResult(errArgCount("handshakeTrackAcquired", 4))
			}
			out, err := bridge.HandshakeTrackAcquired(args[0].Int(), int64(args[1].Float()), uint64(args[2].Float()), args[3].String())
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "result_json": out}
		}),
		"handshakeFrame": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 8 {
				return jsErrorResult(errArgCount("handshakeFrame", 8))
			}
			out, err := bridge.HandshakeFrame(
				args[0].Int(),
				int64(args[1].Float()),
				uint64(args[2].Float()),
				float32SliceFromJS(args[3]),
				args[4].Bool(),
				args[5].Bool(),
				args[6].Bool(),
				args[7].Bool(),
			)
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "step_json": out}
		}),
		"handshakeLifecycle": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 4 {
				return jsErrorResult(errArgCount("handshakeLifecycle", 4))
			}
			out, err := bridge.HandshakeLifecycle(args[0].Int(), int64(args[1].Float()), uint64(args[2].Float()), args[3].String())
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "result_json": out}
		}),
		"handshakeReadyTonePCM": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 2 {
				return jsErrorResult(errArgCount("handshakeReadyTonePCM", 2))
			}
			pcm, err := bridge.HandshakeReadyTonePCM(args[0].Int(), args[1].Int())
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "pcm": jsFloat32ArrayFromSlice(pcm)}
		}),
		"handshakeRetainedWAV": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 2 {
				return jsErrorResult(errArgCount("handshakeRetainedWAV", 2))
			}
			out, err := bridge.HandshakeRetainedWAVBase64(args[0].Int(), args[1].Int())
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "wav_json": out}
		}),
		"handshakeSetReadyTone": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 3 {
				return jsErrorResult(errArgCount("handshakeSetReadyTone", 3))
			}
			if err := bridge.HandshakeSetReadyTone(args[0].Int(), args[1].Bool(), args[2].Bool()); err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true}
		}),
		"destroyHandshake": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) >= 1 {
				bridge.DestroyHandshake(args[0].Int())
			}
			return map[string]any{"ok": true}
		}),
		"createScheduler": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 3 {
				return jsErrorResult(errArgCount("createScheduler", 3))
			}
			id, err := bridge.CreateScheduler(args[0].String(), args[1].Int(), args[2].Int())
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "id": id}
		}),
		"schedulerSnapshot": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 1 {
				return jsErrorResult(errArgCount("schedulerSnapshot", 1))
			}
			out, err := bridge.SchedulerSnapshotJSON(args[0].Int())
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "snapshot_json": out}
		}),
		"observeFinalPresented": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 5 {
				return jsErrorResult(errArgCount("observeFinalPresented", 5))
			}
			out, err := bridge.ObserveFinalPresented(args[0].String(), args[1].String(), uint64(args[2].Float()), args[3].String(), args[4].Bool())
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "result_json": out}
		}),
		"markPresentedSynced": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) >= 3 {
				bridge.MarkPresentedSynced(args[0].String(), uint64(args[1].Float()), args[2].String())
			}
			return map[string]any{"ok": true}
		}),
		"unsyncedPresented": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 2 {
				return jsErrorResult(errArgCount("unsyncedPresented", 2))
			}
			out, err := bridge.UnsyncedPresentedJSON(args[0].String(), uint64(args[1].Float()))
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "pending_json": out}
		}),
		"clearPresentedSession": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) >= 1 {
				bridge.ClearPresentedSession(args[0].String())
			}
			return map[string]any{"ok": true}
		}),
		"setSwitch": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 2 {
				return jsErrorResult(errArgCount("setSwitch", 2))
			}
			out, err := bridge.SetSwitch(args[0].String(), args[1].Bool())
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "switches_json": out}
		}),
		"getSwitches": js.FuncOf(func(_ js.Value, _ []js.Value) any {
			out, err := bridge.SwitchesJSON()
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "switches_json": out}
		}),
		"checkD3Promotion": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 1 {
				return jsErrorResult(errArgCount("checkD3Promotion", 1))
			}
			ok, err := bridge.CheckD3Promotion(args[0].String())
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "promote": ok}
		}),
		"evaluateBargeIn": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 1 {
				return jsErrorResult(errArgCount("evaluateBargeIn", 1))
			}
			out, err := bridge.EvaluateBargeIn(args[0].String())
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "decision_json": out}
		}),
		"voiceContract": js.FuncOf(func(_ js.Value, _ []js.Value) any {
			out, err := bridge.VoiceContractJSON()
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "contract_json": out}
		}),
		"exportRedactedTelemetry": js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) < 1 {
				return jsErrorResult(errArgCount("exportRedactedTelemetry", 1))
			}
			out, err := bridge.ExportRedactedTelemetryJSON(args[0].String())
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "telemetry_json": out}
		}),
		"runGoldenParity": js.FuncOf(func(_ js.Value, _ []js.Value) any {
			out, err := bridge.RunGoldenParityJSON()
			if err != nil {
				return jsErrorResult(err)
			}
			return map[string]any{"ok": true, "vectors_json": out}
		}),
	}

	js.Global().Set("AdaCaptureWASM", js.ValueOf(api))
	select {}
}

type argCountErr struct {
	fn   string
	want int
}

func errArgCount(fn string, want int) error { return argCountErr{fn: fn, want: want} }

func (e argCountErr) Error() string {
	return "AdaCaptureWASM." + e.fn + " requires more arguments"
}
