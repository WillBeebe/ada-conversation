package main

import (
	"encoding/base64"
	"encoding/json"
	"testing"

	"github.com/WillBeebe/ada-conversation/browser"
	"github.com/WillBeebe/ada-conversation/capture"
)

func TestWasmBridgeDSPEqualsCapture(t *testing.T) {
	b := NewWasmBridge()

	// 48 kHz synthetic utterance: bridge BuildCanonicalWAV must match capture byte-for-byte.
	pcm := capture.SynthesizeUtterance(48000, [][2]int{{320, 440}}, []int{600}, 0.25)
	trimmedA := capture.TrimSlice(pcm, 48000, 0, 15360)
	trimmedB := b.TrimSlice(pcm, 48000, 0, 15360)
	wavA, err := capture.BuildCanonicalWAV(trimmedA, 48000)
	if err != nil {
		t.Fatalf("capture.BuildCanonicalWAV: %v", err)
	}
	wavB, err := b.BuildCanonicalWAV(trimmedB, 48000)
	if err != nil {
		t.Fatalf("bridge.BuildCanonicalWAV: %v", err)
	}
	if !b.EqualPCM16WAV(wavA, wavB) {
		t.Fatalf("WASM bridge WAV diverged from capture WAV (%d vs %d bytes)", len(wavA), len(wavB))
	}

	// Detector handle lifecycle over ScriptProcessor-sized chunks (2048 samples).
	id, err := b.CreateDetector(`{"sample_rate":48000,"arm":"P300","mode":"script_processor","enabled":true,"consented":true,"source_mic":true,"private_route":true,"backend_compatible":true}`)
	if err != nil {
		t.Fatalf("CreateDetector: %v", err)
	}
	defer b.DestroyDetector(id)

	var previewWAV, finalWAV []byte
	for off := 0; off < len(pcm); off += 2048 {
		end := min(off+2048, len(pcm))
		evJSON, err := b.ProcessDetectorChunk(id, pcm[off:end])
		if err != nil {
			t.Fatalf("ProcessDetectorChunk: %v", err)
		}
		var evs []browser.DetectorEventJSON
		if err := json.Unmarshal([]byte(evJSON), &evs); err != nil {
			t.Fatalf("unmarshal events: %v", err)
		}
		for _, ev := range evs {
			raw, _ := base64.StdEncoding.DecodeString(ev.WAVBase64)
			if ev.Kind == capture.EventPreview {
				previewWAV = raw
			}
			if ev.Kind == capture.EventFinal {
				finalWAV = raw
			}
		}
	}
	if len(previewWAV) == 0 || len(finalWAV) == 0 {
		t.Fatalf("expected preview and final WAV from bridge detector, got preview=%d final=%d", len(previewWAV), len(finalWAV))
	}
	if !b.EqualPCM16WAV(previewWAV, finalWAV) {
		t.Fatal("preview WAV and final WAV must be byte-identical on uninterrupted turn")
	}
}

func TestWasmBridgeSwitchesAndContracts(t *testing.T) {
	b := NewWasmBridge()
	swJSON, err := b.SwitchesJSON()
	if err != nil {
		t.Fatalf("SwitchesJSON: %v", err)
	}
	var sw browser.BrowserSwitches
	if err := json.Unmarshal([]byte(swJSON), &sw); err != nil {
		t.Fatalf("unmarshal switches: %v", err)
	}
	if sw.A1 || sw.D3 || sw.E3 || sw.A4 || sw.B4 || sw.A3Adaptive || sw.E4Learning {
		t.Fatalf("expected all switches default-off, got %+v", sw)
	}
	// Locked A3 and E4 must fail closed.
	if _, err := b.SetSwitch("A3", true); err == nil {
		t.Fatal("expected SetSwitch(A3, true) to fail closed")
	}
	if _, err := b.SetSwitch("E4", true); err == nil {
		t.Fatal("expected SetSwitch(E4, true) to fail closed")
	}
	// D3 promotion fails closed when switch is off, passes only when all 6 invariants hold and D3 is on.
	allSix := `{"PhraseMatch":true,"PhonemeMatch":true,"ContextMatch":true,"VoiceBuildMatch":true,"PredictorStateMatch":true,"RevisionMatch":true,"Stopped":false,"Evicted":false}`
	if ok, err := b.CheckD3Promotion(allSix); err != nil || ok {
		t.Fatalf("D3 promotion must stay closed while switch is off: ok=%v err=%v", ok, err)
	}
	if _, err := b.SetSwitch("D3", true); err != nil {
		t.Fatalf("SetSwitch(D3, true): %v", err)
	}
	if ok, err := b.CheckD3Promotion(allSix); err != nil || !ok {
		t.Fatalf("expected D3 promotion true when enabled and all 6 invariants hold: ok=%v err=%v", ok, err)
	}
	// Golden parity vectors run cleanly through bridge.
	vecJSON, err := b.RunGoldenParityJSON()
	if err != nil {
		t.Fatalf("RunGoldenParityJSON: %v", err)
	}
	var vecs []browser.GoldenWAVVector
	if err := json.Unmarshal([]byte(vecJSON), &vecs); err != nil {
		t.Fatalf("unmarshal golden vectors: %v", err)
	}
	if len(vecs) < 6 {
		t.Fatalf("expected >=6 golden vectors, got %d", len(vecs))
	}
}
