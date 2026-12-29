package browser_test

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"testing"

	"github.com/WillBeebe/ada-conversation/browser"
	"github.com/WillBeebe/ada-conversation/capture"
	"github.com/WillBeebe/ada-conversation/f1"
	"github.com/WillBeebe/ada-conversation/f2"
	"github.com/WillBeebe/ada-conversation/features"
	"github.com/WillBeebe/ada-conversation/features/d3"
	"github.com/WillBeebe/ada-conversation/features/e3"
	"github.com/WillBeebe/ada-conversation/turn"
	"github.com/WillBeebe/fari/wire/compiler"
)

func TestCrossLanguageGoldenWAVByteParity(t *testing.T) {
	specs := browser.DefaultGoldenVectorSpecs()
	computed := make([]browser.GoldenWAVVector, 0, len(specs))
	wavByID := make(map[string][]byte, len(specs))

	for _, spec := range specs {
		vec, wav, err := browser.ComputeGoldenWAVVector(spec)
		if err != nil {
			t.Fatalf("ComputeGoldenWAVVector(%s): %v", spec.ID, err)
		}
		computed = append(computed, vec)
		wavByID[spec.ID] = wav

		// Independent direct capture pipeline parity check (zero duplicated DSP).
		pcm := capture.SynthesizeUtterance(spec.SampleRate, spec.SpeechSegmentsMS, spec.PausesMS, spec.Amplitude)
		directDet, err := capture.NewDetector(capture.Config{
			SampleRate:        spec.SampleRate,
			Arm:               spec.Arm,
			Mode:              spec.Mode,
			Enabled:           spec.Arm != capture.ArmS0,
			Consented:         true,
			SourceMic:         true,
			PrivateRoute:      true,
			BackendCompatible: true,
		})
		if err != nil {
			t.Fatalf("capture.NewDetector(%s): %v", spec.ID, err)
		}
		var directFinal []byte
		for off := 0; off < len(pcm); off += spec.ChunkSamples {
			end := min(off+spec.ChunkSamples, len(pcm))
			evs, err := directDet.ProcessChunk(pcm[off:end])
			if err != nil {
				t.Fatalf("directDet.ProcessChunk(%s): %v", spec.ID, err)
			}
			for _, ev := range evs {
				if ev.Kind == capture.EventFinal {
					directFinal = ev.WAV
				}
			}
		}
		if !capture.EqualPCM16WAV(wav, directFinal) {
			t.Fatalf("vector %s diverged between browser core and direct capture.Detector", spec.ID)
		}
	}

	// AudioWorklet (128-sample) vs ScriptProcessor (2048/4096-sample) MUST be byte-identical!
	if !capture.EqualPCM16WAV(
		wavByID["uninterrupted_48k_worklet_p300"],
		wavByID["uninterrupted_48k_scriptproc_2048_p300"],
	) {
		t.Fatal("48 kHz AudioWorklet vs ScriptProcessor-2048 final WAV must be byte-identical")
	}
	if !capture.EqualPCM16WAV(
		wavByID["uninterrupted_44k1_worklet_p400"],
		wavByID["uninterrupted_44k1_scriptproc_4096_p400"],
	) {
		t.Fatal("44.1 kHz AudioWorklet vs ScriptProcessor-4096 final WAV must be byte-identical")
	}

	// Verify uninterrupted turns have preview == final WAV byte parity.
	for _, vec := range computed {
		if strings.HasPrefix(vec.ID, "uninterrupted_") && !vec.PreviewMatchesFinalWAV {
			t.Fatalf("uninterrupted vector %s expected PreviewMatchesFinalWAV=true", vec.ID)
		}
		if vec.ID == "cello_to_piano_420ms_resume_48k_p300" {
			if len(vec.PreviewEventTimesMS) != 2 || len(vec.RevokeEventTimesMS) != 1 || vec.FinalRevision != 1 || vec.EligibleRevision == nil || *vec.EligibleRevision != 1 || !vec.PreviewMatchesFinalWAV {
				t.Fatalf("420ms resume vector unexpected transitions: %+v", vec)
			}
		}
		if vec.ID == "double_pause_cap_16k_r300" {
			if len(vec.PreviewEventTimesMS) != 2 || len(vec.RevokeEventTimesMS) != 2 || vec.FinalRevision != 2 || vec.EligibleRevision != nil {
				t.Fatalf("double pause vector must cap previews at 2 and finish with nil eligible revision: %+v", vec)
			}
		}
	}

	// Allow controlled regeneration ONLY when explicitly requested via env var.
	if os.Getenv("UPDATE_ADA_BROWSER_GOLDEN") == "1" {
		formatted, err := json.MarshalIndent(computed, "", "  ")
		if err != nil {
			t.Fatalf("marshal golden vectors: %v", err)
		}
		formatted = append(formatted, '\n')
		if err := os.WriteFile("golden_wav_vectors.json", formatted, 0o644); err != nil {
			t.Fatalf("write golden_wav_vectors.json: %v", err)
		}
	}

	// Verify exact byte-for-byte parity against checked-in golden_wav_vectors.json.
	rawGolden, err := os.ReadFile("golden_wav_vectors.json")
	if err != nil {
		t.Fatalf("read golden_wav_vectors.json: %v", err)
	}
	var checkedIn []browser.GoldenWAVVector
	if err := json.Unmarshal(rawGolden, &checkedIn); err != nil {
		t.Fatalf("unmarshal golden_wav_vectors.json: %v", err)
	}
	if len(checkedIn) != len(computed) {
		t.Fatalf("golden_wav_vectors.json count mismatch: got %d want %d", len(checkedIn), len(computed))
	}
	for i := range computed {
		gotJSON, _ := json.Marshal(computed[i])
		wantJSON, _ := json.Marshal(checkedIn[i])
		if !bytes.Equal(gotJSON, wantJSON) {
			t.Fatalf("golden vector %s mismatch:\n got: %s\nwant: %s", computed[i].ID, gotJSON, wantJSON)
		}
	}

	// True cross-language JS packetization + compiled Go WASM parity across both
	// sample rates (48 kHz & 44.1 kHz), both capture bindings (AudioWorklet & ScriptProcessor),
	// and resumed speech trajectories (48 kHz & 44.1 kHz + 16 kHz double-pause cap).
	verifyCrossLanguageJSWASMParity(t, specs)
}

type jsParityFixture struct {
	ID           string              `json:"id"`
	SampleRate   int                 `json:"sample_rate"`
	Arm          capture.Arm         `json:"arm"`
	Mode         capture.CaptureMode `json:"mode"`
	ChunkSamples int                 `json:"chunk_samples"`
	PCMF32Base64 string              `json:"pcm_f32_base64"`
}

type jsParityRequest struct {
	Fixtures []jsParityFixture `json:"fixtures"`
}

type jsParityFixtureResult struct {
	ID                       string                      `json:"id"`
	Mode                     capture.CaptureMode         `json:"mode"`
	SampleRate               int                         `json:"sample_rate"`
	EmittedFrames            int                         `json:"emitted_frames"`
	Events                   []browser.DetectorEventJSON `json:"events"`
	DirectCanonicalWAVBase64 string                      `json:"direct_canonical_wav_base64"`
}

type jsParityResponse struct {
	ProtocolVersion string                  `json:"protocol_version"`
	Results         []jsParityFixtureResult `json:"results"`
}

func encodeFloat32LEBase64(pcm []float32) string {
	buf := make([]byte, len(pcm)*4)
	for i, v := range pcm {
		binary.LittleEndian.PutUint32(buf[i*4:i*4+4], math.Float32bits(v))
	}
	return base64.StdEncoding.EncodeToString(buf)
}

func findNodeBinary(t *testing.T) string {
	t.Helper()
	candidates := []string{
		os.Getenv("ADA_NODE_BIN"),
		os.Getenv("NODE_BIN"),
	}
	for _, name := range []string{"node", "nodejs"} {
		if p, err := exec.LookPath(name); err == nil {
			candidates = append(candidates, p)
		}
	}
	candidates = append(candidates,
		"/usr/local/bin/node",
		"/usr/bin/node",
	)
	for _, p := range candidates {
		if p == "" {
			continue
		}
		if info, err := os.Stat(p); err == nil && !info.IsDir() && info.Mode()&0o111 != 0 {
			return p
		}
	}
	t.Fatalf("no executable Node.js runtime found (checked PATH, ADA_NODE_BIN, standard paths); cross-language JS+WASM parity tests require Node")
	return ""
}

func compileBrowserWASM(t *testing.T) (wasmPath, wasmExecJS string) {
	t.Helper()
	wasmPath = filepath.Join(t.TempDir(), "ada_capture.wasm")
	env := append(os.Environ(), "GOOS=js", "GOARCH=wasm", "GOWORK=off")

	buildCmd := exec.Command("go", "build", "-o", wasmPath, "./wasm")
	buildCmd.Env = env
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("GOOS=js GOARCH=wasm go build ./wasm failed: %v\n%s", err, out)
	}
	raw, err := os.ReadFile(wasmPath)
	if err != nil {
		t.Fatalf("read compiled wasm: %v", err)
	}
	wasmMagic := []byte{0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00}
	if len(raw) < 1024 || !bytes.HasPrefix(raw, wasmMagic) {
		t.Fatalf("invalid compiled wasm output (len=%d)", len(raw))
	}

	gorootOut, err := exec.Command("go", "env", "GOROOT").Output()
	if err != nil {
		t.Fatalf("go env GOROOT failed: %v", err)
	}
	goroot := strings.TrimSpace(string(gorootOut))
	for _, rel := range []string{
		filepath.Join("lib", "wasm", "wasm_exec.js"),
		filepath.Join("misc", "wasm", "wasm_exec.js"),
	} {
		cand := filepath.Join(goroot, rel)
		if info, err := os.Stat(cand); err == nil && !info.IsDir() {
			wasmExecJS = cand
			break
		}
	}
	if wasmExecJS == "" {
		t.Fatalf("Go wasm_exec.js not found under GOROOT %q", goroot)
	}
	return wasmPath, wasmExecJS
}

func verifyCrossLanguageJSWASMParity(t *testing.T, baseSpecs []browser.GoldenWAVVector) {
	t.Helper()
	nodeBin := findNodeBinary(t)
	wasmPath, wasmExecJS := compileBrowserWASM(t)

	// Extend the 6 golden vectors with 44.1 kHz resumed speech across BOTH
	// AudioWorklet (128-sample) and ScriptProcessor (4096-sample) JS bindings.
	specs := append([]browser.GoldenWAVVector(nil), baseSpecs...)
	specs = append(specs,
		browser.GoldenWAVVector{
			ID:               "resume_44k1_worklet_p300",
			SampleRate:       44100,
			Arm:              capture.ArmP300,
			Mode:             capture.CaptureModeWorklet,
			ChunkSamples:     128,
			SpeechSegmentsMS: [][2]int{{320, 440}, {320, 660}},
			PausesMS:         []int{420, 700},
			Amplitude:        0.24,
		},
		browser.GoldenWAVVector{
			ID:               "resume_44k1_scriptproc_4096_p300",
			SampleRate:       44100,
			Arm:              capture.ArmP300,
			Mode:             capture.CaptureModeScriptProcessor,
			ChunkSamples:     4096,
			SpeechSegmentsMS: [][2]int{{320, 440}, {320, 660}},
			PausesMS:         []int{420, 700},
			Amplitude:        0.24,
		},
	)

	type nativeExpectation struct {
		events          []capture.Event
		directCanonical []byte
		expectedFrames  int
	}
	nativeByID := make(map[string]nativeExpectation, len(specs))
	req := jsParityRequest{Fixtures: make([]jsParityFixture, 0, len(specs))}

	for _, spec := range specs {
		pcm := capture.SynthesizeUtterance(spec.SampleRate, spec.SpeechSegmentsMS, spec.PausesMS, spec.Amplitude)
		det, err := capture.NewDetector(capture.Config{
			SampleRate:        spec.SampleRate,
			Arm:               spec.Arm,
			Mode:              spec.Mode,
			Enabled:           spec.Arm != capture.ArmS0,
			Consented:         true,
			SourceMic:         true,
			PrivateRoute:      true,
			BackendCompatible: true,
		})
		if err != nil {
			t.Fatalf("native capture.NewDetector(%s): %v", spec.ID, err)
		}
		var nativeEvents []capture.Event
		for off := 0; off < len(pcm); off += spec.ChunkSamples {
			end := min(off+spec.ChunkSamples, len(pcm))
			evs, err := det.ProcessChunk(pcm[off:end])
			if err != nil {
				t.Fatalf("native det.ProcessChunk(%s): %v", spec.ID, err)
			}
			nativeEvents = append(nativeEvents, evs...)
		}
		directCanonical, err := capture.BuildCanonicalWAV(pcm, spec.SampleRate)
		if err != nil {
			t.Fatalf("native capture.BuildCanonicalWAV(%s): %v", spec.ID, err)
		}
		frameSamples := (capture.FrameMS * spec.SampleRate) / 1000
		nativeByID[spec.ID] = nativeExpectation{
			events:          nativeEvents,
			directCanonical: directCanonical,
			expectedFrames:  len(pcm) / frameSamples,
		}
		req.Fixtures = append(req.Fixtures, jsParityFixture{
			ID:           spec.ID,
			SampleRate:   spec.SampleRate,
			Arm:          spec.Arm,
			Mode:         spec.Mode,
			ChunkSamples: spec.ChunkSamples,
			PCMF32Base64: encodeFloat32LEBase64(pcm),
		})
	}

	reqBytes, err := json.Marshal(req)
	if err != nil {
		t.Fatalf("marshal js parity request: %v", err)
	}

	cmd := exec.Command(nodeBin, "wasm_parity_runner.mjs")
	cmd.Env = append(os.Environ(),
		"ADA_WASM_PATH="+wasmPath,
		"GO_WASM_EXEC_JS="+wasmExecJS,
	)
	cmd.Stdin = bytes.NewReader(reqBytes)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("JS+WASM parity runner failed: %v\nstderr:\n%s\nstdout:\n%s", err, stderr.String(), stdout.String())
	}

	var resp jsParityResponse
	if err := json.Unmarshal(stdout.Bytes(), &resp); err != nil {
		t.Fatalf("unmarshal JS+WASM parity output: %v\nraw: %s", err, stdout.String())
	}
	if resp.ProtocolVersion != browser.ProtocolVersion {
		t.Fatalf("WASM protocolVersion mismatch: got %q want %q", resp.ProtocolVersion, browser.ProtocolVersion)
	}
	if len(resp.Results) != len(specs) {
		t.Fatalf("JS+WASM result count mismatch: got %d want %d", len(resp.Results), len(specs))
	}

	jsFinalWAVByID := make(map[string][]byte, len(specs))
	for _, res := range resp.Results {
		want := nativeByID[res.ID]
		if res.EmittedFrames != want.expectedFrames {
			t.Fatalf("%s: JS packetizer emitted %d frames, want %d", res.ID, res.EmittedFrames, want.expectedFrames)
		}

		// Verify direct BuildCanonicalWAV export matches native Go bit-for-bit.
		gotDirectWAV, err := base64.StdEncoding.DecodeString(res.DirectCanonicalWAVBase64)
		if err != nil {
			t.Fatalf("%s: decode direct_canonical_wav_base64: %v", res.ID, err)
		}
		if !bytes.Equal(gotDirectWAV, want.directCanonical) || !capture.EqualPCM16WAV(gotDirectWAV, want.directCanonical) {
			t.Fatalf("%s: JS+WASM buildCanonicalWAV bytes diverged from native Go (got %d bytes, want %d bytes)", res.ID, len(gotDirectWAV), len(want.directCanonical))
		}

		// Verify EVERY detector event (preview, revoke, final) and EVERY WAV byte bit-for-bit.
		if len(res.Events) != len(want.events) {
			t.Fatalf("%s: JS+WASM event count %d != native Go %d", res.ID, len(res.Events), len(want.events))
		}
		for i, gotEv := range res.Events {
			wantEv := want.events[i]
			if gotEv.Kind != wantEv.Kind ||
				gotEv.Arm != wantEv.Arm ||
				gotEv.Frame != wantEv.Frame ||
				gotEv.TimeMS != wantEv.TimeMS ||
				gotEv.SilenceMS != wantEv.SilenceMS ||
				gotEv.Revision != wantEv.Revision ||
				gotEv.NextRevision != wantEv.NextRevision ||
				gotEv.Attempt != wantEv.Attempt {
				t.Fatalf("%s event[%d] metadata mismatch:\n got=%+v\nwant=%+v", res.ID, i, gotEv, wantEv)
			}
			if (gotEv.EligibleRevision == nil) != (wantEv.EligibleRevision == nil) ||
				(gotEv.EligibleRevision != nil && *gotEv.EligibleRevision != *wantEv.EligibleRevision) {
				t.Fatalf("%s event[%d] EligibleRevision mismatch: got=%v want=%v", res.ID, i, gotEv.EligibleRevision, wantEv.EligibleRevision)
			}
			if len(wantEv.WAV) > 0 {
				gotWAV, err := base64.StdEncoding.DecodeString(gotEv.WAVBase64)
				if err != nil {
					t.Fatalf("%s event[%d] decode wav_base64: %v", res.ID, i, err)
				}
				if len(gotWAV) != gotEv.WAVBytes {
					t.Fatalf("%s event[%d] wav_bytes=%d != decoded len=%d", res.ID, i, gotEv.WAVBytes, len(gotWAV))
				}
				if !bytes.Equal(gotWAV, wantEv.WAV) || !capture.EqualPCM16WAV(gotWAV, wantEv.WAV) {
					t.Fatalf("%s event[%d] (%s rev=%d) JS+WASM WAV bytes diverged from native Go (got %d bytes, want %d bytes)", res.ID, i, gotEv.Kind, gotEv.Revision, len(gotWAV), len(wantEv.WAV))
				}
				if gotEv.WAVSHA256 != browser.WAVSHA256Hex(wantEv.WAV) {
					t.Fatalf("%s event[%d] sha256=%s != native %s", res.ID, i, gotEv.WAVSHA256, browser.WAVSHA256Hex(wantEv.WAV))
				}
				if gotEv.Kind == capture.EventFinal {
					jsFinalWAVByID[res.ID] = gotWAV
				}
			} else if gotEv.WAVBase64 != "" || gotEv.WAVBytes != 0 {
				t.Fatalf("%s event[%d] (%s) unexpectedly carried WAV bytes", res.ID, i, gotEv.Kind)
			}
		}
		if len(jsFinalWAVByID[res.ID]) == 0 {
			t.Fatalf("%s: JS+WASM runner did not emit EventFinal WAV", res.ID)
		}
		if res.ID == "resume_44k1_worklet_p300" || res.ID == "resume_44k1_scriptproc_4096_p300" {
			var previews, revokes, finals int
			var lastEligible *int
			for _, ev := range res.Events {
				switch ev.Kind {
				case capture.EventPreview:
					previews++
				case capture.EventRevoke:
					revokes++
				case capture.EventFinal:
					finals++
					lastEligible = ev.EligibleRevision
				}
			}
			if previews != 2 || revokes != 1 || finals != 1 || lastEligible == nil || *lastEligible != 1 {
				t.Fatalf("%s: expected 44.1 kHz resumed speech transitions (2 previews, 1 revoke, 1 final, eligible=1), got previews=%d revokes=%d finals=%d eligible=%v", res.ID, previews, revokes, finals, lastEligible)
			}
		}
		t.Logf("JS+WASM parity OK: id=%s rate=%dHz mode=%s frames=%d events=%d final_wav_bytes=%d sha256=%s",
			res.ID, res.SampleRate, res.Mode, res.EmittedFrames, len(res.Events), len(jsFinalWAVByID[res.ID]), browser.WAVSHA256Hex(jsFinalWAVByID[res.ID]))
	}

	// Cross-binding parity through real JS packetizers + compiled WASM:
	// AudioWorklet (128-sample) vs ScriptProcessor (2048/4096-sample) MUST emit bit-for-bit identical WAVs!
	pairs := [][2]string{
		{"uninterrupted_48k_worklet_p300", "uninterrupted_48k_scriptproc_2048_p300"},
		{"uninterrupted_44k1_worklet_p400", "uninterrupted_44k1_scriptproc_4096_p400"},
		{"resume_44k1_worklet_p300", "resume_44k1_scriptproc_4096_p300"},
	}
	for _, pair := range pairs {
		if !bytes.Equal(jsFinalWAVByID[pair[0]], jsFinalWAVByID[pair[1]]) {
			t.Fatalf("JS+WASM AudioWorklet (%s) vs ScriptProcessor (%s) final WAV bytes diverged", pair[0], pair[1])
		}
	}
}

func TestBrowserChatClientDeferredPromiseLifecycleWithCompiledWASM(t *testing.T) {
	nodeBin := findNodeBinary(t)
	wasmPath, wasmExecJS := compileBrowserWASM(t)

	cmd := exec.Command(nodeBin, "chat_client_lifecycle_test.mjs")
	cmd.Env = append(os.Environ(),
		"ADA_WASM_PATH="+wasmPath,
		"GO_WASM_EXEC_JS="+wasmExecJS,
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("JS deferred-promise lifecycle tests failed against compiled WASM: %v\n%s", err, out)
	}
	if !strings.Contains(string(out), "ALL 38/38 lifecycle tests passed (mode=compiled_wasm)") {
		t.Fatalf("unexpected lifecycle test output:\n%s", out)
	}
}

type statusRecordingWriter struct {
	http.ResponseWriter
	status int
}

func (w *statusRecordingWriter) WriteHeader(code int) {
	w.status = code
	w.ResponseWriter.WriteHeader(code)
}

func (w *statusRecordingWriter) Flush() {
	if fl, ok := w.ResponseWriter.(http.Flusher); ok {
		fl.Flush()
	}
}

func TestBrowserClientEndToEndWithRealTurnServerAndWASM(t *testing.T) {
	nodeBin := findNodeBinary(t)
	wasmPath, wasmExecJS := compileBrowserWASM(t)

	cfg := turn.SpeculativeEngineConfig(capture.ArmP300)
	cfg.Model = "qwen3-1.7b"
	cfg.Clock = turn.NewVirtualClock(1_000_000)
	fw := turn.NewFakeWhisper(cfg.Clock)
	fw.SetLatencyNS(0)
	fq := turn.NewFakeQwen(cfg.Clock)
	fq.SetTimings(0, 0, 0)
	fq.SetResponder(func(req turn.LLMRequest) ([]string, error) {
		return []string{"So, what's on ", "your mind?"}, nil
	})
	cfg.ASR = fw
	cfg.LLM = fq

	engine := turn.NewEngine(cfg)
	defer engine.Close()
	srv := turn.NewServer(engine)
	relay := turn.NewRelayHandler(srv, turn.DefaultRelayConfig())

	type routeRec struct {
		path   string
		status int
	}
	var mu sync.Mutex
	var records []routeRec
	clearCalls := 0

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/preview" && r.Body != nil {
			bodyBytes, _ := io.ReadAll(r.Body)
			r.Body.Close()
			var p struct {
				Session string `json:"session"`
			}
			if json.Unmarshal(bodyBytes, &p) == nil && p.Session != "" {
				engine.SetF2Readiness(p.Session, true, nil)
			}
			r.Body = io.NopCloser(bytes.NewReader(bodyBytes))
		}
		if r.URL.Path == "/clear" {
			mu.Lock()
			clearCalls++
			failOffline := clearCalls == 2
			mu.Unlock()
			if failOffline {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = w.Write([]byte(`{"error":"offline"}`))
				mu.Lock()
				records = append(records, routeRec{path: r.URL.Path, status: http.StatusServiceUnavailable})
				mu.Unlock()
				return
			}
		}
		rec := &statusRecordingWriter{ResponseWriter: w, status: http.StatusOK}
		relay.ServeHTTP(rec, r)
		mu.Lock()
		records = append(records, routeRec{path: r.URL.Path, status: rec.status})
		mu.Unlock()
	}))
	defer ts.Close()

	cmd := exec.Command(nodeBin, "chat_client_lifecycle_test.mjs")
	cmd.Env = append(os.Environ(),
		"ADA_WASM_PATH="+wasmPath,
		"GO_WASM_EXEC_JS="+wasmExecJS,
		"ADA_E2E_SERVER_URL="+ts.URL,
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("E2E real turn.Server + compiled WASM client failed: %v\n%s", err, out)
	}
	outStr := strings.TrimSpace(string(out))
	if !strings.Contains(outStr, "E2E_REAL_SERVER_PASS turns=3") {
		t.Fatalf("unexpected E2E output: %s", outStr)
	}

	var onlineSession, offlineRotatedSession, cardTextB64 string
	for _, field := range strings.Fields(outStr) {
		if strings.HasPrefix(field, "online_session=") {
			onlineSession = strings.TrimPrefix(field, "online_session=")
		}
		if strings.HasPrefix(field, "offline_rotated_session=") {
			offlineRotatedSession = strings.TrimPrefix(field, "offline_rotated_session=")
		}
		if strings.HasPrefix(field, "card_text_b64=") {
			cardTextB64 = strings.TrimPrefix(field, "card_text_b64=")
		}
	}
	if onlineSession == "" || offlineRotatedSession == "" || onlineSession == offlineRotatedSession || cardTextB64 == "" {
		t.Fatalf("unexpected session IDs or card_text_b64 in E2E output: %s", outStr)
	}
	cardTextBytes, decErr := base64.StdEncoding.DecodeString(cardTextB64)
	if decErr != nil {
		t.Fatalf("decode card_text_b64: %v", decErr)
	}
	cardText := string(cardTextBytes)

	counts := make(map[string]int)
	mu.Lock()
	for _, r := range records {
		if r.status == http.StatusConflict {
			mu.Unlock()
			t.Fatalf("unexpected 409 Conflict on %s (all records: %+v)", r.path, records)
		}
		counts[fmt.Sprintf("%s:%d", r.path, r.status)]++
	}
	mu.Unlock()

	for _, want := range []struct {
		key string
		min int
	}{
		{"/health:200", 1},
		{"/preview:202", 4},
		{"/revoke:204", 1},
		{"/ask:200", 3},
		{"/presented:204", 3},
		{"/ack:200", 3},
		{"/clear:200", 1},
		{"/clear:503", 1},
	} {
		if counts[want.key] < want.min {
			t.Fatalf("E2E route %s count=%d < want>=%d (counts=%v)", want.key, counts[want.key], want.min, counts)
		}
	}

	// Verify Turn 2 committed on online_session after /clear (history len == 1),
	// and Turn 3 committed on offline_rotated_session (history len == 1),
	// matching exact rendered assistant transcript card text without duplication.
	hOnline := engine.History(onlineSession)
	if len(hOnline) != 1 {
		t.Fatalf("online_session history len=%d want 1 after /clear + Turn 2", len(hOnline))
	}
	if hOnline[0].AssistantText != cardText {
		t.Fatalf("online_session committed text=%q != rendered cardText=%q", hOnline[0].AssistantText, cardText)
	}
	hRotated := engine.History(offlineRotatedSession)
	if len(hRotated) != 1 {
		t.Fatalf("offline_rotated_session history len=%d want 1 after Turn 3", len(hRotated))
	}
	if hRotated[0].AssistantText != cardText {
		t.Fatalf("offline_rotated_session committed text=%q != rendered cardText=%q", hRotated[0].AssistantText, cardText)
	}
}

func TestBrowserClientDeferredPlaybackAndInterruptWithRealTurnServer(t *testing.T) {
	nodeBin := findNodeBinary(t)
	wasmPath, wasmExecJS := compileBrowserWASM(t)

	cfg := turn.SpeculativeEngineConfig(capture.ArmP300)
	cfg.Model = "qwen3-1.7b"
	cfg.Clock = turn.NewVirtualClock(2_000_000)
	fw := turn.NewFakeWhisper(cfg.Clock)
	fw.SetLatencyNS(0)
	fq := turn.NewFakeQwen(cfg.Clock)
	fq.SetTimings(0, 0, 0)
	var respMu sync.Mutex
	turnSeq := 0
	fq.SetResponder(func(req turn.LLMRequest) ([]string, error) {
		respMu.Lock()
		turnSeq++
		n := turnSeq
		respMu.Unlock()
		switch n {
		case 1:
			return []string{"Interrupted turn one reply."}, nil
		case 2:
			return []string{"Failed playback turn two reply."}, nil
		default:
			return []string{"Completed turn three reply."}, nil
		}
	})
	cfg.ASR = fw
	cfg.LLM = fq

	engine := turn.NewEngine(cfg)
	defer engine.Close()
	srv := turn.NewServer(engine)
	relay := turn.NewRelayHandler(srv, turn.DefaultRelayConfig())

	type routeRec struct {
		path   string
		status int
	}
	var mu sync.Mutex
	var records []routeRec

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/preview" && r.Body != nil {
			bodyBytes, _ := io.ReadAll(r.Body)
			r.Body.Close()
			var p struct {
				Session string `json:"session"`
			}
			if json.Unmarshal(bodyBytes, &p) == nil && p.Session != "" {
				engine.SetF2Readiness(p.Session, true, nil)
			}
			r.Body = io.NopCloser(bytes.NewReader(bodyBytes))
		}
		rec := &statusRecordingWriter{ResponseWriter: w, status: http.StatusOK}
		relay.ServeHTTP(rec, r)
		mu.Lock()
		records = append(records, routeRec{path: r.URL.Path, status: rec.status})
		mu.Unlock()
	}))
	defer ts.Close()

	cmd := exec.Command(nodeBin, "chat_client_lifecycle_test.mjs")
	cmd.Env = append(os.Environ(),
		"ADA_WASM_PATH="+wasmPath,
		"GO_WASM_EXEC_JS="+wasmExecJS,
		"ADA_E2E_SERVER_URL="+ts.URL,
		"ADA_E2E_MODE=playback_interrupt",
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("E2E deferred playback/interrupt test failed: %v\n%s", err, out)
	}
	outStr := strings.TrimSpace(string(out))
	if !strings.Contains(outStr, "E2E_DEFERRED_PLAYBACK_PASS") {
		t.Fatalf("unexpected deferred playback E2E output: %s", outStr)
	}

	var sessionID, committedTurn, cardTextB64 string
	for _, field := range strings.Fields(outStr) {
		if strings.HasPrefix(field, "session=") {
			sessionID = strings.TrimPrefix(field, "session=")
		}
		if strings.HasPrefix(field, "committed_turn=") {
			committedTurn = strings.TrimPrefix(field, "committed_turn=")
		}
		if strings.HasPrefix(field, "card_text_b64=") {
			cardTextB64 = strings.TrimPrefix(field, "card_text_b64=")
		}
	}
	if sessionID == "" || committedTurn == "" || cardTextB64 == "" {
		t.Fatalf("missing session/committed_turn/card_text_b64 in output: %s", outStr)
	}
	cardTextBytes, decErr := base64.StdEncoding.DecodeString(cardTextB64)
	if decErr != nil {
		t.Fatalf("decode card_text_b64: %v", decErr)
	}
	cardText := string(cardTextBytes)

	counts := make(map[string]int)
	mu.Lock()
	for _, r := range records {
		counts[fmt.Sprintf("%s:%d", r.path, r.status)]++
	}
	mu.Unlock()

	if counts["/stop:204"] < 1 {
		t.Fatalf("expected >=1 /stop:204 for interrupted Turn 1, got counts=%v", counts)
	}
	if counts["/ack:409"] != 1 {
		t.Fatalf("expected exactly 1 /ack:409 negative ACK discard for failed Turn 2, got counts=%v", counts)
	}
	if counts["/ack:200"] != 1 {
		t.Fatalf("expected exactly 1 /ack:200 positive ACK commit for Turn 3, got counts=%v", counts)
	}

	hist := engine.History(sessionID)
	if len(hist) != 1 {
		t.Fatalf("server history len=%d want 1 (only completed Turn 3 may commit); history=%+v", len(hist), hist)
	}
	if hist[0].TurnID != committedTurn {
		t.Fatalf("committed history TurnID=%q want %q", hist[0].TurnID, committedTurn)
	}
	if hist[0].AssistantText != cardText {
		t.Fatalf("committed history AssistantText=%q != rendered cardText=%q", hist[0].AssistantText, cardText)
	}
}

func TestFariStylesheetPinnedRegeneration(t *testing.T) {
	src, err := os.ReadFile("style.fari")
	if err != nil {
		t.Fatalf("read style.fari: %v", err)
	}
	wantCSS, err := compiler.CompileCSS(src)
	if err != nil {
		t.Fatalf("compiler.CompileCSS(style.fari): %v", err)
	}
	gotCSS, err := os.ReadFile("style.css")
	if err != nil {
		t.Fatalf("read style.css: %v", err)
	}
	const header = "/* Code generated by faricss. Sources: style.fari. DO NOT EDIT. */\n"
	if !bytes.HasPrefix(gotCSS, []byte(header)) {
		t.Fatalf("style.css missing required faricss header %q", header)
	}
	body := bytes.TrimPrefix(gotCSS, []byte(header))
	if !bytes.Equal(body, wantCSS) {
		t.Fatal("style.css is out of sync with style.fari (run go generate ./browser)")
	}
}

func TestWASMBuildAndVetTarget(t *testing.T) {
	outWasm := filepath.Join(t.TempDir(), "ada_capture.wasm")
	env := append(os.Environ(), "GOOS=js", "GOARCH=wasm", "GOWORK=off")

	buildCmd := exec.Command("go", "build", "-o", outWasm, "./wasm")
	buildCmd.Env = env
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("GOOS=js GOARCH=wasm go build ./wasm failed: %v\n%s", err, out)
	}
	raw, err := os.ReadFile(outWasm)
	if err != nil {
		t.Fatalf("read compiled wasm: %v", err)
	}
	// WebAssembly binary magic header: \0asm + version 1
	wasmMagic := []byte{0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00}
	if len(raw) < 1024 || !bytes.HasPrefix(raw, wasmMagic) {
		t.Fatalf("invalid compiled wasm output (len=%d)", len(raw))
	}

	vetCmd := exec.Command("go", "vet", "./wasm")
	vetCmd.Env = env
	if out, err := vetCmd.CombinedOutput(); err != nil {
		t.Fatalf("GOOS=js GOARCH=wasm go vet ./wasm failed: %v\n%s", err, out)
	}
}

func TestF2FirstFrameHandshakeAndLifecycle(t *testing.T) {
	cfg := browser.DefaultHandshakeConfig()
	hc := browser.NewHandshakeController(cfg)

	// Zero pre-click capture.
	if s := hc.Snapshot(); s.Active || s.ReadyConfirmed || s.ActiveTrackCount != 0 {
		t.Fatalf("expected idle zero pre-click state, got %+v", s)
	}

	// Synchronous tap feedback + Cancel usable.
	const ms = int64(1_000_000)
	tapSnap := hc.OnTap(1000 * ms)
	if tapSnap.Status != f2.StatusStartingMic || !tapSnap.CancelUsable || tapSnap.ReadyConfirmed || tapSnap.LiveMeterActive {
		t.Fatalf("unexpected tap snapshot: %+v", tapSnap)
	}
	epoch1 := tapSnap.Epoch

	stopLate, _ := hc.OnTrackAcquired(1020*ms, epoch1, "trk-1")
	if stopLate {
		t.Fatal("active turn track should not be stopped")
	}

	// Frame 1 (20 ms non-zero speech onset): retained immediately, NOT yet Listening!
	frameSamples := make([]float32, 960)
	for i := range frameSamples {
		frameSamples[i] = 0.05
	}
	step1 := hc.OnFrame(1040*ms, epoch1, frameSamples, true, true, true, true)
	if !step1.Accepted || step1.BecameReady || step1.Snapshot.Status != f2.StatusStartingMic {
		t.Fatalf("frame 1 must not show Listening yet: %+v", step1)
	}
	if step1.Snapshot.RetainedSampleCount != 960 {
		t.Fatalf("expected 960 retained samples from frame 1, got %d", step1.Snapshot.RetainedSampleCount)
	}

	// Frame 2 (2x20ms confirmed): now transitions to "Listening — speak now" with muted-by-default ready tone!
	step2 := hc.OnFrame(1060*ms, epoch1, frameSamples, true, true, true, true)
	if !step2.BecameReady || step2.Snapshot.Status != f2.StatusListening || !step2.Snapshot.LiveMeterActive {
		t.Fatalf("frame 2 expected Listening ready state: %+v", step2)
	}
	if step2.PlayReadyTone || step2.Snapshot.ReadyTonePlayed {
		t.Fatal("ready tone must remain muted/off by default")
	}
	if err := step2.Snapshot.Trace.ValidateMonotonic(); err != nil {
		t.Fatalf("F2 trace not monotonic: %v", err)
	}

	// Turn end releases tracks strictly and drops retained audio.
	released, endSnap := hc.OnLifecycle(1200*ms, epoch1, f2.EventEnd)
	if released != 1 || endSnap.ActiveTrackCount != 0 || endSnap.RetainedSampleCount != 0 {
		t.Fatalf("expected strict track release and buffer drop on end: released=%d snap=%+v", released, endSnap)
	}

	// Delayed frame callback from stale epoch1 must NEVER relight Listening!
	stale := hc.OnFrame(1250*ms, epoch1, frameSamples, true, true, true, true)
	if stale.Accepted || stale.BecameReady || stale.Snapshot.Status == f2.StatusListening {
		t.Fatalf("stale epoch callback must never relight Listening: %+v", stale)
	}

	// Cancel before track arrival -> late track must be stopped immediately!
	cancelTap := hc.OnTap(2000 * ms)
	hc.OnLifecycle(2050*ms, cancelTap.Epoch, f2.EventCancel)
	stopLate, _ = hc.OnTrackAcquired(2100*ms, cancelTap.Epoch, "trk-late")
	if !stopLate {
		t.Fatal("late track arriving after cancel must be stopped immediately")
	}

	// Prolonged zero frames stall in Starting microphone... and time out cleanly at 3000 ms.
	zeroTap := hc.OnTap(3000 * ms)
	hc.OnTrackAcquired(3010*ms, zeroTap.Epoch, "trk-zero")
	zeros := make([]float32, 960)
	var lastStep browser.FrameHandshakeStep
	for i := 1; i <= 11; i++ {
		lastStep = hc.OnFrame((3010+int64(i*20))*ms, zeroTap.Epoch, zeros, true, true, true, true)
	}
	if !lastStep.ProlongedZeroStall || lastStep.Snapshot.ReadyConfirmed || lastStep.Snapshot.Status != f2.StatusStartingMic {
		t.Fatalf("prolonged zero frames must stay in Starting microphone: %+v", lastStep)
	}
	timeoutStep := hc.OnFrame(6100*ms, zeroTap.Epoch, zeros, true, true, true, true)
	if !timeoutStep.TimedOut || timeoutStep.Snapshot.Status != f2.StatusTimeoutRetry || timeoutStep.Snapshot.ActiveTrackCount != 0 {
		t.Fatalf("expected bounded startup timeout and track release: %+v", timeoutStep)
	}

	// Explicit enabled + unmuted gentle ready tone plays ONLY when live and has smooth raised-cosine edges.
	hc.SetReadyToneControls(true, false)
	toneTap := hc.OnTap(7000 * ms)
	hc.OnTrackAcquired(7010*ms, toneTap.Epoch, "trk-tone")
	hc.OnFrame(7030*ms, toneTap.Epoch, frameSamples, true, true, true, true)
	toneReady := hc.OnFrame(7050*ms, toneTap.Epoch, frameSamples, true, true, true, true)
	if !toneReady.PlayReadyTone || !toneReady.Snapshot.ReadyTonePlayed {
		t.Fatalf("expected enabled+unmuted ready tone on live confirmation: %+v", toneReady)
	}
	tonePCM := hc.ReadyToneSamples(48000)
	if len(tonePCM) == 0 || tonePCM[0] != 0 {
		t.Fatalf("expected gentle ramp ready tone starting at 0, len=%d first=%v", len(tonePCM), tonePCM)
	}
	hc.OnLifecycle(7100*ms, toneTap.Epoch, f2.EventTabHidden)
	if hc.Snapshot().ActiveTrackCount != 0 {
		t.Fatal("tab_hidden must strictly release all tracks")
	}
}

func TestAda07LoopbackSpeculativePreviewRevokeFinalAndCelloToPiano(t *testing.T) {
	cfg := turn.SpeculativeEngineConfig(capture.ArmP300)
	cfg.Clock = turn.NewVirtualClock(1_000_000)
	cfg.ASR = turn.NewFakeWhisper(cfg.Clock)
	cfg.LLM = turn.NewFakeQwen(cfg.Clock)

	engine := turn.NewEngine(cfg)
	defer engine.Close()
	srv := turn.NewServer(engine)
	relay := turn.NewRelayHandler(srv, turn.DefaultRelayConfig())
	ts := httptest.NewServer(relay)
	defer ts.Close()

	// 1. Verify /health capability disclosure.
	hResp, err := http.Get(ts.URL + "/health")
	if err != nil {
		t.Fatalf("GET /health: %v", err)
	}
	defer hResp.Body.Close()
	var health turn.HealthResponse
	if err := json.NewDecoder(hResp.Body).Decode(&health); err != nil {
		t.Fatalf("decode /health: %v", err)
	}
	if health.ProtocolVersion != browser.ProtocolVersion || health.A3EndpointMS != 560 || health.E4LearningEnabled {
		t.Fatalf("unexpected /health payload: %+v", health)
	}

	postJSON := func(path string, body any) *http.Response {
		t.Helper()
		raw, err := json.Marshal(body)
		if err != nil {
			t.Fatalf("marshal %s: %v", path, err)
		}
		req, err := http.NewRequest(http.MethodPost, ts.URL+path, bytes.NewReader(raw))
		if err != nil {
			t.Fatalf("new request %s: %v", path, err)
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("POST %s: %v", path, err)
		}
		return resp
	}

	// 2. 420 ms cello-to-piano resumed turn driven by browser.DetectorSession after F2 readiness handshake.
	sessionID, epoch, _ := engine.NewSession("user-local")
	engine.SetF2Readiness(sessionID, true, nil)
	turnID := turn.NewUUID()
	pcm := capture.SynthesizeUtterance(48000, [][2]int{{320, 440}, {320, 660}}, []int{420, 700}, 0.25)
	det, err := browser.NewDetectorSession(browser.DetectorConfig{
		SampleRate:        48000,
		Arm:               capture.ArmP300,
		Mode:              capture.CaptureModeWorklet,
		Enabled:           true,
		Consented:         true,
		SourceMic:         true,
		PrivateRoute:      true,
		BackendCompatible: true,
	})
	if err != nil {
		t.Fatalf("NewDetectorSession: %v", err)
	}

	var previewCount int
	var sawRevoke, sawFinal bool
	var finalWAV []byte
	var eligibleRev *int
	for off := 0; off < len(pcm); off += 128 {
		end := min(off+128, len(pcm))
		evs, err := det.ProcessChunk(pcm[off:end])
		if err != nil {
			t.Fatalf("ProcessChunk: %v", err)
		}
		for _, ev := range evs {
			switch ev.Kind {
			case capture.EventPreview:
				previewCount++
				hint := "Play something on the cello"
				if ev.Revision >= 1 {
					hint = "Play something on the cello, actually make that the piano"
				}
				resp := postJSON("/preview", map[string]any{
					"version":  browser.ProtocolVersion,
					"session":  sessionID,
					"id":       turnID,
					"revision": ev.Revision,
					"arm":      string(ev.Arm),
					"model":    "private",
					"source":   "mic",
					"wav":      base64.StdEncoding.EncodeToString(ev.WAV),
					"hint":     hint,
				})
				bodyBytes, _ := io.ReadAll(resp.Body)
				resp.Body.Close()
				if resp.StatusCode != http.StatusAccepted || len(bodyBytes) != 0 {
					t.Fatalf("POST /preview (rev=%d) expected 202 empty body, got %d (%q)", ev.Revision, resp.StatusCode, string(bodyBytes))
				}
			case capture.EventRevoke:
				sawRevoke = true
				resp := postJSON("/revoke", map[string]any{
					"version":  browser.ProtocolVersion,
					"session":  sessionID,
					"id":       turnID,
					"revision": ev.Revision,
				})
				resp.Body.Close()
				if resp.StatusCode != http.StatusNoContent {
					t.Fatalf("POST /revoke expected 204, got %d", resp.StatusCode)
				}
			case capture.EventFinal:
				sawFinal = true
				finalWAV = ev.WAV
				eligibleRev = ev.EligibleRevision
			}
		}
	}
	if previewCount != 2 || !sawRevoke || !sawFinal || eligibleRev == nil || *eligibleRev != 1 {
		t.Fatalf("expected preview(0)->revoke(0)->preview(1)->final(eligible=1), got previews=%d revoke=%v final=%v eligible=%v", previewCount, sawRevoke, sawFinal, eligibleRev)
	}

	askResp := postJSON("/ask", map[string]any{
		"version":  browser.ProtocolVersion,
		"session":  sessionID,
		"id":       turnID,
		"revision": eligibleRev,
		"arm":      "P300",
		"model":    "private",
		"source":   "mic",
		"wav":      base64.StdEncoding.EncodeToString(finalWAV),
		"hint":     "Play something on the cello, actually make that the piano",
	})
	askBody, _ := io.ReadAll(askResp.Body)
	askResp.Body.Close()
	if askResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /ask expected 200, got %d: %s", askResp.StatusCode, askBody)
	}
	streamEvents, err := turn.ParseNDJSON(askBody)
	if err != nil || len(streamEvents) == 0 {
		t.Fatalf("ParseNDJSON failed: err=%v count=%d", err, len(streamEvents))
	}
	var fullReply strings.Builder
	for i, ev := range streamEvents {
		if ev.Seq != i+1 {
			t.Fatalf("out-of-order 1-based seq at %d: got %d want %d", i, ev.Seq, i+1)
		}
		if ev.Type == turn.EventDelta {
			fullReply.WriteString(ev.Text)
		}
	}
	if !strings.Contains(strings.ToLower(fullReply.String()), "piano") {
		t.Fatalf("expected final answer to address piano after 420ms revoke, got %q", fullReply.String())
	}

	// Confirm playback ACK and session clear.
	ackResp := postJSON("/ack", map[string]any{
		"version":     browser.ProtocolVersion,
		"session":     sessionID,
		"id":          turnID,
		"epoch":       epoch,
		"playback_ok": true,
	})
	ackResp.Body.Close()
	if ackResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /ack expected 200, got %d", ackResp.StatusCode)
	}

	clearResp := postJSON("/clear", map[string]any{
		"version": browser.ProtocolVersion,
		"session": sessionID,
	})
	clearResp.Body.Close()
	if clearResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /clear expected 200, got %d", clearResp.StatusCode)
	}
}

func TestF1LocalPresentationLatchAndIdempotentPresented(t *testing.T) {
	latch := browser.NewPresentationLatch()
	sessionID := turn.NewUUID()
	turnID := turn.NewUUID()

	// Drafts MUST NOT latch or call /presented.
	if _, _, err := latch.ObserveFinalText(sessionID, turnID, 1, "What's on your mind?", true); !errors.Is(err, browser.ErrDraftPresentationForbidden) {
		t.Fatalf("expected ErrDraftPresentationForbidden for draft, got %v", err)
	}
	if latch.IsLatched(sessionID, 1, f1.IntentOpenTopic) {
		t.Fatal("draft must never set presentation latch")
	}

	// Control follow-up does NOT latch opener.
	if _, matched, err := latch.ObserveFinalText(sessionID, turnID, 1, "What's on your mind about the cello?", false); err != nil || matched {
		t.Fatalf("specific follow-up control must not latch opener: matched=%v err=%v", matched, err)
	}

	// Final opener latches immediately and queues idempotent POST /presented payload.
	payload, matched, err := latch.ObserveFinalText(sessionID, turnID, 1, "So, what's on your mind?", false)
	if err != nil || !matched || payload.IsDraft || payload.Intent != f1.IntentOpenTopic {
		t.Fatalf("expected final opener latch, got matched=%v payload=%+v err=%v", matched, payload, err)
	}
	if !latch.IsLatched(sessionID, 1, f1.IntentOpenTopic) {
		t.Fatal("expected local presentation latch active immediately")
	}
	// Lost network receipt retains unsynced retry payload.
	unsynced := latch.UnsyncedPayloads(sessionID, 1)
	if len(unsynced) != 1 || unsynced[0].ID != turnID {
		t.Fatalf("expected 1 unsynced /presented retry payload, got %+v", unsynced)
	}

	// Exercise real loopback /presented endpoint (draft forbidden 403, final idempotent 204).
	engine := turn.NewEngine(turn.DefaultEngineConfig())
	defer engine.Close()
	engine.SetF2Readiness(sessionID, true, nil)
	ts := httptest.NewServer(turn.NewRelayHandler(turn.NewServer(engine), turn.DefaultRelayConfig()))
	defer ts.Close()

	sendPresented := func(p browser.PresentedPayload) int {
		raw, _ := json.Marshal(p)
		req, _ := http.NewRequest(http.MethodPost, ts.URL+"/presented", bytes.NewReader(raw))
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("POST /presented: %v", err)
		}
		resp.Body.Close()
		return resp.StatusCode
	}

	draftPayload := payload
	draftPayload.IsDraft = true
	if code := sendPresented(draftPayload); code != http.StatusForbidden {
		t.Fatalf("server /presented with is_draft=true expected 403, got %d", code)
	}
	// First send + idempotent replay both succeed (204).
	if code := sendPresented(payload); code != http.StatusNoContent {
		t.Fatalf("first POST /presented expected 204, got %d", code)
	}
	if code := sendPresented(payload); code != http.StatusNoContent {
		t.Fatalf("idempotent replay POST /presented expected 204, got %d", code)
	}
	latch.MarkSynced(sessionID, 1, payload.Intent)
	if len(latch.UnsyncedPayloads(sessionID, 1)) != 0 {
		t.Fatal("expected 0 unsynced payloads after MarkSynced")
	}

	// Session clear discards latches for fresh epoch.
	latch.ClearSession(sessionID)
	if latch.IsLatched(sessionID, 1, f1.IntentOpenTopic) {
		t.Fatal("ClearSession must discard prior-epoch latches")
	}
}

func TestDefaultOffSwitchesD3IsolationE3A4B4And64Specialists(t *testing.T) {
	sw := browser.DefaultBrowserSwitches()
	if sw.A1 || sw.D3 || sw.E3 || sw.A4 || sw.B4 || sw.A3Adaptive || sw.E4Learning {
		t.Fatalf("expected all switches default-off, got %+v", sw)
	}
	if err := sw.Set("A3", true); !errors.Is(err, features.ErrA3AdaptiveDeferred) {
		t.Fatalf("expected ErrA3AdaptiveDeferred, got %v", err)
	}
	if err := sw.Set("E4", true); !errors.Is(err, features.ErrE4LearningRetired) {
		t.Fatalf("expected ErrE4LearningRetired, got %v", err)
	}

	// Toggle A1, D3, E3, A4, B4 and verify D3 stays stripped from foundation IDs.
	for _, id := range []string{"A1", "D3", "E3", "A4", "B4"} {
		if err := sw.Set(id, true); err != nil {
			t.Fatalf("Set(%s, true): %v", id, err)
		}
	}
	for _, fid := range sw.EnabledFoundationIDs() {
		if fid == "D3" {
			t.Fatal("D3 must never appear in EnabledFoundationIDs")
		}
	}
	if err := sw.Rollback("D3"); err != nil || sw.D3 || !sw.A1 || !sw.E3 {
		t.Fatalf("single-flag rollback of D3 must not perturb sibling switches: %+v", sw)
	}
	sw.RollbackAll()
	if sw != browser.DefaultBrowserSwitches() {
		t.Fatalf("RollbackAll must restore exact S0 default-off state: %+v", sw)
	}

	// Frozen 64-specialist worker contract preserved.
	vc := browser.FrozenVoiceWorkerContract()
	if vc.TotalSpecialists != 64 || vc.GroupCount != 8 || vc.SpecialistsPerGroup != 8 || len(vc.Specialists) != 64 {
		t.Fatalf("broken 64-specialist worker contract: %+v", vc)
	}
	if vc.MaxSilentBufferBytes != 64000 || vc.FrozenWorkerSHA256 != browser.FrozenVoiceWorkerSHA256 {
		t.Fatalf("unexpected frozen worker pins: %+v", vc)
	}

	// D3 6-invariant promotion gate.
	allOK := d3.PromotionInput{
		PhraseMatch: true, PhonemeMatch: true, ContextMatch: true,
		VoiceBuildMatch: true, PredictorStateMatch: true, RevisionMatch: true,
	}
	if browser.CheckD3Promotion(false, allOK) {
		t.Fatal("D3 promotion must fail closed while switch is off")
	}
	if !browser.CheckD3Promotion(true, allOK) {
		t.Fatal("D3 promotion must succeed when enabled and all 6 invariants hold")
	}
	mismatch := allOK
	mismatch.PredictorStateMatch = false
	if browser.CheckD3Promotion(true, mismatch) {
		t.Fatal("D3 promotion must reject predictor state mismatch")
	}

	// E3 scheduler default fallback vs opt-in bounded priority.
	fbSched := browser.NewBrowserScheduler(false, e3.Worklet48kProfile())
	if fbSched.Mode() != e3.ModeFallbackCapped {
		t.Fatalf("expected E3 default ModeFallbackCapped, got %s", fbSched.Mode())
	}
	optSched := browser.NewBrowserScheduler(true, e3.Worklet48kProfile())
	if optSched.Mode() != e3.ModeBoundedPriority {
		t.Fatalf("expected E3 opt-in ModeBoundedPriority, got %s", optSched.Mode())
	}
	optSched.SetLoad(e3.LoadCPULoad)
	if optSched.EagerAllowed() {
		t.Fatal("E3 must disable eager speculative generation under CPU load")
	}

	// A4 barge-in: manual_only when off, ignore_echo on echo, duck_then_stop on consented speech.
	if d := browser.EvaluateBargeIn(browser.BargeInInput{A4Enabled: false, FullDuplexConsent: true, ActiveMicIndicator: true, PlaybackActive: true, SpeechRMS: 0.1, ConfirmedFrames: 3}); d.Action != "manual_only" {
		t.Fatalf("A4 off must remain manual_only, got %+v", d)
	}
	if d := browser.EvaluateBargeIn(browser.BargeInInput{A4Enabled: true, FullDuplexConsent: true, ActiveMicIndicator: true, PlaybackActive: true, EchoOnly: true, SpeechRMS: 0.1, ConfirmedFrames: 3}); d.Action != "ignore_echo" {
		t.Fatalf("A4 echo-only must ignore_echo, got %+v", d)
	}
	if d := browser.EvaluateBargeIn(browser.BargeInInput{A4Enabled: true, FullDuplexConsent: true, ActiveMicIndicator: true, PlaybackActive: true, EchoOnly: false, SpeechRMS: 0.08, ConfirmedFrames: 2}); d.Action != "duck_then_stop" || !d.StopPlayback || !d.SuppressAck {
		t.Fatalf("A4 real speech expected duck_then_stop, got %+v", d)
	}

	// B4 audible-prefix ledger stops obsolete queued tails after stop fence.
	ledger := browser.NewAudiblePrefixLedger(true, "turn-b4")
	if !ledger.RecordClausePlayed(0, 28) {
		t.Fatal("expected clause 0 recorded before fence")
	}
	ledger.FenceStop()
	if ledger.CanStartQueuedClause() {
		t.Fatal("obsolete queued clause must never start after B4 stop fence")
	}
	eligible, clauses, chars, dropped := ledger.RepairSummary()
	if !eligible || clauses != 1 || chars != 28 || dropped != 1 {
		t.Fatalf("unexpected B4 repair summary: eligible=%v clauses=%d chars=%d dropped=%d", eligible, clauses, chars, dropped)
	}
}

func TestRedactedMonotonicTelemetryExporter(t *testing.T) {
	tap := int64(10_000_000)
	usable := int64(50_000_000)
	finalSend := int64(900_000_000)
	tel := browser.RedactedTelemetry{
		SessionID:      "sess-1",
		TurnID:         "turn-1",
		Epoch:          1,
		Arm:            capture.ArmS0,
		CaptureMode:    capture.CaptureModeWorklet,
		ActiveFeatures: []string{"A1", "D3", "E4"}, // D3 & E4 must be stripped automatically.
		F2Trace: f2.Trace{
			Category:             f2.StartupAlreadyGranted,
			Mode:                 f2.ModeF2,
			Processor:            f2.ProcessorAudioWorklet,
			SampleRate:           48000,
			Epoch:                1,
			TurnID:               1,
			UserGestureNS:        f2.Timestamp(tap),
			TapFeedbackNS:        f2.Timestamp(tap),
			FirstVerifiedFrameNS: f2.Timestamp(usable),
			VisualReadyCueNS:     f2.Timestamp(usable),
		},
		TapNS:         f2.Timestamp(tap),
		UsableFrameNS: f2.Timestamp(usable),
		FinalSendNS:   f2.Timestamp(finalSend),
		InputWAVBytes: 32044,
		D3Isolated: &browser.D3IsolatedTelemetry{
			Enabled:             true,
			PeakPCMBytesPerTurn: 16000,
		},
	}

	raw, err := tel.ValidateAndExportJSON()
	if err != nil {
		t.Fatalf("ValidateAndExportJSON: %v", err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("unmarshal exported telemetry: %v", err)
	}
	// Unavailable milestones must be omitted, NEVER 0.
	if _, exists := decoded["ack_ns"]; exists {
		t.Fatal("unavailable ack_ns must be omitted, never mapped to 0")
	}
	if decoded["a3_endpoint_ms"].(float64) != 560 || decoded["e4_learning_enabled"].(bool) {
		t.Fatalf("locked telemetry fields violated: %v", decoded)
	}
	// D3 stripped from foundation active_features while preserved in isolated block.
	if feats, ok := decoded["active_features"].([]any); ok {
		for _, f := range feats {
			if f == "D3" || f == "E4" {
				t.Fatalf("forbidden feature %v leaked into foundation active_features", f)
			}
		}
	}

	// Non-monotonic timestamps must fail validation.
	badOrder := tel
	badOrder.FinalSendNS = f2.Timestamp(tap - 1)
	if _, err := badOrder.ValidateAndExportJSON(); !errors.Is(err, browser.ErrInvalidTelemetryOrder) {
		t.Fatalf("expected ErrInvalidTelemetryOrder, got %v", err)
	}

	// Redaction audit must reject transcripts, WAV payloads, or audio hashes.
	for _, leaky := range []string{
		`{"session_id":"s","transcript":"secret"}`,
		`{"session_id":"s","wav_sha256":"deadbeef"}`,
		`{"session_id":"s","nested":{"wav":"UklGRg=="}}`,
	} {
		if err := browser.AuditRedactedJSON([]byte(leaky)); !errors.Is(err, browser.ErrRedactionViolation) {
			t.Fatalf("AuditRedactedJSON(%s) expected ErrRedactionViolation, got %v", leaky, err)
		}
	}
}

func TestBrowserAssetsHygieneZeroPythonZeroDeviceNamesAndNoDuplicatedDSP(t *testing.T) {
	// 1. Embedded asset handler serves every required browser file with Cache-Control: no-store.
	requiredPaths := []string{
		"/",
		"/style.css",
		"/capture-worklet.js",
		"/scriptproc-fallback.js",
		"/speculative-voice-worker.js",
		"/playback-sink.js",
		"/chat-client.js",
		"/golden_wav_vectors.json",
	}
	handler := browser.AssetHandler()
	for _, reqPath := range requiredPaths {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodGet, reqPath, nil)
		handler.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK || rec.Body.Len() == 0 {
			t.Fatalf("AssetHandler GET %s expected 200 non-empty, got %d (%d bytes)", reqPath, rec.Code, rec.Body.Len())
		}
		if rec.Header().Get("Cache-Control") != "no-store" {
			t.Fatalf("AssetHandler GET %s missing Cache-Control: no-store", reqPath)
		}
	}

	// 2. Scan all files under browser/ for zero Python and zero personal device names.
	forbiddenDevice := regexp.MustCompile(`(?i)\b(` + strings.Join([]string{"el" + "ora", "m" + "acos", "cloud" + "top", "saf" + "ari", "m" + "ac"}, "|") + `)\b`)
	forbiddenPy := "py" + "thon3"
	err := filepath.WalkDir(".", func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() {
			return nil
		}
		if strings.HasSuffix(strings.ToLower(path), ".py") {
			t.Errorf("Python file forbidden in ada-conversation/browser: %s", path)
		}
		raw, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		text := string(raw)
		if m := forbiddenDevice.FindString(text); m != "" {
			t.Errorf("personal/platform device name %q found in %s", m, path)
		}
		if strings.Contains(text, forbiddenPy) {
			t.Errorf("%s reference forbidden in %s", forbiddenPy, path)
		}
		// Ensure JS files do not duplicate Blackman-sinc resampling or RIFF/WAVE encoding.
		if strings.HasSuffix(path, ".js") {
			for _, dup := range []string{"0.42 - 0.5", "\"RIFF\"", "'RIFF'", "sincBlackman"} {
				if strings.Contains(text, dup) {
					t.Errorf("duplicated DSP logic (%q) found in %s; must reuse Go WASM capture", dup, path)
				}
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("WalkDir: %v", err)
	}

	// 3. Verify key runtime contracts exist in JS/HTML assets.
	chatJS, err := os.ReadFile("chat-client.js")
	if err != nil {
		t.Fatalf("read chat-client.js: %v", err)
	}
	chatSrc := string(chatJS)
	for _, needle := range []string{
		"AbortController",
		"previewAbortController",
		"finalAbortController",
		"Starting microphone…",
		"Listening — speak now",
		"/preview",
		"/revoke",
		"/ask",
		"/presented",
		"/ack",
		"/stop",
		"/clear",
		"/health",
		"ada07/v1",
		"SPECULATION_CONSENT_NOTICE",
		"exportRedactedTelemetry",
		"createBrowserPlaybackSink",
		"waitForDrain",
	} {
		if !strings.Contains(chatSrc, needle) {
			t.Errorf("chat-client.js missing required contract token %q", needle)
		}
	}

	workerJS, err := os.ReadFile("speculative-voice-worker.js")
	if err != nil {
		t.Fatalf("read speculative-voice-worker.js: %v", err)
	}
	for _, needle := range []string{
		"TOTAL_SPECIALISTS = 64",
		"MAX_SILENT_BUFFER_BYTES = 64000",
		browser.FrozenVoiceWorkerSHA256,
		"PhraseMatch",
		"PredictorStateMatch",
	} {
		if !strings.Contains(string(workerJS), needle) {
			t.Errorf("speculative-voice-worker.js missing required contract token %q", needle)
		}
	}

	// 4. Verify index.html links Fari-compiled style.css, wasm_exec.js, and chat-client.js.
	indexHTML, err := os.ReadFile("index.html")
	if err != nil {
		t.Fatalf("read index.html: %v", err)
	}
	for _, needle := range []string{`href="./style.css"`, `src="./wasm_exec.js"`, `src="./chat-client.js"`, `ada-switch-d3`, `ada-consent-box`} {
		if !strings.Contains(string(indexHTML), needle) {
			t.Errorf("index.html missing required element/link %q", needle)
		}
	}

	// 5. Verify ES module import/export consistency across local JS files.
	jsFiles := []string{"capture-worklet.js", "scriptproc-fallback.js", "speculative-voice-worker.js", "playback-sink.js", "chat-client.js"}
	jsContents := make(map[string]string, len(jsFiles))
	for _, f := range jsFiles {
		raw, err := os.ReadFile(f)
		if err != nil {
			t.Fatalf("read %s: %v", f, err)
		}
		jsContents[f] = string(raw)
	}
	importRe := regexp.MustCompile(`(?s)import\s*\{([^}]+)\}\s*from\s*"\.\/([^"]+)"`)
	for fname, src := range jsContents {
		matches := importRe.FindAllStringSubmatch(src, -1)
		for _, m := range matches {
			targetFile := m[2]
			targetSrc, ok := jsContents[targetFile]
			if !ok {
				t.Errorf("%s imports missing local module %q", fname, targetFile)
				continue
			}
			for _, sym := range strings.Split(m[1], ",") {
				sym = strings.TrimSpace(sym)
				if sym == "" {
					continue
				}
				exportPat := regexp.MustCompile(`\bexport\s+(?:async\s+)?(?:const|let|var|function|class)\s+` + regexp.QuoteMeta(sym) + `\b`)
				if !exportPat.MatchString(targetSrc) {
					t.Errorf("%s imports %q from %s, but %s does not export it", fname, sym, targetFile, targetFile)
				}
			}
		}
	}
}
