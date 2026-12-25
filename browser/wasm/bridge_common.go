package main

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"sync"

	"github.com/WillBeebe/ada-conversation/browser"
	"github.com/WillBeebe/ada-conversation/capture"
	"github.com/WillBeebe/ada-conversation/f2"
	"github.com/WillBeebe/ada-conversation/features/d3"
	"github.com/WillBeebe/ada-conversation/features/e3"
)

// WasmBridge provides handle-based access to the shared Go capture, F1, F2,
// feature switches, D3/E3/A4/B4, and redacted telemetry engine for both the
// GOOS=js GOARCH=wasm entry point and native Go bridge tests.
type WasmBridge struct {
	mu         sync.Mutex
	nextID     int
	detectors  map[int]*browser.DetectorSession
	handshakes map[int]*browser.HandshakeController
	schedulers map[int]e3.BrowserScheduler
	ledgers    map[int]*browser.AudiblePrefixLedger
	latch      *browser.PresentationLatch
	switches   browser.BrowserSwitches
}

// NewWasmBridge initializes a fresh bridge in the frozen S0 default-off state.
func NewWasmBridge() *WasmBridge {
	return &WasmBridge{
		nextID:     1,
		detectors:  make(map[int]*browser.DetectorSession),
		handshakes: make(map[int]*browser.HandshakeController),
		schedulers: make(map[int]e3.BrowserScheduler),
		ledgers:    make(map[int]*browser.AudiblePrefixLedger),
		latch:      browser.NewPresentationLatch(),
		switches:   browser.DefaultBrowserSwitches(),
	}
}

// TrimSlice delegates directly to capture.TrimSlice via browser.TrimSlice.
func (b *WasmBridge) TrimSlice(samples []float32, sampleRate, firstVoiced, lastVoiced int) []float32 {
	return browser.TrimSlice(samples, sampleRate, firstVoiced, lastVoiced)
}

// ResampleSinc delegates directly to capture.ResampleSinc via browser.ResampleSinc.
func (b *WasmBridge) ResampleSinc(samples []float32, srcRate, dstRate int) []float32 {
	return browser.ResampleSinc(samples, srcRate, dstRate)
}

// EncodeWAVPCM16 delegates directly to capture.EncodeWAVPCM16 via browser.EncodeWAVPCM16.
func (b *WasmBridge) EncodeWAVPCM16(samples []float32, sampleRate int) ([]byte, error) {
	return browser.EncodeWAVPCM16(samples, sampleRate)
}

// BuildCanonicalWAV delegates directly to capture.BuildCanonicalWAV via browser.BuildCanonicalWAV.
func (b *WasmBridge) BuildCanonicalWAV(samples []float32, srcRate int) ([]byte, error) {
	return browser.BuildCanonicalWAV(samples, srcRate)
}

// EqualPCM16WAV delegates directly to capture.EqualPCM16WAV via browser.EqualPCM16WAV.
func (b *WasmBridge) EqualPCM16WAV(a, c []byte) bool {
	return browser.EqualPCM16WAV(a, c)
}

// CreateDetector creates a 20 ms frame-cursor detector handle from JSON config.
func (b *WasmBridge) CreateDetector(cfgJSON string) (int, error) {
	var cfg browser.DetectorConfig
	if err := json.Unmarshal([]byte(cfgJSON), &cfg); err != nil {
		return 0, fmt.Errorf("invalid detector config JSON: %w", err)
	}
	b.mu.Lock()
	if !cfg.A1Enabled && b.switches.A1 {
		cfg.A1Enabled = true
	}
	b.mu.Unlock()

	det, err := browser.NewDetectorSession(cfg)
	if err != nil {
		return 0, err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	id := b.nextID
	b.nextID++
	b.detectors[id] = det
	return id, nil
}

// ProcessDetectorChunk feeds copied float32 PCM samples into a detector handle
// and returns JSON-encoded DetectorEventJSON records.
func (b *WasmBridge) ProcessDetectorChunk(id int, chunk []float32) (string, error) {
	b.mu.Lock()
	det, ok := b.detectors[id]
	b.mu.Unlock()
	if !ok {
		return "", fmt.Errorf("unknown detector handle %d", id)
	}
	evs, err := det.ProcessChunk(chunk)
	if err != nil {
		return "", err
	}
	enc := browser.EncodeDetectorEvents(evs)
	raw, err := json.Marshal(enc)
	if err != nil {
		return "", err
	}
	return string(raw), nil
}

// SetDetectorAckPending updates ackPending on a detector handle.
func (b *WasmBridge) SetDetectorAckPending(id int, pending bool) error {
	b.mu.Lock()
	det, ok := b.detectors[id]
	b.mu.Unlock()
	if !ok {
		return fmt.Errorf("unknown detector handle %d", id)
	}
	det.SetAckPending(pending)
	return nil
}

// DetectorStateJSON returns a JSON snapshot of capture.State for handle id.
func (b *WasmBridge) DetectorStateJSON(id int) (string, error) {
	b.mu.Lock()
	det, ok := b.detectors[id]
	b.mu.Unlock()
	if !ok {
		return "", fmt.Errorf("unknown detector handle %d", id)
	}
	raw, err := json.Marshal(det.State())
	if err != nil {
		return "", err
	}
	return string(raw), nil
}

// DestroyDetector releases a detector handle and its retained sample buffer.
func (b *WasmBridge) DestroyDetector(id int) {
	b.mu.Lock()
	delete(b.detectors, id)
	b.mu.Unlock()
}

// CreateHandshake creates an F2 first-frame handshake controller handle.
func (b *WasmBridge) CreateHandshake(cfgJSON string) (int, error) {
	cfg := browser.DefaultHandshakeConfig()
	if cfgJSON != "" {
		if err := json.Unmarshal([]byte(cfgJSON), &cfg); err != nil {
			return 0, fmt.Errorf("invalid handshake config JSON: %w", err)
		}
	}
	hc := browser.NewHandshakeController(cfg)
	b.mu.Lock()
	defer b.mu.Unlock()
	id := b.nextID
	b.nextID++
	b.handshakes[id] = hc
	return id, nil
}

// HandshakeTap handles synchronous tap transition to "Starting microphone…".
func (b *WasmBridge) HandshakeTap(id int, nowNS int64) (string, error) {
	b.mu.Lock()
	hc, ok := b.handshakes[id]
	b.mu.Unlock()
	if !ok {
		return "", fmt.Errorf("unknown handshake handle %d", id)
	}
	raw, err := json.Marshal(hc.OnTap(nowNS))
	return string(raw), err
}

// HandshakePermissionPending transitions F2 UI to permission prompt notice.
func (b *WasmBridge) HandshakePermissionPending(id int, nowNS int64, epoch uint64) (string, error) {
	b.mu.Lock()
	hc, ok := b.handshakes[id]
	b.mu.Unlock()
	if !ok {
		return "", fmt.Errorf("unknown handshake handle %d", id)
	}
	raw, err := json.Marshal(hc.OnPermissionPending(nowNS, epoch))
	return string(raw), err
}

// HandshakePermissionDenied records denied microphone access and releases tracks.
func (b *WasmBridge) HandshakePermissionDenied(id int, nowNS int64, epoch uint64) (string, error) {
	b.mu.Lock()
	hc, ok := b.handshakes[id]
	b.mu.Unlock()
	if !ok {
		return "", fmt.Errorf("unknown handshake handle %d", id)
	}
	raw, err := json.Marshal(hc.OnPermissionDenied(nowNS, epoch))
	return string(raw), err
}

// HandshakeTrackAcquired registers a MediaStreamTrack or signals immediate stop for late tracks.
func (b *WasmBridge) HandshakeTrackAcquired(id int, nowNS int64, epoch uint64, trackID string) (string, error) {
	b.mu.Lock()
	hc, ok := b.handshakes[id]
	b.mu.Unlock()
	if !ok {
		return "", fmt.Errorf("unknown handshake handle %d", id)
	}
	stopNow, snap := hc.OnTrackAcquired(nowNS, epoch, trackID)
	raw, err := json.Marshal(struct {
		StopImmediately bool                      `json:"stop_immediately"`
		Snapshot        browser.HandshakeSnapshot `json:"snapshot"`
	}{
		StopImmediately: stopNow,
		Snapshot:        snap,
	})
	return string(raw), err
}

// HandshakeFrame feeds one captured audio frame into the F2 handshake.
func (b *WasmBridge) HandshakeFrame(id int, nowNS int64, epoch uint64, samples []float32, trackLive, trackEnabled, trackUnmuted, contextRunning bool) (string, error) {
	b.mu.Lock()
	hc, ok := b.handshakes[id]
	b.mu.Unlock()
	if !ok {
		return "", fmt.Errorf("unknown handshake handle %d", id)
	}
	step := hc.OnFrame(nowNS, epoch, samples, trackLive, trackEnabled, trackUnmuted, contextRunning)
	raw, err := json.Marshal(step)
	return string(raw), err
}

// HandshakeLifecycle handles end/cancel/tab_hidden/navigation/route_change/permission_loss/device_error.
func (b *WasmBridge) HandshakeLifecycle(id int, nowNS int64, epoch uint64, event string) (string, error) {
	b.mu.Lock()
	hc, ok := b.handshakes[id]
	b.mu.Unlock()
	if !ok {
		return "", fmt.Errorf("unknown handshake handle %d", id)
	}
	released, snap := hc.OnLifecycle(nowNS, epoch, f2.LifecycleEvent(event))
	raw, err := json.Marshal(struct {
		TracksReleased int                       `json:"tracks_released"`
		Snapshot       browser.HandshakeSnapshot `json:"snapshot"`
	}{
		TracksReleased: released,
		Snapshot:       snap,
	})
	return string(raw), err
}

// HandshakeReadyTonePCM returns synthesized gentle raised-cosine ready tone samples.
func (b *WasmBridge) HandshakeReadyTonePCM(id int, sampleRate int) ([]float32, error) {
	b.mu.Lock()
	hc, ok := b.handshakes[id]
	b.mu.Unlock()
	if !ok {
		return nil, fmt.Errorf("unknown handshake handle %d", id)
	}
	return hc.ReadyToneSamples(sampleRate), nil
}

// HandshakeRetainedWAVBase64 encodes retained samples for manual Send Now via capture.BuildCanonicalWAV.
func (b *WasmBridge) HandshakeRetainedWAVBase64(id int, sampleRate int) (string, error) {
	b.mu.Lock()
	hc, ok := b.handshakes[id]
	b.mu.Unlock()
	if !ok {
		return "", fmt.Errorf("unknown handshake handle %d", id)
	}
	samples := hc.RetainedSamples()
	if len(samples) == 0 {
		return "", fmt.Errorf("no retained audio samples available")
	}
	return b.BuildCanonicalWAVBase64(samples, sampleRate)
}

// HandshakeSetReadyTone updates ready tone enabled/muted controls on a handshake handle.
func (b *WasmBridge) HandshakeSetReadyTone(id int, enabled, muted bool) error {
	b.mu.Lock()
	hc, ok := b.handshakes[id]
	b.mu.Unlock()
	if !ok {
		return fmt.Errorf("unknown handshake handle %d", id)
	}
	hc.SetReadyToneControls(enabled, muted)
	return nil
}

// DestroyHandshake releases a handshake controller handle.
func (b *WasmBridge) DestroyHandshake(id int) {
	b.mu.Lock()
	delete(b.handshakes, id)
	b.mu.Unlock()
}

// CreateScheduler creates an E3 browser scheduler handle (bounded priority if E3 on, capped FIFO fallback if off).
func (b *WasmBridge) CreateScheduler(backendKind string, sampleRate, framesPerQuantum int) (int, error) {
	b.mu.Lock()
	e3On := b.switches.E3
	b.mu.Unlock()
	kind := e3.BackendAudioWorklet
	mainThread := false
	if backendKind == string(e3.BackendScriptProcessor) || backendKind == "script_processor" {
		kind = e3.BackendScriptProcessor
		mainThread = true
	}
	prof, err := e3.NewAudioBackendProfile("browser_runtime", kind, sampleRate, framesPerQuantum, mainThread)
	if err != nil {
		prof = e3.Worklet48kProfile()
	}
	sched := browser.NewBrowserScheduler(e3On, prof)
	b.mu.Lock()
	defer b.mu.Unlock()
	id := b.nextID
	b.nextID++
	b.schedulers[id] = sched
	return id, nil
}

// SchedulerSnapshotJSON returns the current E3 BrowserScheduler telemetry snapshot.
func (b *WasmBridge) SchedulerSnapshotJSON(id int) (string, error) {
	b.mu.Lock()
	sched, ok := b.schedulers[id]
	b.mu.Unlock()
	if !ok {
		return "", fmt.Errorf("unknown scheduler handle %d", id)
	}
	raw, err := json.Marshal(sched.Snapshot())
	return string(raw), err
}

// ObserveFinalPresented evaluates F1 opener latching strictly for final text.
func (b *WasmBridge) ObserveFinalPresented(sessionID, turnID string, epoch uint64, text string, isDraft bool) (string, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	payload, matched, err := b.latch.ObserveFinalText(sessionID, turnID, epoch, text, isDraft)
	if err != nil {
		return "", err
	}
	raw, mErr := json.Marshal(struct {
		Matched bool                     `json:"matched"`
		Payload browser.PresentedPayload `json:"payload,omitempty"`
	}{
		Matched: matched,
		Payload: payload,
	})
	return string(raw), mErr
}

// MarkPresentedSynced records confirmed server receipt for a latched intent.
func (b *WasmBridge) MarkPresentedSynced(sessionID string, epoch uint64, intent string) {
	b.mu.Lock()
	b.latch.MarkSynced(sessionID, epoch, intent)
	b.mu.Unlock()
}

// UnsyncedPresentedJSON returns any pending /presented retries for (sessionID, epoch).
func (b *WasmBridge) UnsyncedPresentedJSON(sessionID string, epoch uint64) (string, error) {
	b.mu.Lock()
	pending := b.latch.UnsyncedPayloads(sessionID, epoch)
	b.mu.Unlock()
	raw, err := json.Marshal(pending)
	return string(raw), err
}

// ClearPresentedSession clears all latches for sessionID on /clear.
func (b *WasmBridge) ClearPresentedSession(sessionID string) {
	b.mu.Lock()
	b.latch.ClearSession(sessionID)
	b.mu.Unlock()
}

// SetSwitch toggles an isolated browser feature switch (A1/D3/E3/A4/B4); fails closed on A3/E4.
func (b *WasmBridge) SetSwitch(id string, enabled bool) (string, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.switches.Set(id, enabled); err != nil {
		return "", err
	}
	raw, err := json.Marshal(b.switches.Effective())
	return string(raw), err
}

// SwitchesJSON returns the current effective browser switches.
func (b *WasmBridge) SwitchesJSON() (string, error) {
	b.mu.Lock()
	sw := b.switches.Effective()
	b.mu.Unlock()
	raw, err := json.Marshal(sw)
	return string(raw), err
}

// CheckD3Promotion evaluates Fari 5 D3 6-invariant promotion under the current D3 switch.
func (b *WasmBridge) CheckD3Promotion(inputJSON string) (bool, error) {
	var in d3.PromotionInput
	if err := json.Unmarshal([]byte(inputJSON), &in); err != nil {
		return false, err
	}
	b.mu.Lock()
	enabled := b.switches.D3
	b.mu.Unlock()
	return browser.CheckD3Promotion(enabled, in), nil
}

// EvaluateBargeIn evaluates opt-in A4 barge-in under the current A4 switch.
func (b *WasmBridge) EvaluateBargeIn(inputJSON string) (string, error) {
	var in browser.BargeInInput
	if err := json.Unmarshal([]byte(inputJSON), &in); err != nil {
		return "", err
	}
	b.mu.Lock()
	in.A4Enabled = in.A4Enabled && b.switches.A4
	b.mu.Unlock()
	raw, err := json.Marshal(browser.EvaluateBargeIn(in))
	return string(raw), err
}

// VoiceContractJSON returns the preserved frozen 64-specialist voice worker contract.
func (b *WasmBridge) VoiceContractJSON() (string, error) {
	raw, err := json.Marshal(browser.FrozenVoiceWorkerContract())
	return string(raw), err
}

// ExportRedactedTelemetryJSON validates monotonic timestamps and redaction rules.
func (b *WasmBridge) ExportRedactedTelemetryJSON(telemetryJSON string) (string, error) {
	var t browser.RedactedTelemetry
	if err := json.Unmarshal([]byte(telemetryJSON), &t); err != nil {
		return "", fmt.Errorf("invalid telemetry JSON: %w", err)
	}
	raw, err := t.ValidateAndExportJSON()
	if err != nil {
		return "", err
	}
	return string(raw), nil
}

// RunGoldenParityJSON runs all canonical golden WAV parity vectors through the
// WASM-shared capture core and returns JSON results for cross-language self-test.
func (b *WasmBridge) RunGoldenParityJSON() (string, error) {
	specs := browser.DefaultGoldenVectorSpecs()
	out := make([]browser.GoldenWAVVector, 0, len(specs))
	for _, spec := range specs {
		vec, _, err := browser.ComputeGoldenWAVVector(spec)
		if err != nil {
			return "", err
		}
		out = append(out, vec)
	}
	raw, err := json.Marshal(out)
	return string(raw), err
}

// BuildCanonicalWAVBase64 is a convenience helper returning base64 WAV + SHA-256.
func (b *WasmBridge) BuildCanonicalWAVBase64(samples []float32, srcRate int) (string, error) {
	wav, err := b.BuildCanonicalWAV(samples, srcRate)
	if err != nil {
		return "", err
	}
	raw, err := json.Marshal(struct {
		WAVBase64  string `json:"wav_base64"`
		ByteLength int    `json:"byte_length"`
		SampleRate int    `json:"sample_rate"`
		SHA256     string `json:"sha256"`
	}{
		WAVBase64:  base64.StdEncoding.EncodeToString(wav),
		ByteLength: len(wav),
		SampleRate: capture.CanonicalSampleRate,
		SHA256:     browser.WAVSHA256Hex(wav),
	})
	return string(raw), err
}
