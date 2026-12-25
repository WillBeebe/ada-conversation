// Package browser provides the portable Go capture, F2 first-frame handshake,
// F1 presentation latch, Ada 07 speculative capture/revoke/final, isolated
// default-off feature switches (A1/D3/E3/A4/B4), frozen 64-specialist voice
// worker contract, and redacted monotonic telemetry core shared identically
// between native Go tests and the browser WebAssembly target (browser/wasm).
//
// All DSP operations (trimming, Blackman-windowed sinc resampling, canonical
// 16 kHz mono PCM16 WAV encoding/validation/comparison, and 20 ms frame-cursor
// detection) reuse ada-conversation/capture directly without duplicating logic.
package browser

import (
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"fmt"
	"strings"

	"github.com/WillBeebe/ada-conversation/capture"
	"github.com/WillBeebe/ada-conversation/features"
	"github.com/WillBeebe/ada-conversation/features/d3"
	"github.com/WillBeebe/ada-conversation/features/e3"
	"github.com/WillBeebe/ada-conversation/features/listen"
	"github.com/WillBeebe/ada-conversation/features/voice"
)

const (
	// ProtocolVersion is the Ada 07 HTTP/NDJSON wire protocol version.
	ProtocolVersion = "ada07/v1"

	// FrozenVoiceWorkerSHA256 pins the preserved 64-specialist prewarmed voice worker.
	FrozenVoiceWorkerSHA256 = "192417adf0d234547630d4ec8df186829f5b23de3016af1d64e27d41c892c218"

	// SpeculationConsentNotice is shown explicitly before the first mic click when
	// a non-S0 speculative experiment arm is selected.
	SpeculationConsentNotice = "Experiment mode: microphone audio may be sent to the configured private local server during a pause to prepare a draft. Drafts are never shown or spoken and are discarded immediately if you keep speaking."
)

// -----------------------------------------------------------------------------
// Zero-Duplication DSP Delegation to ada-conversation/capture
// -----------------------------------------------------------------------------

// TrimSlice delegates directly to capture.TrimSlice (220 ms onset, 160 ms release).
func TrimSlice(samples []float32, sampleRate, firstVoicedSample, lastVoicedSample int) []float32 {
	return capture.TrimSlice(samples, sampleRate, firstVoicedSample, lastVoicedSample)
}

// ResampleSinc delegates directly to capture.ResampleSinc (Blackman-windowed sinc).
func ResampleSinc(samples []float32, srcRate, dstRate int) []float32 {
	return capture.ResampleSinc(samples, srcRate, dstRate)
}

// EncodeWAVPCM16 delegates directly to capture.EncodeWAVPCM16 (canonical 16 kHz mono PCM16).
func EncodeWAVPCM16(samples []float32, sampleRate int) ([]byte, error) {
	return capture.EncodeWAVPCM16(samples, sampleRate)
}

// BuildCanonicalWAV delegates directly to capture.BuildCanonicalWAV.
func BuildCanonicalWAV(slice []float32, srcRate int) ([]byte, error) {
	return capture.BuildCanonicalWAV(slice, srcRate)
}

// DecodeAndValidateWAVPCM16 delegates directly to capture.DecodeAndValidateWAVPCM16.
func DecodeAndValidateWAVPCM16(wav []byte, maxBytes int) ([]int16, int, error) {
	if maxBytes <= 0 {
		maxBytes = capture.DefaultMaxWAVBytes
	}
	return capture.DecodeAndValidateWAVPCM16(wav, maxBytes)
}

// EqualPCM16WAV delegates directly to capture.EqualPCM16WAV.
func EqualPCM16WAV(a, b []byte) bool {
	return capture.EqualPCM16WAV(a, b)
}

// WAVSHA256Hex returns the lowercase hex SHA-256 digest of a WAV payload.
func WAVSHA256Hex(wav []byte) string {
	sum := sha256.Sum256(wav)
	return hex.EncodeToString(sum[:])
}

// -----------------------------------------------------------------------------
// Browser Default-Off Feature Switches (A1, D3, E3, A4, B4) & Locked A3/E4
// -----------------------------------------------------------------------------

// BrowserSwitches holds all browser-side opt-in feature switches. Its zero value
// is the exact frozen S0 baseline (all switches off).
//
// D3 is strictly isolated outside foundation comparison telemetry.
// A3Adaptive and E4Learning are permanently locked off (fail-closed).
type BrowserSwitches struct {
	A1 bool `json:"a1"` // Quiet-speech dual-threshold hysteresis detector
	D3 bool `json:"d3"` // Isolated silent speculative RAM voice worker (outside foundation comparison)
	E3 bool `json:"e3"` // Priority-capped browser audio deadline scheduler
	A4 bool `json:"a4"` // Consented full-duplex barge-in duck-then-stop policy
	B4 bool `json:"b4"` // Audible-prefix ledger & graceful mid-turn clause repair

	// Permanently locked retired/deferred controls (must remain false).
	A3Adaptive bool `json:"a3_adaptive"`
	E4Learning bool `json:"e4_learning"`
}

// DefaultBrowserSwitches returns the frozen S0 default-off switch state.
func DefaultBrowserSwitches() BrowserSwitches {
	return BrowserSwitches{}
}

// Validate rejects any attempt to enable deferred A3 adaptive endpointing or
// retired E4 online speculation learning.
func (s BrowserSwitches) Validate() error {
	if s.A3Adaptive {
		return features.ErrA3AdaptiveDeferred
	}
	if s.E4Learning {
		return features.ErrE4LearningRetired
	}
	return nil
}

// Effective returns a fail-closed copy with locked controls forced off.
func (s BrowserSwitches) Effective() BrowserSwitches {
	s.A3Adaptive = false
	s.E4Learning = false
	return s
}

// FoundationSwitches strips isolated D3 so foundation comparison never includes D3.
func (s BrowserSwitches) FoundationSwitches() BrowserSwitches {
	eff := s.Effective()
	eff.D3 = false
	return eff
}

// EnabledFoundationIDs returns sorted active foundation browser switch IDs (never D3).
func (s BrowserSwitches) EnabledFoundationIDs() []string {
	f := s.FoundationSwitches()
	var out []string
	if f.A1 {
		out = append(out, "A1")
	}
	if f.A4 {
		out = append(out, "A4")
	}
	if f.B4 {
		out = append(out, "B4")
	}
	if f.E3 {
		out = append(out, "E3")
	}
	return out
}

// Set toggles one browser feature switch by canonical ID; fails closed on A3/E4/unknown.
func (s *BrowserSwitches) Set(id string, enabled bool) error {
	norm := strings.ToUpper(strings.TrimSpace(id))
	norm = strings.ReplaceAll(norm, "-", "_")
	switch norm {
	case "A1":
		s.A1 = enabled
	case "D3":
		s.D3 = enabled
	case "E3":
		s.E3 = enabled
	case "A4":
		s.A4 = enabled
	case "B4":
		s.B4 = enabled
	case "A3", "A3_ADAPTIVE", "A3_ENDPOINT", "ADAPTIVE_ENDPOINT":
		s.A3Adaptive = false
		if enabled {
			return features.ErrA3AdaptiveDeferred
		}
	case "E4", "E4_LEARNING", "E4_ADAPTIVE", "ADAPTIVE_SPECULATION", "ONLINE_LEARNING":
		s.E4Learning = false
		if enabled {
			return features.ErrE4LearningRetired
		}
	default:
		return fmt.Errorf("%w: %q", features.ErrUnknownFeature, id)
	}
	return nil
}

// Rollback disables a single switch without affecting other active switches.
func (s *BrowserSwitches) Rollback(id string) error {
	return s.Set(id, false)
}

// RollbackAll resets every browser feature switch to the frozen S0 baseline.
func (s *BrowserSwitches) RollbackAll() {
	*s = BrowserSwitches{}
}

// -----------------------------------------------------------------------------
// Detector Session (Frozen capture.Detector default + opt-in A1 switch)
// -----------------------------------------------------------------------------

// DetectorConfig configures a browser capture detector reusing capture.Config.
type DetectorConfig struct {
	SampleRate         int                 `json:"sample_rate"`
	Arm                capture.Arm         `json:"arm"`
	Mode               capture.CaptureMode `json:"mode"`
	Enabled            bool                `json:"enabled"`
	Consented          bool                `json:"consented"`
	SourceMic          bool                `json:"source_mic"`
	PrivateRoute       bool                `json:"private_route"`
	AckPending         bool                `json:"ack_pending"`
	BackendCompatible  bool                `json:"backend_compatible"`
	VoiceThreshold     float32             `json:"voice_threshold,omitempty"`
	EndpointGateMS     int                 `json:"endpoint_gate_ms,omitempty"`
	MaxPreviewsPerTurn int                 `json:"max_previews_per_turn,omitempty"`
	A1Enabled          bool                `json:"a1_enabled,omitempty"`
}

// DetectorEventJSON is the portable wire/WASM serialization of capture.Event.
type DetectorEventJSON struct {
	Kind             capture.EventKind `json:"kind"`
	Arm              capture.Arm       `json:"arm"`
	Frame            int               `json:"frame"`
	TimeMS           int               `json:"time_ms"`
	SilenceMS        int               `json:"silence_ms"`
	Revision         int               `json:"revision"`
	NextRevision     int               `json:"next_revision"`
	EligibleRevision *int              `json:"eligible_revision,omitempty"`
	Attempt          int               `json:"attempt,omitempty"`
	WAVBase64        string            `json:"wav_base64,omitempty"`
	WAVBytes         int               `json:"wav_bytes,omitempty"`
	WAVSHA256        string            `json:"wav_sha256,omitempty"`
}

// DetectorSession wraps capture.Detector (frozen default) or listen.AdaptiveTwoThresholdDetector
// (when opt-in A1 switch is enabled) while locking endpoint gate to fixed 560 ms (550 ms threshold).
type DetectorSession struct {
	a1Enabled bool
	frozen    *capture.Detector
	adaptive  *listen.AdaptiveTwoThresholdDetector
	cfg       capture.Config
}

// NewDetectorSession constructs a deterministic 20 ms frame-cursor detector.
func NewDetectorSession(cfg DetectorConfig) (*DetectorSession, error) {
	base := capture.Config{
		SampleRate:         cfg.SampleRate,
		Arm:                cfg.Arm,
		Mode:               cfg.Mode,
		Enabled:            cfg.Enabled,
		Consented:          cfg.Consented,
		SourceMic:          cfg.SourceMic,
		PrivateRoute:       cfg.PrivateRoute,
		AckPending:         cfg.AckPending,
		BackendCompatible:  cfg.BackendCompatible,
		VoiceThreshold:     cfg.VoiceThreshold,
		EndpointGateMS:     capture.EndpointGateMS,
		MaxPreviewsPerTurn: cfg.MaxPreviewsPerTurn,
	}
	if cfg.A1Enabled {
		ad, err := listen.NewAdaptiveTwoThresholdDetector(listen.AdaptiveConfig{
			Base:    base,
			Enabled: true,
			Params:  listen.DefaultAdaptiveParams(),
		})
		if err != nil {
			return nil, err
		}
		return &DetectorSession{
			a1Enabled: true,
			adaptive:  ad,
			cfg:       base,
		}, nil
	}
	det, err := capture.NewDetector(base)
	if err != nil {
		return nil, err
	}
	return &DetectorSession{
		a1Enabled: false,
		frozen:    det,
		cfg:       base,
	}, nil
}

// ProcessChunk advances the 20 ms frame cursor without peeking ahead.
func (d *DetectorSession) ProcessChunk(chunk []float32) ([]capture.Event, error) {
	if d.a1Enabled && d.adaptive != nil {
		return d.adaptive.ProcessChunk(chunk)
	}
	return d.frozen.ProcessChunk(chunk)
}

// SetAckPending updates whether prior playback ACK is pending (blocks previews).
func (d *DetectorSession) SetAckPending(pending bool) {
	if d.frozen != nil {
		d.frozen.SetAckPending(pending)
	}
	d.cfg.AckPending = pending
}

// State returns a value snapshot of the underlying capture.State.
func (d *DetectorSession) State() capture.State {
	if d.a1Enabled && d.adaptive != nil {
		return d.adaptive.State()
	}
	return d.frozen.State()
}

// EncodeDetectorEvents converts capture.Events into JSON-friendly WASM envelopes.
func EncodeDetectorEvents(events []capture.Event) []DetectorEventJSON {
	out := make([]DetectorEventJSON, 0, len(events))
	for _, ev := range events {
		item := DetectorEventJSON{
			Kind:             ev.Kind,
			Arm:              ev.Arm,
			Frame:            ev.Frame,
			TimeMS:           ev.TimeMS,
			SilenceMS:        ev.SilenceMS,
			Revision:         ev.Revision,
			NextRevision:     ev.NextRevision,
			EligibleRevision: ev.EligibleRevision,
			Attempt:          ev.Attempt,
		}
		if len(ev.WAV) > 0 {
			item.WAVBase64 = base64.StdEncoding.EncodeToString(ev.WAV)
			item.WAVBytes = len(ev.WAV)
			item.WAVSHA256 = WAVSHA256Hex(ev.WAV)
		}
		out = append(out, item)
	}
	return out
}

// -----------------------------------------------------------------------------
// A4 Barge-In, B4 Audible-Prefix Ledger, D3 Promotion, E3 Scheduler & 64-Specialist Contract
// -----------------------------------------------------------------------------

// VoiceWorkerContract describes the preserved frozen 64-specialist browser voice worker.
type VoiceWorkerContract struct {
	TotalSpecialists     int                         `json:"total_specialists"`
	GroupCount           int                         `json:"group_count"`
	SpecialistsPerGroup  int                         `json:"specialists_per_group"`
	SampleRate           int                         `json:"sample_rate"`
	TargetLoudnessDBFS   float64                     `json:"target_loudness_dbfs"`
	MaxSilentBufferBytes int                         `json:"max_silent_buffer_bytes"`
	FrozenWorkerSHA256   string                      `json:"frozen_worker_sha256"`
	Groups               []voice.SpecialistGroupInfo `json:"groups"`
	Specialists          []voice.Specialist          `json:"specialists"`
}

// FrozenVoiceWorkerContract returns the exact 64-specialist worker contract from features/voice and features/d3.
func FrozenVoiceWorkerContract() VoiceWorkerContract {
	return VoiceWorkerContract{
		TotalSpecialists:     voice.TotalSpecialists,
		GroupCount:           voice.SpecialistGroupCount,
		SpecialistsPerGroup:  voice.SpecialistsPerGroup,
		SampleRate:           voice.SampleRate,
		TargetLoudnessDBFS:   voice.TargetLoudnessDBFS,
		MaxSilentBufferBytes: d3.MaxSilentBufferBytes,
		FrozenWorkerSHA256:   FrozenVoiceWorkerSHA256,
		Groups:               voice.SpecialistGroups(),
		Specialists:          voice.AllSpecialists(),
	}
}

// CheckD3Admission evaluates Fari 5 D3 silent render admission (fails closed if D3 switch off).
func CheckD3Admission(d3SwitchEnabled bool, in d3.AdmissionInput) bool {
	if !d3SwitchEnabled {
		return false
	}
	return d3.AdmitSilentRender(in)
}

// CheckD3Promotion evaluates Fari 5 D3 6-invariant promotion gate (fails closed if D3 switch off).
func CheckD3Promotion(d3SwitchEnabled bool, in d3.PromotionInput) bool {
	if !d3SwitchEnabled {
		return false
	}
	return d3.CanPromoteBuffer(in)
}

// NewBrowserScheduler constructs an E3 browser scheduler (ModeBoundedPriority when
// e3Enabled, otherwise ModeFallbackCapped) reusing features/e3 directly.
func NewBrowserScheduler(e3Enabled bool, backend e3.AudioBackendProfile) e3.BrowserScheduler {
	if !e3Enabled {
		return e3.FallbackCappedScheduler(backend)
	}
	return e3.NewBrowserScheduler(e3.ModeBoundedPriority, backend, e3.DefaultLaneCaps())
}

// BargeInInput captures inputs for opt-in A4 duck-then-stop barge-in evaluation.
type BargeInInput struct {
	A4Enabled          bool    `json:"a4_enabled"`
	FullDuplexConsent  bool    `json:"full_duplex_consent"`
	ActiveMicIndicator bool    `json:"active_mic_indicator"`
	PlaybackActive     bool    `json:"playback_active"`
	EchoOnly           bool    `json:"echo_only"`
	SpeechRMS          float64 `json:"speech_rms"`
	EchoGuardThreshold float64 `json:"echo_guard_threshold"`
	ConfirmedFrames    int     `json:"confirmed_frames"`
}

// BargeInDecision reports whether A4 ducks and stops playback or stays in manual interrupt fallback.
type BargeInDecision struct {
	Action       string  `json:"action"` // "manual_only" | "ignore_echo" | "duck_then_stop"
	DuckGain     float64 `json:"duck_gain"`
	StopPlayback bool    `json:"stop_playback"`
	SuppressAck  bool    `json:"suppress_ack"`
}

// EvaluateBargeIn implements the default-off A4 speech-confirmed duck-then-stop rule.
func EvaluateBargeIn(in BargeInInput) BargeInDecision {
	if !in.A4Enabled || !in.FullDuplexConsent || !in.ActiveMicIndicator || !in.PlaybackActive {
		return BargeInDecision{Action: "manual_only", DuckGain: 1.0}
	}
	thresh := in.EchoGuardThreshold
	if thresh <= 0 {
		thresh = 0.035
	}
	if in.EchoOnly || in.SpeechRMS < thresh || in.ConfirmedFrames < 2 {
		return BargeInDecision{Action: "ignore_echo", DuckGain: 1.0}
	}
	return BargeInDecision{
		Action:       "duck_then_stop",
		DuckGain:     0.15,
		StopPlayback: true,
		SuppressAck:  true,
	}
}

// AudiblePrefixLedger implements the default-off B4 audible-prefix boundary tracker.
type AudiblePrefixLedger struct {
	enabled           bool
	turnID            string
	playedClauseCount int
	playedCharOffset  int
	stopFenced        bool
	droppedObsolete   int
}

// NewAudiblePrefixLedger constructs a B4 audible-prefix ledger (inert when enabled=false).
func NewAudiblePrefixLedger(enabled bool, turnID string) *AudiblePrefixLedger {
	return &AudiblePrefixLedger{enabled: enabled, turnID: turnID}
}

// RecordClausePlayed records a completed played clause boundary before any stop fence.
func (b *AudiblePrefixLedger) RecordClausePlayed(clauseIdx, charLen int) bool {
	if b.stopFenced {
		b.droppedObsolete++
		return false
	}
	if clauseIdx >= b.playedClauseCount {
		b.playedClauseCount = clauseIdx + 1
	}
	if charLen > 0 {
		b.playedCharOffset += charLen
	}
	return true
}

// FenceStop immediately fences obsolete queued audio tails so none can start after interrupt.
func (b *AudiblePrefixLedger) FenceStop() {
	b.stopFenced = true
}

// CanStartQueuedClause returns false once fenced so zero obsolete tail audio starts.
func (b *AudiblePrefixLedger) CanStartQueuedClause() bool {
	if b.stopFenced {
		b.droppedObsolete++
		return false
	}
	return true
}

// RepairSummary reports whether in-flight repair is eligible (B4 enabled & partial prefix heard).
func (b *AudiblePrefixLedger) RepairSummary() (repairEligible bool, playedClauses, playedChars, droppedObsolete int) {
	return b.enabled && b.stopFenced && b.playedClauseCount > 0, b.playedClauseCount, b.playedCharOffset, b.droppedObsolete
}

// -----------------------------------------------------------------------------
// Cross-Language Golden WAV Parity Vector Generator
// -----------------------------------------------------------------------------

// GoldenWAVVector pins exact canonical 16 kHz mono PCM16 WAV outputs across
// sample rates, capture chunk sizes (AudioWorklet vs ScriptProcessor), and
// Ada 07 pause/resume trajectories for cross-language Go <-> WASM <-> JS parity.
type GoldenWAVVector struct {
	ID                     string              `json:"id"`
	SampleRate             int                 `json:"sample_rate"`
	Arm                    capture.Arm         `json:"arm"`
	Mode                   capture.CaptureMode `json:"mode"`
	ChunkSamples           int                 `json:"chunk_samples"`
	SpeechSegmentsMS       [][2]int            `json:"speech_segments_ms"`
	PausesMS               []int               `json:"pauses_ms"`
	Amplitude              float32             `json:"amplitude"`
	EventKinds             []capture.EventKind `json:"event_kinds"`
	PreviewEventTimesMS    []int               `json:"preview_event_times_ms,omitempty"`
	RevokeEventTimesMS     []int               `json:"revoke_event_times_ms,omitempty"`
	FinalEventTimeMS       int                 `json:"final_event_time_ms"`
	FinalRevision          int                 `json:"final_revision"`
	EligibleRevision       *int                `json:"eligible_revision,omitempty"`
	PreviewMatchesFinalWAV bool                `json:"preview_matches_final_wav"`
	FinalWAVBytes          int                 `json:"final_wav_bytes"`
	FinalWAVSHA256         string              `json:"final_wav_sha256"`
	HeaderHex              string              `json:"header_hex"`
	First8PCM16            []int16             `json:"first_8_pcm16"`
	Last8PCM16             []int16             `json:"last_8_pcm16"`
}

// DefaultGoldenVectorSpecs returns the canonical cross-language WAV parity corpus.
func DefaultGoldenVectorSpecs() []GoldenWAVVector {
	return []GoldenWAVVector{
		{
			ID:               "uninterrupted_48k_worklet_p300",
			SampleRate:       48000,
			Arm:              capture.ArmP300,
			Mode:             capture.CaptureModeWorklet,
			ChunkSamples:     128,
			SpeechSegmentsMS: [][2]int{{400, 440}},
			PausesMS:         []int{700},
			Amplitude:        0.25,
		},
		{
			ID:               "uninterrupted_48k_scriptproc_2048_p300",
			SampleRate:       48000,
			Arm:              capture.ArmP300,
			Mode:             capture.CaptureModeScriptProcessor,
			ChunkSamples:     2048,
			SpeechSegmentsMS: [][2]int{{400, 440}},
			PausesMS:         []int{700},
			Amplitude:        0.25,
		},
		{
			ID:               "uninterrupted_44k1_worklet_p400",
			SampleRate:       44100,
			Arm:              capture.ArmP400,
			Mode:             capture.CaptureModeWorklet,
			ChunkSamples:     128,
			SpeechSegmentsMS: [][2]int{{360, 520}},
			PausesMS:         []int{700},
			Amplitude:        0.22,
		},
		{
			ID:               "uninterrupted_44k1_scriptproc_4096_p400",
			SampleRate:       44100,
			Arm:              capture.ArmP400,
			Mode:             capture.CaptureModeScriptProcessor,
			ChunkSamples:     4096,
			SpeechSegmentsMS: [][2]int{{360, 520}},
			PausesMS:         []int{700},
			Amplitude:        0.22,
		},
		{
			ID:               "cello_to_piano_420ms_resume_48k_p300",
			SampleRate:       48000,
			Arm:              capture.ArmP300,
			Mode:             capture.CaptureModeWorklet,
			ChunkSamples:     128,
			SpeechSegmentsMS: [][2]int{{320, 440}, {320, 660}},
			PausesMS:         []int{420, 700},
			Amplitude:        0.25,
		},
		{
			ID:               "double_pause_cap_16k_r300",
			SampleRate:       16000,
			Arm:              capture.ArmR300,
			Mode:             capture.CaptureModeWorklet,
			ChunkSamples:     320,
			SpeechSegmentsMS: [][2]int{{240, 440}, {240, 550}, {240, 660}},
			PausesMS:         []int{360, 360, 700},
			Amplitude:        0.25,
		},
	}
}

// ComputeGoldenWAVVector deterministically executes one vector through the exact
// capture.Detector + BuildCanonicalWAV pipeline.
func ComputeGoldenWAVVector(spec GoldenWAVVector) (GoldenWAVVector, []byte, error) {
	pcm := capture.SynthesizeUtterance(spec.SampleRate, spec.SpeechSegmentsMS, spec.PausesMS, spec.Amplitude)
	det, err := NewDetectorSession(DetectorConfig{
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
		return GoldenWAVVector{}, nil, err
	}
	step := spec.ChunkSamples
	if step <= 0 {
		step = (capture.FrameMS * spec.SampleRate) / 1000
	}

	var allEvents []capture.Event
	for off := 0; off < len(pcm); off += step {
		end := off + step
		if end > len(pcm) {
			end = len(pcm)
		}
		evs, err := det.ProcessChunk(pcm[off:end])
		if err != nil {
			return GoldenWAVVector{}, nil, err
		}
		allEvents = append(allEvents, evs...)
	}

	out := spec
	out.EventKinds = nil
	out.PreviewEventTimesMS = nil
	out.RevokeEventTimesMS = nil
	var lastPreviewWAV, finalWAV []byte
	for _, ev := range allEvents {
		out.EventKinds = append(out.EventKinds, ev.Kind)
		switch ev.Kind {
		case capture.EventPreview:
			out.PreviewEventTimesMS = append(out.PreviewEventTimesMS, ev.TimeMS)
			lastPreviewWAV = ev.WAV
		case capture.EventRevoke:
			out.RevokeEventTimesMS = append(out.RevokeEventTimesMS, ev.TimeMS)
			lastPreviewWAV = nil
		case capture.EventFinal:
			out.FinalEventTimeMS = ev.TimeMS
			out.FinalRevision = ev.Revision
			out.EligibleRevision = ev.EligibleRevision
			finalWAV = ev.WAV
		}
	}
	if len(finalWAV) == 0 {
		return GoldenWAVVector{}, nil, fmt.Errorf("vector %q did not emit EventFinal", spec.ID)
	}
	samples16, _, err := DecodeAndValidateWAVPCM16(finalWAV, capture.DefaultMaxWAVBytes)
	if err != nil {
		return GoldenWAVVector{}, nil, fmt.Errorf("vector %q invalid final WAV: %w", spec.ID, err)
	}
	out.PreviewMatchesFinalWAV = len(lastPreviewWAV) > 0 && EqualPCM16WAV(lastPreviewWAV, finalWAV)
	out.FinalWAVBytes = len(finalWAV)
	out.FinalWAVSHA256 = WAVSHA256Hex(finalWAV)
	out.HeaderHex = hex.EncodeToString(finalWAV[:capture.WAVHeaderBytes])
	firstN := min(8, len(samples16))
	out.First8PCM16 = append([]int16(nil), samples16[:firstN]...)
	lastStart := len(samples16) - min(8, len(samples16))
	out.Last8PCM16 = append([]int16(nil), samples16[lastStart:]...)
	return out, finalWAV, nil
}
