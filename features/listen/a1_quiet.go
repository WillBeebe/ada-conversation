package listen

import (
	"fmt"
	"math"

	"github.com/WillBeebe/ada-conversation/capture"
)

const (
	// A1ExperimentID is the canonical SWARM.md experiment identifier for A1.
	A1ExperimentID = "A1"

	// A1ArmBaseline is the frozen RMS baseline arm.
	A1ArmBaseline = "A1_S0"

	// A1ArmAdaptive is the dual-threshold hysteresis treatment arm.
	A1ArmAdaptive = "A1_ADAPT"

	// MicJSFixtureSchemaVersion versions the deterministic mic.js interop fixture.
	MicJSFixtureSchemaVersion = "ada-a1-micjs-fixture/v1"

	// A1MinRecoveryRate is the SWARM.md gate requiring >= 50% recovery of
	// baseline clipped endings.
	A1MinRecoveryRate = 0.50

	// A1MaxMedianEndpointMovementMS is the SWARM.md gate requiring median
	// endpoint movement strictly under 40 ms.
	A1MaxMedianEndpointMovementMS = 40.0

	// A1ClipToleranceMS is the frame-boundary tolerance (0 ms: missing even one
	// 20 ms annotated ending frame counts as a clipped ending).
	A1ClipToleranceMS = 0

	// A1FirstWordToleranceMS is the onset boundary tolerance beyond which a new
	// onset miss counts as first-word loss.
	A1FirstWordToleranceMS = 20
)

// NoiseLevel identifies one of the three fixed noise levels for A1 evaluation.
type NoiseLevel string

const (
	NoiseLevelLow    NoiseLevel = "low_noise"
	NoiseLevelMedium NoiseLevel = "medium_noise"
	NoiseLevelHigh   NoiseLevel = "high_noise"
)

// AllNoiseLevels lists the three fixed SNR / noise levels in canonical order.
var AllNoiseLevels = []NoiseLevel{NoiseLevelLow, NoiseLevelMedium, NoiseLevelHigh}

func noiseLevelRMS(level NoiseLevel) float64 {
	switch level {
	case NoiseLevelLow:
		return 0.0015
	case NoiseLevelMedium:
		return 0.0040
	case NoiseLevelHigh:
		return 0.0070
	default:
		return 0.0015
	}
}

// FrameLabel records per-20ms-frame telemetry and state labels for debugging,
// boundary analysis, and deterministic mic.js fixture parity.
type FrameLabel struct {
	Frame           int        `json:"frame"`
	TimeMS          int        `json:"time_ms"`
	RMS             float64    `json:"rms"`
	NoiseFloor      float64    `json:"noise_floor"`
	SignalEst       float64    `json:"signal_est"`
	SNRMilli        int        `json:"snr_milli"`
	HighThreshMilli int        `json:"high_thresh_milli"`
	LowThreshMilli  int        `json:"low_thresh_milli"`
	State           VoiceState `json:"state"`
	Voiced          bool       `json:"voiced"`
}

// FrameDetector is the shared interface implemented by FrozenRMSDetector and
// AdaptiveTwoThresholdDetector.
type FrameDetector interface {
	ProcessChunk(chunk []float32) ([]capture.Event, error)
	State() capture.State
	FrameLabels() []FrameLabel
}

// FrozenRMSDetector wraps the frozen baseline RMS detector semantics
// (capture.DefaultVoiceThreshold = 0.015, capture.EndpointGateMS = 550 ms,
// capture.TrimSlice 220 ms onset / 160 ms release) while recording per-frame labels.
type FrozenRMSDetector struct {
	inner        *capture.Detector
	cfg          capture.Config
	frameSamples int
	ring         []float32
	cursorFrame  int
	labels       []FrameLabel
}

// NewFrozenRMSDetector creates a baseline FrozenRMSDetector.
func NewFrozenRMSDetector(cfg capture.Config) (*FrozenRMSDetector, error) {
	if cfg.VoiceThreshold <= 0 {
		cfg.VoiceThreshold = capture.DefaultVoiceThreshold
	}
	if cfg.EndpointGateMS <= 0 {
		cfg.EndpointGateMS = capture.EndpointGateMS
	}
	det, err := capture.NewDetector(cfg)
	if err != nil {
		return nil, err
	}
	return &FrozenRMSDetector{
		inner:        det,
		cfg:          cfg,
		frameSamples: det.FrameSamples(),
	}, nil
}

// FallbackDetector returns the safe A1 fallback (original frozen RMS detector).
func FallbackDetector(cfg capture.Config) (*FrozenRMSDetector, error) {
	return NewFrozenRMSDetector(cfg)
}

// State returns the underlying capture.State snapshot.
func (d *FrozenRMSDetector) State() capture.State {
	return d.inner.State()
}

// FrameLabels returns a defensive copy of recorded per-frame labels.
func (d *FrozenRMSDetector) FrameLabels() []FrameLabel {
	cp := make([]FrameLabel, len(d.labels))
	copy(cp, d.labels)
	return cp
}

// ProcessChunk processes audio through the frozen RMS detector and captures
// exact per-20ms-frame labels using the frozen threshold.
func (d *FrozenRMSDetector) ProcessChunk(chunk []float32) ([]capture.Event, error) {
	if d.inner.State().Finalized || len(chunk) == 0 {
		return nil, nil
	}
	d.ring = append(d.ring, chunk...)
	events, err := d.inner.ProcessChunk(chunk)
	if err != nil {
		return events, err
	}

	targetFrames := d.inner.State().CursorFrame
	thresh := float64(d.cfg.VoiceThreshold)
	for d.cursorFrame < targetFrames {
		start := d.cursorFrame * d.frameSamples
		end := start + d.frameSamples
		if end > len(d.ring) {
			break
		}
		rms := calcFrameRMS(d.ring[start:end])
		voiced := float32(rms) >= d.cfg.VoiceThreshold
		st := VoiceStateSilence
		if voiced {
			if len(d.labels) == 0 || !d.labels[len(d.labels)-1].Voiced {
				st = VoiceStateOnset
			} else {
				st = VoiceStateActive
			}
		}
		snr := 0
		if thresh > 0 {
			snr = int(math.Round((rms / thresh) * 1000.0))
		}
		d.labels = append(d.labels, FrameLabel{
			Frame:           d.cursorFrame,
			TimeMS:          (d.cursorFrame + 1) * capture.FrameMS,
			RMS:             round6(rms),
			NoiseFloor:      round6(thresh),
			SignalEst:       round6(thresh),
			SNRMilli:        snr,
			HighThreshMilli: 1000,
			LowThreshMilli:  1000,
			State:           st,
			Voiced:          voiced,
		})
		d.cursorFrame++
	}
	return events, nil
}

// AdaptiveParams defines the deterministic dual-threshold hysteresis constants
// shared between Go and mic.js fixtures.
type AdaptiveParams struct {
	MinNoiseFloor     float64 `json:"min_noise_floor"`
	HighThresholdMult float64 `json:"high_threshold_mult"` // upper onset SNR multiplier (e.g. 2.6x)
	LowThresholdMult  float64 `json:"low_threshold_mult"`  // lower continuation/release SNR multiplier (e.g. 1.55x)
	MaxHangFrames     int     `json:"max_hang_frames"`     // stop-consonant closure bridge frames (20 ms each)
	NoiseAlpha        float64 `json:"noise_alpha"`         // EMA smoothing for background noise floor
	SignalAlpha       float64 `json:"signal_alpha"`        // EMA smoothing for recent active speech level
	SignalFloorRatio  float64 `json:"signal_floor_ratio"`  // minimum continuation floor relative to recent speech
	WarmupFrames      int     `json:"warmup_frames"`       // initial frames used to seed noise floor
}

// DefaultAdaptiveParams returns the locked A1 dual-threshold hysteresis parameters.
func DefaultAdaptiveParams() AdaptiveParams {
	return AdaptiveParams{
		MinNoiseFloor:     0.0030,
		HighThresholdMult: 2.60,
		LowThresholdMult:  1.50,
		MaxHangFrames:     3, // 60 ms closure bridge for final /t/ bursts
		NoiseAlpha:        0.12,
		SignalAlpha:       0.18,
		SignalFloorRatio:  0.045,
		WarmupFrames:      4,
	}
}

// AdaptiveConfig configures AdaptiveTwoThresholdDetector with an explicit
// Enabled off-switch (when false, delegates identically to FrozenRMSDetector).
type AdaptiveConfig struct {
	Base    capture.Config
	Enabled bool
	Params  AdaptiveParams
}

// AdaptiveTwoThresholdDetector tracks recent signal and noise floor estimates
// and runs the Fari 5 dual-threshold hysteresis FSM (onset/active/hold/silence)
// while keeping the endpoint rule (550 ms -> 560 ms) and PCM trimming
// (capture.TrimSlice: 220 ms onset, 160 ms release) strictly frozen.
type AdaptiveTwoThresholdDetector struct {
	cfg          AdaptiveConfig
	fallback     *FrozenRMSDetector
	frameSamples int
	ring         []float32
	state        capture.State
	voiceState   VoiceState
	hangFrames   int
	noiseFloor   float64
	noiseSeeded  bool
	signalEst    float64
	labels       []FrameLabel
}

// NewAdaptiveTwoThresholdDetector creates an AdaptiveTwoThresholdDetector.
// When cfg.Enabled is false, it safely wraps FrozenRMSDetector with identical output.
func NewAdaptiveTwoThresholdDetector(cfg AdaptiveConfig) (*AdaptiveTwoThresholdDetector, error) {
	base := cfg.Base
	if base.SampleRate <= 0 || (capture.FrameMS*base.SampleRate)%1000 != 0 {
		return nil, fmt.Errorf("sample rate %d does not divide cleanly into %d ms frames", base.SampleRate, capture.FrameMS)
	}
	if base.Arm == "" {
		base.Arm = capture.ArmS0
	}
	if !capture.ValidArm(base.Arm) {
		return nil, fmt.Errorf("unknown arm %q", base.Arm)
	}
	if base.Mode == "" {
		base.Mode = capture.CaptureModeWorklet
	}
	if base.VoiceThreshold <= 0 {
		base.VoiceThreshold = capture.DefaultVoiceThreshold
	}
	if base.EndpointGateMS <= 0 {
		base.EndpointGateMS = capture.EndpointGateMS
	}
	if base.MaxPreviewsPerTurn <= 0 {
		base.MaxPreviewsPerTurn = capture.MaxPreviewsPerTurn
	}
	cfg.Base = base

	if cfg.Params.MinNoiseFloor <= 0 {
		cfg.Params = DefaultAdaptiveParams()
	}

	if !cfg.Enabled {
		fb, err := FallbackDetector(base)
		if err != nil {
			return nil, err
		}
		return &AdaptiveTwoThresholdDetector{
			cfg:      cfg,
			fallback: fb,
		}, nil
	}

	return &AdaptiveTwoThresholdDetector{
		cfg:          cfg,
		frameSamples: (capture.FrameMS * base.SampleRate) / 1000,
		voiceState:   VoiceStateSilence,
		noiseFloor:   cfg.Params.MinNoiseFloor,
		state: capture.State{
			ActivePreviewRevision: -1,
			FirstVoicedFrame:      -1,
			LastVoicedFrame:       -1,
			EndpointFrame:         -1,
		},
	}, nil
}

// Enabled reports whether adaptive dual-threshold hysteresis is enabled.
func (d *AdaptiveTwoThresholdDetector) Enabled() bool {
	return d.cfg.Enabled
}

// State returns a value copy of the detector state.
func (d *AdaptiveTwoThresholdDetector) State() capture.State {
	if !d.cfg.Enabled && d.fallback != nil {
		return d.fallback.State()
	}
	return d.state
}

// FrameLabels returns a defensive copy of recorded per-frame labels.
func (d *AdaptiveTwoThresholdDetector) FrameLabels() []FrameLabel {
	if !d.cfg.Enabled && d.fallback != nil {
		return d.fallback.FrameLabels()
	}
	cp := make([]FrameLabel, len(d.labels))
	copy(cp, d.labels)
	return cp
}

// ProcessChunk appends chunk to the live ring and steps the 20 ms frame cursor
// strictly causally (one frame at a time, never peeking ahead).
func (d *AdaptiveTwoThresholdDetector) ProcessChunk(chunk []float32) ([]capture.Event, error) {
	if !d.cfg.Enabled && d.fallback != nil {
		return d.fallback.ProcessChunk(chunk)
	}
	if d.state.Finalized || len(chunk) == 0 {
		return nil, nil
	}

	d.ring = append(d.ring, chunk...)
	var events []capture.Event
	triggerMS := capture.ArmTriggerMS(d.cfg.Base.Arm)
	p := d.cfg.Params

	for !d.state.Finalized {
		cursorStart := d.state.CursorFrame * d.frameSamples
		cursorEnd := cursorStart + d.frameSamples
		if len(d.ring) < cursorEnd {
			break
		}

		frame := d.ring[cursorStart:cursorEnd]
		rms := calcFrameRMS(frame)
		frameIdx := d.state.CursorFrame
		timeMS := (frameIdx + 1) * capture.FrameMS

		// Seed noise floor cleanly on early quiet frames before speech onset.
		if !d.noiseSeeded {
			if rms < float64(d.cfg.Base.VoiceThreshold)*1.8 {
				d.noiseFloor = math.Max(p.MinNoiseFloor, rms)
			}
			d.noiseSeeded = true
		}

		effNoise := math.Max(d.noiseFloor, p.MinNoiseFloor)
		snrMilli := int(math.Round((rms / effNoise) * 1000.0))
		if snrMilli > maxFariRange {
			snrMilli = maxFariRange
		}

		highThreshMilli := int(math.Round(p.HighThresholdMult * 1000.0))
		// Lower continuation/release threshold blends SNR floor with a bounded
		// fraction of recent active speech estimate so quiet endings are kept
		// without holding indefinitely on room reverberation.
		lowThreshRMS := p.LowThresholdMult * effNoise
		if d.signalEst > 0 {
			sigFloor := p.SignalFloorRatio * d.signalEst
			if sigFloor > lowThreshRMS {
				lowThreshRMS = sigFloor
			}
		}
		highThreshRMS := p.HighThresholdMult * effNoise
		if lowThreshRMS > highThreshRMS*0.85 {
			lowThreshRMS = highThreshRMS * 0.85
		}
		lowThreshMilli := int(math.Round((lowThreshRMS / effNoise) * 1000.0))
		if lowThreshMilli > highThreshMilli {
			lowThreshMilli = highThreshMilli
		}

		nextState := EvalFrameState(
			d.voiceState,
			snrMilli,
			highThreshMilli,
			lowThreshMilli,
			d.hangFrames,
			p.MaxHangFrames,
		)
		voiced := nextState.IsVoiced()

		d.labels = append(d.labels, FrameLabel{
			Frame:           frameIdx,
			TimeMS:          timeMS,
			RMS:             round6(rms),
			NoiseFloor:      round6(effNoise),
			SignalEst:       round6(d.signalEst),
			SNRMilli:        snrMilli,
			HighThreshMilli: highThreshMilli,
			LowThreshMilli:  lowThreshMilli,
			State:           nextState,
			Voiced:          voiced,
		})

		// Update hysteresis hang counter and online signal/noise estimates.
		switch nextState {
		case VoiceStateOnset, VoiceStateActive:
			d.hangFrames = 0
			if d.signalEst == 0 {
				d.signalEst = rms
			} else {
				d.signalEst = (1.0-p.SignalAlpha)*d.signalEst + p.SignalAlpha*rms
			}
		case VoiceStateHold:
			d.hangFrames++
		case VoiceStateSilence:
			d.hangFrames = 0
			// Update background noise floor only during confirmed silence frames.
			alpha := p.NoiseAlpha
			if frameIdx < p.WarmupFrames {
				alpha = 0.35
			}
			// Guard against sudden transients pulling the noise estimate up.
			if rms <= effNoise*1.8 {
				d.noiseFloor = math.Max(p.MinNoiseFloor, (1.0-alpha)*d.noiseFloor+alpha*rms)
			}
		}
		d.voiceState = nextState

		// Preserve frozen endpoint rule & PCM trimming identically to capture.Detector.
		if voiced {
			if capture.ShouldRevoke(d.state.PreviewActive, true) {
				revokedRev := d.state.ActivePreviewRevision
				d.state.PreviewActive = false
				d.state.ActivePreviewRevision = -1
				d.state.Revision++
				events = append(events, capture.Event{
					Kind:         capture.EventRevoke,
					Arm:          d.cfg.Base.Arm,
					Frame:        frameIdx,
					TimeMS:       timeMS,
					SilenceMS:    0,
					Revision:     revokedRev,
					NextRevision: d.state.Revision,
				})
			}
			if !d.state.SpeechActive {
				d.state.SpeechActive = true
				d.state.FirstVoicedFrame = frameIdx
			}
			d.state.LastVoicedFrame = frameIdx
			d.state.VoicedFrames++
			d.state.SilenceMS = 0
		} else if d.state.SpeechActive {
			// Both Hold and Silence advance SilenceMS so the 550 ms -> 560 ms
			// endpoint gate stays frozen and never drifts when no trailing speech occurs.
			d.state.SilenceMS += capture.FrameMS

			if capture.EndpointReached(d.state.SpeechActive, d.state.SilenceMS, d.cfg.Base.EndpointGateMS) {
				wav, err := d.snapshotWAV(cursorEnd)
				if err != nil {
					return events, err
				}
				d.state.EndpointFrame = frameIdx
				d.state.Finalized = true

				var eligibleRev *int
				if d.state.PreviewActive && d.state.ActivePreviewRevision >= 0 {
					rev := d.state.ActivePreviewRevision
					eligibleRev = &rev
				}

				events = append(events, capture.Event{
					Kind:             capture.EventFinal,
					Arm:              d.cfg.Base.Arm,
					Frame:            frameIdx,
					TimeMS:           timeMS,
					SilenceMS:        d.state.SilenceMS,
					Revision:         d.state.Revision,
					NextRevision:     d.state.Revision,
					EligibleRevision: eligibleRev,
					WAV:              wav,
				})
				d.state.CursorFrame++
				break
			}

			eligible := capture.IsEligibleForSpeculation(
				d.cfg.Base.SourceMic,
				d.cfg.Base.PrivateRoute,
				d.cfg.Base.AckPending,
				d.cfg.Base.BackendCompatible,
			)
			if eligible && capture.CanPreview(
				d.cfg.Base.Enabled,
				d.cfg.Base.Consented,
				d.state.SpeechActive,
				d.state.VoicedFrames,
				d.state.SilenceMS,
				triggerMS,
				d.state.PreviewAttempts,
				d.cfg.Base.MaxPreviewsPerTurn,
				d.state.PreviewActive,
				d.cfg.Base.AckPending,
			) {
				wav, err := d.snapshotWAV(cursorEnd)
				if err != nil {
					return events, err
				}
				d.state.PreviewActive = true
				d.state.PreviewAttempts++
				d.state.ActivePreviewRevision = d.state.Revision
				events = append(events, capture.Event{
					Kind:         capture.EventPreview,
					Arm:          d.cfg.Base.Arm,
					Frame:        frameIdx,
					TimeMS:       timeMS,
					SilenceMS:    d.state.SilenceMS,
					Revision:     d.state.Revision,
					NextRevision: d.state.Revision,
					Attempt:      d.state.PreviewAttempts,
					WAV:          wav,
				})
			}
		}

		d.state.CursorFrame++
	}

	return events, nil
}

func (d *AdaptiveTwoThresholdDetector) snapshotWAV(cursorEnd int) ([]byte, error) {
	firstSample := d.state.FirstVoicedFrame * d.frameSamples
	lastSample := (d.state.LastVoicedFrame + 1) * d.frameSamples
	trimmed := capture.TrimSlice(d.ring[:cursorEnd], d.cfg.Base.SampleRate, firstSample, lastSample)
	return capture.BuildCanonicalWAV(trimmed, d.cfg.Base.SampleRate)
}

func calcFrameRMS(frame []float32) float64 {
	if len(frame) == 0 {
		return 0
	}
	var sum float64
	for _, s := range frame {
		v := float64(s)
		sum += v * v
	}
	return math.Sqrt(sum / float64(len(frame)))
}

func round6(v float64) float64 {
	return math.Round(v*1e6) / 1e6
}

