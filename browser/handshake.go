package browser

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/WillBeebe/ada-conversation/capture"
	"github.com/WillBeebe/ada-conversation/f1"
	"github.com/WillBeebe/ada-conversation/f2"
)

var (
	// ErrDraftPresentationForbidden is returned if a draft attempts to latch or emit /presented.
	ErrDraftPresentationForbidden = errors.New("browser: drafts cannot latch or call /presented")
)

// -----------------------------------------------------------------------------
// F2 First-Frame Handshake & Lifecycle Controller (Delegates to f2 Fari 5 Policy)
// -----------------------------------------------------------------------------

// HandshakeConfig configures the browser F2 first-frame handshake.
type HandshakeConfig struct {
	Category            f2.StartupCategory `json:"category"`
	Processor           f2.ProcessorKind   `json:"processor"`
	SampleRate          int                `json:"sample_rate"`
	ConfirmFrames       int                `json:"confirm_frames"`
	ProlongedZeroFrames int                `json:"prolonged_zero_frames"`
	StartupTimeoutMS    int                `json:"startup_timeout_ms"`
	TurnLimitMS         int                `json:"turn_limit_ms"`
	ContinuousMode      bool               `json:"continuous_mode"`
	ContinuousConsent   bool               `json:"continuous_consent"`
	ReadyToneEnabled    bool               `json:"ready_tone_enabled"`
	ReadyToneMuted      bool               `json:"ready_tone_muted"`
}

// DefaultHandshakeConfig returns F2 safe defaults: 2x20ms confirm frames,
// 3s startup timeout, 20s turn limit, visual-only muted-by-default gentle ready tone.
func DefaultHandshakeConfig() HandshakeConfig {
	return HandshakeConfig{
		Category:            f2.StartupAlreadyGranted,
		Processor:           f2.ProcessorAudioWorklet,
		SampleRate:          48000,
		ConfirmFrames:       2,
		ProlongedZeroFrames: 10,
		StartupTimeoutMS:    3000,
		TurnLimitMS:         20000,
		ContinuousMode:      false,
		ContinuousConsent:   false,
		ReadyToneEnabled:    false,
		ReadyToneMuted:      true,
	}
}

// HandshakeSnapshot is a serializable view of F2 readiness & lifecycle state.
type HandshakeSnapshot struct {
	Epoch                 uint64      `json:"epoch"`
	TurnID                uint64      `json:"turn_id"`
	Status                f2.UIStatus `json:"status"`
	Active                bool        `json:"active"`
	ReadyConfirmed        bool        `json:"ready_confirmed"`
	Canceled              bool        `json:"canceled"`
	PermissionDenied      bool        `json:"permission_denied"`
	CancelUsable          bool        `json:"cancel_usable"`
	LiveMeterActive       bool        `json:"live_meter_active"`
	LastMeterRMS          float64     `json:"last_meter_rms"`
	RetryAvailable        bool        `json:"retry_available"`
	ActiveMicIndicator    bool        `json:"active_mic_indicator"`
	ConfirmedFrames       int         `json:"confirmed_frames"`
	RequiredFrames        int         `json:"required_frames"`
	ConsecutiveZeroFrames int         `json:"consecutive_zero_frames"`
	ProlongedZeroStall    bool        `json:"prolonged_zero_stall"`
	RetainedSampleCount   int         `json:"retained_sample_count"`
	ActiveTrackCount      int         `json:"active_track_count"`
	ReadyToneEnabled      bool        `json:"ready_tone_enabled"`
	ReadyToneMuted        bool        `json:"ready_tone_muted"`
	ReadyTonePlayed       bool        `json:"ready_tone_played"`
	Trace                 f2.Trace    `json:"trace"`
}

// FrameHandshakeStep reports the result of feeding one audio frame into HandshakeController.
type FrameHandshakeStep struct {
	Accepted           bool              `json:"accepted"`
	BecameReady        bool              `json:"became_ready"`
	PlayReadyTone      bool              `json:"play_ready_tone"`
	ProlongedZeroStall bool              `json:"prolonged_zero_stall"`
	TimedOut           bool              `json:"timed_out"`
	Snapshot           HandshakeSnapshot `json:"snapshot"`
}

// HandshakeController drives F2 capture startup, 2x20ms first-frame confirmation,
// truthful UI status gating, gentle ready tone gating, and strict track release
// directly through f2's compiled Fari 5 predicates.
type HandshakeController struct {
	cfg                HandshakeConfig
	cue                *f2.CueController
	epoch              uint64
	turnID             uint64
	tapNS              int64
	turnClockStartNS   *int64
	active             bool
	ready              bool
	canceled           bool
	denied             bool
	activeMicIndicator bool
	confirmedFrames    int
	consecutiveZeros   int
	hasAnyNonZero      bool
	prolongedZeroStall bool
	hasLastFrameTS     bool
	lastFrameTS        int64
	retainedSamples    []float32
	activeTracks       map[string]bool
	trace              f2.Trace
}

// NewHandshakeController constructs an idle F2 handshake controller (zero pre-click capture).
func NewHandshakeController(cfg HandshakeConfig) *HandshakeController {
	def := DefaultHandshakeConfig()
	if cfg.Category == "" {
		cfg.Category = def.Category
	}
	if cfg.Processor == "" {
		cfg.Processor = def.Processor
	}
	if cfg.SampleRate <= 0 {
		cfg.SampleRate = def.SampleRate
	}
	if cfg.ConfirmFrames <= 0 {
		cfg.ConfirmFrames = def.ConfirmFrames
	}
	if cfg.ProlongedZeroFrames <= 0 {
		cfg.ProlongedZeroFrames = def.ProlongedZeroFrames
	}
	if cfg.StartupTimeoutMS <= 0 {
		cfg.StartupTimeoutMS = def.StartupTimeoutMS
	}
	if cfg.TurnLimitMS <= 0 {
		cfg.TurnLimitMS = def.TurnLimitMS
	}
	cueCfg := f2.DefaultCueConfig()
	cueCfg.ReadyToneEnabled = cfg.ReadyToneEnabled
	cueCfg.ReadyToneMuted = cfg.ReadyToneMuted
	return &HandshakeController{
		cfg:          cfg,
		cue:          f2.NewCueController(cueCfg),
		activeTracks: make(map[string]bool),
	}
}

// SetReadyToneControls updates the ready tone opt-in and visible mute switch.
func (h *HandshakeController) SetReadyToneControls(enabled, muted bool) {
	h.cfg.ReadyToneEnabled = enabled
	h.cfg.ReadyToneMuted = muted
	h.cue.SetReadyToneEnabled(enabled)
	h.cue.SetReadyToneMuted(muted)
}

// OnTap synchronously transitions to "Starting microphone…" with Cancel immediately usable.
func (h *HandshakeController) OnTap(nowNS int64) HandshakeSnapshot {
	h.epoch++
	h.turnID++
	h.tapNS = nowNS
	h.turnClockStartNS = nil
	h.active = true
	h.ready = false
	h.canceled = false
	h.denied = false
	h.confirmedFrames = 0
	h.consecutiveZeros = 0
	h.hasAnyNonZero = false
	h.prolongedZeroStall = false
	h.hasLastFrameTS = false
	h.lastFrameTS = 0
	h.retainedSamples = nil

	h.trace = f2.Trace{
		Category:              h.cfg.Category,
		Mode:                  f2.ModeF2,
		Processor:             h.cfg.Processor,
		SampleRate:            h.cfg.SampleRate,
		Epoch:                 h.epoch,
		TurnID:                h.turnID,
		UserGestureNS:         f2.Timestamp(nowNS),
		TapFeedbackNS:         f2.Timestamp(nowNS),
		PermissionRequestedNS: f2.Timestamp(nowNS),
	}
	h.cue.OnTap(nowNS, h.epoch)
	return h.Snapshot()
}

// OnPermissionPending updates UI while browser permission prompt awaits response.
func (h *HandshakeController) OnPermissionPending(nowNS int64, epoch uint64) HandshakeSnapshot {
	if epoch == h.epoch && h.active && !h.canceled {
		h.cue.OnPermissionPending(nowNS, epoch)
	}
	return h.Snapshot()
}

// OnTrackAcquired registers a newly acquired MediaStreamTrack or immediately stops it
// if permission resolved after cancellation/epoch change (Fari 5 ShouldStopLateTrack).
func (h *HandshakeController) OnTrackAcquired(nowNS int64, epoch uint64, trackID string) (stopImmediately bool, snap HandshakeSnapshot) {
	epochMatch := epoch == h.epoch
	if f2.ShouldStopLateTrack(h.canceled, epochMatch, h.active) {
		return true, h.Snapshot()
	}
	if trackID != "" {
		h.activeTracks[trackID] = true
	}
	h.activeMicIndicator = len(h.activeTracks) > 0
	if h.trace.PermissionResolvedNS == nil {
		h.trace.PermissionResolvedNS = f2.Timestamp(nowNS)
	}
	if h.trace.TrackUnmutedNS == nil {
		h.trace.TrackUnmutedNS = f2.Timestamp(nowNS)
	}
	return false, h.Snapshot()
}

// OnPermissionDenied records denied microphone access and releases any tracks.
func (h *HandshakeController) OnPermissionDenied(nowNS int64, epoch uint64) HandshakeSnapshot {
	if epoch != h.epoch {
		return h.Snapshot()
	}
	h.denied = true
	h.active = false
	h.ready = false
	h.releaseAllTracks()
	h.retainedSamples = nil
	h.cue.OnPermissionDenied(nowNS, epoch)
	return h.Snapshot()
}

// OnAudioContextRunning records monotonic AudioContext running milestone.
func (h *HandshakeController) OnAudioContextRunning(nowNS int64, epoch uint64) {
	if epoch == h.epoch && h.trace.AudioContextRunningNS == nil {
		h.trace.AudioContextRunningNS = f2.Timestamp(nowNS)
	}
}

// OnInputModuleReady records monotonic input worklet/scriptprocessor module milestone.
func (h *HandshakeController) OnInputModuleReady(nowNS int64, epoch uint64) {
	if epoch == h.epoch && h.trace.InputModuleReadyNS == nil {
		h.trace.InputModuleReadyNS = f2.Timestamp(nowNS)
	}
}

// OnGraphConnected records monotonic capture graph connection milestone (does NOT show Listening).
func (h *HandshakeController) OnGraphConnected(nowNS int64, epoch uint64) {
	if epoch == h.epoch && h.trace.GraphConnectedNS == nil {
		h.trace.GraphConnectedNS = f2.Timestamp(nowNS)
	}
}

// OnFrame processes one captured frame against the F2 first-frame handshake.
// Frames are retained from frame 1 so the first syllable is never lost, while
// "Listening — speak now" is shown ONLY after ConfirmFrames (2x20ms) pass Fari 5
// CanConfirmReady and CanShowListening.
func (h *HandshakeController) OnFrame(
	nowNS int64,
	epoch uint64,
	samples []float32,
	trackLive, trackEnabled, trackUnmuted, contextRunning bool,
) FrameHandshakeStep {
	step := FrameHandshakeStep{}
	epochMatch := epoch == h.epoch
	if !epochMatch || !h.active || h.canceled || h.denied {
		step.Snapshot = h.Snapshot()
		return step
	}

	elapsedMS := int((nowNS - h.tapNS) / 1_000_000)
	if f2.ShouldTimeoutStartup(elapsedMS, h.cfg.StartupTimeoutMS, h.ready, h.canceled) {
		h.active = false
		h.ready = false
		h.releaseAllTracks()
		h.retainedSamples = nil
		h.cue.OnTimeout(nowNS, epoch)
		step.TimedOut = true
		step.Snapshot = h.Snapshot()
		return step
	}

	if h.trace.FirstInputCallbackNS == nil {
		h.trace.FirstInputCallbackNS = f2.Timestamp(nowNS)
	}

	timestampsAdvancing := !h.hasLastFrameTS || nowNS > h.lastFrameTS
	if !timestampsAdvancing {
		step.Snapshot = h.Snapshot()
		return step
	}
	h.hasLastFrameTS = true
	h.lastFrameTS = nowNS

	rms, allZero := sliceRMSAndZero(samples)
	if allZero {
		h.consecutiveZeros++
	} else {
		h.consecutiveZeros = 0
		h.hasAnyNonZero = true
	}

	// Retain samples from frame 1 (preserving onset margin).
	h.retainedSamples = append(h.retainedSamples, samples...)
	step.Accepted = true

	if f2.IsProlongedZeroStall(h.consecutiveZeros, h.cfg.ProlongedZeroFrames, h.hasAnyNonZero) {
		h.prolongedZeroStall = true
		step.ProlongedZeroStall = true
		step.Snapshot = h.Snapshot()
		return step
	}

	if trackLive && trackEnabled && trackUnmuted && contextRunning {
		if h.hasAnyNonZero || h.consecutiveZeros < h.cfg.ProlongedZeroFrames {
			h.confirmedFrames++
		}
	}

	nonZeroProgress := h.hasAnyNonZero && !h.prolongedZeroStall
	if !h.ready && f2.CanConfirmReady(
		trackLive,
		trackEnabled,
		trackUnmuted,
		contextRunning,
		timestampsAdvancing,
		h.confirmedFrames,
		h.cfg.ConfirmFrames,
		nonZeroProgress,
		h.canceled,
		epochMatch,
	) {
		h.ready = true
		h.turnClockStartNS = f2.Timestamp(nowNS)
		h.trace.FirstVerifiedFrameNS = f2.Timestamp(nowNS)
		visNS, audNS, shown := h.cue.OnReadyConfirmed(nowNS, epoch, trackLive && trackEnabled && trackUnmuted && contextRunning)
		if shown {
			h.trace.VisualReadyCueNS = f2.Timestamp(visNS)
			if audNS != nil {
				h.trace.AudibleCueOnsetNS = audNS
				step.PlayReadyTone = true
			}
			step.BecameReady = true
		}
	}

	if h.ready {
		h.cue.OnMeterSample(nowNS, epoch, rms)
		if rms >= float64(capture.DefaultVoiceThreshold) && h.trace.FirstSpeechFrameNS == nil {
			h.trace.FirstSpeechFrameNS = f2.Timestamp(nowNS)
			h.trace.FirstCapturedPhonemeNS = f2.Timestamp(nowNS)
		}
	}

	step.Snapshot = h.Snapshot()
	return step
}

// OnLifecycle handles end, cancel, tab_hidden, navigation, route_change,
// permission_loss, and device_error through Fari 5 ShouldReleaseTracks.
func (h *HandshakeController) OnLifecycle(nowNS int64, epoch uint64, ev f2.LifecycleEvent) (tracksReleased int, snap HandshakeSnapshot) {
	if epoch != h.epoch && ev != f2.EventTabHidden && ev != f2.EventNavigation && ev != f2.EventRouteChange && ev != f2.EventPermissionLoss && ev != f2.EventDeviceError {
		return 0, h.Snapshot()
	}

	singleDone := ev == f2.EventEnd
	release := f2.ShouldReleaseTracks(
		singleDone,
		h.cfg.ContinuousMode,
		h.cfg.ContinuousConsent,
		ev == f2.EventEnd,
		ev == f2.EventTabHidden,
		ev == f2.EventNavigation,
		ev == f2.EventRouteChange,
		ev == f2.EventPermissionLoss,
		ev == f2.EventDeviceError,
		ev == f2.EventCancel,
	)

	h.active = false
	h.ready = false
	if ev == f2.EventCancel {
		h.canceled = true
		h.cue.OnCancel(nowNS, h.epoch)
	} else if ev == f2.EventEnd {
		h.cue.OnTurnEnd(nowNS, h.epoch)
	} else {
		h.cue.OnDeviceError(nowNS, h.epoch)
	}

	h.retainedSamples = nil
	if release {
		tracksReleased = h.releaseAllTracks()
	}
	return tracksReleased, h.Snapshot()
}

// RetainedSamples returns a defensive copy of buffered PCM samples for manual Send Now.
func (h *HandshakeController) RetainedSamples() []float32 {
	out := make([]float32, len(h.retainedSamples))
	copy(out, h.retainedSamples)
	return out
}

// EffectiveTurnElapsedMS keeps silent startup wait separate from the 20 s turn budget.
func (h *HandshakeController) EffectiveTurnElapsedMS(nowNS int64) float64 {
	if h.turnClockStartNS == nil || nowNS < *h.turnClockStartNS {
		return 0
	}
	return float64(nowNS-*h.turnClockStartNS) / 1e6
}

// ReadyToneSamples delegates gentle raised-cosine ready tone synthesis to f2.
func (h *HandshakeController) ReadyToneSamples(sampleRate int) []float32 {
	return h.cue.ReadyToneSamples(sampleRate)
}

// Snapshot returns a complete immutable snapshot of the F2 handshake state.
func (h *HandshakeController) Snapshot() HandshakeSnapshot {
	return HandshakeSnapshot{
		Epoch:                 h.epoch,
		TurnID:                h.turnID,
		Status:                h.cue.Status(),
		Active:                h.active,
		ReadyConfirmed:        h.ready,
		Canceled:              h.canceled,
		PermissionDenied:      h.denied,
		CancelUsable:          h.cue.CancelUsable(),
		LiveMeterActive:       h.cue.LiveMeterActive(),
		LastMeterRMS:          h.cue.LastMeterLevel(),
		RetryAvailable:        h.cue.RetryAvailable(),
		ActiveMicIndicator:    h.activeMicIndicator,
		ConfirmedFrames:       h.confirmedFrames,
		RequiredFrames:        h.cfg.ConfirmFrames,
		ConsecutiveZeroFrames: h.consecutiveZeros,
		ProlongedZeroStall:    h.prolongedZeroStall,
		RetainedSampleCount:   len(h.retainedSamples),
		ActiveTrackCount:      len(h.activeTracks),
		ReadyToneEnabled:      h.cfg.ReadyToneEnabled,
		ReadyToneMuted:        h.cfg.ReadyToneMuted,
		ReadyTonePlayed:       h.cue.ReadyTonePlayed(),
		Trace:                 h.trace,
	}
}

func (h *HandshakeController) releaseAllTracks() int {
	n := len(h.activeTracks)
	clear(h.activeTracks)
	h.activeMicIndicator = false
	return n
}

func sliceRMSAndZero(samples []float32) (float64, bool) {
	if len(samples) == 0 {
		return 0, true
	}
	var sum float64
	allZero := true
	for _, s := range samples {
		if s != 0 {
			allZero = false
		}
		v := float64(s)
		sum += v * v
	}
	return math.Sqrt(sum / float64(len(samples))), allZero
}

// -----------------------------------------------------------------------------
// F1 Local Presentation Latch & Idempotent POST /presented
// -----------------------------------------------------------------------------

// PresentedPayload matches Ada 07 POST /presented wire schema.
type PresentedPayload struct {
	Version string `json:"version"`
	Session string `json:"session"`
	ID      string `json:"id"`
	Epoch   uint64 `json:"epoch"`
	Intent  string `json:"intent"`
	IsDraft bool   `json:"is_draft"`
}

type latchEntry struct {
	payload PresentedPayload
	synced  bool
}

// PresentationLatch tracks session-epoch-scoped presented openers locally so an
// interrupted opener cannot re-ask, retries lost /presented receipts on the next
// turn, and resets cleanly on /clear (new epoch).
type PresentationLatch struct {
	entries map[string]latchEntry
}

// NewPresentationLatch constructs an empty session-epoch presentation latch.
func NewPresentationLatch() *PresentationLatch {
	return &PresentationLatch{entries: make(map[string]latchEntry)}
}

func latchKey(sessionID string, epoch uint64, intent string) string {
	return fmt.Sprintf("%s:%d:%s", sessionID, epoch, intent)
}

// ObserveFinalText checks visible/played FINAL text via f1.MatchIntent. Drafts
// are strictly forbidden from latching or calling /presented.
func (l *PresentationLatch) ObserveFinalText(sessionID, turnID string, epoch uint64, text string, isDraft bool) (PresentedPayload, bool, error) {
	if isDraft {
		return PresentedPayload{}, false, ErrDraftPresentationForbidden
	}
	res := f1.MatchIntent(text)
	if res.Class != f1.ClassBlockOpener && res.Class != f1.ClassAmbiguous {
		return PresentedPayload{}, false, nil
	}
	intent := res.Intent
	if intent == "" {
		intent = f1.IntentOpenTopic
	}
	key := latchKey(sessionID, epoch, intent)
	if existing, ok := l.entries[key]; ok {
		return existing.payload, true, nil
	}
	payload := PresentedPayload{
		Version: ProtocolVersion,
		Session: sessionID,
		ID:      turnID,
		Epoch:   epoch,
		Intent:  intent,
		IsDraft: false,
	}
	l.entries[key] = latchEntry{payload: payload, synced: false}
	return payload, true, nil
}

// IsLatched reports whether intent was already presented in (sessionID, epoch).
func (l *PresentationLatch) IsLatched(sessionID string, epoch uint64, intent string) bool {
	_, ok := l.entries[latchKey(sessionID, epoch, intent)]
	return ok
}

// MarkSynced records a confirmed 204 response from POST /presented.
func (l *PresentationLatch) MarkSynced(sessionID string, epoch uint64, intent string) {
	key := latchKey(sessionID, epoch, intent)
	if ent, ok := l.entries[key]; ok {
		ent.synced = true
		l.entries[key] = ent
	}
}

// UnsyncedPayloads returns any latched /presented events whose server receipt was
// lost so the browser resends them idempotently on the next turn.
func (l *PresentationLatch) UnsyncedPayloads(sessionID string, epoch uint64) []PresentedPayload {
	prefix := fmt.Sprintf("%s:%d:", sessionID, epoch)
	var out []PresentedPayload
	for k, ent := range l.entries {
		if strings.HasPrefix(k, prefix) && !ent.synced {
			out = append(out, ent.payload)
		}
	}
	slices.SortFunc(out, func(a, b PresentedPayload) int {
		if a.Intent != b.Intent {
			return strings.Compare(a.Intent, b.Intent)
		}
		return strings.Compare(a.ID, b.ID)
	})
	return out
}

// ClearSession discards all latches for sessionID (called on /clear / epoch reset).
func (l *PresentationLatch) ClearSession(sessionID string) {
	prefix := sessionID + ":"
	for k := range l.entries {
		if strings.HasPrefix(k, prefix) {
			delete(l.entries, k)
		}
	}
}
