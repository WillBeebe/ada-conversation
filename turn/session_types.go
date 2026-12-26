package turn

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"sync"

	"github.com/WillBeebe/ada-conversation/capture"
	"github.com/WillBeebe/ada-conversation/f1"
	"github.com/WillBeebe/ada-conversation/f2"
	"github.com/WillBeebe/ada-conversation/features"
	"github.com/WillBeebe/ada-conversation/features/c4"
	"github.com/WillBeebe/ada-conversation/features/memory"
	"github.com/WillBeebe/ada-conversation/features/plan"
)

const (
	// ProtocolVersion is disclosed by /health and checked on Ada 07 endpoints.
	ProtocolVersion = "ada07/v1"

	// DefaultPromptFingerprint identifies the frozen Ada 07 reply policy/settings.
	DefaultPromptFingerprint = "ada07-prompt-v1"

	// MaxSessionHistory preserves five acknowledged exchanges in RAM (matches local host).
	MaxSessionHistory = f1.MaxAcknowledgedHistory

	// DefaultMaxConsecutiveDraftFailures degrades a session to S0 after repeated failures.
	DefaultMaxConsecutiveDraftFailures = 3
)

var (
	ErrDuplicateFinal     = errors.New("turn: duplicate final /ask for turn")
	ErrInvalidRequest     = errors.New("turn: invalid request")
	ErrUnsupportedModel   = errors.New("turn: model not allowed")
	ErrUnsupportedVersion = errors.New("turn: unsupported protocol version")
	ErrAckRejected        = errors.New("turn: playback ack rejected")
	ErrPresentedRejected  = errors.New("turn: presentation event rejected")
	ErrDraftPresented     = errors.New("turn: draft cannot call /presented")
	ErrStaleEpoch         = errors.New("turn: stale conversation epoch")
	ErrTurnStopped        = errors.New("turn: turn stopped")
	ErrEngineClosed       = errors.New("turn: engine closed")
	ErrEmptyTranscript    = errors.New("turn: empty speech transcript")
	ErrStaleRevision      = errors.New("turn: stale revision")
)

// NewUUID generates an unguessable RFC 4122 v4 UUID using crypto/rand.
func NewUUID() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		panic(fmt.Sprintf("turn.NewUUID: %v", err))
	}
	b[6] = (b[6] & 0x0f) | 0x40
	b[8] = (b[8] & 0x3f) | 0x80
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x",
		b[0:4], b[4:6], b[6:8], b[8:10], b[10:16])
}

// ValidateID checks that an opaque session or turn ID is non-empty, bounded,
// and free of control characters or whitespace.
func ValidateID(id string) bool {
	if len(id) == 0 || len(id) > 128 {
		return false
	}
	for i := 0; i < len(id); i++ {
		c := id[i]
		if c <= 0x20 || c >= 0x7f || c == '/' || c == '\\' {
			return false
		}
	}
	return true
}

// EngineConfig configures the conversation Engine and its independent per-feature switches.
type EngineConfig struct {
	F1Enabled                   bool
	F2Enabled                   bool
	SpeculationEnabled          bool
	Arm                         capture.Arm
	Features                    features.Switches
	Model                       string
	AllowedModels               []string
	PromptFingerprint           string
	MaxWAVBytes                 int
	MaxActiveDrafts             int
	MaxAttemptsPerTurn          int
	UnclaimedTTLNS              int64
	MaxBufferedBytes            int
	MaxAnswerTokens             int
	MaxFences                   int
	MaxConsecutiveDraftFailures int
	Clock                       Clock
	ASR                         ASRProvider
	LLM                         LLMProvider
}

// DefaultEngineConfig returns the frozen S0 baseline configuration:
// F1+F2 enabled, ArmS0, SpeculationEnabled=false, and all Wave 1-3 feature
// switches disabled (features.Switches{}).
func DefaultEngineConfig() EngineConfig {
	return EngineConfig{
		F1Enabled:                   true,
		F2Enabled:                   true,
		SpeculationEnabled:          false,
		Arm:                         capture.ArmS0,
		Features:                    features.DefaultSwitches(),
		Model:                       DefaultQwenModelID,
		AllowedModels:               []string{DefaultQwenModelID, "local", "private"},
		PromptFingerprint:           DefaultPromptFingerprint,
		MaxWAVBytes:                 capture.DefaultMaxWAVBytes,
		MaxActiveDrafts:             MaxActiveDrafts,
		MaxAttemptsPerTurn:          MaxAttemptsPerTurn,
		UnclaimedTTLNS:              UnclaimedTTLNS,
		MaxBufferedBytes:            MaxBufferedBytes,
		MaxAnswerTokens:             MaxAnswerTokens,
		MaxFences:                   MaxFences,
		MaxConsecutiveDraftFailures: DefaultMaxConsecutiveDraftFailures,
	}
}

// SpeculativeEngineConfig returns a configuration opting into speculative arm
// execution (defaulting to P300 if arm is empty or S0) while keeping all
// Wave 1-3 Features switches disabled by default.
func SpeculativeEngineConfig(arm capture.Arm) EngineConfig {
	cfg := DefaultEngineConfig()
	if arm == "" || arm == capture.ArmS0 {
		arm = capture.ArmP300
	}
	cfg.Arm = arm
	cfg.SpeculationEnabled = true
	return cfg
}

// PendingTurn holds a finished final turn waiting for confirmed playback ACK.
type PendingTurn struct {
	TurnID        string
	Epoch         uint64
	Generation    uint64
	UserText      string
	AssistantText string
}

// SessionInfo is a read-only snapshot of a session's versioned state.
type SessionInfo struct {
	SessionID           string
	UserID              string
	Generation          uint64
	Epoch               uint64
	HistoryVersion      uint64
	F1StateVersion      uint64
	Model               string
	PromptFingerprint   string
	HistoryCount        int
	PendingCount        int
	F2Ready             bool
	SpeculationDegraded bool
	Diagnostic          string
}

type sessionState struct {
	mu                  sync.Mutex
	sessionID           string
	userID              string
	generation          uint64
	historyVersion      uint64
	model               string
	promptFingerprint   string
	history             []Exchange
	pending             map[string]*PendingTurn
	ackedTurns          map[string]bool
	stoppedTurns        map[string]bool
	failedTurns         map[string]bool
	finalizedTurns      map[string]bool
	activeFinalTurn     string
	activeFinalCancel   context.CancelFunc
	activePromotedJob   *DraftJob
	cleared             bool
	closed              bool
	f2Ready             bool
	f2Trace             *f2.Trace
	consecutiveFailures int
	specDegraded        bool
	diagnostic          string
	f1Mem               *f1.SessionMemory
	c1Matcher           *memory.IntentMatcher
	c2Facts             *memory.FactIndex
	b2DAG               *plan.PlanDAG
	c4Encoder           *c4.SideChannelEncoder
	c4Decoder           *c4.SideChannelDecoder
}

// PreviewRequest models an incoming POST /preview request.
type PreviewRequest struct {
	Version   string
	UserID    string
	SessionID string
	TurnID    string
	Revision  int
	Arm       capture.Arm
	Model     string
	Source    string
	WAV       []byte
	SentAtNS  *int64
	Hint      string
}

// PreviewResponse summarizes whether the preview was admitted (202) or skipped (204).
type PreviewResponse struct {
	Admitted bool
	Attempt  int
	Reason   string
}

// RevokeRequest models POST /revoke.
type RevokeRequest struct {
	Version   string
	SessionID string
	TurnID    string
	Revision  int
}

// AskRequest models POST /ask.
type AskRequest struct {
	Version          string
	UserID           string
	SessionID        string
	TurnID           string
	Revision         *int // nullable eligible preview revision
	Arm              capture.Arm
	Model            string
	Source           string // "mic" or "typed"
	WAV              []byte
	Text             string // only for Source == "typed"
	Hint             string // optional test hint for FakeWhisper
	RunID            string
	TrialID          string
	ClipID           string
	SourceCluster    string
	BrowserTapNS     *int64
	BrowserUsableNS  *int64
	BrowserTriggerNS *int64
	BrowserResumeNS  *int64
	BrowserRevokeNS  *int64
	BrowserFinalNS   *int64
}

// PresentedRequest models POST /presented (F1 presentation suppression only).
type PresentedRequest struct {
	Version   string
	SessionID string
	TurnID    string
	Epoch     uint64
	Intent    string
	IsDraft   bool
}

// StopRequest models POST /stop.
type StopRequest struct {
	Version   string
	SessionID string
	TurnID    string
	Epoch     uint64
}

// AckRequest models POST /ack.
type AckRequest struct {
	Version    string
	SessionID  string
	TurnID     string
	Epoch      uint64
	PlaybackOK bool
}

// AckResponse reports the result of /ack.
type AckResponse struct {
	Committed bool `json:"committed"`
	Duplicate bool `json:"duplicate"`
}

// ClearResponse reports the new generation and epoch after /clear.
type ClearResponse struct {
	Epoch      uint64 `json:"epoch"`
	Generation uint64 `json:"generation"`
}

// TurnTelemetry records redacted local-host and browser-side timing and resource
// counters for one turn. Unavailable timestamps are nil and never mapped to 0.
// Raw transcripts, audio hashes, and private addresses are excluded.
type TurnTelemetry struct {
	RunID              string      `json:"run_id,omitempty"`
	TrialID            string      `json:"trial_id,omitempty"`
	ClipID             string      `json:"clip_id,omitempty"`
	SourceCluster      string      `json:"source_cluster,omitempty"`
	SessionID          string      `json:"session_id"`
	TurnID             string      `json:"turn_id"`
	Arm                capture.Arm `json:"arm"`
	ModelID            string      `json:"model_id"`
	PromptFingerprint  string      `json:"prompt_fingerprint"`
	ProtocolVersion    string      `json:"protocol_version"`
	F1Enabled          bool        `json:"f1_enabled"`
	F2Enabled          bool        `json:"f2_enabled"`
	SpeculationEnabled bool        `json:"speculation_enabled"`
	FinalRevision      int         `json:"final_revision"`
	EligibleRevision   *int        `json:"eligible_revision,omitempty"`
	Disposition        string      `json:"disposition"`

	// Browser-side monotonic timestamps (nil when unavailable).
	TapNS                *int64 `json:"tap_ns,omitempty"`
	UsableFrameNS        *int64 `json:"usable_frame_ns,omitempty"`
	SpeculativeTriggerNS *int64 `json:"speculative_trigger_ns,omitempty"`
	ResumeNS             *int64 `json:"resume_ns,omitempty"`
	RevokeSentNS         *int64 `json:"revoke_sent_ns,omitempty"`
	FinalSendNS          *int64 `json:"final_send_ns,omitempty"`
	FirstHeardNS         *int64 `json:"first_heard_ns,omitempty"`
	FirstTextNS          *int64 `json:"first_text_ns,omitempty"`
	FirstClauseNS        *int64 `json:"first_clause_ns,omitempty"`
	AudioReceiptNS       *int64 `json:"audio_receipt_ns,omitempty"`
	ScheduledStartNS     *int64 `json:"scheduled_start_ns,omitempty"`
	DetectedOnsetNS      *int64 `json:"detected_onset_ns,omitempty"`
	PlaybackEndNS        *int64 `json:"playback_end_ns,omitempty"`
	AckNS                *int64 `json:"ack_ns,omitempty"`

	// Local-host monotonic timestamps (nil when unavailable).
	PreviewArrivalNS   *int64 `json:"preview_arrival_ns,omitempty"`
	PreviewQueueNS     *int64 `json:"preview_queue_ns,omitempty"`
	PreviewASRStartNS  *int64 `json:"preview_asr_start_ns,omitempty"`
	PreviewASREndNS    *int64 `json:"preview_asr_end_ns,omitempty"`
	PreviewFirstQwenNS *int64 `json:"preview_first_qwen_ns,omitempty"`
	RevokeArrivalNS    *int64 `json:"revoke_arrival_ns,omitempty"`
	FinalArrivalNS     *int64 `json:"final_arrival_ns,omitempty"`
	FinalQueueNS       *int64 `json:"final_queue_ns,omitempty"`
	FinalASRStartNS    *int64 `json:"final_asr_start_ns,omitempty"`
	FinalASREndNS      *int64 `json:"final_asr_end_ns,omitempty"`
	FinalFirstQwenNS   *int64 `json:"final_first_qwen_ns,omitempty"`
	PromotionNS        *int64 `json:"promotion_ns,omitempty"`
	CancellationNS     *int64 `json:"cancellation_ns,omitempty"`
	SlotReleaseNS      *int64 `json:"slot_release_ns,omitempty"`
	FinalEndNS         *int64 `json:"final_end_ns,omitempty"`

	// Counters & resource metrics.
	PreviewAttempts     int      `json:"preview_attempts"`
	PreviewAdmitted     int      `json:"preview_admitted"`
	PreviewSkipped      int      `json:"preview_skipped"`
	PreviewRevoked      int      `json:"preview_revoked"`
	PreviewHit          bool     `json:"preview_hit"`
	Promoted            bool     `json:"promoted"`
	NoProgressPromotion bool     `json:"no_progress_promotion"`
	UsefulQwenLeadMS    float64  `json:"useful_qwen_lead_ms"`
	ASRBusyMS           float64  `json:"asr_busy_ms"`
	QwenBusyMS          float64  `json:"qwen_busy_ms"`
	DiscardedASRMS      float64  `json:"discarded_asr_ms"`
	DiscardedQwenMS     float64  `json:"discarded_qwen_ms"`
	SlotBlockingMS      float64  `json:"slot_blocking_ms"`
	InputWAVBytes       int      `json:"input_wav_bytes"`
	BufferedEventBytes  int      `json:"buffered_event_bytes"`
	PeakMemoryBytes     int64    `json:"peak_memory_bytes"`
	TokensEmitted       int      `json:"tokens_emitted"`
	GapsCount           int      `json:"gaps_count"`
	CutoffCount         int      `json:"cutoff_count"`
	ErrorCount          int      `json:"error_count"`
	RetryCount          int      `json:"retry_count"`
	F1SuppressedCount   int      `json:"f1_suppressed_count"`
	F1FallbackUsed      bool     `json:"f1_fallback_used"`
	F2Ready             bool     `json:"f2_ready"`
	SpeculationDegraded bool     `json:"speculation_degraded"`
	ActiveFeatures      []string `json:"active_features,omitempty"`
	D3IsolatedEnabled   bool     `json:"d3_isolated_enabled,omitempty"`
	C3BudgetTokens      int      `json:"c3_budget_tokens,omitempty"`
	C3SelectedTokens    int      `json:"c3_selected_tokens,omitempty"`
	C1RepeatedBlocked   bool     `json:"c1_repeated_blocked,omitempty"`
	E1GateReason        string   `json:"e1_gate_reason,omitempty"`
	Diagnostic          string   `json:"diagnostic,omitempty"`
	ErrorCode           string   `json:"error_code,omitempty"`
}
