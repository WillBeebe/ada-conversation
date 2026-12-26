package turn

import (
	"github.com/WillBeebe/ada-conversation/capture"
	"github.com/WillBeebe/ada-conversation/f1"
	"github.com/WillBeebe/ada-conversation/f2"
	"github.com/WillBeebe/ada-conversation/features"
)

// ContractVersion identifies the frozen canonical ada-conversation runtime contract.
const ContractVersion = "ada-conversation/v1"

// ContractSnapshot captures the frozen invariants of the canonical conversation
// engine, capture pipeline, session bounds, default-off switches, retired
// treatment locks, and Fari 5 policy source digests. Downstream hosts (Ada,
// Nectere adapters, and research harnesses) can assert against FrozenContract()
// to guarantee contract parity without importing internal state.
type ContractSnapshot struct {
	ContractVersion             string            `json:"contract_version"`
	ProtocolVersion             string            `json:"protocol_version"`
	DefaultPromptFingerprint    string            `json:"default_prompt_fingerprint"`
	DefaultBaselineArm          capture.Arm       `json:"default_baseline_arm"`
	DefaultSpeculationEnabled   bool              `json:"default_speculation_enabled"`
	DefaultFeaturesAllOff       bool              `json:"default_features_all_off"`
	A3EndpointMS                int               `json:"a3_endpoint_ms"`
	A3AdaptiveLockedOff         bool              `json:"a3_adaptive_locked_off"`
	E4LearningLockedOff         bool              `json:"e4_learning_locked_off"`
	CaptureSampleRate           int               `json:"capture_sample_rate"`
	CaptureFrameMS              int               `json:"capture_frame_ms"`
	CaptureEndpointGateMS       int               `json:"capture_endpoint_gate_ms"`
	CaptureMinVoicedFrames      int               `json:"capture_min_voiced_frames"`
	CaptureMaxPreviewsPerTurn   int               `json:"capture_max_previews_per_turn"`
	CaptureDefaultMaxWAVBytes   int               `json:"capture_default_max_wav_bytes"`
	MaxSessionHistory           int               `json:"max_session_history"`
	MaxActiveDrafts             int               `json:"max_active_drafts"`
	MaxBacklog                  int               `json:"max_backlog"`
	MaxAttemptsPerTurn          int               `json:"max_attempts_per_turn"`
	UnclaimedTTLNS              int64             `json:"unclaimed_ttl_ns"`
	MaxBufferedBytes            int               `json:"max_buffered_bytes"`
	MaxAnswerTokens             int               `json:"max_answer_tokens"`
	MaxFences                   int               `json:"max_fences"`
	MaxCaptionBytes             int               `json:"max_caption_bytes"`
	MaxConsecutiveDraftFailures int               `json:"max_consecutive_draft_failures"`
	PolicySourceDigests         map[string]string `json:"policy_source_digests"`
}

// FrozenContract returns the canonical frozen contract snapshot for ada-conversation.
func FrozenContract() ContractSnapshot {
	def := DefaultEngineConfig()
	return ContractSnapshot{
		ContractVersion:             ContractVersion,
		ProtocolVersion:             ProtocolVersion,
		DefaultPromptFingerprint:    DefaultPromptFingerprint,
		DefaultBaselineArm:          def.Arm,
		DefaultSpeculationEnabled:   def.SpeculationEnabled,
		DefaultFeaturesAllOff:       def.Features.IsS0Baseline(),
		A3EndpointMS:                features.FixedA3EndpointMS,
		A3AdaptiveLockedOff:         !def.Features.A3Adaptive,
		E4LearningLockedOff:         !def.Features.E4Learning,
		CaptureSampleRate:           capture.CanonicalSampleRate,
		CaptureFrameMS:              capture.FrameMS,
		CaptureEndpointGateMS:       capture.EndpointGateMS,
		CaptureMinVoicedFrames:      capture.MinVoicedFrames,
		CaptureMaxPreviewsPerTurn:   capture.MaxPreviewsPerTurn,
		CaptureDefaultMaxWAVBytes:   capture.DefaultMaxWAVBytes,
		MaxSessionHistory:           MaxSessionHistory,
		MaxActiveDrafts:             MaxActiveDrafts,
		MaxBacklog:                  MaxBacklog,
		MaxAttemptsPerTurn:          MaxAttemptsPerTurn,
		UnclaimedTTLNS:              UnclaimedTTLNS,
		MaxBufferedBytes:            MaxBufferedBytes,
		MaxAnswerTokens:             MaxAnswerTokens,
		MaxFences:                   MaxFences,
		MaxCaptionBytes:             MaxCaptionBytes,
		MaxConsecutiveDraftFailures: DefaultMaxConsecutiveDraftFailures,
		PolicySourceDigests: map[string]string{
			"capture": capture.PolicySourceSHA256(),
			"f1":      f1.PolicySourceSHA256(),
			"f2":      f2.PolicySourceSHA256(),
			"turn":    PolicySourceSHA256(),
		},
	}
}
