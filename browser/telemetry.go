package browser

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/WillBeebe/ada-conversation/capture"
	"github.com/WillBeebe/ada-conversation/f2"
	"github.com/WillBeebe/ada-conversation/features"
)

var (
	// ErrRedactionViolation is returned if forbidden content appears in telemetry output.
	ErrRedactionViolation = errors.New("browser: telemetry redaction violation")
	// ErrInvalidTelemetryOrder is returned if monotonic timestamps decrease or violate causality.
	ErrInvalidTelemetryOrder = errors.New("browser: non-monotonic telemetry timestamps")
)

// D3IsolatedTelemetry keeps isolated silent voice worker overhead completely
// separate from foundation comparison telemetry.
type D3IsolatedTelemetry struct {
	Enabled             bool    `json:"enabled"`
	AdmittedBuffers     int     `json:"admitted_buffers"`
	PromotedBuffers     int     `json:"promoted_buffers"`
	MismatchDiscards    int     `json:"mismatch_discards"`
	StoppedDiscards     int     `json:"stopped_discards"`
	PeakPCMBytesPerTurn int     `json:"peak_pcm_bytes_per_turn"`
	WorkerWallMS        float64 `json:"worker_wall_ms"`
}

// RedactedTelemetry is the scrubbed browser-side monotonic telemetry envelope.
// Unavailable timestamps remain nil (omitted in JSON) and are NEVER coerced to 0.
// Raw transcripts, PCM/WAV bytes, audio hashes, and private URLs are excluded.
type RedactedTelemetry struct {
	SchemaVersion      string              `json:"schema_version"`
	ProtocolVersion    string              `json:"protocol_version"`
	SessionID          string              `json:"session_id"`
	TurnID             string              `json:"turn_id"`
	Epoch              uint64              `json:"epoch"`
	Arm                capture.Arm         `json:"arm"`
	CaptureMode        capture.CaptureMode `json:"capture_mode"`
	SpeculationEnabled bool                `json:"speculation_enabled"`
	Consented          bool                `json:"consented"`
	A3EndpointMS       int                 `json:"a3_endpoint_ms"`
	E4LearningEnabled  bool                `json:"e4_learning_enabled"`
	ActiveFeatures     []string            `json:"active_features,omitempty"`
	F2Trace            f2.Trace            `json:"f2_trace"`

	// Browser-side monotonic turn milestones (nil when unavailable, never 0).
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

	// Counters (no raw content or audio hashes).
	PreviewAttempts  int  `json:"preview_attempts"`
	PreviewRevoked   int  `json:"preview_revoked"`
	PresentedLatched bool `json:"presented_latched"`
	InputWAVBytes    int  `json:"input_wav_bytes"`
	DroppedFrames    int  `json:"dropped_frames"`
	AudioGaps        int  `json:"audio_gaps"`

	// Strictly isolated D3 worker telemetry (separate from foundation comparison).
	D3Isolated *D3IsolatedTelemetry `json:"d3_isolated,omitempty"`
}

// ValidateAndExportJSON verifies monotonic ordering and redaction invariants,
// forcing locked fields (A3=560ms, E4=false) and omitting forbidden fields.
func (t RedactedTelemetry) ValidateAndExportJSON() ([]byte, error) {
	if t.SchemaVersion == "" {
		t.SchemaVersion = "ada-browser-telemetry/v1"
	}
	if t.ProtocolVersion == "" {
		t.ProtocolVersion = ProtocolVersion
	}
	t.A3EndpointMS = features.FixedA3EndpointMS
	t.E4LearningEnabled = false

	// Strip D3 and locked controls from foundation ActiveFeatures.
	if len(t.ActiveFeatures) > 0 {
		cleaned := make([]string, 0, len(t.ActiveFeatures))
		for _, id := range t.ActiveFeatures {
			u := strings.ToUpper(strings.TrimSpace(id))
			if u == "D3" || u == "A3" || u == "A3_ADAPTIVE" || u == "E4" || u == "E4_LEARNING" {
				continue
			}
			cleaned = append(cleaned, u)
		}
		slices.Sort(cleaned)
		t.ActiveFeatures = slices.Compact(cleaned)
	}

	if err := t.F2Trace.ValidateMonotonic(); err != nil {
		return nil, fmt.Errorf("%w: f2_trace: %v", ErrInvalidTelemetryOrder, err)
	}

	named := []struct {
		name string
		ts   *int64
	}{
		{"tap_ns", t.TapNS},
		{"usable_frame_ns", t.UsableFrameNS},
		{"speculative_trigger_ns", t.SpeculativeTriggerNS},
		{"resume_ns", t.ResumeNS},
		{"revoke_sent_ns", t.RevokeSentNS},
		{"final_send_ns", t.FinalSendNS},
		{"first_heard_ns", t.FirstHeardNS},
		{"first_text_ns", t.FirstTextNS},
		{"first_clause_ns", t.FirstClauseNS},
		{"audio_receipt_ns", t.AudioReceiptNS},
		{"scheduled_start_ns", t.ScheduledStartNS},
		{"detected_onset_ns", t.DetectedOnsetNS},
		{"playback_end_ns", t.PlaybackEndNS},
		{"ack_ns", t.AckNS},
	}
	for _, item := range named {
		if item.ts != nil && *item.ts < 0 {
			return nil, fmt.Errorf("%w: negative %s=%d", ErrInvalidTelemetryOrder, item.name, *item.ts)
		}
	}
	pairs := []struct {
		aName string
		a     *int64
		bName string
		b     *int64
	}{
		{"tap_ns", t.TapNS, "usable_frame_ns", t.UsableFrameNS},
		{"usable_frame_ns", t.UsableFrameNS, "final_send_ns", t.FinalSendNS},
		{"speculative_trigger_ns", t.SpeculativeTriggerNS, "resume_ns", t.ResumeNS},
		{"resume_ns", t.ResumeNS, "revoke_sent_ns", t.RevokeSentNS},
		{"final_send_ns", t.FinalSendNS, "first_heard_ns", t.FirstHeardNS},
		{"first_heard_ns", t.FirstHeardNS, "playback_end_ns", t.PlaybackEndNS},
		{"playback_end_ns", t.PlaybackEndNS, "ack_ns", t.AckNS},
	}
	for _, p := range pairs {
		if p.a != nil && p.b != nil && *p.b < *p.a {
			return nil, fmt.Errorf("%w: %s (%d) > %s (%d)", ErrInvalidTelemetryOrder, p.aName, *p.a, p.bName, *p.b)
		}
	}

	raw, err := json.Marshal(t)
	if err != nil {
		return nil, err
	}
	if err := AuditRedactedJSON(raw); err != nil {
		return nil, err
	}
	return raw, nil
}

// AuditRedactedJSON verifies that a serialized telemetry payload contains no
// forbidden keys (transcripts, raw audio, audio hashes, private credentials).
func AuditRedactedJSON(raw []byte) error {
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		return err
	}
	forbiddenKeys := []string{
		"transcript", "text", "user_text", "assistant_text", "heard",
		"wav", "wav_base64", "pcm", "audio_hash", "wav_sha256", "pcm_sha256",
		"authorization", "token", "password", "ssh_host",
	}
	var walk func(v any) error
	walk = func(v any) error {
		switch x := v.(type) {
		case map[string]any:
			for k, val := range x {
				low := strings.ToLower(k)
				for _, fk := range forbiddenKeys {
					if low == fk {
						return fmt.Errorf("%w: forbidden telemetry field %q", ErrRedactionViolation, k)
					}
				}
				if err := walk(val); err != nil {
					return err
				}
			}
		case []any:
			for _, elem := range x {
				if err := walk(elem); err != nil {
					return err
				}
			}
		}
		return nil
	}
	return walk(m)
}
