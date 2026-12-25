// Package features defines the independent per-feature opt-in switches,
// single-flag rollback controls, D3 foundation-isolation contract, and
// non-reopenable retired/deferred treatment guards for ada-conversation.
package features

import (
	"errors"
	"fmt"
	"strings"
)

const (
	// FixedA3EndpointMS is the frozen 560 ms silence-gate endpoint contract
	// enforced while the A3 adaptive threshold retest remains deferred.
	FixedA3EndpointMS = 560
)

var (
	// ErrUnknownFeature is returned when addressing an unrecognized feature ID.
	ErrUnknownFeature = errors.New("features: unknown feature switch")
	// ErrA3AdaptiveDeferred is returned when any caller attempts to reopen
	// A3 adaptive early release (must remain on fixed 560 ms fallback).
	ErrA3AdaptiveDeferred = errors.New("features: A3 adaptive endpoint retest is deferred; fixed 560 ms fallback is mandatory")
	// ErrE4LearningRetired is returned when any caller attempts to enable
	// E4 online adaptive speculation learning (must remain off).
	ErrE4LearningRetired = errors.New("features: E4 online adaptive speculation learning is retired and cannot be enabled")
)

// FeatureKind classifies whether a feature participates in foundation
// comparison, runs on an isolated render lane, or is locked to a retired fallback.
type FeatureKind string

const (
	KindFoundation FeatureKind = "foundation"
	KindIsolated   FeatureKind = "isolated_render"
	KindDeferred   FeatureKind = "deferred_fallback"
	KindRetired    FeatureKind = "retired_off"
)

// Descriptor documents one reusable feature switch and its rollback contract.
type Descriptor struct {
	ID              string      `json:"id"`
	Track           string      `json:"track"`
	Name            string      `json:"name"`
	Kind            FeatureKind `json:"kind"`
	DefaultEnabled  bool        `json:"default_enabled"`
	FallbackSummary string      `json:"fallback_summary"`
}

// Switches configures independent opt-in activation of reusable Wave 1-3
// features on turn.Engine. Its zero value is the exact frozen S0 baseline
// (every switch off).
//
// Each active feature (A1, A2, B1, B2, B3, C1, C2, C3, C4, D3, E1, E2, E3) can
// be rolled back independently by setting its boolean back to false.
//
// D3 is isolated outside foundation comparison (see FoundationSwitches).
// A3Adaptive and E4Learning MUST remain false: Validate rejects them and
// Effective unconditionally forces both off.
type Switches struct {
	// Track A (Listening)
	A1 bool `json:"a1,omitempty"` // Quiet-speech dual-threshold detector
	A2 bool `json:"a2,omitempty"` // Pause continuation predictor

	// Track B (Planning)
	B1 bool `json:"b1,omitempty"` // Syntactic first-clause boundary splitter
	B2 bool `json:"b2,omitempty"` // Dependency PlanDAG nonverbal reuse
	B3 bool `json:"b3,omitempty"` // Bounded dual-sketch hypothesis planner

	// Track C (Memory)
	C1 bool `json:"c1,omitempty"` // Semantic repeat-question IntentMatcher
	C2 bool `json:"c2,omitempty"` // ACK-gated bounded FactIndex
	C3 bool `json:"c3,omitempty"` // Token-budgeted ContextSelector
	C4 bool `json:"c4,omitempty"` // Bounded session-local living glyph codec

	// Track D (Voice — strictly isolated outside foundation comparison)
	D3 bool `json:"d3,omitempty"` // Isolated silent speculative RAM voice worker

	// Track E (Runtime)
	E1 bool `json:"e1,omitempty"` // Speculative admission & per-stage backpressure
	E2 bool `json:"e2,omitempty"` // Verified prefix/tail audio transport
	E3 bool `json:"e3,omitempty"` // Priority-capped browser audio deadline scheduler

	// Explicitly locked retired/deferred controls (must remain false).
	A3Adaptive bool `json:"a3_adaptive,omitempty"` // Deferred; must stay false (fixed 560 ms fallback)
	E4Learning bool `json:"e4_learning,omitempty"` // Retired; must stay false (learning off / Defer)
}

// DefaultSwitches returns the frozen S0 baseline configuration (all switches off).
func DefaultSwitches() Switches {
	return Switches{}
}

// Validate enforces that deferred/retired controls (A3Adaptive, E4Learning)
// cannot be enabled.
func (s Switches) Validate() error {
	if s.A3Adaptive {
		return ErrA3AdaptiveDeferred
	}
	if s.E4Learning {
		return ErrE4LearningRetired
	}
	return nil
}

// Effective returns a fail-closed sanitized copy of s with deferred/retired
// controls unconditionally forced off.
func (s Switches) Effective() Switches {
	s.A3Adaptive = false
	s.E4Learning = false
	return s
}

// FoundationSwitches returns the effective switch vector with D3 stripped so
// silent voice rendering stays strictly isolated outside foundation comparison.
func (s Switches) FoundationSwitches() Switches {
	eff := s.Effective()
	eff.D3 = false
	return eff
}

// IsS0Baseline reports whether every opt-in feature switch is off.
func (s Switches) IsS0Baseline() bool {
	eff := s.Effective()
	return eff == (Switches{})
}

// EnabledIDs returns the sorted canonical IDs of all active opt-in switches
// (excluding retired/deferred controls).
func (s Switches) EnabledIDs() []string {
	eff := s.Effective()
	var out []string
	if eff.A1 {
		out = append(out, "A1")
	}
	if eff.A2 {
		out = append(out, "A2")
	}
	if eff.B1 {
		out = append(out, "B1")
	}
	if eff.B2 {
		out = append(out, "B2")
	}
	if eff.B3 {
		out = append(out, "B3")
	}
	if eff.C1 {
		out = append(out, "C1")
	}
	if eff.C2 {
		out = append(out, "C2")
	}
	if eff.C3 {
		out = append(out, "C3")
	}
	if eff.C4 {
		out = append(out, "C4")
	}
	if eff.D3 {
		out = append(out, "D3")
	}
	if eff.E1 {
		out = append(out, "E1")
	}
	if eff.E2 {
		out = append(out, "E2")
	}
	if eff.E3 {
		out = append(out, "E3")
	}
	return out
}

// EnabledFoundationIDs returns sorted active feature IDs excluding isolated D3.
func (s Switches) EnabledFoundationIDs() []string {
	return s.FoundationSwitches().EnabledIDs()
}

// Set toggles one feature switch by canonical ID (case-insensitive). Attempts
// to enable A3/A3_ADAPTIVE or E4/E4_LEARNING (or renamed aliases) fail closed.
func (s *Switches) Set(id string, enabled bool) error {
	norm := normalizeFeatureID(id)
	switch norm {
	case "A1":
		s.A1 = enabled
	case "A2":
		s.A2 = enabled
	case "A3", "A3_ADAPTIVE", "A3_ENDPOINT", "ADAPTIVE_ENDPOINT":
		s.A3Adaptive = false
		if enabled {
			return ErrA3AdaptiveDeferred
		}
	case "B1":
		s.B1 = enabled
	case "B2":
		s.B2 = enabled
	case "B3":
		s.B3 = enabled
	case "C1":
		s.C1 = enabled
	case "C2":
		s.C2 = enabled
	case "C3":
		s.C3 = enabled
	case "C4":
		s.C4 = enabled
	case "D3":
		s.D3 = enabled
	case "E1":
		s.E1 = enabled
	case "E2":
		s.E2 = enabled
	case "E3":
		s.E3 = enabled
	case "E4", "E4_LEARNING", "E4_ADAPTIVE", "ADAPTIVE_SPECULATION", "ONLINE_LEARNING":
		s.E4Learning = false
		if enabled {
			return ErrE4LearningRetired
		}
	default:
		return fmt.Errorf("%w: %q", ErrUnknownFeature, id)
	}
	return nil
}

// Rollback disables a single feature switch by ID without perturbing any other
// active switch.
func (s *Switches) Rollback(id string) error {
	return s.Set(id, false)
}

// RollbackAll restores the exact frozen S0 baseline (all switches off).
func (s *Switches) RollbackAll() {
	*s = Switches{}
}

// Catalog returns metadata for all 15 tracked runtime features (13 opt-in +
// A3 fixed-560 fallback + E4 learning-off guard).
func Catalog() []Descriptor {
	return []Descriptor{
		{ID: "A1", Track: "listen", Name: "quiet_speech_detector", Kind: KindFoundation, DefaultEnabled: false, FallbackSummary: "Frozen RMS capture.Detector"},
		{ID: "A2", Track: "listen", Name: "pause_continuation_predictor", Kind: KindFoundation, DefaultEnabled: false, FallbackSummary: "Fixed silence trigger fallback"},
		{ID: "A3", Track: "listen", Name: "fixed_560ms_endpoint_contract", Kind: KindDeferred, DefaultEnabled: false, FallbackSummary: "Fixed 560 ms silence gate (adaptive retest deferred)"},
		{ID: "B1", Track: "plan", Name: "syntactic_clause_splitter", Kind: KindFoundation, DefaultEnabled: false, FallbackSummary: "Legacy incremental clause splitter"},
		{ID: "B2", Track: "plan", Name: "dependency_plan_dag", Kind: KindFoundation, DefaultEnabled: false, FallbackSummary: "Direct turn generation without DAG reuse"},
		{ID: "B3", Track: "plan", Name: "bounded_hypothesis_planner", Kind: KindFoundation, DefaultEnabled: false, FallbackSummary: "Single-job fallback planner (1 LLM slot)"},
		{ID: "C1", Track: "memory", Name: "semantic_repeat_matcher", Kind: KindFoundation, DefaultEnabled: false, FallbackSummary: "F1 opener-only suppression"},
		{ID: "C2", Track: "memory", Name: "ack_gated_fact_index", Kind: KindFoundation, DefaultEnabled: false, FallbackSummary: "5-exchange rolling RAM history"},
		{ID: "C3", Track: "memory", Name: "token_budgeted_context_selector", Kind: KindFoundation, DefaultEnabled: false, FallbackSummary: "Unmodified F1 provider context"},
		{ID: "C4", Track: "memory", Name: "living_glyph_sidechannel", Kind: KindFoundation, DefaultEnabled: false, FallbackSummary: "Literal escape wire frames"},
		{ID: "D3", Track: "voice", Name: "silent_speculative_voice_worker", Kind: KindIsolated, DefaultEnabled: false, FallbackSummary: "Normal final-clause synthesis (isolated outside foundation comparison)"},
		{ID: "E1", Track: "runtime", Name: "bounded_final_priority_admission", Kind: KindFoundation, DefaultEnabled: false, FallbackSummary: "Standard DraftRegistry admission"},
		{ID: "E2", Track: "runtime", Name: "verified_prefix_tail_transport", Kind: KindFoundation, DefaultEnabled: false, FallbackSummary: "Full canonical WAV upload fallback"},
		{ID: "E3", Track: "runtime", Name: "priority_capped_browser_scheduler", Kind: KindFoundation, DefaultEnabled: false, FallbackSummary: "Capped FIFO fallback scheduler"},
		{ID: "E4", Track: "runtime", Name: "learning_off_speculation_guard", Kind: KindRetired, DefaultEnabled: false, FallbackSummary: "Learning permanently disabled (Defer via Fari 5 e4policy)"},
	}
}

func normalizeFeatureID(id string) string {
	s := strings.ToUpper(strings.TrimSpace(id))
	s = strings.ReplaceAll(s, "-", "_")
	s = strings.ReplaceAll(s, " ", "_")
	return s
}
