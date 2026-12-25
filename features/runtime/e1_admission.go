package runtime

import (
	"sync"
)

// E1Policy identifies the speculative scheduling and admission policy.
type E1Policy string

const (
	// PolicyImmediateDispatch admits speculative previews without final-work
	// reservation or per-stage backpressure.
	PolicyImmediateDispatch E1Policy = "immediate_dispatch"

	// PolicyBoundedFinalPriority enforces Fari 5 bounded admission, per-stage
	// backpressure limits, final-first reservation, and reclamation tracking.
	PolicyBoundedFinalPriority E1Policy = "bounded_final_priority"

	// PolicySkipPreviewFallback skips preview work whenever a final turn is
	// waiting, slot capacity is uncertain, or slot reclamation is pending.
	PolicySkipPreviewFallback E1Policy = "skip_preview_fallback"
)

// InterruptionStage classifies where in the pipeline an interruption occurs.
type InterruptionStage string

const (
	StageUpload         InterruptionStage = "upload"
	StageSerialWhisper  InterruptionStage = "serial_whisper"
	StageActiveQwen     InterruptionStage = "active_qwen"
	StageCompletedDraft InterruptionStage = "completed_draft"
	StageBackpressure   InterruptionStage = "backpressure"
)

// StageBackpressureLimits configures explicit per-stage queue depth caps
// preserving 1 resident ASR slot and 1 single-slot LLM instance.
type StageBackpressureLimits struct {
	UploadQueueLimit  int `json:"upload_queue_limit"`
	WhisperQueueLimit int `json:"whisper_queue_limit"`
	QwenQueueLimit    int `json:"qwen_queue_limit"`
	MaxActiveDrafts   int `json:"max_active_drafts"`
}

// DefaultStageBackpressureLimits returns the canonical E1 per-stage limits.
func DefaultStageBackpressureLimits() StageBackpressureLimits {
	return StageBackpressureLimits{
		UploadQueueLimit:  1,
		WhisperQueueLimit: 1,
		QwenQueueLimit:    1,
		MaxActiveDrafts:   1,
	}
}

// AdmissionSnapshot summarizes the live slot/queue signals evaluated by the E1
// Fari 5 admission gate before allowing a speculative preview.
type AdmissionSnapshot struct {
	SpecEnabled        bool
	FinalWaiting       bool
	QueueDepth         int
	QueueLimit         int
	SlotUncertain      bool
	ReclamationPending bool
	SlotBusy           bool
}

// AdmissionDecision captures the deterministic Fari 5 E1 admission verdict.
type AdmissionDecision struct {
	Admitted bool   `json:"admitted"`
	Skipped  bool   `json:"skipped"`
	Reason   string `json:"reason"`
}

// E1AdmissionGate is a concurrency-safe reusable runtime gate backed by the
// Fari 5 rtpolicy admission and backpressure predicates.
type E1AdmissionGate struct {
	mu                 sync.Mutex
	policy             E1Policy
	limits             StageBackpressureLimits
	finalWaiting       bool
	slotUncertain      bool
	reclamationPending bool
	admittedCount      int
	deniedCount        int
	skippedCount       int
}

// NewE1AdmissionGate constructs an E1AdmissionGate with bounded defaults.
func NewE1AdmissionGate(policy E1Policy, limits StageBackpressureLimits) *E1AdmissionGate {
	if policy == "" {
		policy = PolicyBoundedFinalPriority
	}
	if limits.UploadQueueLimit <= 0 || limits.WhisperQueueLimit <= 0 || limits.QwenQueueLimit <= 0 || limits.MaxActiveDrafts <= 0 {
		limits = DefaultStageBackpressureLimits()
	}
	return &E1AdmissionGate{
		policy: policy,
		limits: limits,
	}
}

// Limits returns the configured per-stage queue caps.
func (g *E1AdmissionGate) Limits() StageBackpressureLimits {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.limits
}

// SetFinalWaiting marks whether an authoritative final turn is waiting on a slot.
func (g *E1AdmissionGate) SetFinalWaiting(waiting bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.finalWaiting = waiting
}

// SetSlotUncertain marks whether downstream slot availability is currently uncertain.
func (g *E1AdmissionGate) SetSlotUncertain(uncertain bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.slotUncertain = uncertain
}

// SetReclamationPending marks whether slot unwind/reclamation is still in progress.
func (g *E1AdmissionGate) SetReclamationPending(reclaiming bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.reclamationPending = reclaiming
}

// EvaluatePreview evaluates whether a speculative preview may be admitted
// under Fari 5 rtpolicy rules.
func (g *E1AdmissionGate) EvaluatePreview(snap AdmissionSnapshot) AdmissionDecision {
	g.mu.Lock()
	defer g.mu.Unlock()

	finalWaiting := snap.FinalWaiting || g.finalWaiting
	uncertain := snap.SlotUncertain || g.slotUncertain
	reclaiming := snap.ReclamationPending || g.reclamationPending
	limit := snap.QueueLimit
	if limit <= 0 {
		limit = g.limits.MaxActiveDrafts
	}

	if g.policy == PolicySkipPreviewFallback || ShouldSkipPreview(finalWaiting, uncertain, reclaiming) {
		g.skippedCount++
		switch {
		case finalWaiting:
			return AdmissionDecision{Admitted: false, Skipped: true, Reason: "e1_final_waiting"}
		case uncertain:
			return AdmissionDecision{Admitted: false, Skipped: true, Reason: "e1_slot_uncertain"}
		case reclaiming:
			return AdmissionDecision{Admitted: false, Skipped: true, Reason: "e1_reclamation_pending"}
		default:
			return AdmissionDecision{Admitted: false, Skipped: true, Reason: "e1_skip_preview_fallback"}
		}
	}

	if !AdmitSpeculativeJob(
		snap.SpecEnabled,
		finalWaiting,
		snap.QueueDepth,
		limit,
		uncertain,
		reclaiming,
		snap.SlotBusy,
	) {
		g.deniedCount++
		if snap.SlotBusy {
			return AdmissionDecision{Admitted: false, Reason: "e1_slot_busy"}
		}
		if snap.QueueDepth >= limit {
			return AdmissionDecision{Admitted: false, Reason: "e1_backpressure_limit"}
		}
		return AdmissionDecision{Admitted: false, Reason: "e1_policy_denied"}
	}

	g.admittedCount++
	return AdmissionDecision{Admitted: true, Reason: "e1_admitted"}
}

// Stats returns admission, denial, and skip totals.
func (g *E1AdmissionGate) Stats() (admitted, denied, skipped int) {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.admittedCount, g.deniedCount, g.skippedCount
}
