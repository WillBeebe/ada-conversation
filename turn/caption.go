package turn

import (
	"fmt"
	"strings"
	"sync"
	"unicode/utf8"
)

// MaxCaptionBytes bounds a single partial or final caption payload in UTF-8 bytes.
const MaxCaptionBytes = 4096

// CaptionUpdate is one revisioned interim (Partial=true) or final (Partial=false)
// caption/transcript observation for a single turn.
type CaptionUpdate struct {
	Epoch    uint64
	Revision int
	Text     string
	Partial  bool
}

// CaptionDecision describes the deterministic outcome of CaptionWindow.Observe.
// Partial captions NEVER set CommittedFinal=true and carry zero command authority.
type CaptionDecision struct {
	Accepted       bool
	CommittedFinal bool
	Stale          bool
	Revised        bool
	Revision       int
	Text           string
}

// CaptionSummary is a redacted telemetry summary of a CaptionWindow lifecycle.
// Raw caption text is strictly excluded.
type CaptionSummary struct {
	SessionID         string `json:"session_id"`
	TurnID            string `json:"turn_id"`
	Epoch             uint64 `json:"epoch"`
	HighestRevision   int    `json:"highest_revision"`
	FinalRevision     int    `json:"final_revision"`
	PartialCount      int    `json:"partial_count"`
	RevisionCount     int    `json:"revision_count"`
	StaleIgnoredCount int    `json:"stale_ignored_count"`
	Finalized         bool   `json:"finalized"`
	Canceled          bool   `json:"canceled"`
}

// CaptionWindow tracks monotonic partial caption revisions and single-final
// sealing for one conversation turn. It owns zero side-effect or command
// execution authority: hosts inspect CommittedFinal to decide whether to invoke
// their own authorization and execution boundaries.
type CaptionWindow struct {
	mu                sync.Mutex
	sessionID         string
	turnID            string
	epoch             uint64
	hasRevision       bool
	highestRevision   int
	finalRevision     int
	latestPartial     string
	finalText         string
	partialCount      int
	revisionCount     int
	staleIgnoredCount int
	finalized         bool
	canceled          bool
}

// NewCaptionWindow constructs a fresh revisioned caption tracker bound to
// (sessionID, turnID, epoch).
func NewCaptionWindow(sessionID, turnID string, epoch uint64) (*CaptionWindow, error) {
	if !ValidateID(sessionID) || !ValidateID(turnID) {
		return nil, ErrInvalidRequest
	}
	return &CaptionWindow{
		sessionID:       sessionID,
		turnID:          turnID,
		epoch:           epoch,
		highestRevision: -1,
		finalRevision:   -1,
	}, nil
}

// Observe applies one partial or final caption observation deterministically.
//
// Contract invariants:
//   - Invalid UTF-8, NUL bytes, negative revisions, or captions > MaxCaptionBytes fail with ErrInvalidRequest.
//   - Stale epoch (when u.Epoch > 0 && u.Epoch != window epoch) fails with ErrStaleEpoch.
//   - Any observation after Cancel fails with ErrTurnStopped.
//   - Any final after a committed final fails with ErrDuplicateFinal; any partial after final is ignored as Stale.
//   - Partial observations with Revision < highestRevision are ignored cleanly (Accepted=false, Stale=true).
//   - Final observations with Revision < highestRevision fail with ErrStaleRevision.
//   - Empty/whitespace final observations fail with ErrEmptyTranscript without committing.
//   - At most one final commits per turn window (CommittedFinal=true).
func (w *CaptionWindow) Observe(u CaptionUpdate) (CaptionDecision, error) {
	if u.Revision < 0 || len(u.Text) > MaxCaptionBytes || !utf8.ValidString(u.Text) || strings.ContainsRune(u.Text, 0) {
		return CaptionDecision{}, ErrInvalidRequest
	}

	w.mu.Lock()
	defer w.mu.Unlock()

	if u.Epoch > 0 && u.Epoch != w.epoch {
		return CaptionDecision{}, ErrStaleEpoch
	}
	if w.canceled {
		return CaptionDecision{}, ErrTurnStopped
	}
	if w.finalized {
		if !u.Partial {
			return CaptionDecision{}, ErrDuplicateFinal
		}
		w.staleIgnoredCount++
		return CaptionDecision{
			Accepted: false,
			Stale:    true,
			Revision: w.finalRevision,
		}, nil
	}

	if u.Partial {
		if w.hasRevision && u.Revision < w.highestRevision {
			w.staleIgnoredCount++
			return CaptionDecision{
				Accepted: false,
				Stale:    true,
				Revision: w.highestRevision,
			}, nil
		}
		revised := w.hasRevision && (u.Revision > w.highestRevision || u.Text != w.latestPartial)
		w.hasRevision = true
		w.highestRevision = u.Revision
		w.latestPartial = u.Text
		w.partialCount++
		if revised {
			w.revisionCount++
		}
		return CaptionDecision{
			Accepted:       true,
			CommittedFinal: false,
			Revised:        revised,
			Revision:       u.Revision,
			Text:           u.Text,
		}, nil
	}

	// Final caption path.
	if w.hasRevision && u.Revision < w.highestRevision {
		w.staleIgnoredCount++
		return CaptionDecision{
			Accepted: false,
			Stale:    true,
			Revision: w.highestRevision,
		}, fmt.Errorf("%w: final revision %d < latest revision %d", ErrStaleRevision, u.Revision, w.highestRevision)
	}
	trimmed := strings.TrimSpace(u.Text)
	if trimmed == "" {
		return CaptionDecision{}, ErrEmptyTranscript
	}

	revised := w.hasRevision && (u.Revision > w.highestRevision || trimmed != strings.TrimSpace(w.latestPartial))
	w.hasRevision = true
	w.highestRevision = u.Revision
	w.finalRevision = u.Revision
	w.finalText = trimmed
	w.finalized = true
	if revised {
		w.revisionCount++
	}
	return CaptionDecision{
		Accepted:       true,
		CommittedFinal: true,
		Revised:        revised,
		Revision:       u.Revision,
		Text:           trimmed,
	}, nil
}

// Cancel seals the caption window as canceled. Neither subsequent partials nor
// finals can commit after Cancel.
func (w *CaptionWindow) Cancel() {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.canceled = true
}

// Reset rotates the window to a new epoch and turn ID, clearing prior partial,
// final, and canceled state.
func (w *CaptionWindow) Reset(epoch uint64, turnID string) error {
	if !ValidateID(turnID) {
		return ErrInvalidRequest
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	w.epoch = epoch
	w.turnID = turnID
	w.hasRevision = false
	w.highestRevision = -1
	w.finalRevision = -1
	w.latestPartial = ""
	w.finalText = ""
	w.partialCount = 0
	w.revisionCount = 0
	w.staleIgnoredCount = 0
	w.finalized = false
	w.canceled = false
	return nil
}

// FinalText returns the committed final caption text and true iff the window
// finalized without cancellation.
func (w *CaptionWindow) FinalText() (string, bool) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if !w.finalized || w.canceled {
		return "", false
	}
	return w.finalText, true
}

// TelemetrySummary returns a redacted summary with counts and state flags only
// (strictly zero raw caption text).
func (w *CaptionWindow) TelemetrySummary() CaptionSummary {
	w.mu.Lock()
	defer w.mu.Unlock()
	return CaptionSummary{
		SessionID:         w.sessionID,
		TurnID:            w.turnID,
		Epoch:             w.epoch,
		HighestRevision:   w.highestRevision,
		FinalRevision:     w.finalRevision,
		PartialCount:      w.partialCount,
		RevisionCount:     w.revisionCount,
		StaleIgnoredCount: w.staleIgnoredCount,
		Finalized:         w.finalized,
		Canceled:          w.canceled,
	}
}
