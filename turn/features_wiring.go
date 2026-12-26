package turn

import (
	"context"
	"fmt"
	"sync"

	"github.com/WillBeebe/ada-conversation/capture"
	"github.com/WillBeebe/ada-conversation/f1"
	"github.com/WillBeebe/ada-conversation/features"
	"github.com/WillBeebe/ada-conversation/features/a3"
	"github.com/WillBeebe/ada-conversation/features/b3"
	"github.com/WillBeebe/ada-conversation/features/c3"
	"github.com/WillBeebe/ada-conversation/features/c4"
	"github.com/WillBeebe/ada-conversation/features/d3"
	"github.com/WillBeebe/ada-conversation/features/e3"
	"github.com/WillBeebe/ada-conversation/features/e4"
	"github.com/WillBeebe/ada-conversation/features/listen"
	"github.com/WillBeebe/ada-conversation/features/memory"
	"github.com/WillBeebe/ada-conversation/features/plan"
	featuresruntime "github.com/WillBeebe/ada-conversation/features/runtime"
)

// d3Handle pairs a live D3 controller with an in-flight operation WaitGroup so
// retirement drains active submit/finalize/audit calls cleanly before Close.
//
// Lock discipline:
//   - e.featureMu guards e.features, e.closed, and e.d3Handle as a single
//     atomic invariant: (e.d3Handle != nil) == (e.features.D3 && !e.closed).
//   - borrowD3 calls h.wg.Add(1) while holding e.featureMu.RLock() so no
//     Add can race with Wait after detachD3Locked clears e.d3Handle under
//     e.featureMu.Lock().
//   - detachD3Locked increments e.d3RetireWG under e.featureMu.Lock();
//     retireD3Handle waits h.wg.Wait(), closes h.ctrl, and calls
//     e.d3RetireWG.Done() strictly outside e.featureMu.
type d3Handle struct {
	ctrl *d3.SilentRenderController
	wg   sync.WaitGroup
}

func newD3Handle() *d3Handle {
	return &d3Handle{
		ctrl: d3.NewSilentRenderController(d3.ControllerConfig{Enabled: true}),
	}
}

func (e *Engine) detachD3Locked() *d3Handle {
	retired := e.d3Handle
	if retired != nil {
		e.d3Handle = nil
		e.d3RetireWG.Add(1)
	}
	return retired
}

func (e *Engine) retireD3Handle(retired *d3Handle) {
	if retired == nil {
		return
	}
	defer e.d3RetireWG.Done()
	retired.wg.Wait()
	retired.ctrl.Close()
}

func (e *Engine) borrowD3() *d3Handle {
	e.featureMu.RLock()
	if e.closed || !e.features.D3 || e.d3Handle == nil {
		e.featureMu.RUnlock()
		return nil
	}
	h := e.d3Handle
	h.wg.Add(1)
	e.featureMu.RUnlock()
	return h
}

func (e *Engine) d3StateSnapshot() (flag bool, hasController bool, closed bool) {
	e.featureMu.RLock()
	defer e.featureMu.RUnlock()
	return e.features.D3, e.d3Handle != nil, e.closed
}

// Features returns a sanitized snapshot of all active opt-in feature switches.
func (e *Engine) Features() features.Switches {
	e.featureMu.RLock()
	defer e.featureMu.RUnlock()
	return e.features.Effective()
}

// FoundationFeatures returns the active feature switch vector with D3 stripped
// so isolated silent voice rendering never perturbs foundation comparisons.
func (e *Engine) FoundationFeatures() features.Switches {
	return e.Features().FoundationSwitches()
}

// SetFeatures validates sw (rejecting deferred A3 adaptive or retired E4
// learning attempts) and atomically updates active opt-in feature switches and
// the isolated D3 controller lifecycle in one serialized transition.
func (e *Engine) SetFeatures(sw features.Switches) error {
	if err := sw.Validate(); err != nil {
		return err
	}
	eff := sw.Effective()

	e.featureMu.Lock()
	if e.closed {
		e.featureMu.Unlock()
		return ErrEngineClosed
	}
	e.features = eff
	var retired *d3Handle
	if eff.D3 {
		if e.d3Handle == nil {
			e.d3Handle = newD3Handle()
		}
	} else {
		retired = e.detachD3Locked()
	}
	e.featureMu.Unlock()

	e.retireD3Handle(retired)
	return nil
}

// RollbackFeature disables a single feature switch by canonical ID without
// perturbing any other active switch, atomically reconciling D3 lifecycle.
func (e *Engine) RollbackFeature(id string) error {
	e.featureMu.Lock()
	next := e.features
	if err := next.Rollback(id); err != nil {
		e.featureMu.Unlock()
		return err
	}
	eff := next.Effective()
	if e.closed {
		eff.D3 = false
	}
	e.features = eff
	var retired *d3Handle
	if !eff.D3 {
		retired = e.detachD3Locked()
	}
	e.featureMu.Unlock()

	e.retireD3Handle(retired)
	return nil
}

// RollbackAllFeatures restores the frozen S0 feature baseline (all switches off)
// and drains/closes any active D3 worker.
func (e *Engine) RollbackAllFeatures() {
	e.featureMu.Lock()
	e.features.RollbackAll()
	retired := e.detachD3Locked()
	e.featureMu.Unlock()

	e.retireD3Handle(retired)
}

func (e *Engine) isClosed() bool {
	e.featureMu.RLock()
	defer e.featureMu.RUnlock()
	return e.closed
}

// Close marks the Engine closed, closes DraftRegistry to reject and cancel
// speculative previews, cancels active turns, atomically disables isolated D3
// rendering, and waits for all active and retiring D3 worker goroutines to exit
// cleanly. Safe to call repeatedly.
func (e *Engine) Close() {
	e.featureMu.Lock()
	e.closed = true
	e.features.D3 = false
	retired := e.detachD3Locked()
	e.featureMu.Unlock()

	var nowNS int64
	if e.clock != nil {
		nowNS = e.clock.NowNS()
	}

	if e.registry != nil {
		e.registry.Close()
	}

	e.mu.Lock()
	sessions := make([]*sessionState, 0, len(e.sessions))
	for _, s := range e.sessions {
		sessions = append(sessions, s)
	}
	e.mu.Unlock()

	var cancels []context.CancelFunc
	var promoted []*DraftJob
	for _, s := range sessions {
		s.mu.Lock()
		s.closed = true
		if s.activeFinalCancel != nil {
			cancels = append(cancels, s.activeFinalCancel)
			s.activeFinalCancel = nil
		}
		if s.activePromotedJob != nil {
			promoted = append(promoted, s.activePromotedJob)
			s.activePromotedJob = nil
		}
		s.activeFinalTurn = ""
		s.generation++
		s.mu.Unlock()
	}
	for _, fn := range cancels {
		fn()
	}
	for _, job := range promoted {
		job.CancelPromoted(nowNS, ErrEngineClosed)
	}

	e.retireD3Handle(retired)
	e.d3RetireWG.Wait()
}

// NewCaptureDetector returns the A1 adaptive dual-threshold detector when
// Features.A1 is enabled, or the frozen RMS capture detector fallback otherwise.
func (e *Engine) NewCaptureDetector(cfg capture.Config) (listen.FrameDetector, error) {
	if e.FoundationFeatures().A1 {
		return listen.NewAdaptiveTwoThresholdDetector(listen.AdaptiveConfig{
			Base:    cfg,
			Enabled: true,
			Params:  listen.DefaultAdaptiveParams(),
		})
	}
	return listen.NewFrozenRMSDetector(cfg)
}

// TrainA2Pause updates the online A2 continuation predictor weights with one
// labeled pause observation (concurrency-safe).
func (e *Engine) TrainA2Pause(obs listen.PauseObservation, willContinue bool) error {
	e.featureMu.Lock()
	defer e.featureMu.Unlock()
	return e.a2Predictor.TrainOnline(obs, willContinue)
}

// EvaluatePause returns the A2 continuation prediction when Features.A2 is
// enabled, or the fixed silence-trigger fallback otherwise.
func (e *Engine) EvaluatePause(obs listen.PauseObservation) listen.PausePrediction {
	e.featureMu.RLock()
	a2On := e.features.Effective().A2
	if a2On {
		pred := e.a2Predictor.Predict(obs)
		e.featureMu.RUnlock()
		return pred
	}
	e.featureMu.RUnlock()
	fb := listen.NewFixedTriggerFallback(listen.A2DefaultFallbackTriggerMS)
	return fb.Predict(obs)
}

// EndpointDecision enforces the mandatory A3 fixed 560 ms endpoint contract
// (adaptive early-release retest remains deferred and cannot be reopened).
func (e *Engine) EndpointDecision(obs listen.PauseObservation, transportReady bool) a3.EndpointDecision {
	return e.a3Fixed.Decide(obs, transportReady)
}

// SessionPlanDAG returns the session's B2 PlanDAG when Features.B2 is enabled,
// or nil when B2 is off.
func (e *Engine) SessionPlanDAG(sessionID string) (*plan.PlanDAG, bool) {
	if !e.FoundationFeatures().B2 {
		return nil, false
	}
	s, ok := e.getOrCreateSession("", sessionID)
	if !ok {
		return nil, false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b2DAG, true
}

// PlanHypotheses selects a B3 speculation strategy when Features.B3 is enabled,
// or falls back to b3.SingleJobFallback when B3 is off.
func (e *Engine) PlanHypotheses(obs listen.PauseObservation, slotBusy, lateNegationRisk bool) (b3.Strategy, listen.PausePrediction) {
	e.featureMu.RLock()
	b3On := e.features.Effective().B3
	if b3On {
		strat, pred := e.b3Planner.SelectStrategy(obs, slotBusy, lateNegationRisk)
		e.featureMu.RUnlock()
		return strat, pred
	}
	e.featureMu.RUnlock()
	fb := b3.SingleJobFallback()
	return fb.SelectStrategy(obs, slotBusy, lateNegationRisk)
}

// EvaluateQuestionRepeat evaluates C1 semantic repeat gating for sessionID
// when Features.C1 is enabled, or returns F1-only fallback semantics when off.
func (e *Engine) EvaluateQuestionRepeat(sessionID, utterance string) memory.IntentMatchEvaluation {
	if !e.FoundationFeatures().C1 {
		fb := memory.NewIntentMatcher(sessionID, memory.FallbackMatcherConfig())
		return fb.Evaluate(utterance)
	}
	s, ok := e.getOrCreateSession("", sessionID)
	if !ok {
		fb := memory.NewIntentMatcher(sessionID, memory.FallbackMatcherConfig())
		return fb.Evaluate(utterance)
	}
	s.mu.Lock()
	matcher := s.c1Matcher
	s.mu.Unlock()
	return matcher.Evaluate(utterance)
}

// StageSessionFact stages a C2 fact update for an active final turn when
// Features.C2 is enabled (rejected when C2 is off or IsDraft is true).
func (e *Engine) StageSessionFact(sessionID, turnID string, req memory.FactWriteRequest) error {
	if !e.FoundationFeatures().C2 {
		return nil
	}
	s, ok := e.getOrCreateSession("", sessionID)
	if !ok {
		return ErrEngineClosed
	}
	s.mu.Lock()
	epoch := s.f1Mem.Epoch()
	facts := s.c2Facts
	s.mu.Unlock()
	return facts.StageTurnFact(sessionID, epoch, turnID, req)
}

// RecallSessionFact queries the session's C2 FactIndex when Features.C2 is enabled.
func (e *Engine) RecallSessionFact(sessionID, questionKey string) (memory.FactRecord, bool) {
	if !e.FoundationFeatures().C2 {
		return memory.FactRecord{}, false
	}
	s, ok := e.getSession(sessionID)
	if !ok {
		return memory.FactRecord{}, false
	}
	s.mu.Lock()
	facts := s.c2Facts
	s.mu.Unlock()
	return facts.Recall(questionKey)
}

// SelectContextPacket selects a bounded C3 ContextPacket for sessionID when
// Features.C3 is enabled, or uses c3.Last5TurnsFallback when C3 is off.
func (e *Engine) SelectContextPacket(sessionID, query string) (c3.ContextPacket, error) {
	s, ok := e.getOrCreateSession("", sessionID)
	if !ok {
		return c3.ContextPacket{}, ErrEngineClosed
	}
	s.mu.Lock()
	epoch := s.f1Mem.Epoch()
	f1Snap := s.f1Mem.Snapshot()
	histCopy := make([]Exchange, len(s.history))
	copy(histCopy, s.history)
	c2Facts := s.c2Facts
	b2DAG := s.b2DAG
	s.mu.Unlock()

	foundationSw := e.FoundationFeatures()
	pctx := f1.BuildProviderContext(f1Snap)
	c3Turns := make([]c3.ContextTurn, 0, len(histCopy))
	for i, ex := range histCopy {
		c3Turns = append(c3Turns, c3.ContextTurn{
			TurnID:       ex.TurnID,
			TurnIndex:    i + 1,
			SessionID:    sessionID,
			Epoch:        ex.Epoch,
			UserText:     ex.UserText,
			AdaText:      ex.AssistantText,
			Acknowledged: true,
		})
	}
	req := c3.SelectionRequest{
		SessionID:        sessionID,
		Epoch:            epoch,
		CurrentTurnIndex: len(c3Turns) + 1,
		Query:            query,
		History:          c3Turns,
		ProviderContext:  &pctx,
	}
	if foundationSw.C2 {
		req.Facts = c2Facts
	}
	if foundationSw.B2 {
		req.PlanDAG = b2DAG
	}
	if foundationSw.C3 {
		return c3.NewSelectorBudgeted(c3.Budget256).Select(req)
	}
	return c3.Last5TurnsFallback().Select(req)
}

// EncodeDecodeSessionContextGlyphs encodes and decodes a C3 ContextPacket over
// a revision-scoped private channel using C4 living glyphs when Features.C4 is
// enabled, or literal escape framing when C4 is off.
func (e *Engine) EncodeDecodeSessionContextGlyphs(sessionID, turnID string, pkt c3.ContextPacket) (c4.EncodedFrame, string, error) {
	s, ok := e.getOrCreateSession("", sessionID)
	if !ok {
		return c4.EncodedFrame{}, "", ErrEngineClosed
	}
	s.mu.Lock()
	epoch := s.f1Mem.Epoch()
	enc := s.c4Encoder
	dec := s.c4Decoder
	s.mu.Unlock()

	sc := d3.NewSideChannelEpoch(turnID, sessionID, epoch, 1, true, true)
	if !e.FoundationFeatures().C4 {
		litEnc := c4.NewLiteralFallbackEncoder()
		litDec := c4.NewSideChannelDecoder(c4.LiteralFallbackConfig())
		frame, err := litEnc.EncodeContextPacket(pkt, sc, turnID)
		if err != nil {
			return frame, "", err
		}
		text, _, err := litDec.DecodeFrame(frame.Wire, sc)
		return frame, text, err
	}
	frame, err := enc.EncodeContextPacket(pkt, sc, turnID)
	if err != nil {
		return frame, "", err
	}
	text, _, err := dec.DecodeFrame(frame.Wire, sc)
	return frame, text, err
}

// D3Enabled reports whether the isolated D3 silent voice render lane is active.
// D3 is strictly isolated outside foundation comparison.
func (e *Engine) D3Enabled() bool {
	e.featureMu.RLock()
	defer e.featureMu.RUnlock()
	return !e.closed && e.features.D3 && e.d3Handle != nil
}

// SubmitSilentClauseDraft submits a tentative first clause to the strictly
// isolated D3 silent speculative RAM voice worker. Returns d3.ErrSilentRenderDisabled
// whenever Features.D3 is off or the Engine is closed. Never invoked by foundation
// /preview or /ask paths.
func (e *Engine) SubmitSilentClauseDraft(turnID, sessionID string, revision int, dag *plan.PlanDAG, turnIdx int) (d3.SilentDraftReceipt, error) {
	h := e.borrowD3()
	if h == nil {
		return d3.SilentDraftReceipt{
			TurnID:         turnID,
			Revision:       revision,
			Admitted:       false,
			RejectedReason: "silent_render_disabled",
		}, d3.ErrSilentRenderDisabled
	}
	defer h.wg.Done()
	h.ctrl.BeginTurn(turnID, sessionID, revision, true)
	return h.ctrl.SubmitFromDAG(turnID, dag, revision, turnIdx)
}

// FinalizeSilentClause runs strict 6-invariant promotion or clean fallback on
// the strictly isolated D3 voice lane. Returns d3.ErrSilentRenderDisabled
// whenever Features.D3 is off or the Engine is closed.
func (e *Engine) FinalizeSilentClause(req d3.FinalizeRequest) (d3.FinalizeOutcome, error) {
	h := e.borrowD3()
	if h == nil {
		return d3.FinalizeOutcome{}, fmt.Errorf("%w: isolated D3 lane is disabled", d3.ErrSilentRenderDisabled)
	}
	defer h.wg.Done()
	return h.ctrl.FinalizeAndSpeak(req)
}

// D3Audits returns the isolated D3 controller safety audit counts, or zero counts
// when the isolated D3 lane is disabled or closed.
func (e *Engine) D3Audits() d3.ControllerAudits {
	h := e.borrowD3()
	if h == nil {
		return d3.ControllerAudits{}
	}
	defer h.wg.Done()
	return h.ctrl.Audits()
}

// E1Gate returns the engine's E1 speculative admission and backpressure gate.
func (e *Engine) E1Gate() *featuresruntime.E1AdmissionGate {
	return e.e1Gate
}

// AudioTransport returns E2 verified prefix/tail audio transport when
// Features.E2 is enabled, or canonical FullWAVFallback otherwise.
func (e *Engine) AudioTransport() featuresruntime.AudioTransport {
	if e.FoundationFeatures().E2 {
		return featuresruntime.NewAudioTransport(featuresruntime.ModeVerifiedPrefixTail)
	}
	return featuresruntime.FullWAVFallback()
}

// BrowserScheduler returns the E3 priority-capped browser deadline scheduler
// when Features.E3 is enabled, or FallbackCappedScheduler otherwise.
func (e *Engine) BrowserScheduler(backend e3.AudioBackendProfile) e3.BrowserScheduler {
	if e.FoundationFeatures().E3 {
		return e3.NewBrowserScheduler(e3.ModeBoundedPriority, backend, e3.DefaultLaneCaps())
	}
	return e3.FallbackCappedScheduler(backend)
}

// DecideAdaptiveSpeculation enforces the retired E4 learning-off policy via
// Fari 5 e4policy (learning_enabled=false -> fail-closed ActionDefer).
func (e *Engine) DecideAdaptiveSpeculation(ctx e4.CausalContext, requested e4.SpecAction) e4.LearningOffDecision {
	return e.e4Guard.Decide(ctx, requested)
}
