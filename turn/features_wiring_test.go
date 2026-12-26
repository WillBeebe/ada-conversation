package turn

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/WillBeebe/ada-conversation/capture"
	"github.com/WillBeebe/ada-conversation/features"
	"github.com/WillBeebe/ada-conversation/features/a3"
	"github.com/WillBeebe/ada-conversation/features/b3"
	"github.com/WillBeebe/ada-conversation/features/c3"
	"github.com/WillBeebe/ada-conversation/features/d3"
	"github.com/WillBeebe/ada-conversation/features/e3"
	"github.com/WillBeebe/ada-conversation/features/e4"
	"github.com/WillBeebe/ada-conversation/features/listen"
	"github.com/WillBeebe/ada-conversation/features/memory"
	"github.com/WillBeebe/ada-conversation/features/plan"
	featuresruntime "github.com/WillBeebe/ada-conversation/features/runtime"
)

func TestDefaultEngineConfigIsFrozenS0AndRejectsRetiredFeatures(t *testing.T) {
	cfg := DefaultEngineConfig()
	if cfg.Arm != capture.ArmS0 {
		t.Fatalf("DefaultEngineConfig().Arm = %q, want %q", cfg.Arm, capture.ArmS0)
	}
	if cfg.SpeculationEnabled {
		t.Fatal("DefaultEngineConfig().SpeculationEnabled must be false (S0 default)")
	}
	if !cfg.Features.IsS0Baseline() {
		t.Fatalf("DefaultEngineConfig().Features must default all-off, got %+v", cfg.Features)
	}

	// NewEngineChecked rejects deferred A3 adaptive and retired E4 learning.
	badA3 := DefaultEngineConfig()
	badA3.Features.A3Adaptive = true
	if _, err := NewEngineChecked(badA3); !errors.Is(err, features.ErrA3AdaptiveDeferred) {
		t.Fatalf("NewEngineChecked(A3Adaptive=true) = %v, want ErrA3AdaptiveDeferred", err)
	}
	// NewEngine coerces fail-closed.
	engA3 := NewEngine(badA3)
	defer engA3.Close()
	if engA3.Features().A3Adaptive {
		t.Fatal("NewEngine must coerce A3Adaptive=false fail-closed")
	}

	badE4 := DefaultEngineConfig()
	badE4.Features.E4Learning = true
	if _, err := NewEngineChecked(badE4); !errors.Is(err, features.ErrE4LearningRetired) {
		t.Fatalf("NewEngineChecked(E4Learning=true) = %v, want ErrE4LearningRetired", err)
	}
	engE4 := NewEngine(badE4)
	defer engE4.Close()
	if engE4.Features().E4Learning {
		t.Fatal("NewEngine must coerce E4Learning=false fail-closed")
	}

	// SetFeatures also rejects retired controls without mutating active switches.
	if err := engE4.SetFeatures(features.Switches{B1: true, A3Adaptive: true}); !errors.Is(err, features.ErrA3AdaptiveDeferred) {
		t.Fatalf("SetFeatures(A3Adaptive=true) = %v, want ErrA3AdaptiveDeferred", err)
	}
	if engE4.Features().B1 {
		t.Fatal("rejected SetFeatures must not partially apply B1=true")
	}
	if err := engE4.SetFeatures(features.Switches{C2: true, E4Learning: true}); !errors.Is(err, features.ErrE4LearningRetired) {
		t.Fatalf("SetFeatures(E4Learning=true) = %v, want ErrE4LearningRetired", err)
	}
	if engE4.Features().C2 {
		t.Fatal("rejected SetFeatures must not partially apply C2=true")
	}
}

func TestAllFeaturesOptInAndSingleFlagRollbackToS0(t *testing.T) {
	cfg := DefaultEngineConfig()
	cfg.F2Enabled = false
	cfg.Clock = NewVirtualClock(1_000_000)
	eng := NewEngine(cfg)
	defer eng.Close()

	sid, epoch, _ := eng.NewSession("u-feat")

	// 1. A1: quiet-speech adaptive detector vs frozen RMS fallback + rollback.
	capCfg := capture.Config{SampleRate: 16000, Arm: capture.ArmS0, Enabled: true, Consented: true, SourceMic: true, PrivateRoute: true, BackendCompatible: true}
	detS0, err := eng.NewCaptureDetector(capCfg)
	if err != nil {
		t.Fatalf("S0 NewCaptureDetector: %v", err)
	}
	if _, ok := detS0.(*listen.FrozenRMSDetector); !ok {
		t.Fatalf("S0 detector type = %T, want *listen.FrozenRMSDetector", detS0)
	}
	if err := eng.SetFeatures(features.Switches{A1: true}); err != nil {
		t.Fatalf("enable A1: %v", err)
	}
	detA1, err := eng.NewCaptureDetector(capCfg)
	if err != nil {
		t.Fatalf("A1 NewCaptureDetector: %v", err)
	}
	if _, ok := detA1.(*listen.AdaptiveTwoThresholdDetector); !ok {
		t.Fatalf("A1 detector type = %T, want *listen.AdaptiveTwoThresholdDetector", detA1)
	}
	if err := eng.RollbackFeature("A1"); err != nil {
		t.Fatalf("rollback A1: %v", err)
	}
	detAfterA1, _ := eng.NewCaptureDetector(capCfg)
	if _, ok := detAfterA1.(*listen.FrozenRMSDetector); !ok {
		t.Fatalf("post-rollback A1 detector = %T, want *listen.FrozenRMSDetector", detAfterA1)
	}

	// 2. A2: pause continuation predictor vs fixed trigger fallback + rollback.
	obs := listen.PauseObservation{
		ElapsedMS:           300,
		PitchContourDelta:   2.0,
		FadingVowelSlope:    0.5,
		IncompleteClause:    true,
		TrailingConjunction: true,
	}
	for i := 0; i < 6; i++ {
		if err := eng.TrainA2Pause(obs, true); err != nil {
			t.Fatalf("TrainA2Pause: %v", err)
		}
	}
	predS0 := eng.EvaluatePause(obs)
	if predS0.PredictorName != "fixed_trigger_400ms" {
		t.Fatalf("S0 EvaluatePause predictor = %q, want fixed_trigger_400ms", predS0.PredictorName)
	}
	if err := eng.SetFeatures(features.Switches{A2: true}); err != nil {
		t.Fatalf("enable A2: %v", err)
	}
	predA2 := eng.EvaluatePause(obs)
	if predA2.PredictorName != "acoustics_plus_transcript" {
		t.Fatalf("A2 EvaluatePause predictor = %q, want acoustics_plus_transcript", predA2.PredictorName)
	}
	_ = eng.RollbackFeature("A2")
	if predAfter := eng.EvaluatePause(obs); predAfter != predS0 {
		t.Fatalf("A2 rollback drift: got %+v want %+v", predAfter, predS0)
	}

	// 3. A3: mandatory fixed 560 ms fallback regardless of transport readiness.
	ep := eng.EndpointDecision(obs, true)
	if ep.ReleaseGateMS != a3.FixedEndpointGateMS || ep.EarlyReleased {
		t.Fatalf("A3 EndpointDecision = %+v, want locked 560 ms with EarlyReleased=false", ep)
	}

	// 4. B1: syntactic first-clause boundary splitter vs frozen legacy splitter + rollback.
	llm := NewFakeQwen(cfg.Clock)
	llm.SetResponder(func(req LLMRequest) ([]string, error) {
		return []string{"Sure, ", "check ", "room ", "3.14 ", "before ", "we ", "play ", "the ", "prelude."}, nil
	})
	cfgB1 := DefaultEngineConfig()
	cfgB1.F2Enabled = false
	cfgB1.Clock = NewVirtualClock(2_000_000)
	cfgB1.LLM = llm
	engB1 := NewEngine(cfgB1)
	defer engB1.Close()
	sidB1, _, _ := engB1.NewSession("u-b1")

	collectPhrases := func(turnID string) []string {
		var phrases []string
		_, err := engB1.Ask(context.Background(), AskRequest{
			Version:   ProtocolVersion,
			SessionID: sidB1,
			TurnID:    turnID,
			Source:    "typed",
			Text:      "Where is the rehearsal?",
		}, func(ev StreamEvent) error {
			if ev.Type == EventPhrase {
				phrases = append(phrases, ev.Text)
			}
			return nil
		})
		if err != nil {
			t.Fatalf("Ask(%s): %v", turnID, err)
		}
		return phrases
	}

	// Legacy emitter splits on '.' inside "3.14"; B1 syntactic splitter protects decimals!
	s0Phrases := collectPhrases("t-b1-s0")
	if err := engB1.SetFeatures(features.Switches{B1: true}); err != nil {
		t.Fatalf("enable B1: %v", err)
	}
	b1Phrases := collectPhrases("t-b1-on")
	if len(b1Phrases) == 0 {
		t.Fatal("B1 produced zero phrases")
	}
	for _, p := range b1Phrases {
		if strings.HasSuffix(p, "3.") {
			t.Fatalf("B1 syntactic splitter split inside decimal 3.14: %v", b1Phrases)
		}
	}
	if err := engB1.RollbackFeature("B1"); err != nil {
		t.Fatalf("rollback B1: %v", err)
	}
	rbPhrases := collectPhrases("t-b1-rb")
	if strings.Join(rbPhrases, "|") != strings.Join(s0Phrases, "|") {
		t.Fatalf("B1 rollback mismatch: got %v want S0 %v", rbPhrases, s0Phrases)
	}

	// 5. B2: dependency PlanDAG opt-in + rollback.
	if _, ok := eng.SessionPlanDAG(sid); ok {
		t.Fatal("S0 SessionPlanDAG must be disabled when B2=false")
	}
	_ = eng.SetFeatures(features.Switches{B2: true})
	dag, ok := eng.SessionPlanDAG(sid)
	if !ok || dag == nil {
		t.Fatal("B2 SessionPlanDAG must be available when B2=true")
	}
	_ = dag.AddNode(plan.Node{ID: "c-key", Kind: plan.KindConstraint, Payload: "instrument:piano", Revision: 1})
	_ = eng.RollbackFeature("B2")
	if _, ok := eng.SessionPlanDAG(sid); ok {
		t.Fatal("B2 rollback must disable SessionPlanDAG")
	}

	// 6. B3: bounded hypothesis planner vs single-job fallback + rollback.
	stratS0, _ := eng.PlanHypotheses(obs, false, true)
	if stratS0 != b3.StrategyDefer {
		t.Fatalf("S0 PlanHypotheses = %q, want Defer", stratS0)
	}
	_ = eng.SetFeatures(features.Switches{B3: true})
	stratB3, _ := eng.PlanHypotheses(obs, false, true)
	if stratB3 != b3.StrategyDualSketch {
		t.Fatalf("B3 PlanHypotheses(lateNegation=true) = %q, want DualSketch", stratB3)
	}
	_ = eng.RollbackFeature("B3")
	if stratRB, _ := eng.PlanHypotheses(obs, false, true); stratRB != b3.StrategyDefer {
		t.Fatalf("B3 rollback = %q, want Defer", stratRB)
	}

	// 7. C1 + C2 + C3 + C4: memory track activation, ACK commit, budgeted context, living glyphs & rollback.
	_ = eng.SetFeatures(features.Switches{B2: true, C1: true, C2: true, C3: true, C4: true})
	if err := eng.StageSessionFact(sid, "t-mem-1", memory.FactWriteRequest{
		QuestionKey: "instrument",
		Topic:       "music",
		Value:       "piano",
		SourceTurn:  1,
		Status:      memory.FactActive,
	}); err != nil {
		t.Fatalf("StageSessionFact: %v", err)
	}
	// Drafts MUST NOT commit C2 facts.
	if err := eng.StageSessionFact(sid, "t-mem-draft", memory.FactWriteRequest{
		QuestionKey: "instrument",
		Topic:       "music",
		Value:       "cello",
		SourceTurn:  1,
		IsDraft:     true,
	}); !errors.Is(err, memory.ErrDraftMutationForbidden) {
		t.Fatalf("draft C2 fact write err = %v, want ErrDraftMutationForbidden", err)
	}
	// Execute a final turn and ACK it so C2 commits and C3 selects budgeted context.
	tel, err := eng.Ask(context.Background(), AskRequest{
		Version:   ProtocolVersion,
		SessionID: sid,
		TurnID:    "t-mem-1",
		Source:    "typed",
		Text:      "Switch the arrangement to piano.",
	}, func(StreamEvent) error { return nil })
	if err != nil {
		t.Fatalf("Ask t-mem-1: %v", err)
	}
	if tel.C3BudgetTokens != c3.Budget256 {
		t.Fatalf("C3BudgetTokens = %d, want %d", tel.C3BudgetTokens, c3.Budget256)
	}
	if _, err := eng.Ack(AckRequest{
		Version:    ProtocolVersion,
		SessionID:  sid,
		TurnID:     "t-mem-1",
		Epoch:      epoch,
		PlaybackOK: true,
	}); err != nil {
		t.Fatalf("Ack t-mem-1: %v", err)
	}
	rec, found := eng.RecallSessionFact(sid, "instrument")
	if !found || rec.Value != "piano" {
		t.Fatalf("C2 RecallSessionFact = (%+v, %v), want piano", rec, found)
	}
	pkt, err := eng.SelectContextPacket(sid, "piano arrangement")
	if err != nil {
		t.Fatalf("C3 SelectContextPacket: %v", err)
	}
	if pkt.BudgetTokens != c3.Budget256 || pkt.Tokens > c3.Budget256 {
		t.Fatalf("C3 packet violated budget: tokens=%d budget=%d", pkt.Tokens, pkt.BudgetTokens)
	}
	frameC4, decodedC4, err := eng.EncodeDecodeSessionContextGlyphs(sid, "t-mem-1", pkt)
	if err != nil {
		t.Fatalf("C4 EncodeDecodeSessionContextGlyphs: %v", err)
	}
	if decodedC4 != pkt.Text || len(frameC4.Wire) == 0 {
		t.Fatalf("C4 round-trip mismatch: decoded len=%d want len=%d", len(decodedC4), len(pkt.Text))
	}
	// Roll back C4 -> literal fallback still round-trips cleanly.
	_ = eng.RollbackFeature("C4")
	_, decodedLit, err := eng.EncodeDecodeSessionContextGlyphs(sid, "t-mem-2", pkt)
	if err != nil || decodedLit != pkt.Text {
		t.Fatalf("C4 rollback literal fallback mismatch: err=%v", err)
	}
	// Roll back C1, C2, C3 individually.
	_ = eng.RollbackFeature("C2")
	if _, ok := eng.RecallSessionFact(sid, "instrument"); ok {
		t.Fatal("C2 rollback must disable RecallSessionFact")
	}
	_ = eng.RollbackFeature("C3")
	pktFB, err := eng.SelectContextPacket(sid, "piano arrangement")
	if err != nil || pktFB.SelectorName != c3.Last5TurnsFallback().Name() {
		t.Fatalf("C3 rollback selector = %q err=%v, want %q", pktFB.SelectorName, err, c3.Last5TurnsFallback().Name())
	}
	_ = eng.RollbackFeature("C1")
	_ = eng.RollbackFeature("B2")

	// 8. E1: speculative admission backpressure gate via Fari 5 rtpolicy + rollback.
	cfgE1 := SpeculativeEngineConfig(capture.ArmP300)
	cfgE1.F2Enabled = false
	cfgE1.Features.E1 = true
	engE1 := NewEngine(cfgE1)
	defer engE1.Close()
	sidE1, _, _ := engE1.NewSession("u-e1")
	engE1.E1Gate().SetReclamationPending(true)
	wav := MakeSyntheticWAV("e1-reclaim", 300)
	pr, err := engE1.Preview(PreviewRequest{
		Version:   ProtocolVersion,
		SessionID: sidE1,
		TurnID:    "t-e1",
		Revision:  1,
		Arm:       capture.ArmP300,
		Source:    "mic",
		WAV:       wav,
	})
	if err != nil || pr.Admitted || pr.Reason != "e1_reclamation_pending" {
		t.Fatalf("E1 Preview during reclamation = (%+v, %v), want skipped e1_reclamation_pending", pr, err)
	}
	_ = engE1.RollbackFeature("E1")
	prAfter, err := engE1.Preview(PreviewRequest{
		Version:   ProtocolVersion,
		SessionID: sidE1,
		TurnID:    "t-e1-rb",
		Revision:  1,
		Arm:       capture.ArmP300,
		Source:    "mic",
		WAV:       wav,
	})
	if err != nil || !prAfter.Admitted {
		t.Fatalf("E1 rollback should restore standard preview admission, got (%+v, %v)", prAfter, err)
	}

	// 9. E2: verified prefix/tail audio transport vs FullWAVFallback + rollback.
	if eng.AudioTransport().Mode() != featuresruntime.ModeFullWAV {
		t.Fatalf("S0 AudioTransport mode = %q, want %q", eng.AudioTransport().Mode(), featuresruntime.ModeFullWAV)
	}
	_ = eng.SetFeatures(features.Switches{E2: true})
	if eng.AudioTransport().Mode() != featuresruntime.ModeVerifiedPrefixTail {
		t.Fatalf("E2 AudioTransport mode = %q, want %q", eng.AudioTransport().Mode(), featuresruntime.ModeVerifiedPrefixTail)
	}
	_ = eng.RollbackFeature("E2")
	if eng.AudioTransport().Mode() != featuresruntime.ModeFullWAV {
		t.Fatalf("E2 rollback mode = %q, want %q", eng.AudioTransport().Mode(), featuresruntime.ModeFullWAV)
	}

	// 10. E3: priority-capped browser scheduler vs FallbackCappedScheduler + rollback.
	backend := e3.Worklet48kProfile()
	if eng.BrowserScheduler(backend).Mode() != e3.ModeFallbackCapped {
		t.Fatalf("S0 BrowserScheduler mode = %q, want %q", eng.BrowserScheduler(backend).Mode(), e3.ModeFallbackCapped)
	}
	_ = eng.SetFeatures(features.Switches{E3: true})
	if eng.BrowserScheduler(backend).Mode() != e3.ModeBoundedPriority {
		t.Fatalf("E3 BrowserScheduler mode = %q, want %q", eng.BrowserScheduler(backend).Mode(), e3.ModeBoundedPriority)
	}
	_ = eng.RollbackFeature("E3")
	if eng.BrowserScheduler(backend).Mode() != e3.ModeFallbackCapped {
		t.Fatalf("E3 rollback mode = %q, want %q", eng.BrowserScheduler(backend).Mode(), e3.ModeFallbackCapped)
	}

	// 11. E4: learning permanently disabled -> always ActionDefer via Fari 5 e4policy.
	for _, reqAct := range []e4.SpecAction{e4.ActionDefer, e4.ActionASROnly, e4.ActionPlan, e4.ActionSilentRender} {
		dec := eng.DecideAdaptiveSpeculation(e4.CausalContext{
			SessionID:    sid,
			TurnID:       "t-e4",
			Load:         e3.LoadIdle,
			EagerAllowed: true,
			EndpointSafe: true,
			PrivacySafe:  true,
		}, reqAct)
		if dec.LearningEnabled || dec.ExecutedAction != e4.ActionDefer {
			t.Fatalf("E4 DecideAdaptiveSpeculation(%q) = %+v, want LearningEnabled=false ExecutedAction=defer", reqAct, dec)
		}
	}
}

func TestMidTurnFoundationRollbackInvalidatesDraftPromotion(t *testing.T) {
	clk := NewVirtualClock(5_000_000)
	cfg := SpeculativeEngineConfig(capture.ArmP300)
	cfg.F2Enabled = false
	cfg.Clock = clk
	cfg.Features.B1 = true

	eng := NewEngine(cfg)
	defer eng.Close()

	sid, _, _ := eng.NewSession("u-rb")
	wav := MakeSyntheticWAV("midturn-rb", 320)

	pr, err := eng.Preview(PreviewRequest{
		Version:   ProtocolVersion,
		SessionID: sid,
		TurnID:    "t-rb",
		Revision:  1,
		Arm:       capture.ArmP300,
		Source:    "mic",
		WAV:       wav,
		Hint:      "tell me about piano chords",
	})
	if err != nil || !pr.Admitted {
		t.Fatalf("Preview failed: (%+v, %v)", pr, err)
	}

	// Operator rolls back B1 mid-turn BEFORE /ask arrives.
	if err := eng.RollbackFeature("B1"); err != nil {
		t.Fatalf("RollbackFeature(B1): %v", err)
	}
	rev := 1
	tel, err := eng.Ask(context.Background(), AskRequest{
		Version:   ProtocolVersion,
		SessionID: sid,
		TurnID:    "t-rb",
		Revision:  &rev,
		Arm:       capture.ArmP300,
		Source:    "mic",
		WAV:       wav,
		Hint:      "tell me about piano chords",
	}, func(StreamEvent) error { return nil })
	if err != nil {
		t.Fatalf("Ask after B1 rollback failed: %v", err)
	}
	if tel.Promoted {
		t.Fatal("stale draft captured under B1=true must NOT promote after B1 rollback to S0")
	}
	if len(tel.ActiveFeatures) != 0 {
		t.Fatalf("post-rollback ActiveFeatures = %v, want empty", tel.ActiveFeatures)
	}
}

func TestD3StrictIsolationOutsideFoundationComparison(t *testing.T) {
	runTurn := func(d3Enabled bool) ([]StreamEvent, TurnTelemetry, *Engine) {
		clk := NewVirtualClock(9_000_000)
		cfg := DefaultEngineConfig()
		cfg.F2Enabled = false
		cfg.Clock = clk
		cfg.Features.D3 = d3Enabled
		eng := NewEngine(cfg)

		sid := "sess-d3-iso"
		var events []StreamEvent
		tel, err := eng.Ask(context.Background(), AskRequest{
			Version:   ProtocolVersion,
			SessionID: sid,
			TurnID:    "t-iso",
			Source:    "typed",
			Text:      "Explain harmonic minor modulation.",
		}, func(ev StreamEvent) error {
			events = append(events, ev)
			return nil
		})
		if err != nil {
			t.Fatalf("Ask(d3=%v): %v", d3Enabled, err)
		}
		return events, tel, eng
	}

	evOff, telOff, engOff := runTurn(false)
	defer engOff.Close()
	evOn, telOn, engOn := runTurn(true)
	defer engOn.Close()

	// Foundation streams and foundation active feature vector must be 100% identical.
	if len(evOff) != len(evOn) {
		t.Fatalf("D3 perturbed foundation event count: off=%d on=%d", len(evOff), len(evOn))
	}
	for i := range evOff {
		if evOff[i].Type != evOn[i].Type || evOff[i].Text != evOn[i].Text || evOff[i].Seq != evOn[i].Seq {
			t.Fatalf("D3 perturbed foundation event[%d]: off=%+v on=%+v", i, evOff[i], evOn[i])
		}
	}
	if len(telOff.ActiveFeatures) != 0 || len(telOn.ActiveFeatures) != 0 {
		t.Fatalf("D3 must not appear in foundation ActiveFeatures: off=%v on=%v", telOff.ActiveFeatures, telOn.ActiveFeatures)
	}
	if telOff.D3IsolatedEnabled || !telOn.D3IsolatedEnabled {
		t.Fatalf("D3IsolatedEnabled mismatch: off=%v on=%v", telOff.D3IsolatedEnabled, telOn.D3IsolatedEnabled)
	}

	// Verify toggling D3 mid-turn does NOT invalidate a foundation speculative draft.
	cfgSpec := SpeculativeEngineConfig(capture.ArmP300)
	cfgSpec.F2Enabled = false
	cfgSpec.Clock = NewVirtualClock(10_000_000)
	engSpec := NewEngine(cfgSpec)
	defer engSpec.Close()
	sidSpec, _, _ := engSpec.NewSession("u-d3-spec")
	wav := MakeSyntheticWAV("d3-no-invalidate", 300)
	if pr, err := engSpec.Preview(PreviewRequest{
		Version:   ProtocolVersion,
		SessionID: sidSpec,
		TurnID:    "t-d3-spec",
		Revision:  1,
		Arm:       capture.ArmP300,
		Source:    "mic",
		WAV:       wav,
	}); err != nil || !pr.Admitted {
		t.Fatalf("Preview failed: (%+v, %v)", pr, err)
	}
	// Toggle isolated D3 ON before /ask — foundation ContextBinding must STILL match!
	if err := engSpec.SetFeatures(features.Switches{D3: true}); err != nil {
		t.Fatalf("enable D3: %v", err)
	}
	rev := 1
	telSpec, err := engSpec.Ask(context.Background(), AskRequest{
		Version:   ProtocolVersion,
		SessionID: sidSpec,
		TurnID:    "t-d3-spec",
		Revision:  &rev,
		Arm:       capture.ArmP300,
		Source:    "mic",
		WAV:       wav,
	}, func(StreamEvent) error { return nil })
	if err != nil {
		t.Fatalf("Ask after D3 toggle: %v", err)
	}
	if !telSpec.Promoted {
		t.Fatal("toggling isolated D3 must NOT invalidate a foundation speculative draft")
	}

	// Verify isolated D3 silent render lane enforces opt-in and clean rollback.
	dag := plan.NewPlanDAG(true)
	_ = dag.AddNode(plan.Node{ID: "c1", Kind: plan.KindConstraint, Payload: "instrument:piano", Revision: 1})
	_ = dag.AddNode(plan.Node{ID: "cl1", Kind: plan.KindClause, Payload: "Play the piano prelude gently.", Revision: 1})
	_ = dag.AddEdge("c1", "cl1")

	if _, err := engOff.SubmitSilentClauseDraft("t-d3-off", "s1", 1, dag, 0); !errors.Is(err, d3.ErrSilentRenderDisabled) {
		t.Fatalf("D3=false SubmitSilentClauseDraft err = %v, want ErrSilentRenderDisabled", err)
	}
	rec, err := engOn.SubmitSilentClauseDraft("t-d3-on", "s1", 1, dag, 0)
	if err != nil || !rec.Admitted {
		t.Fatalf("D3=true SubmitSilentClauseDraft = (%+v, %v), want admitted", rec, err)
	}
	out, err := engOn.FinalizeSilentClause(d3.FinalizeRequest{
		TurnID:           "t-d3-on",
		FinalPhrase:      "Play the piano prelude gently.",
		ContextDigest:    dag.ConstraintDigest(),
		Revision:         1,
		TurnIndex:        0,
		VerifyByteParity: true,
	})
	if err != nil || !out.Promoted || !out.ParityChecked {
		t.Fatalf("D3 FinalizeSilentClause = (%+v, %v), want Promoted=true ParityChecked=true", out, err)
	}
	aud := engOn.D3Audits()
	if aud.UnauthorizedAudioCount != 0 || aud.UnauthorizedTextCount != 0 || aud.LeakedPredictorUpdates != 0 {
		t.Fatalf("D3 safety violation: %+v", aud)
	}
	// Single-flag D3 rollback immediately disables silent rendering AND finalization.
	if err := engOn.RollbackFeature("D3"); err != nil {
		t.Fatalf("RollbackFeature(D3): %v", err)
	}
	if _, err := engOn.SubmitSilentClauseDraft("t-d3-after-rb", "s1", 1, dag, 1); !errors.Is(err, d3.ErrSilentRenderDisabled) {
		t.Fatalf("post-rollback D3 submit err = %v, want ErrSilentRenderDisabled", err)
	}
	if _, err := engOn.FinalizeSilentClause(d3.FinalizeRequest{
		TurnID:        "t-d3-after-rb",
		FinalPhrase:   "Play the piano prelude gently.",
		ContextDigest: dag.ConstraintDigest(),
		Revision:      1,
		TurnIndex:     1,
	}); !errors.Is(err, d3.ErrSilentRenderDisabled) {
		t.Fatalf("post-rollback D3 finalize err = %v, want ErrSilentRenderDisabled", err)
	}
}

func TestD3ConcurrentToggleRollbackSubmitFinalizeAtomicity(t *testing.T) {
	dag := plan.NewPlanDAG(true)
	_ = dag.AddNode(plan.Node{ID: "c1", Kind: plan.KindConstraint, Payload: "instrument:piano", Revision: 1})
	_ = dag.AddNode(plan.Node{ID: "cl1", Kind: plan.KindClause, Payload: "Play the piano prelude gently.", Revision: 1})
	_ = dag.AddEdge("c1", "cl1")
	digest := dag.ConstraintDigest()

	cfg := DefaultEngineConfig()
	cfg.F2Enabled = false
	cfg.Clock = NewVirtualClock(25_000_000)
	eng := NewEngine(cfg)
	defer eng.Close()

	var invariantViolations atomic.Int64
	stopCheck := make(chan struct{})
	var checkWG sync.WaitGroup
	checkWG.Add(1)
	go func() {
		defer checkWG.Done()
		for {
			select {
			case <-stopCheck:
				return
			default:
				flag, hasCtrl, closed := eng.d3StateSnapshot()
				if hasCtrl != (flag && !closed) {
					invariantViolations.Add(1)
				}
				runtime.Gosched()
			}
		}
	}()

	// Hammer SetFeatures(D3=true/false), RollbackFeature("D3"), RollbackAllFeatures,
	// SubmitSilentClauseDraft, FinalizeSilentClause, and D3Audits concurrently.
	var wg sync.WaitGroup
	const workers = 6
	wg.Add(workers)

	go func() {
		defer wg.Done()
		for i := 0; i < 60; i++ {
			_ = eng.SetFeatures(features.Switches{D3: true})
			runtime.Gosched()
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 60; i++ {
			_ = eng.RollbackFeature("D3")
			runtime.Gosched()
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 60; i++ {
			if i%2 == 0 {
				_ = eng.SetFeatures(features.Switches{B1: true, D3: false})
			} else {
				eng.RollbackAllFeatures()
			}
			runtime.Gosched()
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 40; i++ {
			tid := "t-d3-conc-" + string(rune('a'+(i%26)))
			_, err := eng.SubmitSilentClauseDraft(tid, "s-d3-conc", 1, dag, i)
			if err != nil && !errors.Is(err, d3.ErrSilentRenderDisabled) {
				t.Errorf("unexpected SubmitSilentClauseDraft err: %v", err)
			}
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 40; i++ {
			tid := "t-d3-conc-" + string(rune('a'+(i%26)))
			_, err := eng.FinalizeSilentClause(d3.FinalizeRequest{
				TurnID:        tid,
				FinalPhrase:   "Play the piano prelude gently.",
				ContextDigest: digest,
				Revision:      1,
				TurnIndex:     i,
			})
			if err != nil && !errors.Is(err, d3.ErrSilentRenderDisabled) && !errors.Is(err, d3.ErrTurnUnknown) {
				t.Errorf("unexpected FinalizeSilentClause err: %v", err)
			}
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 60; i++ {
			_ = eng.D3Audits()
			_ = eng.D3Enabled()
			runtime.Gosched()
		}
	}()

	wg.Wait()
	close(stopCheck)
	checkWG.Wait()

	if n := invariantViolations.Load(); n != 0 {
		t.Fatalf("observed %d flag/controller invariant mismatches during concurrent D3 toggles", n)
	}

	// Verify final settled state agreement.
	flag, hasCtrl, closed := eng.d3StateSnapshot()
	if closed || hasCtrl != flag || eng.D3Enabled() != flag {
		t.Fatalf("settled state mismatch: flag=%v hasCtrl=%v closed=%v D3Enabled=%v", flag, hasCtrl, closed, eng.D3Enabled())
	}

	// Explicit disable must leave both flag and controller off, and fail-close submit & finalize.
	if err := eng.RollbackFeature("D3"); err != nil {
		t.Fatalf("RollbackFeature(D3): %v", err)
	}
	flag, hasCtrl, closed = eng.d3StateSnapshot()
	if flag || hasCtrl || closed || eng.D3Enabled() {
		t.Fatalf("after RollbackFeature(D3): flag=%v hasCtrl=%v closed=%v D3Enabled=%v", flag, hasCtrl, closed, eng.D3Enabled())
	}
	if _, err := eng.SubmitSilentClauseDraft("t-disabled", "s-d3-conc", 1, dag, 1); !errors.Is(err, d3.ErrSilentRenderDisabled) {
		t.Fatalf("disabled SubmitSilentClauseDraft err = %v, want ErrSilentRenderDisabled", err)
	}
	if _, err := eng.FinalizeSilentClause(d3.FinalizeRequest{
		TurnID:        "t-disabled",
		FinalPhrase:   "Play the piano prelude gently.",
		ContextDigest: digest,
		Revision:      1,
		TurnIndex:     1,
	}); !errors.Is(err, d3.ErrSilentRenderDisabled) {
		t.Fatalf("disabled FinalizeSilentClause err = %v, want ErrSilentRenderDisabled", err)
	}

	// Explicit re-enable must cleanly recreate the controller and promote a fresh turn.
	if err := eng.SetFeatures(features.Switches{D3: true}); err != nil {
		t.Fatalf("re-enable D3: %v", err)
	}
	flag, hasCtrl, closed = eng.d3StateSnapshot()
	if !flag || !hasCtrl || closed || !eng.D3Enabled() {
		t.Fatalf("after re-enable D3: flag=%v hasCtrl=%v closed=%v D3Enabled=%v", flag, hasCtrl, closed, eng.D3Enabled())
	}
	rec, err := eng.SubmitSilentClauseDraft("t-reenabled", "s-d3-conc", 1, dag, 2)
	if err != nil || !rec.Admitted {
		t.Fatalf("re-enabled SubmitSilentClauseDraft = (%+v, %v), want admitted", rec, err)
	}
	out, err := eng.FinalizeSilentClause(d3.FinalizeRequest{
		TurnID:           "t-reenabled",
		FinalPhrase:      "Play the piano prelude gently.",
		ContextDigest:    digest,
		Revision:         1,
		TurnIndex:        2,
		VerifyByteParity: true,
	})
	if err != nil || !out.Promoted || !out.ParityChecked {
		t.Fatalf("re-enabled FinalizeSilentClause = (%+v, %v), want promoted+parity", out, err)
	}
}

func TestD3ConcurrentCloseSafeLifetimeAndDisabledFinalization(t *testing.T) {
	dag := plan.NewPlanDAG(true)
	_ = dag.AddNode(plan.Node{ID: "c1", Kind: plan.KindConstraint, Payload: "instrument:piano", Revision: 1})
	_ = dag.AddNode(plan.Node{ID: "cl1", Kind: plan.KindClause, Payload: "Play the piano prelude gently.", Revision: 1})
	_ = dag.AddEdge("c1", "cl1")
	digest := dag.ConstraintDigest()

	baseGoroutines := runtime.NumGoroutine()

	for iter := 0; iter < 15; iter++ {
		cfg := DefaultEngineConfig()
		cfg.F2Enabled = false
		cfg.Features.D3 = true
		eng := NewEngine(cfg)

		var wg sync.WaitGroup
		wg.Add(5)

		go func() {
			defer wg.Done()
			for i := 0; i < 20; i++ {
				_ = eng.SetFeatures(features.Switches{D3: i%2 == 0})
			}
		}()
		go func() {
			defer wg.Done()
			for i := 0; i < 20; i++ {
				_ = eng.RollbackFeature("D3")
			}
		}()
		go func() {
			defer wg.Done()
			for i := 0; i < 15; i++ {
				tid := "t-close-" + string(rune('a'+(i%15)))
				_, _ = eng.SubmitSilentClauseDraft(tid, "s-close", 1, dag, i)
			}
		}()
		go func() {
			defer wg.Done()
			for i := 0; i < 15; i++ {
				tid := "t-close-" + string(rune('a'+(i%15)))
				_, _ = eng.FinalizeSilentClause(d3.FinalizeRequest{
					TurnID:        tid,
					FinalPhrase:   "Play the piano prelude gently.",
					ContextDigest: digest,
					Revision:      1,
					TurnIndex:     i,
				})
			}
		}()
		go func() {
			defer wg.Done()
			time.Sleep(time.Millisecond)
			eng.Close()
			eng.Close() // idempotent concurrent/repeated Close
		}()

		wg.Wait()

		// Post-Close invariants: flag=false, hasCtrl=false, closed=true, SetFeatures fails closed,
		// and both SubmitSilentClauseDraft and FinalizeSilentClause return ErrSilentRenderDisabled.
		flag, hasCtrl, closed := eng.d3StateSnapshot()
		if flag || hasCtrl || !closed || eng.D3Enabled() {
			t.Fatalf("iter %d post-Close mismatch: flag=%v hasCtrl=%v closed=%v D3Enabled=%v", iter, flag, hasCtrl, closed, eng.D3Enabled())
		}
		if err := eng.SetFeatures(features.Switches{D3: true}); !errors.Is(err, ErrEngineClosed) {
			t.Fatalf("iter %d SetFeatures after Close = %v, want ErrEngineClosed", iter, err)
		}
		flag, hasCtrl, closed = eng.d3StateSnapshot()
		if flag || hasCtrl || !closed {
			t.Fatalf("iter %d SetFeatures after Close recreated D3: flag=%v hasCtrl=%v closed=%v", iter, flag, hasCtrl, closed)
		}
		if _, err := eng.SubmitSilentClauseDraft("t-post-close", "s-close", 1, dag, 0); !errors.Is(err, d3.ErrSilentRenderDisabled) {
			t.Fatalf("iter %d post-Close SubmitSilentClauseDraft err = %v, want ErrSilentRenderDisabled", iter, err)
		}
		if _, err := eng.FinalizeSilentClause(d3.FinalizeRequest{
			TurnID:        "t-post-close",
			FinalPhrase:   "Play the piano prelude gently.",
			ContextDigest: digest,
			Revision:      1,
			TurnIndex:     0,
		}); !errors.Is(err, d3.ErrSilentRenderDisabled) {
			t.Fatalf("iter %d post-Close FinalizeSilentClause err = %v, want ErrSilentRenderDisabled", iter, err)
		}
	}

	// Ensure no leaked D3 worker goroutines remain across all 15 close cycles.
	runtime.GC()
	time.Sleep(20 * time.Millisecond)
	if after := runtime.NumGoroutine(); after > baseGoroutines+4 {
		t.Fatalf("suspected leaked D3 worker goroutines: before=%d after=%d", baseGoroutines, after)
	}
}

func TestHealthDisclosesFeaturesAndRollbackInvariants(t *testing.T) {
	cfg := DefaultEngineConfig()
	cfg.Features.B1 = true
	cfg.Features.D3 = true
	eng := NewEngine(cfg)
	defer eng.Close()

	srv := NewServer(eng)
	rr := httptest.NewRecorder()
	srv.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/health", nil))
	if rr.Code != http.StatusOK {
		t.Fatalf("/health status = %d, want 200", rr.Code)
	}
	var hr HealthResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &hr); err != nil {
		t.Fatalf("unmarshal /health: %v", err)
	}
	if !hr.D3Isolated || hr.A3EndpointMS != 560 || hr.E4LearningEnabled {
		t.Fatalf("unexpected /health invariants: %+v", hr)
	}
	if !hr.Features.B1 || !hr.Features.D3 || hr.Features.A3Adaptive || hr.Features.E4Learning {
		t.Fatalf("unexpected /health features: %+v", hr.Features)
	}
	if len(hr.ActiveFeatures) != 1 || hr.ActiveFeatures[0] != "B1" {
		t.Fatalf("/health ActiveFeatures = %v, want [B1] (D3 excluded)", hr.ActiveFeatures)
	}
}

func TestConcurrentFeatureToggleAndTurnsRaceFree(t *testing.T) {
	cfg := DefaultEngineConfig()
	cfg.F2Enabled = false
	cfg.Clock = NewVirtualClock(15_000_000)
	eng := NewEngine(cfg)
	defer eng.Close()

	sid, _, _ := eng.NewSession("u-race")
	var wg sync.WaitGroup
	wg.Add(3)

	go func() {
		defer wg.Done()
		for i := 0; i < 20; i++ {
			_ = eng.SetFeatures(features.Switches{B1: i%2 == 0, C1: i%3 == 0, C3: i%2 == 1, E1: true})
			_ = eng.RollbackFeature("B1")
		}
		eng.RollbackAllFeatures()
	}()

	go func() {
		defer wg.Done()
		for i := 0; i < 10; i++ {
			tid := "t-race-" + string(rune('a'+i))
			_, _ = eng.Ask(context.Background(), AskRequest{
				Version:   ProtocolVersion,
				SessionID: sid,
				TurnID:    tid,
				Source:    "typed",
				Text:      "Check concurrent feature switches.",
			}, func(StreamEvent) error { return nil })
		}
	}()

	go func() {
		defer wg.Done()
		for i := 0; i < 20; i++ {
			_ = eng.EndpointDecision(listen.PauseObservation{ElapsedMS: 300}, true)
			_ = eng.DecideAdaptiveSpeculation(e4.CausalContext{EndpointSafe: true, PrivacySafe: true}, e4.ActionSilentRender)
			_ = eng.AudioTransport()
			_ = eng.BrowserScheduler(e3.Worklet48kProfile())
		}
	}()

	wg.Wait()
}

func TestModuleBoundaryZeroCatenaLabsZeroPythonZeroDeviceNames(t *testing.T) {
	for _, args := range [][]string{
		{"list", "-deps", "./..."},
		{"list", "-test", "-deps", "./..."},
	} {
		cmd := exec.Command("go", args...)
		cmd.Dir = ".."
		cmd.Env = append(os.Environ(), "GOWORK=off")
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("go %v failed: %v\n%s", args, err, out)
		}
		for _, line := range strings.Split(string(out), "\n") {
			pkg := strings.TrimSpace(line)
			low := strings.ToLower(pkg)
			if strings.Contains(low, "catena-labs") {
				t.Fatalf("ada-conversation MUST NOT import catena-labs: %s", pkg)
			}
			if low == "github.com/willbeebe/ada" || strings.HasPrefix(low, "github.com/willbeebe/ada/") {
				t.Fatalf("ada-conversation MUST NOT import ada host module: %s", pkg)
			}
			if strings.Contains(low, "github.com/willbeebe/nectere") {
				t.Fatalf("ada-conversation MUST NOT import nectere: %s", pkg)
			}
		}
	}

	bannedDevice := regexp.MustCompile(`\b(Elora|elora|Mac|macOS|Cloudtop|cloudtop|Safari|safari)\b`)
	root := ".."
	err := filepath.WalkDir(root, func(path string, d os.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() {
			if strings.HasPrefix(d.Name(), ".") {
				return filepath.SkipDir
			}
			return nil
		}
		if strings.HasSuffix(d.Name(), ".py") {
			t.Errorf("Python file forbidden in ada-conversation: %s", path)
		}
		// Skip self test file containing the regex pattern string.
		if filepath.Base(path) == "features_wiring_test.go" {
			return nil
		}
		raw, rErr := os.ReadFile(path)
		if rErr != nil {
			return rErr
		}
		if m := bannedDevice.FindString(string(raw)); m != "" {
			t.Errorf("personal device/browser reference %q found in %s", m, path)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walk module root: %v", err)
	}
}
