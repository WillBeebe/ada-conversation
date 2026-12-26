package turn

import (
	"context"
	"fmt"
	"strings"

	"github.com/WillBeebe/ada-conversation/f1"
	"github.com/WillBeebe/ada-conversation/features/c3"
	"github.com/WillBeebe/ada-conversation/features/memory"
	"github.com/WillBeebe/ada-conversation/features/plan"
)

func (e *Engine) populatePromotedPTelemetry(tel *TurnTelemetry, js DraftStats) {
	tel.PreviewQueueNS = copyTS(js.QueueNS)
	tel.PreviewASRStartNS = copyTS(js.ASRStartNS)
	tel.PreviewASREndNS = copyTS(js.ASREndNS)
	tel.PreviewFirstQwenNS = copyTS(js.FirstQwenNS)
	tel.FinalFirstQwenNS = copyTS(js.FirstQwenNS)
	tel.SlotReleaseNS = copyTS(js.SlotReleaseNS)
	tel.ASRBusyMS += float64(js.ASRRes.BusyNS) / 1e6
	tel.QwenBusyMS += float64(js.LLMRes.BusyNS) / 1e6
	tel.SlotBlockingMS += float64(js.ASRRes.SlotWaitNS+js.LLMRes.SlotWaitNS) / 1e6
	tel.BufferedEventBytes = js.PeakBufferedBytes
	tel.TokensEmitted = js.LLMRes.TokensEmitted
	tel.F1SuppressedCount = js.F1SuppressedCount
	tel.F1FallbackUsed = js.F1FallbackUsed

	if js.PromotedAtNS != nil {
		if js.FirstQwenNS != nil && *js.FirstQwenNS < *js.PromotedAtNS {
			tel.UsefulQwenLeadMS = float64(*js.PromotedAtNS-*js.FirstQwenNS) / 1e6
		} else if js.ASREndNS == nil || *js.ASREndNS > *js.PromotedAtNS {
			tel.NoProgressPromotion = true
		}
	}
}

func (e *Engine) runFinalLLM(
	ctx context.Context,
	s *sessionState,
	binding ContextBinding,
	turnID string,
	rev int,
	transcript string,
	history []Exchange,
	f1Snap f1.MemorySnapshot,
	tel *TurnTelemetry,
	sendOutward func(typ EventType, text, errMsg, code string, rev int) error,
) (string, error) {
	pctx := f1.BuildProviderContext(f1Snap)
	if binding.FoundationFeatures.C3 {
		s.mu.Lock()
		c2Facts := s.c2Facts
		b2DAG := s.b2DAG
		s.mu.Unlock()
		var dagForC3 *plan.PlanDAG
		if binding.FoundationFeatures.B2 {
			dagForC3 = b2DAG
		}
		var factsForC3 *memory.FactIndex
		if binding.FoundationFeatures.C2 {
			factsForC3 = c2Facts
		}
		c3Turns := make([]c3.ContextTurn, 0, len(history))
		for i, ex := range history {
			c3Turns = append(c3Turns, c3.ContextTurn{
				TurnID:       ex.TurnID,
				TurnIndex:    i + 1,
				SessionID:    binding.SessionID,
				Epoch:        ex.Epoch,
				UserText:     ex.UserText,
				AdaText:      ex.AssistantText,
				Acknowledged: true,
			})
		}
		sel := c3.NewSelectorBudgeted(c3.Budget256)
		pkt, selErr := sel.Select(c3.SelectionRequest{
			SessionID:        binding.SessionID,
			Epoch:            binding.Epoch,
			CurrentTurnIndex: len(history) + 1,
			Query:            transcript,
			History:          c3Turns,
			Facts:            factsForC3,
			PlanDAG:          dagForC3,
			ProviderContext:  &pctx,
		})
		if selErr == nil {
			tel.C3BudgetTokens = pkt.BudgetTokens
			tel.C3SelectedTokens = pkt.Tokens
			if strings.TrimSpace(pkt.Text) != "" {
				pctx.Summary = pkt.Text
			}
		}
	}
	if binding.FoundationFeatures.C1 {
		s.mu.Lock()
		c1Matcher := s.c1Matcher
		s.mu.Unlock()
		if c1Matcher != nil {
			ev := c1Matcher.Evaluate(transcript)
			if ev.Action == memory.ActionBlock {
				tel.C1RepeatedBlocked = true
			}
		}
	}
	guard := f1.NewStreamGuard(f1.GuardConfig{
		Enabled: binding.F1Enabled,
		Topic:   transcript,
		Session: s.f1Mem,
		Epoch:   binding.Epoch,
		TurnID:  turnID,
		IsDraft: false,
		RetryFn: func(req f1.RetryRequest) (string, error) {
			var b strings.Builder
			rRes, rErr := e.llm.Stream(ctx, LLMRequest{
				SessionID:         binding.SessionID,
				TurnID:            turnID,
				Revision:          rev,
				IsDraft:           false,
				Model:             binding.Model,
				PromptFingerprint: binding.PromptFingerprint,
				Transcript:        transcript,
				History:           history,
				ProviderContext:   pctx,
				RetryInstruction:  req.Instruction,
				MaxTokens:         e.cfg.MaxAnswerTokens,
			}, func(tok string) error {
				b.WriteString(tok)
				return nil
			})
			tel.QwenBusyMS += float64(rRes.BusyNS) / 1e6
			tel.TokensEmitted += rRes.TokensEmitted
			return b.String(), rErr
		},
	})

	clauseSplitter := newClauseEmitter(binding.FoundationFeatures.B1)
	llmRes, llmErr := e.llm.Stream(ctx, LLMRequest{
		SessionID:         binding.SessionID,
		TurnID:            turnID,
		Revision:          rev,
		IsDraft:           false,
		Model:             binding.Model,
		PromptFingerprint: binding.PromptFingerprint,
		Transcript:        transcript,
		History:           history,
		ProviderContext:   pctx,
		MaxTokens:         e.cfg.MaxAnswerTokens,
	}, func(tok string) error {
		if tel.FinalFirstQwenNS == nil {
			tel.FinalFirstQwenNS = tsPtr(e.clock.NowNS())
		}
		accepted := guard.Push(tok)
		for _, delta := range accepted {
			if err := sendOutward(EventDelta, delta, "", "", rev); err != nil {
				return err
			}
			for _, phrase := range clauseSplitter.Push(delta) {
				if err := sendOutward(EventPhrase, phrase, "", "", rev); err != nil {
					return err
				}
			}
		}
		return nil
	})

	tel.QwenBusyMS += float64(llmRes.BusyNS) / 1e6
	tel.SlotBlockingMS += float64(llmRes.SlotWaitNS) / 1e6
	tel.TokensEmitted += llmRes.TokensEmitted
	if llmRes.SlotReleasedNS > 0 {
		tel.SlotReleaseNS = tsPtr(llmRes.SlotReleasedNS)
	}
	if llmRes.CanceledAtNS != nil {
		tel.CancellationNS = copyTS(llmRes.CanceledAtNS)
	}
	if llmErr != nil {
		return "", llmErr
	}

	flushRes, flushErr := guard.Flush()
	if flushErr != nil {
		return "", flushErr
	}
	tel.F1SuppressedCount = flushRes.OpenerSuppressedCount
	tel.F1FallbackUsed = flushRes.FallbackUsed

	for _, delta := range flushRes.EmittedDeltas {
		if err := sendOutward(EventDelta, delta, "", "", rev); err != nil {
			return "", err
		}
		for _, phrase := range clauseSplitter.Push(delta) {
			if err := sendOutward(EventPhrase, phrase, "", "", rev); err != nil {
				return "", err
			}
		}
	}
	for _, tail := range clauseSplitter.FlushAll() {
		if tail != "" {
			if err := sendOutward(EventPhrase, tail, "", "", rev); err != nil {
				return "", err
			}
		}
	}
	if binding.FoundationFeatures.C1 {
		s.mu.Lock()
		c1Matcher := s.c1Matcher
		s.mu.Unlock()
		if c1Matcher != nil && strings.TrimSpace(flushRes.AcceptedText) != "" {
			c1Matcher.RecordAsked(turnID, flushRes.AcceptedText)
		}
	}
	if flushRes.Status == f1.GuardRequestRetry {
		return "", fmt.Errorf("f1 guard requested retry: no non-repetitive answer available")
	}
	return flushRes.AcceptedText, nil
}
