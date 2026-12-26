package turn

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/WillBeebe/ada-conversation/capture"
	"github.com/WillBeebe/ada-conversation/f1"
	"github.com/WillBeebe/ada-conversation/f2"
	"github.com/WillBeebe/ada-conversation/features"
)

func TestContractReplay_FrozenContractAndRetiredGuards(t *testing.T) {
	c := FrozenContract()
	if c.ContractVersion != ContractVersion || c.ProtocolVersion != ProtocolVersion {
		t.Fatalf("unexpected contract versions: %+v", c)
	}
	if c.DefaultBaselineArm != capture.ArmS0 || c.DefaultSpeculationEnabled || !c.DefaultFeaturesAllOff {
		t.Fatalf("frozen default baseline must be S0 with speculation & features off: %+v", c)
	}
	if c.A3EndpointMS != features.FixedA3EndpointMS || !c.A3AdaptiveLockedOff || !c.E4LearningLockedOff {
		t.Fatalf("retired A3/E4 locks violated: %+v", c)
	}
	if c.CaptureFrameMS != 20 || c.CaptureSampleRate != 16000 || c.CaptureEndpointGateMS != 550 {
		t.Fatalf("capture bounds drifted: %+v", c)
	}
	if c.MaxSessionHistory != 5 || c.MaxActiveDrafts != 1 || c.MaxBacklog != 0 ||
		c.MaxAttemptsPerTurn != 2 || c.MaxBufferedBytes != 65536 || c.MaxAnswerTokens != 128 || c.MaxFences != 4096 {
		t.Fatalf("session/draft bounds drifted: %+v", c)
	}
	wantDigests := map[string]string{
		"capture": capture.PolicySourceSHA256(),
		"f1":      f1.PolicySourceSHA256(),
		"f2":      f2.PolicySourceSHA256(),
		"turn":    PolicySourceSHA256(),
	}
	for k, want := range wantDigests {
		if want == "" || c.PolicySourceDigests[k] != want {
			t.Fatalf("policy digest %q = %q, want %q", k, c.PolicySourceDigests[k], want)
		}
	}

	// Retired feature guards remain closed on checked construction.
	cfgA3 := DefaultEngineConfig()
	cfgA3.Features.A3Adaptive = true
	if _, err := NewEngineChecked(cfgA3); !errors.Is(err, features.ErrA3AdaptiveDeferred) {
		t.Fatalf("A3Adaptive expected ErrA3AdaptiveDeferred, got %v", err)
	}
	cfgE4 := DefaultEngineConfig()
	cfgE4.Features.E4Learning = true
	if _, err := NewEngineChecked(cfgE4); !errors.Is(err, features.ErrE4LearningRetired) {
		t.Fatalf("E4Learning expected ErrE4LearningRetired, got %v", err)
	}
}

func TestContractReplay_SilenceEmptyTranscriptNoLLMNoDegradation(t *testing.T) {
	clk := NewVirtualClock(1_000_000)
	asr := NewFakeWhisper(clk)
	llm := NewFakeQwen(clk)

	// Pure canonical 16 kHz mono PCM16 silence WAV (320 ms zeros).
	silenceWAV, err := capture.EncodeWAVPCM16(make([]float32, capture.CanonicalSampleRate*320/1000), capture.CanonicalSampleRate)
	if err != nil {
		t.Fatalf("EncodeWAVPCM16: %v", err)
	}
	asr.RegisterWAV(silenceWAV, "   ")

	cfg := SpeculativeEngineConfig(capture.ArmP300)
	cfg.Clock = clk
	cfg.ASR = asr
	cfg.LLM = llm
	cfg.F2Enabled = false
	eng, err := NewEngineChecked(cfg)
	if err != nil {
		t.Fatalf("NewEngineChecked: %v", err)
	}
	defer eng.Close()

	sid, _, _ := eng.NewSession("user-silence")

	// Five consecutive silent previews must NOT trigger SpeculationDegraded.
	for i := 0; i < 5; i++ {
		tid := "silent-prev-" + string(rune('a'+i))
		resp, pErr := eng.Preview(PreviewRequest{
			Version:   ProtocolVersion,
			SessionID: sid,
			TurnID:    tid,
			Revision:  0,
			Arm:       capture.ArmP300,
			Source:    "mic",
			WAV:       silenceWAV,
		})
		if pErr != nil || !resp.Admitted {
			t.Fatalf("silent preview %d: resp=%+v err=%v", i, resp, pErr)
		}
		if !eng.Registry().WaitIdle(2 * time.Second) {
			t.Fatalf("silent draft %d did not exit", i)
		}
	}
	info, ok := eng.SessionInfo(sid)
	if !ok || info.SpeculationDegraded {
		t.Fatalf("silence must not degrade speculation: %+v", info)
	}

	// Direct final /ask with silent WAV must fail with ErrEmptyTranscript, call LLM 0 times, and leave history empty.
	sink := NewRendererSink(sid, "silent-final", nil)
	tel, askErr := eng.AskToSink(context.Background(), AskRequest{
		Version:   ProtocolVersion,
		SessionID: sid,
		TurnID:    "silent-final",
		Source:    "mic",
		WAV:       silenceWAV,
	}, sink)
	if !errors.Is(askErr, ErrEmptyTranscript) {
		t.Fatalf("expected ErrEmptyTranscript, got %v", askErr)
	}
	if tel.Disposition != "no_speech" || tel.ErrorCode != "empty_transcript" {
		t.Fatalf("unexpected silence telemetry: disposition=%q code=%q", tel.Disposition, tel.ErrorCode)
	}
	if llm.Stats().TotalCalls != 0 {
		t.Fatalf("expected 0 LLM calls on empty silence transcript, got %d", llm.Stats().TotalCalls)
	}
	if len(eng.History(sid)) != 0 || eng.HasPending(sid, "silent-final") {
		t.Fatalf("silence turn must not mutate history or pending state")
	}
	if err := AuditTurnTelemetry(tel); err != nil {
		t.Fatalf("silence telemetry redaction failed: %v", err)
	}
}

func TestContractReplay_InterruptedRequestsAndEngineClose(t *testing.T) {
	t.Run("mid_stream_context_cancel_and_sink_stop", func(t *testing.T) {
		clk := NewVirtualClock(1_000_000)
		asr := NewFakeWhisper(clk)
		llm := NewFakeQwen(clk)

		wav := MakeSyntheticWAV("Give me a two-sentence explanation of why leaves change color.", 240)
		cfg := DefaultEngineConfig()
		cfg.Clock = clk
		cfg.ASR = asr
		cfg.LLM = llm
		cfg.F2Enabled = false
		eng, err := NewEngineChecked(cfg)
		if err != nil {
			t.Fatalf("NewEngineChecked: %v", err)
		}
		defer eng.Close()

		sid, epoch, _ := eng.NewSession("user-cancel")
		turnCtx, cancel := context.WithCancel(context.Background())
		sink := NewRendererSink(sid, "turn-interrupt", nil)

		var deltas int
		sink.SetOnEvent(func(ev StreamEvent) {
			if ev.Type == EventDelta {
				deltas++
				if deltas == 2 {
					sink.Stop()
					cancel()
				}
			}
		})

		tel, askErr := eng.AskToSink(turnCtx, AskRequest{
			Version:   ProtocolVersion,
			SessionID: sid,
			TurnID:    "turn-interrupt",
			Source:    "mic",
			WAV:       wav,
		}, sink)
		if !errors.Is(askErr, context.Canceled) {
			t.Fatalf("expected context.Canceled, got %v", askErr)
		}
		if tel.Disposition != "stopped" || tel.CancellationNS == nil {
			t.Fatalf("expected stopped disposition with CancellationNS, got %+v", tel)
		}
		if eng.HasPending(sid, "turn-interrupt") || len(eng.History(sid)) != 0 {
			t.Fatal("interrupted turn must not leave pending or committed history")
		}
		if _, ackErr := eng.Ack(AckRequest{
			Version:    ProtocolVersion,
			SessionID:  sid,
			TurnID:     "turn-interrupt",
			Epoch:      epoch,
			PlaybackOK: true,
		}); !errors.Is(ackErr, ErrTurnStopped) && !errors.Is(ackErr, ErrAckRejected) {
			t.Fatalf("ack after interrupted turn must fail, got %v", ackErr)
		}
	})

	t.Run("engine_close_cancels_inflight_and_rejects_new_requests", func(t *testing.T) {
		clk := NewManualVirtualClock(1_000_000)
		asr := NewFakeWhisper(clk)
		llm := NewFakeQwen(clk)
		asr.SetLatencyNS(0)
		llm.SetTimings(500_000_000, 10_000_000, 0)

		started := make(chan struct{}, 1)
		llm.SetHooks(func(LLMRequest) {
			select {
			case started <- struct{}{}:
			default:
			}
		}, nil, nil)

		wav := MakeSyntheticWAV("What is your name?", 240)
		cfg := SpeculativeEngineConfig(capture.ArmP300)
		cfg.Clock = clk
		cfg.ASR = asr
		cfg.LLM = llm
		cfg.F2Enabled = false
		eng, err := NewEngineChecked(cfg)
		if err != nil {
			t.Fatalf("NewEngineChecked: %v", err)
		}

		sid, _, _ := eng.NewSession("user-close")
		sink := NewRendererSink(sid, "turn-inflight", nil)
		done := make(chan error, 1)
		go func() {
			_, askErr := eng.AskToSink(context.Background(), AskRequest{
				Version:   ProtocolVersion,
				SessionID: sid,
				TurnID:    "turn-inflight",
				Source:    "mic",
				WAV:       wav,
			}, sink)
			done <- askErr
		}()

		select {
		case <-started:
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for in-flight LLM start")
		}

		eng.Close()
		eng.Close() // idempotent

		select {
		case askErr := <-done:
			if !errors.Is(askErr, context.Canceled) {
				t.Fatalf("in-flight Ask after Engine.Close = %v, want context.Canceled", askErr)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("in-flight Ask did not unblock on Engine.Close")
		}

		if !eng.Registry().WaitIdle(2*time.Second) || eng.Registry().CurrentMemoryBytes() != 0 {
			t.Fatalf("registry not idle/drained after Close: active=%d mem=%d", eng.Registry().ActiveDraftCount(), eng.Registry().CurrentMemoryBytes())
		}

		// Subsequent direct and HTTP Preview/Ask fail closed with ErrEngineClosed / 503.
		if _, pErr := eng.Preview(PreviewRequest{
			Version:   ProtocolVersion,
			SessionID: sid,
			TurnID:    "turn-after-close",
			Revision:  0,
			Arm:       capture.ArmP300,
			Source:    "mic",
			WAV:       wav,
		}); !errors.Is(pErr, ErrEngineClosed) {
			t.Fatalf("Preview after Close = %v, want ErrEngineClosed", pErr)
		}
		if tel, aErr := eng.AskToSink(context.Background(), AskRequest{
			Version:   ProtocolVersion,
			SessionID: sid,
			TurnID:    "turn-after-close",
			Source:    "typed",
			Text:      "hello",
		}, NewRendererSink(sid, "turn-after-close", nil)); !errors.Is(aErr, ErrEngineClosed) || tel.ErrorCode != "engine_closed" {
			t.Fatalf("Ask after Close = tel=%+v err=%v, want ErrEngineClosed", tel, aErr)
		}

		srv := NewServer(eng)
		askPayload, _ := json.Marshal(map[string]any{
			"version": ProtocolVersion,
			"session": sid,
			"id":      "turn-http-closed",
			"source":  "typed",
			"text":    "hello",
		})
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, "/ask", bytes.NewReader(askPayload))
		req.Header.Set("Content-Type", "application/json")
		srv.ServeHTTP(rec, req)
		if rec.Code != http.StatusServiceUnavailable {
			t.Fatalf("HTTP /ask after Close status=%d, want 503; body=%s", rec.Code, rec.Body.String())
		}
	})
}

func TestContractReplay_PartialCaptionsAndRevisions(t *testing.T) {
	win, err := NewCaptionWindow("sess-cap-1", "turn-cap-1", 1)
	if err != nil {
		t.Fatalf("NewCaptionWindow: %v", err)
	}

	// 1. Initial partial caption rev 1: never commits.
	d1, err := win.Observe(CaptionUpdate{Epoch: 1, Revision: 1, Text: "hold build", Partial: true})
	if err != nil || !d1.Accepted || d1.CommittedFinal || d1.Revised || d1.Revision != 1 {
		t.Fatalf("partial rev 1 unexpected: %+v err=%v", d1, err)
	}
	if _, ok := win.FinalText(); ok {
		t.Fatal("partial caption must never populate FinalText")
	}

	// 2. Revised partial caption rev 2 supersedes rev 1.
	d2, err := win.Observe(CaptionUpdate{Epoch: 1, Revision: 2, Text: "hold auth tests", Partial: true})
	if err != nil || !d2.Accepted || d2.CommittedFinal || !d2.Revised || d2.Revision != 2 {
		t.Fatalf("revised partial rev 2 unexpected: %+v err=%v", d2, err)
	}

	// 3. Out-of-order stale partial rev 1 ignored cleanly.
	dStale, err := win.Observe(CaptionUpdate{Epoch: 1, Revision: 1, Text: "hold build", Partial: true})
	if err != nil || dStale.Accepted || !dStale.Stale || dStale.CommittedFinal {
		t.Fatalf("stale partial rev 1 unexpected: %+v err=%v", dStale, err)
	}

	// 4. Stale final rev 1 rejected with ErrStaleRevision.
	if _, err := win.Observe(CaptionUpdate{Epoch: 1, Revision: 1, Text: "hold build", Partial: false}); !errors.Is(err, ErrStaleRevision) {
		t.Fatalf("stale final rev 1 = %v, want ErrStaleRevision", err)
	}

	// 5. Blank final rejected with ErrEmptyTranscript without sealing window.
	if _, err := win.Observe(CaptionUpdate{Epoch: 1, Revision: 2, Text: "   ", Partial: false}); !errors.Is(err, ErrEmptyTranscript) {
		t.Fatalf("empty final = %v, want ErrEmptyTranscript", err)
	}

	// 6. Stale epoch rejected with ErrStaleEpoch (including zero-epoch window with non-zero update).
	if _, err := win.Observe(CaptionUpdate{Epoch: 99, Revision: 2, Text: "hold auth tests", Partial: false}); !errors.Is(err, ErrStaleEpoch) {
		t.Fatalf("stale epoch = %v, want ErrStaleEpoch", err)
	}
	winZero, err := NewCaptionWindow("sess-cap-zero", "turn-cap-zero", 0)
	if err != nil {
		t.Fatalf("NewCaptionWindow(epoch=0): %v", err)
	}
	if _, err := winZero.Observe(CaptionUpdate{Epoch: 1, Revision: 0, Text: "unexpected epoch", Partial: false}); !errors.Is(err, ErrStaleEpoch) {
		t.Fatalf("zero-epoch window with u.Epoch=1 = %v, want ErrStaleEpoch", err)
	}

	// 7. Invalid UTF-8 / NUL / oversize rejected with ErrInvalidRequest.
	for _, bad := range []CaptionUpdate{
		{Epoch: 1, Revision: -1, Text: "x", Partial: true},
		{Epoch: 1, Revision: 2, Text: "bad\x00nul", Partial: true},
		{Epoch: 1, Revision: 2, Text: string([]byte{0xff, 0xfe}), Partial: true},
		{Epoch: 1, Revision: 2, Text: strings.Repeat("a", MaxCaptionBytes+1), Partial: true},
	} {
		if _, err := win.Observe(bad); !errors.Is(err, ErrInvalidRequest) {
			t.Fatalf("bad caption %+v = %v, want ErrInvalidRequest", bad, err)
		}
	}

	// 8. Final caption rev 3 commits exactly once.
	const secretCaption = "CANARY_CAPTION_TEXT_3391 hold auth tests"
	dFin, err := win.Observe(CaptionUpdate{Epoch: 1, Revision: 3, Text: secretCaption, Partial: false})
	if err != nil || !dFin.Accepted || !dFin.CommittedFinal || !dFin.Revised || dFin.Text != secretCaption {
		t.Fatalf("final rev 3 unexpected: %+v err=%v", dFin, err)
	}
	gotFin, ok := win.FinalText()
	if !ok || gotFin != secretCaption {
		t.Fatalf("FinalText() = (%q, %v), want (%q, true)", gotFin, ok, secretCaption)
	}

	// 9. Duplicate final rejected; late partial ignored as stale.
	if _, err := win.Observe(CaptionUpdate{Epoch: 1, Revision: 3, Text: secretCaption, Partial: false}); !errors.Is(err, ErrDuplicateFinal) {
		t.Fatalf("duplicate final = %v, want ErrDuplicateFinal", err)
	}
	dLate, err := win.Observe(CaptionUpdate{Epoch: 1, Revision: 4, Text: "late partial", Partial: true})
	if err != nil || dLate.Accepted || !dLate.Stale || dLate.CommittedFinal {
		t.Fatalf("late partial after final unexpected: %+v err=%v", dLate, err)
	}

	// 10. Redacted telemetry summary contains zero raw caption text.
	sum := win.TelemetrySummary()
	sumJSON, _ := json.Marshal(sum)
	if strings.Contains(string(sumJSON), "CANARY_CAPTION_TEXT_3391") || strings.Contains(string(sumJSON), "hold auth") {
		t.Fatalf("CaptionSummary leaked raw caption text: %s", sumJSON)
	}
	if !sum.Finalized || sum.Canceled || sum.FinalRevision != 3 || sum.PartialCount != 2 || sum.StaleIgnoredCount < 2 {
		t.Fatalf("unexpected CaptionSummary counts: %+v", sum)
	}

	// 11. Reset to epoch 2, observe partial, then Cancel -> zero commits possible.
	if err := win.Reset(2, "turn-cap-2"); err != nil {
		t.Fatalf("Reset: %v", err)
	}
	if _, err := win.Observe(CaptionUpdate{Epoch: 2, Revision: 0, Text: "cancel me", Partial: true}); err != nil {
		t.Fatalf("partial before cancel: %v", err)
	}
	win.Cancel()
	if _, err := win.Observe(CaptionUpdate{Epoch: 2, Revision: 1, Text: "after cancel", Partial: false}); !errors.Is(err, ErrTurnStopped) {
		t.Fatalf("final after Cancel = %v, want ErrTurnStopped", err)
	}
	if _, ok := win.FinalText(); ok {
		t.Fatal("canceled CaptionWindow must not expose FinalText")
	}
}

func TestContractReplay_ConcurrentAndHTTPDuplicateFinals(t *testing.T) {
	clk := NewVirtualClock(1_000_000)
	asr := NewFakeWhisper(clk)
	llm := NewFakeQwen(clk)
	wav := MakeSyntheticWAV("How many days are in a leap year?", 240)

	cfg := DefaultEngineConfig()
	cfg.Clock = clk
	cfg.ASR = asr
	cfg.LLM = llm
	cfg.F2Enabled = false
	eng, err := NewEngineChecked(cfg)
	if err != nil {
		t.Fatalf("NewEngineChecked: %v", err)
	}
	defer eng.Close()

	sid, epoch, _ := eng.NewSession("user-dup")

	const racers = 8
	var wg sync.WaitGroup
	var winners, duplicates atomic.Int32
	for i := 0; i < racers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sink := NewRendererSink(sid, "turn-race-dup", nil)
			tel, askErr := eng.AskToSink(context.Background(), AskRequest{
				Version:   ProtocolVersion,
				SessionID: sid,
				TurnID:    "turn-race-dup",
				Source:    "mic",
				WAV:       wav,
			}, sink)
			if askErr == nil {
				winners.Add(1)
			} else if errors.Is(askErr, ErrDuplicateFinal) && tel.Disposition == "duplicate" {
				duplicates.Add(1)
			} else {
				t.Errorf("unexpected racer error: tel=%+v err=%v", tel, askErr)
			}
		}()
	}
	wg.Wait()

	if winners.Load() != 1 || duplicates.Load() != racers-1 {
		t.Fatalf("concurrent duplicate finals: winners=%d duplicates=%d, want 1 and %d", winners.Load(), duplicates.Load(), racers-1)
	}
	if asr.Stats().FinalCalls != 1 || llm.Stats().FinalCalls != 1 {
		t.Fatalf("expected exactly 1 ASR and 1 LLM call, got asr=%d llm=%d", asr.Stats().FinalCalls, llm.Stats().FinalCalls)
	}

	ack1, err := eng.Ack(AckRequest{Version: ProtocolVersion, SessionID: sid, TurnID: "turn-race-dup", Epoch: epoch, PlaybackOK: true})
	if err != nil || !ack1.Committed || ack1.Duplicate {
		t.Fatalf("first ack unexpected: %+v err=%v", ack1, err)
	}
	ack2, err := eng.Ack(AckRequest{Version: ProtocolVersion, SessionID: sid, TurnID: "turn-race-dup", Epoch: epoch, PlaybackOK: true})
	if err != nil || ack2.Committed || !ack2.Duplicate {
		t.Fatalf("duplicate ack must be idempotent noop: %+v err=%v", ack2, err)
	}
	if len(eng.History(sid)) != 1 {
		t.Fatalf("history len=%d, want 1", len(eng.History(sid)))
	}

	// HTTP /ask duplicate final returns 409 Conflict.
	srv := NewServer(eng)
	body, _ := json.Marshal(map[string]any{
		"version": ProtocolVersion,
		"session": sid,
		"id":      "turn-race-dup",
		"source":  "mic",
		"wav":     base64.StdEncoding.EncodeToString(wav),
	})
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/ask", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusConflict {
		t.Fatalf("HTTP duplicate /ask status=%d, want 409; body=%s", rec.Code, rec.Body.String())
	}
}

func TestContractReplay_ProviderFailuresAndTelemetryRedaction(t *testing.T) {
	const (
		canarySpeech    = "CANARY_SPEECH_TRANSCRIPT_9012"
		canaryAssistant = "CANARY_ASSISTANT_OUTPUT_4477"
		canaryBearer    = "CANARY_BEARER_TOKEN_8833"
		canaryAPIKey    = "CANARY_API_KEY_6611"
	)

	clk := NewVirtualClock(1_000_000)
	asr := NewFakeWhisper(clk)
	llm := NewFakeQwen(clk)

	wav := MakeSyntheticWAV("canary-redaction-utterance", 240)
	wavB64Prefix := base64.StdEncoding.EncodeToString(wav)[:24]
	asr.RegisterWAV(wav, canarySpeech)
	llm.SetResponse(canarySpeech, TokenizeWords(canaryAssistant))

	cfg := SpeculativeEngineConfig(capture.ArmP300)
	cfg.Clock = clk
	cfg.ASR = asr
	cfg.LLM = llm
	cfg.F2Enabled = false
	eng, err := NewEngineChecked(cfg)
	if err != nil {
		t.Fatalf("NewEngineChecked: %v", err)
	}
	defer eng.Close()

	sid, epoch, _ := eng.NewSession("user-redact-e2e")

	// 1. Successful speculative P300 turn with canary speech + reply.
	rev0 := 0
	if resp, pErr := eng.Preview(PreviewRequest{
		Version:   ProtocolVersion,
		SessionID: sid,
		TurnID:    "turn-ok",
		Revision:  rev0,
		Arm:       capture.ArmP300,
		Source:    "mic",
		WAV:       wav,
	}); pErr != nil || !resp.Admitted {
		t.Fatalf("Preview turn-ok: %+v err=%v", resp, pErr)
	}
	sinkOK := NewRendererSink(sid, "turn-ok", &rev0)
	telOK, askErr := eng.AskToSink(context.Background(), AskRequest{
		Version:   ProtocolVersion,
		SessionID: sid,
		TurnID:    "turn-ok",
		Revision:  &rev0,
		Arm:       capture.ArmP300,
		Source:    "mic",
		WAV:       wav,
	}, sinkOK)
	if askErr != nil || !telOK.Promoted || sinkOK.HeardText() != canarySpeech {
		t.Fatalf("promoted turn-ok unexpected: tel=%+v err=%v heard=%q", telOK, askErr, sinkOK.HeardText())
	}
	if _, err := eng.Ack(AckRequest{Version: ProtocolVersion, SessionID: sid, TurnID: "turn-ok", Epoch: epoch, PlaybackOK: true}); err != nil {
		t.Fatalf("Ack turn-ok: %v", err)
	}

	// 2. Repeated draft failures containing canary credentials + speech in provider error
	//    must degrade speculation while emitting only a coded Diagnostic reason.
	asr.SetFault(func(req ASRRequest) error {
		if req.IsDraft {
			return errors.New("upstream 401 Authorization: Bearer " + canaryBearer + " api_key=" + canaryAPIKey + " speech=" + canarySpeech + " wav=" + wavB64Prefix)
		}
		return nil
	})
	for i := 0; i < 3; i++ {
		tid := "turn-fail-draft-" + string(rune('a'+i))
		if resp, pErr := eng.Preview(PreviewRequest{
			Version:   ProtocolVersion,
			SessionID: sid,
			TurnID:    tid,
			Revision:  0,
			Arm:       capture.ArmP300,
			Source:    "mic",
			WAV:       wav,
		}); pErr != nil || !resp.Admitted {
			t.Fatalf("Preview fail %d: %+v err=%v", i, resp, pErr)
		}
		if !eng.Registry().WaitIdle(2 * time.Second) {
			t.Fatalf("failed draft %d did not exit", i)
		}
	}
	asr.SetFault(nil)

	// 3. Final turn after degradation runs on S0 fallback cleanly; verify ALL telemetry records pass redaction audit!
	sinkDeg := NewRendererSink(sid, "turn-post-deg", nil)
	telDeg, degErr := eng.AskToSink(context.Background(), AskRequest{
		Version:   ProtocolVersion,
		SessionID: sid,
		TurnID:    "turn-post-deg",
		Source:    "mic",
		WAV:       wav,
	}, sinkDeg)
	if degErr != nil || !telDeg.SpeculationDegraded || telDeg.Promoted {
		t.Fatalf("post-degradation turn unexpected: tel=%+v err=%v", telDeg, degErr)
	}

	canaries := []string{canarySpeech, canaryAssistant, canaryBearer, canaryAPIKey, wavB64Prefix}
	for i, tel := range eng.AllTelemetry() {
		if err := AuditTurnTelemetry(tel, canaries...); err != nil {
			t.Fatalf("AllTelemetry[%d] violated redaction: %v (tel=%+v)", i, err, tel)
		}
	}
	if err := AuditLLMStats(llm.Stats(), canaries...); err != nil {
		t.Fatalf("LLMStats violated redaction: %v", err)
	}

	// 4. Negative redaction tests: AuditTurnTelemetry MUST catch injected leaks.
	badCases := []struct {
		name string
		tel  TurnTelemetry
	}{
		{"leaked_transcript", TurnTelemetry{Diagnostic: "heard " + canarySpeech}},
		{"leaked_bearer", TurnTelemetry{Diagnostic: "Authorization: Bearer super_secret_token_99"}},
		{"leaked_api_key", TurnTelemetry{Diagnostic: "failed api_key=sk_live_secret_1234"}},
		{"leaked_url_creds", TurnTelemetry{Diagnostic: "dial http://user:pass@127.0.0.1:8080"}},
		{"leaked_wav_b64", TurnTelemetry{Diagnostic: "payload " + wavB64Prefix + "AAAA"}},
	}
	for _, tc := range badCases {
		if err := AuditTurnTelemetry(tc.tel, canaries...); !errors.Is(err, ErrTelemetryRedactionViolation) {
			t.Fatalf("negative redaction case %s: got %v, want ErrTelemetryRedactionViolation", tc.name, err)
		}
	}
}

func TestContractReplay_PromotedP300SilenceSingleASRNoRetry(t *testing.T) {
	clk := NewManualVirtualClock(1_000_000)
	asr := NewFakeWhisper(clk)
	llm := NewFakeQwen(clk)
	asr.SetLatencyNS(120_000_000)

	silenceWAV, err := capture.EncodeWAVPCM16(make([]float32, capture.CanonicalSampleRate*320/1000), capture.CanonicalSampleRate)
	if err != nil {
		t.Fatalf("EncodeWAVPCM16: %v", err)
	}
	asr.RegisterWAV(silenceWAV, "   ")

	asrEntered := make(chan struct{}, 1)
	asrRelease := make(chan struct{})
	asr.SetHooks(nil, func(req ASRRequest) {
		select {
		case asrEntered <- struct{}{}:
		default:
		}
		<-asrRelease
	}, nil)

	cfg := SpeculativeEngineConfig(capture.ArmP300)
	cfg.Clock = clk
	cfg.ASR = asr
	cfg.LLM = llm
	cfg.F2Enabled = false
	eng, err := NewEngineChecked(cfg)
	if err != nil {
		t.Fatalf("NewEngineChecked: %v", err)
	}
	defer eng.Close()

	sid, _, _ := eng.NewSession("user-p300-silence")
	rev0 := 0
	resp, err := eng.Preview(PreviewRequest{
		Version:   ProtocolVersion,
		SessionID: sid,
		TurnID:    "turn-p300-silent",
		Revision:  rev0,
		Arm:       capture.ArmP300,
		Source:    "mic",
		WAV:       silenceWAV,
	})
	if err != nil || !resp.Admitted {
		t.Fatalf("Preview failed: resp=%+v err=%v", resp, err)
	}

	select {
	case <-asrEntered:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for draft ASR start")
	}

	type askOutcome struct {
		tel TurnTelemetry
		err error
	}
	askDone := make(chan askOutcome, 1)
	sink := NewRendererSink(sid, "turn-p300-silent", &rev0)
	go func() {
		tel, askErr := eng.AskToSink(context.Background(), AskRequest{
			Version:   ProtocolVersion,
			SessionID: sid,
			TurnID:    "turn-p300-silent",
			Revision:  &rev0,
			Arm:       capture.ArmP300,
			Source:    "mic",
			WAV:       silenceWAV,
		}, sink)
		askDone <- askOutcome{tel: tel, err: askErr}
	}()

	// Wait until DraftJob is promoted while ASR is still blocked in-flight.
	deadline := time.Now().Add(2 * time.Second)
	for !eng.HasPending(sid, "turn-p300-silent") {
		if eng.Registry().RetainedDraftCount() == 0 && eng.Registry().ActiveDraftCount() == 0 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("timed out waiting for ClaimFinal to promote in-flight P300 draft")
		}
		time.Sleep(1 * time.Millisecond)
	}

	close(asrRelease)
	if !clk.WaitForWaiters(1, 2*time.Second) {
		t.Fatal("timed out waiting for ASR inference sleep")
	}
	clk.AdvanceMS(150)

	var out askOutcome
	select {
	case out = <-askDone:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for promoted P300 Ask")
	}

	if !errors.Is(out.err, ErrEmptyTranscript) {
		t.Fatalf("promoted P300 silence err = %v, want ErrEmptyTranscript", out.err)
	}
	if !out.tel.Promoted || out.tel.Disposition != "no_speech" || out.tel.ErrorCode != "empty_transcript" || out.tel.RetryCount != 0 {
		t.Fatalf("unexpected promoted P300 silence telemetry: %+v", out.tel)
	}
	if asr.Stats().TotalCalls != 1 {
		t.Fatalf("expected strictly 1 ASR call (no redundant retry), got %d", asr.Stats().TotalCalls)
	}
	if llm.Stats().TotalCalls != 0 {
		t.Fatalf("expected 0 LLM calls on promoted P300 silence, got %d", llm.Stats().TotalCalls)
	}
	if len(eng.History(sid)) != 0 || eng.HasPending(sid, "turn-p300-silent") {
		t.Fatal("promoted P300 silence must not commit pending or history")
	}
}

func TestContractReplay_ConcurrentPreviewAndEngineCloseRace(t *testing.T) {
	wav := MakeSyntheticWAV("What is your name?", 240)
	for iter := 0; iter < 10; iter++ {
		clk := NewVirtualClock(1_000_000)
		asr := NewFakeWhisper(clk)
		asr.SetLatencyNS(1_000_000)
		llm := NewFakeQwen(clk)

		cfg := SpeculativeEngineConfig(capture.ArmP300)
		cfg.Clock = clk
		cfg.ASR = asr
		cfg.LLM = llm
		cfg.F2Enabled = false
		cfg.MaxActiveDrafts = 4
		eng, err := NewEngineChecked(cfg)
		if err != nil {
			t.Fatalf("iter %d NewEngineChecked: %v", iter, err)
		}

		existingSID, _, _ := eng.NewSession("user-race-close")
		const workers = 12
		start := make(chan struct{})
		var wg sync.WaitGroup
		for w := 0; w < workers; w++ {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				<-start
				sid := existingSID
				if idx%2 == 1 {
					sid = "fresh-sess-" + string(rune('a'+idx))
				}
				for r := 0; r < 5; r++ {
					_, pErr := eng.Preview(PreviewRequest{
						Version:   ProtocolVersion,
						SessionID: sid,
						TurnID:    "turn-" + string(rune('a'+idx)) + "-" + string(rune('0'+r)),
						Revision:  0,
						Arm:       capture.ArmP300,
						Source:    "mic",
						WAV:       wav,
					})
					if pErr != nil && !errors.Is(pErr, ErrEngineClosed) {
						t.Errorf("iter %d worker %d unexpected preview err: %v", iter, idx, pErr)
					}
				}
			}(w)
		}

		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			eng.Close()
		}()

		close(start)
		wg.Wait()

		if !eng.Registry().WaitIdle(2 * time.Second) {
			t.Fatalf("iter %d: draft producers still active after Close()", iter)
		}
		if eng.Registry().ActiveDraftCount() != 0 || eng.Registry().CurrentMemoryBytes() != 0 {
			t.Fatalf("iter %d: active=%d mem=%d after Close+WaitIdle", iter, eng.Registry().ActiveDraftCount(), eng.Registry().CurrentMemoryBytes())
		}
		if _, pErr := eng.Preview(PreviewRequest{
			Version:   ProtocolVersion,
			SessionID: existingSID,
			TurnID:    "turn-post-close",
			Revision:  0,
			Arm:       capture.ArmP300,
			Source:    "mic",
			WAV:       wav,
		}); !errors.Is(pErr, ErrEngineClosed) {
			t.Fatalf("iter %d: post-Close Preview err=%v, want ErrEngineClosed", iter, pErr)
		}
	}
}
