package providers_test

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/WillBeebe/ada-conversation/capture"
	"github.com/WillBeebe/ada-conversation/providers"
	"github.com/WillBeebe/ada-conversation/turn"
)

func TestLiveProviders_ErrorAndTelemetryCredentialRedaction(t *testing.T) {
	const (
		asrSecret = "CANARY_ASR_BEARER_SECRET_9182"
		llmSecret = "CANARY_LLM_BEARER_SECRET_7364"
		apiKey    = "CANARY_API_KEY_4411"
		urlPass   = "CANARY_URL_PASS_8822"
	)

	wav := turn.MakeSyntheticWAV("redaction-provider-check", 240)

	asrSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = io.WriteString(w, "rejected header Authorization: Bearer "+asrSecret+" api_key="+apiKey+" upstream=http://ops:"+urlPass+"@127.0.0.1:9000 raw=UklGRiQAAABXQVZFZm10IBAAAAABAAEAgD4AAAB9AAACABAAZGF0YQAAAAA=")
	}))
	defer asrSrv.Close()

	liveASR, err := providers.NewLiveASR(providers.LiveASRConfig{
		Endpoint:  asrSrv.URL,
		AuthToken: asrSecret,
		Clock:     turn.NewVirtualClock(1_000_000),
	})
	if err != nil {
		t.Fatalf("NewLiveASR: %v", err)
	}

	_, err = liveASR.Recognize(context.Background(), turn.ASRRequest{
		SessionID: "sess-redact-asr",
		TurnID:    "turn-1",
		WAV:       wav,
	})
	if !errors.Is(err, providers.ErrHTTPStatus) {
		t.Fatalf("expected ErrHTTPStatus, got %v", err)
	}
	for _, secret := range []string{asrSecret, apiKey, urlPass, "UklGRiQAAABXQVZF"} {
		if strings.Contains(err.Error(), secret) {
			t.Fatalf("LiveASR error leaked %q: %s", secret, err.Error())
		}
	}
	if err := turn.AuditASRStats(liveASR.Stats(), asrSecret, apiKey, urlPass); err != nil {
		t.Fatalf("LiveASR stats failed redaction audit: %v", err)
	}

	llmSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = io.WriteString(w, `{"error":"invalid Authorization: Bearer `+llmSecret+` token=`+apiKey+` http://svc:`+urlPass+`@127.0.0.1:8080"}`)
	}))
	defer llmSrv.Close()

	liveLLM, err := providers.NewLiveLLM(providers.LiveLLMConfig{
		BaseURL:         llmSrv.URL,
		AuthToken:       llmSecret,
		SlotReleaseMode: providers.SlotReleaseUnwindEOF,
		Clock:           turn.NewVirtualClock(1_000_000),
	})
	if err != nil {
		t.Fatalf("NewLiveLLM: %v", err)
	}

	_, err = liveLLM.Stream(context.Background(), turn.LLMRequest{
		SessionID:  "sess-redact-llm",
		TurnID:     "turn-1",
		Transcript: "CANARY_SECRET_TRANSCRIPT_PROMPT",
	}, func(string) error { return nil })
	if !errors.Is(err, providers.ErrHTTPStatus) {
		t.Fatalf("expected ErrHTTPStatus from LiveLLM, got %v", err)
	}
	for _, secret := range []string{llmSecret, apiKey, urlPass, "CANARY_SECRET_TRANSCRIPT_PROMPT"} {
		if strings.Contains(err.Error(), secret) {
			t.Fatalf("LiveLLM error leaked %q: %s", secret, err.Error())
		}
	}
	if err := turn.AuditLLMStats(liveLLM.Stats(), llmSecret, apiKey, urlPass, "CANARY_SECRET_TRANSCRIPT_PROMPT"); err != nil {
		t.Fatalf("LiveLLM stats failed redaction audit: %v", err)
	}

	// Wire failing LiveASR into turn.Engine in speculative mode to verify
	// repeated draft failures degrade to S0 without leaking credentials into TurnTelemetry.
	cfg := turn.SpeculativeEngineConfig(capture.ArmP300)
	cfg.ASR = liveASR
	cfg.LLM = liveLLM
	cfg.Clock = turn.NewVirtualClock(1_000_000)
	cfg.F2Enabled = false
	eng, err := turn.NewEngineChecked(cfg)
	if err != nil {
		t.Fatalf("NewEngineChecked: %v", err)
	}
	defer eng.Close()

	sid, _, _ := eng.NewSession("user-redact")
	for i := 0; i < 3; i++ {
		tid := "turn-deg-" + string(rune('a'+i))
		_, pErr := eng.Preview(turn.PreviewRequest{
			Version:   turn.ProtocolVersion,
			SessionID: sid,
			TurnID:    tid,
			Revision:  0,
			Arm:       capture.ArmP300,
			Source:    "mic",
			WAV:       wav,
		})
		if pErr != nil {
			t.Fatalf("Preview %d: %v", i, pErr)
		}
		if !eng.Registry().WaitIdle(2_000_000_000) {
			t.Fatalf("draft %d did not exit cleanly", i)
		}
	}

	info, ok := eng.SessionInfo(sid)
	if !ok || !info.SpeculationDegraded {
		t.Fatalf("expected session degraded after 3 ASR draft failures, got %+v", info)
	}
	for _, secret := range []string{asrSecret, apiKey, urlPass} {
		if strings.Contains(info.Diagnostic, secret) {
			t.Fatalf("SessionInfo.Diagnostic leaked %q: %q", secret, info.Diagnostic)
		}
	}
	if !strings.Contains(info.Diagnostic, "(asr_error)") {
		t.Fatalf("expected coded diagnostic reason (asr_error), got %q", info.Diagnostic)
	}

	sink := turn.NewRendererSink(sid, "turn-after-deg", nil)
	tel, askErr := eng.AskToSink(context.Background(), turn.AskRequest{
		Version:   turn.ProtocolVersion,
		SessionID: sid,
		TurnID:    "turn-after-deg",
		Source:    "mic",
		WAV:       wav,
	}, sink)
	if !errors.Is(askErr, providers.ErrHTTPStatus) {
		t.Fatalf("expected ErrHTTPStatus on final ask, got %v", askErr)
	}
	if err := turn.AuditTurnTelemetry(tel, asrSecret, llmSecret, apiKey, urlPass); err != nil {
		t.Fatalf("TurnTelemetry failed redaction audit: %v", err)
	}
}

type failingReader struct {
	err error
}

func (f failingReader) Read([]byte) (int, error) {
	return 0, f.err
}

type slotFailRoundTripper struct {
	streamErr string
	slotErr   string
}

func (s slotFailRoundTripper) RoundTrip(r *http.Request) (*http.Response, error) {
	if strings.Contains(r.URL.Path, "/slots") {
		return nil, errors.New(s.slotErr)
	}
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(failingReader{err: errors.New(s.streamErr)}),
	}, nil
}

func TestLiveProviders_CLIFallbackStreamReadAndSlotsProbeRedaction(t *testing.T) {
	const (
		authSecret = "CANARY_PROBE_AUTH_3141"
		apiSecret  = "CANARY_PROBE_API_KEY_5926"
		wavCanary  = "UklGRiQAAABXQVZFZm10IBAAAAABAAEAgD4AAAB9AAACABAAZGF0YQAAAAA="
	)
	wav := turn.MakeSyntheticWAV("redaction-cli-slots-check", 240)

	// 1. LiveASR HTTP failure + CLI fallback error containing secret & WAV header.
	asrDown := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = io.WriteString(w, "http Authorization: Bearer "+authSecret)
	}))
	defer asrDown.Close()

	cliASR, err := providers.NewLiveASR(providers.LiveASRConfig{
		Endpoint:               asrDown.URL,
		AuthToken:              authSecret,
		CLIBinary:              "/usr/bin/whisper-cli",
		CLIModelPath:           "/models/tiny.bin",
		CLIFallbackOnHTTPError: true,
		Clock:                  turn.NewVirtualClock(1_000_000),
		CLIExec: func(context.Context, string, []string, []byte) ([]byte, error) {
			return nil, errors.New("cli exec api_key=" + apiSecret + " Bearer " + authSecret + " wav=" + wavCanary)
		},
	})
	if err != nil {
		t.Fatalf("NewLiveASR CLI fallback: %v", err)
	}
	_, err = cliASR.Recognize(context.Background(), turn.ASRRequest{
		SessionID: "sess-cli-redact",
		TurnID:    "turn-1",
		WAV:       wav,
	})
	if err == nil {
		t.Fatal("expected CLI fallback error")
	}
	for _, secret := range []string{authSecret, apiSecret, "UklGRiQAAABXQVZF"} {
		if strings.Contains(err.Error(), secret) {
			t.Fatalf("LiveASR CLI fallback error leaked %q: %s", secret, err.Error())
		}
	}
	if err := turn.AuditASRStats(cliASR.Stats(), authSecret, apiSecret, wavCanary); err != nil {
		t.Fatalf("LiveASR CLI fallback stats leaked secret: %v", err)
	}

	// 2. LiveLLM SSE item.err + /slots probe transport error both redact credentials.
	rt := slotFailRoundTripper{
		streamErr: "stream read Bearer " + authSecret + " api_key=" + apiSecret + " wav=" + wavCanary,
		slotErr:   "slots transport http://ops:pw@127.0.0.1:8080 Bearer " + authSecret + " token=" + apiSecret,
	}
	liveLLM, err := providers.NewLiveLLM(providers.LiveLLMConfig{
		BaseURL:            "http://127.0.0.1:8080",
		AuthToken:          authSecret,
		SlotReleaseMode:    providers.SlotReleasePollSlots,
		SlotReleaseTimeout: 50 * time.Millisecond,
		SlotPollInterval:   5 * time.Millisecond,
		HTTPClient:         &http.Client{Transport: rt},
		Clock:              turn.NewVirtualClock(1_000_000),
	})
	if err != nil {
		t.Fatalf("NewLiveLLM: %v", err)
	}
	_, err = liveLLM.Stream(context.Background(), turn.LLMRequest{
		SessionID:  "sess-slots-redact",
		TurnID:     "turn-1",
		Transcript: "CANARY_SECRET_STREAM_PROMPT",
	}, func(string) error { return nil })
	if err == nil {
		t.Fatal("expected stream/slots failure")
	}
	for _, secret := range []string{authSecret, apiSecret, "ops:pw@", "UklGRiQAAABXQVZF", "CANARY_SECRET_STREAM_PROMPT"} {
		if strings.Contains(err.Error(), secret) {
			t.Fatalf("LiveLLM stream/slots error leaked %q: %s", secret, err.Error())
		}
	}
	if err := turn.AuditLLMStats(liveLLM.Stats(), authSecret, apiSecret, "ops:pw@", wavCanary, "CANARY_SECRET_STREAM_PROMPT"); err != nil {
		t.Fatalf("LiveLLM stream/slots stats leaked secret: %v", err)
	}
}
