package providers

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/WillBeebe/ada-conversation/capture"
	"github.com/WillBeebe/ada-conversation/f1"
	"github.com/WillBeebe/ada-conversation/turn"
)

func makeValidWAV(t *testing.T, tag string, durMS int) []byte {
	t.Helper()
	return turn.MakeSyntheticWAV(tag, durMS)
}

func sseDeltaJSON(token string, finishReason *string) string {
	payload := map[string]any{
		"choices": []map[string]any{
			{
				"index": 0,
				"delta": map[string]any{
					"content": token,
				},
				"finish_reason": finishReason,
			},
		},
	}
	b, _ := json.Marshal(payload)
	return "data: " + string(b) + "\n\n"
}

func TestValidateEndpointURLAndConfigValidation(t *testing.T) {
	t.Parallel()

	good := []string{
		"http://127.0.0.1:8178",
		"http://127.0.0.1:8178/inference",
		"http://localhost:8080/v1/chat/completions",
		"http://[::1]:8080",
		"https://127.0.0.1:8443",
	}
	for _, raw := range good {
		if _, err := ValidateEndpointURL(raw, false); err != nil {
			t.Fatalf("ValidateEndpointURL(%q, false) unexpected err: %v", raw, err)
		}
	}

	bad := []struct {
		raw  string
		want error
	}{
		{"", ErrMissingEndpoint},
		{"   ", ErrMissingEndpoint},
		{"ftp://127.0.0.1:8080", ErrMissingEndpoint},
		{"http:///missing-host", ErrMissingEndpoint},
		{"http://user:pass@127.0.0.1:8080", ErrInvalidAuthToken},
		{"http://example.com:8080", ErrNonLoopbackEndpoint},
		{"http://192.168.1.20:8080", ErrNonLoopbackEndpoint},
		{"http://10.0.0.5:8080", ErrNonLoopbackEndpoint},
	}
	for _, tc := range bad {
		_, err := ValidateEndpointURL(tc.raw, false)
		if !errors.Is(err, tc.want) {
			t.Fatalf("ValidateEndpointURL(%q, false) err=%v, want %v", tc.raw, err, tc.want)
		}
	}

	if _, err := ValidateEndpointURL("http://192.168.1.20:8080", true); err != nil {
		t.Fatalf("ValidateEndpointURL allowNonLoopback=true unexpected err: %v", err)
	}

	if _, err := NewLiveASR(LiveASRConfig{}); !errors.Is(err, ErrMissingEndpoint) {
		t.Fatalf("NewLiveASR empty config err=%v, want ErrMissingEndpoint", err)
	}
	if _, err := NewLiveASR(LiveASRConfig{CLIBinary: "/usr/bin/whisper-cli"}); !errors.Is(err, ErrMissingEndpoint) {
		t.Fatalf("NewLiveASR missing CLIModelPath err=%v, want ErrMissingEndpoint", err)
	}
	if _, err := NewLiveASR(LiveASRConfig{Endpoint: "http://127.0.0.1:8178", AuthToken: "bad\r\ntoken"}); !errors.Is(err, ErrInvalidAuthToken) {
		t.Fatalf("NewLiveASR invalid auth token err=%v, want ErrInvalidAuthToken", err)
	}
	if _, err := NewLiveLLM(LiveLLMConfig{BaseURL: "http://example.com:8080"}); !errors.Is(err, ErrNonLoopbackEndpoint) {
		t.Fatalf("NewLiveLLM non-loopback err=%v, want ErrNonLoopbackEndpoint", err)
	}
	if _, err := NewLiveLLM(LiveLLMConfig{BaseURL: "http://127.0.0.1:8080", AuthToken: "x\x00y"}); !errors.Is(err, ErrInvalidAuthToken) {
		t.Fatalf("NewLiveLLM invalid auth token err=%v, want ErrInvalidAuthToken", err)
	}
	if _, err := NewLiveLLM(LiveLLMConfig{BaseURL: "http://127.0.0.1:8080", SlotReleaseMode: "invalid"}); err == nil {
		t.Fatalf("NewLiveLLM invalid SlotReleaseMode expected error")
	}
}

func TestLiveASR_HTTPHappyPathAndZeroAudioHash(t *testing.T) {
	t.Parallel()

	wantWAV := makeValidWAV(t, "happy-turn", 250)
	var (
		gotAuth       string
		gotLang       string
		gotRespFmt    string
		gotTemp       string
		gotTempInc    string
		gotWAV        []byte
		gotHeaderKeys []string
	)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != DefaultLiveASRPath {
			http.Error(w, "wrong path", http.StatusNotFound)
			return
		}
		gotAuth = r.Header.Get("Authorization")
		for k := range r.Header {
			gotHeaderKeys = append(gotHeaderKeys, strings.ToLower(k))
		}
		mr, err := r.MultipartReader()
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		for {
			part, err := mr.NextPart()
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			data, _ := io.ReadAll(part)
			switch part.FormName() {
			case "file":
				gotWAV = data
			case "language":
				gotLang = string(data)
			case "response_format":
				gotRespFmt = string(data)
			case "temperature":
				gotTemp = string(data)
			case "temperature_inc":
				gotTempInc = string(data)
			}
			_ = part.Close()
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"text":"  What is your name?  "}`)
	}))
	defer srv.Close()

	asr, err := NewLiveASR(LiveASRConfig{
		Endpoint:  srv.URL,
		AuthToken: "loopback-secret",
		Language:  "en",
	})
	if err != nil {
		t.Fatalf("NewLiveASR: %v", err)
	}

	res, err := asr.Recognize(context.Background(), turn.ASRRequest{
		SessionID: "sess-1",
		TurnID:    "turn-1",
		Revision:  1,
		IsDraft:   false,
		WAV:       wantWAV,
		Hint:      "MUST_BE_IGNORED_HINT",
	})
	if err != nil {
		t.Fatalf("Recognize: %v", err)
	}
	if res.Transcript != "What is your name?" {
		t.Fatalf("Transcript=%q, want %q", res.Transcript, "What is your name?")
	}
	if res.Discarded {
		t.Fatalf("Discarded=true, want false")
	}
	if res.BusyNS <= 0 {
		t.Fatalf("BusyNS=%d, want > 0", res.BusyNS)
	}
	if res.ModelID != DefaultLiveASRModelID {
		t.Fatalf("ModelID=%q, want %q", res.ModelID, DefaultLiveASRModelID)
	}
	if gotAuth != "Bearer loopback-secret" {
		t.Fatalf("Authorization=%q, want Bearer loopback-secret", gotAuth)
	}
	if !bytes.Equal(gotWAV, wantWAV) {
		t.Fatalf("uploaded WAV mismatch: got %d bytes, want %d", len(gotWAV), len(wantWAV))
	}
	if gotLang != "en" || gotRespFmt != "json" || gotTemp != "0.0" || gotTempInc != "0.0" {
		t.Fatalf("unexpected deterministic multipart params: lang=%q fmt=%q temp=%q inc=%q", gotLang, gotRespFmt, gotTemp, gotTempInc)
	}
	for _, k := range gotHeaderKeys {
		if strings.Contains(k, "hash") || strings.Contains(k, "sha256") || strings.Contains(k, "digest") {
			t.Fatalf("forbidden audio-hash header sent: %q", k)
		}
	}

	stats := asr.Stats()
	if stats.TotalCalls != 1 || stats.FinalCalls != 1 || stats.DiscardedCalls != 0 || stats.TotalBusyNS <= 0 {
		t.Fatalf("unexpected ASR stats: %+v", stats)
	}
	if stats.Calls[0].InputBytes != len(wantWAV) {
		t.Fatalf("InputBytes=%d, want %d", stats.Calls[0].InputBytes, len(wantWAV))
	}
}

func TestLiveASR_WAVValidationBeforeSlot(t *testing.T) {
	t.Parallel()

	var httpHits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		httpHits.Add(1)
		_, _ = io.WriteString(w, `{"text":"should never run"}`)
	}))
	defer srv.Close()

	asr, err := NewLiveASR(LiveASRConfig{
		Endpoint:    srv.URL,
		MaxWAVBytes: 4096,
	})
	if err != nil {
		t.Fatalf("NewLiveASR: %v", err)
	}

	oversized := makeValidWAV(t, "too-long", 500) // ~16 KiB > 4096
	if len(oversized) <= 4096 {
		t.Fatalf("expected oversized wav > 4096, got %d", len(oversized))
	}

	// Build a stereo 16 kHz WAV (invalid: must be mono).
	stereo := bytes.Clone(makeValidWAV(t, "stereo", 100))
	binary.LittleEndian.PutUint16(stereo[22:24], 2) // NumChannels = 2

	// Build a 44.1 kHz mono WAV (invalid: must be 16 kHz).
	wrongRate := bytes.Clone(makeValidWAV(t, "44k", 100))
	binary.LittleEndian.PutUint32(wrongRate[24:28], 44100)
	binary.LittleEndian.PutUint32(wrongRate[28:32], 44100*2)

	cases := []struct {
		name string
		wav  []byte
	}{
		{"empty", nil},
		{"garbage", []byte("not-a-wav")},
		{"oversized", oversized},
		{"stereo", stereo},
		{"wrong_sample_rate", wrongRate},
	}

	for _, tc := range cases {
		_, err := asr.Recognize(context.Background(), turn.ASRRequest{
			SessionID: "s1",
			TurnID:    "t-" + tc.name,
			WAV:       tc.wav,
			Hint:      "MUST_NOT_SUBSTITUTE",
		})
		if !errors.Is(err, turn.ErrInvalidWAV) {
			t.Fatalf("case %s: err=%v, want turn.ErrInvalidWAV", tc.name, err)
		}
	}
	if httpHits.Load() != 0 {
		t.Fatalf("invalid WAV reached HTTP server %d times, want 0", httpHits.Load())
	}
}

func TestLiveASR_PriorityPreemptionAndNonInterruptibleActiveCall(t *testing.T) {
	t.Parallel()

	activeEntered := make(chan struct{})
	releaseActive := make(chan struct{})

	var (
		mu          sync.Mutex
		order       []string
		inFlight    int
		maxInFlight int
		activeDone  atomic.Bool
	)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		turnID := r.Header.Get("X-Ada-Turn-Id")
		mu.Lock()
		inFlight++
		if inFlight > maxInFlight {
			maxInFlight = inFlight
		}
		order = append(order, turnID)
		mu.Unlock()

		defer func() {
			mu.Lock()
			inFlight--
			mu.Unlock()
		}()

		if turnID == "draft-active" {
			close(activeEntered)
			<-releaseActive
			time.Sleep(25 * time.Millisecond)
			activeDone.Store(true)
		} else {
			time.Sleep(10 * time.Millisecond)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"text":"heard %s"}`, turnID)
	}))
	defer srv.Close()

	asr, err := NewLiveASR(LiveASRConfig{
		Endpoint:    srv.URL,
		CallTimeout: 5 * time.Second,
	})
	if err != nil {
		t.Fatalf("NewLiveASR: %v", err)
	}

	wav := makeValidWAV(t, "preempt", 200)

	// 1. Start active draft holding the single slot.
	activeCtx, activeCancel := context.WithCancel(context.Background())
	var (
		activeRes turn.ASRResult
		activeErr error
		wg        sync.WaitGroup
	)
	wg.Add(1)
	go func() {
		defer wg.Done()
		activeRes, activeErr = asr.Recognize(activeCtx, turn.ASRRequest{
			SessionID: "s1",
			TurnID:    "draft-active",
			Revision:  1,
			IsDraft:   true,
			WAV:       wav,
		})
	}()
	<-activeEntered

	// 2. Enqueue draft-queued, draft-canceled-in-queue, and final-preempt while slot is busy.
	queuedCancelCtx, queuedCancel := context.WithCancel(context.Background())
	var (
		draft2Res turn.ASRResult
		draft2Err error
		finalRes  turn.ASRResult
		finalErr  error
		qCanRes   turn.ASRResult
		qCanErr   error
	)

	wg.Add(3)
	go func() {
		defer wg.Done()
		draft2Res, draft2Err = asr.Recognize(context.Background(), turn.ASRRequest{
			SessionID: "s1",
			TurnID:    "draft-queued",
			Revision:  2,
			IsDraft:   true,
			WAV:       wav,
		})
	}()
	go func() {
		defer wg.Done()
		qCanRes, qCanErr = asr.Recognize(queuedCancelCtx, turn.ASRRequest{
			SessionID: "s1",
			TurnID:    "draft-canceled-queued",
			Revision:  3,
			IsDraft:   true,
			WAV:       wav,
		})
	}()
	go func() {
		defer wg.Done()
		finalRes, finalErr = asr.Recognize(context.Background(), turn.ASRRequest{
			SessionID: "s1",
			TurnID:    "final-preempt",
			Revision:  0,
			IsDraft:   false,
			WAV:       wav,
		})
	}()

	// Wait until all 3 waiters are queued on prioritySlot.
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		f, d := asr.slot.WaitingCounts()
		if f == 1 && d == 2 {
			break
		}
		time.Sleep(2 * time.Millisecond)
	}
	if f, d := asr.slot.WaitingCounts(); f != 1 || d != 2 {
		t.Fatalf("expected 1 final and 2 draft waiters, got finals=%d drafts=%d", f, d)
	}

	// Cancel one queued draft (must exit immediately without reaching server).
	queuedCancel()
	for time.Now().Before(deadline) {
		f, d := asr.slot.WaitingCounts()
		if f == 1 && d == 1 {
			break
		}
		time.Sleep(2 * time.Millisecond)
	}

	// Cancel the ACTIVE draft mid-call: must NOT interrupt server call, must discard result after server finishes.
	activeCancel()
	time.Sleep(15 * time.Millisecond)
	if activeDone.Load() {
		t.Fatalf("active call completed before releaseActive")
	}

	// Now let active call complete cleanly.
	close(releaseActive)
	wg.Wait()

	// Verify canceled-in-queue draft.
	if !errors.Is(qCanErr, context.Canceled) || !qCanRes.Discarded || qCanRes.BusyNS != 0 {
		t.Fatalf("queued canceled draft got res=%+v err=%v", qCanRes, qCanErr)
	}
	// Verify non-interruptible active draft was discarded with full BusyNS recorded.
	if !errors.Is(activeErr, context.Canceled) {
		t.Fatalf("active draft err=%v, want context.Canceled", activeErr)
	}
	if !activeRes.Discarded || activeRes.Transcript != "" || activeRes.BusyNS < int64(20*time.Millisecond) {
		t.Fatalf("active draft result unexpected: %+v", activeRes)
	}
	if !activeDone.Load() {
		t.Fatalf("active server call did not run to completion non-interruptibly")
	}
	// Verify final preempted queued draft and both succeeded with real SlotWaitNS.
	if finalErr != nil || finalRes.Transcript != "heard final-preempt" || finalRes.SlotWaitNS <= 0 {
		t.Fatalf("final result unexpected: res=%+v err=%v", finalRes, finalErr)
	}
	if draft2Err != nil || draft2Res.Transcript != "heard draft-queued" || draft2Res.SlotWaitNS <= 0 {
		t.Fatalf("draft2 result unexpected: res=%+v err=%v", draft2Res, draft2Err)
	}

	mu.Lock()
	gotOrder := append([]string(nil), order...)
	gotMax := maxInFlight
	mu.Unlock()

	if gotMax != 1 {
		t.Fatalf("maxInFlight=%d, want 1 (strict single-slot)", gotMax)
	}
	wantOrder := []string{"draft-active", "final-preempt", "draft-queued"}
	if strings.Join(gotOrder, ",") != strings.Join(wantOrder, ",") {
		t.Fatalf("execution order=%v, want %v", gotOrder, wantOrder)
	}

	stats := asr.Stats()
	if stats.TotalCalls != 3 || stats.DraftCalls != 2 || stats.FinalCalls != 1 || stats.DiscardedCalls != 1 {
		t.Fatalf("unexpected ASR stats: %+v", stats)
	}
	if stats.DiscardedBusyNS <= 0 || stats.TotalSlotWaitNS <= 0 || stats.TotalBusyNS < stats.DiscardedBusyNS {
		t.Fatalf("unexpected ASR busy/wait accounting: %+v", stats)
	}
}

func TestLiveASR_ErrorsTimeoutsAndNoFakeInference(t *testing.T) {
	t.Parallel()

	wav := makeValidWAV(t, "errors", 200)

	t.Run("http_500_no_fake_fallback", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Error(w, "model crashed", http.StatusInternalServerError)
		}))
		defer srv.Close()

		asr, _ := NewLiveASR(LiveASRConfig{Endpoint: srv.URL})
		res, err := asr.Recognize(context.Background(), turn.ASRRequest{
			WAV:  wav,
			Hint: "DO_NOT_RETURN_THIS_HINT",
		})
		if !errors.Is(err, ErrHTTPStatus) || res.Transcript != "" {
			t.Fatalf("got res=%+v err=%v, want ErrHTTPStatus and empty transcript", res, err)
		}
	})

	t.Run("timeout", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			select {
			case <-r.Context().Done():
			case <-time.After(2 * time.Second):
			}
		}))
		defer srv.Close()

		asr, _ := NewLiveASR(LiveASRConfig{Endpoint: srv.URL, CallTimeout: 60 * time.Millisecond})
		res, err := asr.Recognize(context.Background(), turn.ASRRequest{WAV: wav, Hint: "NO_FAKE"})
		if !errors.Is(err, context.DeadlineExceeded) || res.Transcript != "" {
			t.Fatalf("got res=%+v err=%v, want DeadlineExceeded", res, err)
		}
	})

	t.Run("malformed_json_and_invalid_tokens_and_oversized_response", func(t *testing.T) {
		var mode atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch mode.Load() {
			case 0:
				_, _ = io.WriteString(w, `{not-json`)
			case 1:
				_, _ = io.WriteString(w, `{"text":"","error":"decoder fault"}`)
			case 2:
				_, _ = io.WriteString(w, "{\"text\":\"bad\\u0000byte\"}")
			case 3:
				_, _ = io.WriteString(w, `{"text":"surrogate \uD800"}`)
			case 4:
				_, _ = io.WriteString(w, `{"text":"`+strings.Repeat("a", 512)+`"}`)
			}
		}))
		defer srv.Close()

		asr, _ := NewLiveASR(LiveASRConfig{Endpoint: srv.URL, MaxResponseBytes: 128})
		wants := []error{ErrInvalidResponse, ErrInvalidResponse, ErrInvalidToken, ErrInvalidToken, ErrResponseTooLarge}
		for i, want := range wants {
			mode.Store(int32(i))
			res, err := asr.Recognize(context.Background(), turn.ASRRequest{WAV: wav, Hint: "NO_FAKE"})
			if !errors.Is(err, want) || res.Transcript != "" {
				t.Fatalf("mode %d: got res=%+v err=%v, want %v", i, res, err, want)
			}
		}
	})
}

func TestLiveASR_SerializedCLIFallback(t *testing.T) {
	t.Parallel()

	wav := makeValidWAV(t, "cli-fallback", 200)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "resident server busy", http.StatusServiceUnavailable)
	}))
	defer srv.Close()

	var (
		inFlight    atomic.Int32
		maxInFlight atomic.Int32
		gotArgs     []string
		gotWAVLen   int
		mu          sync.Mutex
	)

	asr, err := NewLiveASR(LiveASRConfig{
		Endpoint:               srv.URL,
		CLIBinary:              "/usr/local/bin/whisper-cli",
		CLIModelPath:           "/models/ggml-base.en.bin",
		CLIExtraArgs:           []string{"--threads", "4"},
		CLIFallbackOnHTTPError: true,
		CLIExec: func(ctx context.Context, binary string, args []string, stdinWAV []byte) ([]byte, error) {
			cur := inFlight.Add(1)
			for {
				prev := maxInFlight.Load()
				if cur <= prev || maxInFlight.CompareAndSwap(prev, cur) {
					break
				}
			}
			defer inFlight.Add(-1)
			time.Sleep(20 * time.Millisecond)
			mu.Lock()
			gotArgs = append([]string(nil), args...)
			gotWAVLen = len(stdinWAV)
			mu.Unlock()
			return []byte("  cli transcript ok \n"), nil
		},
	})
	if err != nil {
		t.Fatalf("NewLiveASR: %v", err)
	}

	// Run 3 concurrent calls to confirm CLI fallback stays strictly serialized inside prioritySlot.
	var wg sync.WaitGroup
	errs := make([]error, 3)
	texts := make([]string, 3)
	for i := 0; i < 3; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			res, err := asr.Recognize(context.Background(), turn.ASRRequest{
				TurnID: fmt.Sprintf("cli-%d", idx),
				WAV:    wav,
			})
			errs[idx] = err
			texts[idx] = res.Transcript
		}(i)
	}
	wg.Wait()

	for i := 0; i < 3; i++ {
		if errs[i] != nil || texts[i] != "cli transcript ok" {
			t.Fatalf("call %d got text=%q err=%v", i, texts[i], errs[i])
		}
	}
	if maxInFlight.Load() != 1 {
		t.Fatalf("CLI fallback maxInFlight=%d, want 1", maxInFlight.Load())
	}
	if asr.CLIFallbackCalls() != 3 {
		t.Fatalf("CLIFallbackCalls=%d, want 3", asr.CLIFallbackCalls())
	}
	mu.Lock()
	argsJoined := strings.Join(gotArgs, " ")
	wavLen := gotWAVLen
	mu.Unlock()
	if wavLen != len(wav) {
		t.Fatalf("CLI stdin WAV len=%d, want %d", wavLen, len(wav))
	}
	if !strings.Contains(argsJoined, "-m /models/ggml-base.en.bin -f - -nt -l en -tp 0.0 --threads 4") {
		t.Fatalf("unexpected CLI args: %q", argsJoined)
	}
}

func TestLiveASR_CLIOnlyModeAndInvalidOutput(t *testing.T) {
	t.Parallel()

	wav := makeValidWAV(t, "cli-only", 200)
	var mode atomic.Int32
	asr, err := NewLiveASR(LiveASRConfig{
		CLIBinary:        "/usr/local/bin/whisper-cli",
		CLIModelPath:     "/models/ggml-base.en.bin",
		MaxResponseBytes: 64,
		CLIExec: func(ctx context.Context, binary string, args []string, stdinWAV []byte) ([]byte, error) {
			switch mode.Load() {
			case 0:
				return []byte("clean cli text\n"), nil
			case 1:
				return []byte("bad\x00nul"), nil
			case 2:
				return []byte(strings.Repeat("x", 128)), nil
			default:
				return nil, errors.New("exit status 1")
			}
		},
	})
	if err != nil {
		t.Fatalf("NewLiveASR CLI-only: %v", err)
	}
	if asr.ModelID() != DefaultLiveASRCLIModelID {
		t.Fatalf("ModelID=%q, want %q", asr.ModelID(), DefaultLiveASRCLIModelID)
	}

	res, err := asr.Recognize(context.Background(), turn.ASRRequest{WAV: wav, Hint: "NO_FAKE"})
	if err != nil || res.Transcript != "clean cli text" {
		t.Fatalf("CLI-only happy path got res=%+v err=%v", res, err)
	}

	mode.Store(1)
	if _, err := asr.Recognize(context.Background(), turn.ASRRequest{WAV: wav}); !errors.Is(err, ErrInvalidToken) {
		t.Fatalf("CLI NUL byte err=%v, want ErrInvalidToken", err)
	}
	mode.Store(2)
	if _, err := asr.Recognize(context.Background(), turn.ASRRequest{WAV: wav}); !errors.Is(err, ErrResponseTooLarge) {
		t.Fatalf("CLI oversized err=%v, want ErrResponseTooLarge", err)
	}
	mode.Store(3)
	resFail, errFail := asr.Recognize(context.Background(), turn.ASRRequest{WAV: wav, Hint: "NO_FAKE"})
	if errFail == nil || resFail.Transcript != "" {
		t.Fatalf("CLI failure got res=%+v err=%v, want error and empty transcript", resFail, errFail)
	}
}

func TestWhisperCLIHelperProcess(t *testing.T) {
	if os.Getenv("ADA_TEST_WHISPER_CLI_HELPER") != "1" {
		return
	}
	in, err := io.ReadAll(os.Stdin)
	if err != nil {
		os.Exit(2)
	}
	if _, _, err := capture.DecodeAndValidateWAVPCM16(in, capture.DefaultMaxWAVBytes); err != nil {
		_, _ = io.WriteString(os.Stderr, "invalid wav on stdin")
		os.Exit(3)
	}
	_, _ = io.WriteString(os.Stdout, "real subprocess transcript\n")
	os.Exit(0)
}

func TestLiveASR_DefaultCLISubprocessExecution(t *testing.T) {
	t.Setenv("ADA_TEST_WHISPER_CLI_HELPER", "1")
	wav := makeValidWAV(t, "subprocess-wav", 200)

	asr, err := NewLiveASR(LiveASRConfig{
		CLIBinary:    os.Args[0],
		CLIModelPath: "/models/test.bin",
		CLIExtraArgs: []string{"-test.run=^TestWhisperCLIHelperProcess$"},
	})
	if err != nil {
		t.Fatalf("NewLiveASR: %v", err)
	}
	// Note: Go test binary rejects unknown flags before -test.run, so invoke
	// defaultRunWhisperCLI directly to exercise real stdin/stdout/stderr handling.
	out, err := defaultRunWhisperCLI(DefaultMaxASRResponseBytes)(
		context.Background(),
		os.Args[0],
		[]string{"-test.run=^TestWhisperCLIHelperProcess$"},
		wav,
	)
	if err != nil {
		t.Fatalf("defaultRunWhisperCLI: %v", err)
	}
	if strings.TrimSpace(string(out)) != "real subprocess transcript" {
		t.Fatalf("subprocess stdout=%q, want %q", string(out), "real subprocess transcript")
	}
	_ = asr
}

func TestParseSlotsPayloadFormats(t *testing.T) {
	t.Parallel()

	// Object wrapper + integer state format (0 = idle, 1 = processing).
	rawObj := []byte(`{"slots":[{"id":0,"state":1},{"id":1,"state":0}]}`)
	slots, err := parseSlotsPayload(rawObj)
	if err != nil || len(slots) != 2 || slots[0].State == nil || *slots[0].State != 1 || *slots[1].State != 0 {
		t.Fatalf("parseSlotsPayload object format got slots=%+v err=%v", slots, err)
	}

	// Verify LiveLLM honors integer state field when is_processing is omitted.
	var stateVal atomic.Int32
	stateVal.Store(1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == DefaultLiveLLMSlotsPath {
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{"slots":[{"id":0,"state":%d}]}`, stateVal.Load())
			return
		}
		http.NotFound(w, r)
	}))
	defer srv.Close()

	llm, err := NewLiveLLM(LiveLLMConfig{BaseURL: srv.URL, SlotID: 0})
	if err != nil {
		t.Fatalf("NewLiveLLM: %v", err)
	}
	st, err := llm.probeSlotsOnce(context.Background())
	if err != nil || st != slotProbeBusy {
		t.Fatalf("state=1 probe got st=%v err=%v, want slotProbeBusy", st, err)
	}
	stateVal.Store(0)
	st, err = llm.probeSlotsOnce(context.Background())
	if err != nil || st != slotProbeIdle {
		t.Fatalf("state=0 probe got st=%v err=%v, want slotProbeIdle", st, err)
	}
}

func TestLiveLLM_HappyPathAnd128TokenHardCap(t *testing.T) {
	t.Parallel()

	var (
		mu          sync.Mutex
		gotPayload  chatCompletionRequest
		gotAuth     string
		maxInFlight int
		inFlight    int
	)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == DefaultLiveLLMSlotsPath {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `[{"id":0,"is_processing":false}]`)
			return
		}
		if r.URL.Path != DefaultLiveLLMChatPath {
			http.NotFound(w, r)
			return
		}
		mu.Lock()
		inFlight++
		if inFlight > maxInFlight {
			maxInFlight = inFlight
		}
		gotAuth = r.Header.Get("Authorization")
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &gotPayload)
		mu.Unlock()

		defer func() {
			mu.Lock()
			inFlight--
			mu.Unlock()
		}()

		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)

		// Keep-alive comment line must be ignored cleanly.
		_, _ = io.WriteString(w, ": keepalive\n\n")
		flusher.Flush()

		// Deliberately attempt to stream 160 tokens (> 128 hard cap) to test enforcement.
		for i := 0; i < 160; i++ {
			select {
			case <-r.Context().Done():
				return
			default:
			}
			_, _ = io.WriteString(w, sseDeltaJSON(fmt.Sprintf("w%d ", i), nil))
			flusher.Flush()
		}
		stop := "length"
		_, _ = io.WriteString(w, sseDeltaJSON("", &stop))
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer srv.Close()

	llm, err := NewLiveLLM(LiveLLMConfig{
		BaseURL:      srv.URL,
		AuthToken:    "llm-secret",
		SystemPrompt: "Be concise.",
		MaxTokens:    500, // Must clamp to turn.MaxAnswerTokens (128).
	})
	if err != nil {
		t.Fatalf("NewLiveLLM: %v", err)
	}

	// Supply 7 history entries -> must cap at turn.MaxSessionHistory (5).
	hist := make([]turn.Exchange, 7)
	for i := range hist {
		hist[i] = turn.Exchange{
			TurnID:        fmt.Sprintf("h-%d", i),
			UserText:      fmt.Sprintf("u-%d", i),
			AssistantText: fmt.Sprintf("a-%d", i),
		}
	}

	var emitted []string
	res, err := llm.Stream(context.Background(), turn.LLMRequest{
		SessionID:        "sess-cap",
		TurnID:           "turn-cap",
		Revision:         0,
		IsDraft:          false,
		MaxTokens:        999, // Must clamp to 128.
		Transcript:       "Explain briefly.",
		History:          hist,
		ProviderContext:  f1.ProviderContext{Summary: "Context summary."},
		RetryInstruction: "Stay brief.",
	}, func(tok string) error {
		emitted = append(emitted, tok)
		return nil
	})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	if len(emitted) != turn.MaxAnswerTokens || res.TokensEmitted != turn.MaxAnswerTokens {
		t.Fatalf("emitted=%d res.TokensEmitted=%d, want hard cap %d", len(emitted), res.TokensEmitted, turn.MaxAnswerTokens)
	}
	if res.FirstTokenNS == nil || res.BusyNS <= 0 || res.Canceled {
		t.Fatalf("unexpected result telemetry: %+v", res)
	}

	mu.Lock()
	p := gotPayload
	auth := gotAuth
	maxIF := maxInFlight
	mu.Unlock()

	if auth != "Bearer llm-secret" {
		t.Fatalf("Authorization=%q, want Bearer llm-secret", auth)
	}
	if maxIF != 1 {
		t.Fatalf("maxInFlight=%d, want 1", maxIF)
	}
	if !p.Stream || p.MaxTokens != 128 || p.NPredict != 128 || p.Temperature != 0 || p.TopP != 1 || p.Seed != DefaultLiveLLMSeed || !p.CachePrompt {
		t.Fatalf("non-deterministic request params: %+v", p)
	}
	// Expected messages: 1 system + 5*2 capped history + 1 current user = 12.
	if len(p.Messages) != 12 {
		t.Fatalf("len(Messages)=%d, want 12 (1 system + 5 exchanges + 1 user)", len(p.Messages))
	}
	if p.Messages[0].Role != "system" || !strings.Contains(p.Messages[0].Content, "Be concise.") || !strings.Contains(p.Messages[0].Content, "Context summary.") || !strings.Contains(p.Messages[0].Content, "Retry instruction: Stay brief.") {
		t.Fatalf("unexpected system prompt: %+v", p.Messages[0])
	}
	if p.Messages[1].Content != "u-2" {
		t.Fatalf("history cap kept wrong slice; first user message=%q, want u-2", p.Messages[1].Content)
	}
	if p.Messages[len(p.Messages)-1].Content != "Explain briefly." {
		t.Fatalf("last user message=%q, want Explain briefly.", p.Messages[len(p.Messages)-1].Content)
	}
}

func TestLiveLLM_CancelUnwindLagViaSlotsPoll(t *testing.T) {
	t.Parallel()

	const unwindLag = 70 * time.Millisecond

	var (
		slotBusy     atomic.Bool
		inFlight     atomic.Int32
		maxInFlight  atomic.Int32
		overlapCount atomic.Int32
	)

	firstTokSent := make(chan struct{})
	var firstTokOnce sync.Once

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == DefaultLiveLLMSlotsPath {
			busy := slotBusy.Load()
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `[{"id":0,"is_processing":%t}]`, busy)
			return
		}
		if r.URL.Path != DefaultLiveLLMChatPath {
			http.NotFound(w, r)
			return
		}
		_, _ = io.Copy(io.Discard, r.Body)

		// Verify strict non-overlapping server slot invariant: a new POST must NEVER
		// arrive while the previous request is still unwinding on the server.
		if !slotBusy.CompareAndSwap(false, true) {
			overlapCount.Add(1)
			http.Error(w, "slot still unwinding", http.StatusServiceUnavailable)
			return
		}
		cur := inFlight.Add(1)
		for {
			prev := maxInFlight.Load()
			if cur <= prev || maxInFlight.CompareAndSwap(prev, cur) {
				break
			}
		}
		defer inFlight.Add(-1)

		turnID := r.Header.Get("X-Ada-Turn-Id")
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)

		if turnID == "draft-cancel" {
			_, _ = io.WriteString(w, sseDeltaJSON("tok0 ", nil))
			flusher.Flush()
			_, _ = io.WriteString(w, sseDeltaJSON("tok1 ", nil))
			flusher.Flush()
			firstTokOnce.Do(func() { close(firstTokSent) })

			// Wait for client disconnect, then simulate real GPU/KV-cache unwind lag
			// BEFORE flipping slotBusy back to false.
			<-r.Context().Done()
			time.Sleep(unwindLag)
			slotBusy.Store(false)
			return
		}

		// Final turn completes cleanly.
		stop := "stop"
		_, _ = io.WriteString(w, sseDeltaJSON("final answer", &stop))
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		flusher.Flush()
		slotBusy.Store(false)
	}))
	defer srv.Close()

	llm, err := NewLiveLLM(LiveLLMConfig{
		BaseURL:            srv.URL,
		SlotReleaseMode:    SlotReleaseAuto,
		SlotPollInterval:   5 * time.Millisecond,
		SlotReleaseTimeout: 2 * time.Second,
	})
	if err != nil {
		t.Fatalf("NewLiveLLM: %v", err)
	}

	draftCtx, draftCancel := context.WithCancel(context.Background())
	var (
		draftRes     turn.LLMResult
		draftErr     error
		draftTokCnt  atomic.Int32
		finalRes     turn.LLMResult
		finalErr     error
		finalToks    []string
		wg           sync.WaitGroup
	)
	twoToksSeen := make(chan struct{})
	var twoToksOnce sync.Once

	wg.Add(1)
	go func() {
		defer wg.Done()
		draftRes, draftErr = llm.Stream(draftCtx, turn.LLMRequest{
			SessionID:  "s1",
			TurnID:     "draft-cancel",
			Revision:   1,
			IsDraft:    true,
			Transcript: "draft prompt",
		}, func(tok string) error {
			if draftTokCnt.Add(1) >= 2 {
				twoToksOnce.Do(func() { close(twoToksSeen) })
			}
			return nil
		})
	}()

	<-firstTokSent
	select {
	case <-twoToksSeen:
	case <-time.After(time.Second):
		t.Fatalf("timed out waiting for 2 draft tokens")
	}

	// Queue a final request while the draft holds the slot.
	wg.Add(1)
	go func() {
		defer wg.Done()
		finalRes, finalErr = llm.Stream(context.Background(), turn.LLMRequest{
			SessionID:  "s1",
			TurnID:     "final-after-unwind",
			Revision:   0,
			IsDraft:    false,
			Transcript: "final prompt",
		}, func(tok string) error {
			finalToks = append(finalToks, tok)
			return nil
		})
	}()

	// Wait until final is queued, then cancel the active draft.
	deadline := time.Now().Add(time.Second)
	for time.Now().Before(deadline) {
		f, _ := llm.slot.WaitingCounts()
		if f == 1 {
			break
		}
		time.Sleep(2 * time.Millisecond)
	}

	draftCancel()
	wg.Wait()

	if !errors.Is(draftErr, context.Canceled) {
		t.Fatalf("draftErr=%v, want context.Canceled", draftErr)
	}
	if !draftRes.Canceled || draftRes.CanceledAtNS == nil {
		t.Fatalf("draftRes missing cancel timestamps: %+v", draftRes)
	}
	if draftRes.CancelLagNS < int64(50*time.Millisecond) {
		t.Fatalf("CancelLagNS=%v, want >= 50ms (real measured /slots unwind lag)", time.Duration(draftRes.CancelLagNS))
	}
	if finalErr != nil || strings.Join(finalToks, "") != "final answer" {
		t.Fatalf("final call failed: toks=%v err=%v", finalToks, finalErr)
	}
	if finalRes.SlotWaitNS < int64(50*time.Millisecond) {
		t.Fatalf("final SlotWaitNS=%v, expected to wait across server unwind", time.Duration(finalRes.SlotWaitNS))
	}
	if overlapCount.Load() != 0 || maxInFlight.Load() != 1 {
		t.Fatalf("server overlap detected: overlap=%d maxInFlight=%d", overlapCount.Load(), maxInFlight.Load())
	}
	polls, _, unconf := llm.ReleaseStats()
	if polls < 2 || unconf != 0 {
		t.Fatalf("ReleaseStats polls=%d unconfirmed=%d, want polls>=2 unconfirmed=0", polls, unconf)
	}
}

func TestLiveLLM_CancelUnwindLagViaUnwindEOFWhenSlots404(t *testing.T) {
	t.Parallel()

	const unwindLag = 70 * time.Millisecond

	var (
		slotBusy     atomic.Bool
		overlapCount atomic.Int32
		tokensAfter  atomic.Int32
	)
	tok2Emitted := make(chan struct{})
	var once sync.Once

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == DefaultLiveLLMSlotsPath {
			http.NotFound(w, r) // Simulate OpenAI-compatible server without /slots.
			return
		}
		_, _ = io.Copy(io.Discard, r.Body)
		if !slotBusy.CompareAndSwap(false, true) {
			overlapCount.Add(1)
			http.Error(w, "slot busy", http.StatusServiceUnavailable)
			return
		}
		defer slotBusy.Store(false)

		turnID := r.Header.Get("X-Ada-Turn-Id")
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)

		if turnID == "draft-eof" {
			_, _ = io.WriteString(w, sseDeltaJSON("a ", nil))
			flusher.Flush()
			_, _ = io.WriteString(w, sseDeltaJSON("b ", nil))
			flusher.Flush()
			// Simulate server taking unwindLag before finishing and sending EOF.
			time.Sleep(unwindLag)
			_, _ = io.WriteString(w, sseDeltaJSON("late-must-not-emit ", nil))
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
			flusher.Flush()
			return
		}

		stop := "stop"
		_, _ = io.WriteString(w, sseDeltaJSON("ok-eof", &stop))
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer srv.Close()

	llm, err := NewLiveLLM(LiveLLMConfig{
		BaseURL:            srv.URL,
		SlotReleaseMode:    SlotReleaseAuto, // Auto-detects 404 -> unwind_eof.
		SlotReleaseTimeout: 2 * time.Second,
	})
	if err != nil {
		t.Fatalf("NewLiveLLM: %v", err)
	}

	draftCtx, draftCancel := context.WithCancel(context.Background())
	var (
		draftRes  turn.LLMResult
		draftErr  error
		finalRes  turn.LLMResult
		finalErr  error
		finalText string
		canceled  atomic.Bool
		wg        sync.WaitGroup
	)

	wg.Add(1)
	go func() {
		defer wg.Done()
		count := 0
		draftRes, draftErr = llm.Stream(draftCtx, turn.LLMRequest{
			TurnID:     "draft-eof",
			IsDraft:    true,
			Transcript: "draft eof prompt",
		}, func(tok string) error {
			if canceled.Load() {
				tokensAfter.Add(1)
			}
			count++
			if count == 2 {
				once.Do(func() { close(tok2Emitted) })
			}
			return nil
		})
	}()

	<-tok2Emitted
	canceled.Store(true)
	draftCancel()

	// Immediately launch final turn; it must wait for server unwind EOF before hitting server.
	wg.Add(1)
	go func() {
		defer wg.Done()
		finalRes, finalErr = llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "final-eof",
			IsDraft:    false,
			Transcript: "final eof prompt",
		}, func(tok string) error {
			finalText += tok
			return nil
		})
	}()

	wg.Wait()

	if !errors.Is(draftErr, context.Canceled) {
		t.Fatalf("draftErr=%v, want context.Canceled", draftErr)
	}
	if tokensAfter.Load() != 0 {
		t.Fatalf("emitted %d tokens after caller cancel, want 0", tokensAfter.Load())
	}
	if draftRes.CancelLagNS < int64(40*time.Millisecond) {
		t.Fatalf("CancelLagNS=%v, want >= 40ms (measured server EOF unwind)", time.Duration(draftRes.CancelLagNS))
	}
	if finalErr != nil || finalText != "ok-eof" || finalRes.TokensEmitted != 1 {
		t.Fatalf("final call failed: text=%q res=%+v err=%v", finalText, finalRes, finalErr)
	}
	if overlapCount.Load() != 0 {
		t.Fatalf("server overlapCount=%d, want 0", overlapCount.Load())
	}
	_, eofs, unconf := llm.ReleaseStats()
	if eofs < 1 || unconf != 0 {
		t.Fatalf("ReleaseStats eofs=%d unconfirmed=%d, want eofs>=1 unconfirmed=0", eofs, unconf)
	}
}

func TestLiveLLM_CancelBeforeHeadersPreTTFT(t *testing.T) {
	t.Parallel()

	for _, mode := range []SlotReleaseMode{SlotReleasePollSlots, SlotReleaseUnwindEOF} {
		t.Run(string(mode), func(t *testing.T) {
			var slotBusy atomic.Bool
			var overlap atomic.Int32
			entered := make(chan struct{})
			serverDone := make(chan struct{})
			var once sync.Once

			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == DefaultLiveLLMSlotsPath {
					w.Header().Set("Content-Type", "application/json")
					_, _ = fmt.Fprintf(w, `[{"id":0,"is_processing":%t}]`, slotBusy.Load())
					return
				}
				// Drain request body (as llama-server reads JSON payload before eval)
				// so Go net/http activates connection close detection on r.Context().Done().
				_, _ = io.Copy(io.Discard, r.Body)
				if !slotBusy.CompareAndSwap(false, true) {
					overlap.Add(1)
					http.Error(w, "slot busy", http.StatusServiceUnavailable)
					return
				}
				if r.Header.Get("X-Ada-Turn-Id") == "pre-ttft" {
					once.Do(func() { close(entered) })
					if mode == SlotReleasePollSlots {
						select {
						case <-r.Context().Done():
						case <-serverDone:
						}
						time.Sleep(50 * time.Millisecond)
						slotBusy.Store(false)
						return
					}
					// unwind_eof mode: hold before headers, then emit fast EOF.
					time.Sleep(60 * time.Millisecond)
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, "data: [DONE]\n\n")
					slotBusy.Store(false)
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				stop := "stop"
				_, _ = io.WriteString(w, sseDeltaJSON("after-pre-ttft", &stop))
				_, _ = io.WriteString(w, "data: [DONE]\n\n")
				slotBusy.Store(false)
			}))
			defer func() {
				close(serverDone)
				srv.Close()
			}()

			llm, err := NewLiveLLM(LiveLLMConfig{
				BaseURL:            srv.URL,
				SlotReleaseMode:    mode,
				SlotPollInterval:   5 * time.Millisecond,
				SlotReleaseTimeout: 2 * time.Second,
			})
			if err != nil {
				t.Fatalf("NewLiveLLM: %v", err)
			}

			ctx, cancel := context.WithCancel(context.Background())
			var (
				res1 turn.LLMResult
				err1 error
				wg   sync.WaitGroup
			)
			wg.Add(1)
			go func() {
				defer wg.Done()
				res1, err1 = llm.Stream(ctx, turn.LLMRequest{
					TurnID:     "pre-ttft",
					IsDraft:    true,
					Transcript: "wait before headers",
				}, func(tok string) error { return nil })
			}()

			<-entered
			cancel()
			wg.Wait()

			if !errors.Is(err1, context.Canceled) || errors.Is(err1, ErrSlotReleaseUnconfirmed) || llm.SlotUncertain() || !res1.Canceled || res1.FirstTokenNS != nil {
				t.Fatalf("pre-ttft result unexpected: res=%+v err=%v uncertain=%t", res1, err1, llm.SlotUncertain())
			}
			if res1.CancelLagNS < int64(30*time.Millisecond) {
				t.Fatalf("pre-ttft CancelLagNS=%v, want >= 30ms", time.Duration(res1.CancelLagNS))
			}

			var out string
			_, err2 := llm.Stream(context.Background(), turn.LLMRequest{
				TurnID:     "next-turn",
				IsDraft:    false,
				Transcript: "next",
			}, func(tok string) error {
				out += tok
				return nil
			})
			if err2 != nil || out != "after-pre-ttft" || overlap.Load() != 0 {
				t.Fatalf("post-cancel call failed: out=%q err=%v overlap=%d", out, err2, overlap.Load())
			}
		})
	}
}

func TestLiveLLM_SlotReleaseTimeoutFailClosedAndReconcile(t *testing.T) {
	t.Parallel()

	var (
		slotBusy  atomic.Bool
		postCount atomic.Int32
	)
	tokSent := make(chan struct{})
	var once sync.Once

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == DefaultLiveLLMSlotsPath {
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `[{"id":0,"is_processing":%t}]`, slotBusy.Load())
			return
		}
		postCount.Add(1)
		_, _ = io.Copy(io.Discard, r.Body)
		if r.Header.Get("X-Ada-Turn-Id") == "wedged" {
			slotBusy.Store(true)
			w.Header().Set("Content-Type", "text/event-stream")
			flusher, _ := w.(http.Flusher)
			_, _ = io.WriteString(w, sseDeltaJSON("tok", nil))
			flusher.Flush()
			once.Do(func() { close(tokSent) })
			<-r.Context().Done()
			// Leave slotBusy = true to trigger SlotReleaseTimeout!
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		stop := "stop"
		_, _ = io.WriteString(w, sseDeltaJSON("recovered", &stop))
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()

	llm, err := NewLiveLLM(LiveLLMConfig{
		BaseURL:            srv.URL,
		SlotReleaseMode:    SlotReleasePollSlots,
		SlotPollInterval:   5 * time.Millisecond,
		SlotReleaseTimeout: 70 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("NewLiveLLM: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		<-tokSent
		cancel()
	}()

	res1, err1 := llm.Stream(ctx, turn.LLMRequest{
		TurnID:     "wedged",
		IsDraft:    true,
		Transcript: "wedge me",
	}, func(tok string) error { return nil })
	if !errors.Is(err1, context.Canceled) || !errors.Is(err1, ErrSlotReleaseUnconfirmed) {
		t.Fatalf("err1=%v, want joined context.Canceled + ErrSlotReleaseUnconfirmed", err1)
	}
	if res1.SlotReleasedNS != 0 || res1.CancelLagNS != 0 {
		t.Fatalf("unconfirmed release must not report confirmed timestamps: res1=%+v", res1)
	}
	if !llm.SlotUncertain() {
		t.Fatalf("expected SlotUncertain() == true after unconfirmed release")
	}

	// Next call while slot is STILL busy must fail closed with ErrSlotUncertain WITHOUT hitting POST /v1/chat/completions.
	res2, err2 := llm.Stream(context.Background(), turn.LLMRequest{
		TurnID:     "blocked-while-uncertain",
		IsDraft:    false,
		Transcript: "should not post",
	}, func(tok string) error { return nil })
	if !errors.Is(err2, ErrSlotUncertain) {
		t.Fatalf("err2=%v, want ErrSlotUncertain", err2)
	}
	if res2.SlotReleasedNS != 0 {
		t.Fatalf("uncertain rejection must not report SlotReleasedNS: res2=%+v", res2)
	}
	if postCount.Load() != 1 {
		t.Fatalf("postCount=%d, want 1 (must not POST while slot uncertain)", postCount.Load())
	}

	// Now upstream finishes unwinding; next call reconciles via /slots and succeeds cleanly!
	slotBusy.Store(false)
	var got string
	res3, err3 := llm.Stream(context.Background(), turn.LLMRequest{
		TurnID:     "reconciled",
		IsDraft:    false,
		Transcript: "recover now",
	}, func(tok string) error {
		got += tok
		return nil
	})
	if err3 != nil || got != "recovered" || llm.SlotUncertain() || res3.SlotReleasedNS <= 0 {
		t.Fatalf("recovery failed: got=%q res3=%+v err=%v uncertain=%t", got, res3, err3, llm.SlotUncertain())
	}
	if postCount.Load() != 2 {
		t.Fatalf("postCount=%d, want 2", postCount.Load())
	}
}

func TestLiveLLM_ErrorsInvalidTokensTimeoutsAndTruncatedStream(t *testing.T) {
	t.Parallel()

	var mode atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == DefaultLiveLLMSlotsPath {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `[{"id":0,"is_processing":false}]`)
			return
		}
		switch mode.Load() {
		case 0: // HTTP 500
			http.Error(w, "oom", http.StatusInternalServerError)
		case 1: // Malformed SSE JSON
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {bad-json\n\n")
		case 2: // Upstream error frame
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, `data: {"error":{"message":"context overflow"}}`+"\n\n")
		case 3: // NUL byte in token
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\\u0000\"}}]}\n\n")
		case 4: // Unpaired surrogate decoded to replacement rune
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"bad\\uD800\"}}]}\n\n")
		case 5: // Raw invalid UTF-8 bytes in SSE payload
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\xff\xfe\"}}]}\n\n"))
		case 6: // Truncated EOF without [DONE] or finish_reason
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, sseDeltaJSON("partial ", nil))
		case 7: // Oversized SSE line (> MaxSSELineBytes)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: "+strings.Repeat("x", 512)+"\n\n")
		case 8: // Request timeout
			_, _ = io.Copy(io.Discard, r.Body)
			w.Header().Set("Content-Type", "text/event-stream")
			select {
			case <-r.Context().Done():
			case <-time.After(2 * time.Second):
			}
		}
	}))
	defer srv.Close()

	llm, err := NewLiveLLM(LiveLLMConfig{
		BaseURL:            srv.URL,
		MaxSSELineBytes:    128,
		RequestTimeout:     250 * time.Millisecond,
		SlotReleaseMode:    SlotReleaseAuto,
		SlotPollInterval:   5 * time.Millisecond,
		SlotReleaseTimeout: 500 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("NewLiveLLM: %v", err)
	}

	if _, err := llm.Stream(context.Background(), turn.LLMRequest{Transcript: "hi"}, nil); !errors.Is(err, ErrNilEmitter) {
		t.Fatalf("nil emitter err=%v, want ErrNilEmitter", err)
	}
	if _, err := llm.Stream(context.Background(), turn.LLMRequest{Transcript: "   "}, func(string) error { return nil }); !errors.Is(err, ErrEmptyPrompt) {
		t.Fatalf("empty prompt err=%v, want ErrEmptyPrompt", err)
	}

	wants := []error{
		ErrHTTPStatus,
		ErrInvalidSSE,
		ErrInvalidSSE,
		ErrInvalidToken,
		ErrInvalidToken,
		ErrInvalidToken,
		ErrInvalidSSE,
		ErrResponseTooLarge,
		context.DeadlineExceeded,
	}
	for i, want := range wants {
		mode.Store(int32(i))
		_, err := llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     fmt.Sprintf("err-%d", i),
			Transcript: "test error",
		}, func(string) error { return nil })
		if !errors.Is(err, want) {
			t.Fatalf("mode %d: got err=%v, want %v", i, err, want)
		}
	}
}

func TestLiveProviders_EndToEndTurnEngineLoopback(t *testing.T) {
	t.Parallel()

	asrSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.Header.Get("X-Ada-Draft") == "true" {
			_, _ = io.WriteString(w, `{"text":"Suggest a melody for cello"}`)
			return
		}
		_, _ = io.WriteString(w, `{"text":"Suggest a melody for cello actually make it piano."}`)
	}))
	defer asrSrv.Close()

	var slotBusy atomic.Bool
	llmSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == DefaultLiveLLMSlotsPath {
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `[{"id":0,"is_processing":%t}]`, slotBusy.Load())
			return
		}
		slotBusy.Store(true)
		defer slotBusy.Store(false)
		_, _ = io.Copy(io.Discard, r.Body)

		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		if r.Header.Get("X-Ada-Draft") == "true" {
			_, _ = io.WriteString(w, sseDeltaJSON("Try a warm cello phrase.", nil))
			flusher.Flush()
			select {
			case <-r.Context().Done():
				time.Sleep(25 * time.Millisecond)
				return
			case <-time.After(150 * time.Millisecond):
			}
		} else {
			stop := "stop"
			_, _ = io.WriteString(w, sseDeltaJSON("Try a bright ", nil))
			flusher.Flush()
			_, _ = io.WriteString(w, sseDeltaJSON("piano arpeggio.", &stop))
			flusher.Flush()
		}
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer llmSrv.Close()

	clk := turn.NewRealClock()
	asr, err := NewLiveASR(LiveASRConfig{Endpoint: asrSrv.URL, Clock: clk})
	if err != nil {
		t.Fatalf("NewLiveASR: %v", err)
	}
	llm, err := NewLiveLLM(LiveLLMConfig{
		BaseURL:            llmSrv.URL,
		Clock:              clk,
		SlotPollInterval:   5 * time.Millisecond,
		SlotReleaseTimeout: 2 * time.Second,
	})
	if err != nil {
		t.Fatalf("NewLiveLLM: %v", err)
	}

	cfg := turn.SpeculativeEngineConfig(capture.ArmP300)
	cfg.Clock = clk
	cfg.ASR = asr
	cfg.LLM = llm
	engine := turn.NewEngine(cfg)

	sessID, _, _ := engine.NewSession("user-1")
	engine.SetF2Readiness(sessID, true, nil)
	turnID := turn.NewUUID()

	prevResp, err := engine.Preview(turn.PreviewRequest{
		Version:   turn.ProtocolVersion,
		UserID:    "user-1",
		SessionID: sessID,
		TurnID:    turnID,
		Revision:  1,
		Arm:       capture.ArmP300,
		Model:     turn.DefaultQwenModelID,
		Source:    "mic",
		WAV:       makeValidWAV(t, "preview-cello", 200),
	})
	if err != nil || !prevResp.Admitted {
		t.Fatalf("Preview failed: resp=%+v err=%v", prevResp, err)
	}

	time.Sleep(30 * time.Millisecond)
	if err := engine.Revoke(turn.RevokeRequest{
		Version:   turn.ProtocolVersion,
		SessionID: sessID,
		TurnID:    turnID,
		Revision:  1,
	}); err != nil {
		t.Fatalf("Revoke: %v", err)
	}

	var (
		heardText  string
		answerText strings.Builder
		events     []turn.StreamEvent
	)
	tel, err := engine.Ask(context.Background(), turn.AskRequest{
		Version:   turn.ProtocolVersion,
		UserID:    "user-1",
		SessionID: sessID,
		TurnID:    turnID,
		Arm:       capture.ArmP300,
		Model:     turn.DefaultQwenModelID,
		Source:    "mic",
		WAV:       makeValidWAV(t, "final-piano", 220),
	}, func(ev turn.StreamEvent) error {
		events = append(events, ev)
		switch ev.Type {
		case turn.EventHeard:
			heardText = ev.Text
		case turn.EventDelta:
			answerText.WriteString(ev.Text)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("Ask: %v", err)
	}
	if heardText != "Suggest a melody for cello actually make it piano." {
		t.Fatalf("heardText=%q", heardText)
	}
	if !strings.Contains(answerText.String(), "piano arpeggio.") {
		t.Fatalf("answerText=%q, want piano arpeggio.", answerText.String())
	}
	if len(events) == 0 || events[len(events)-1].Type != turn.EventEnd {
		t.Fatalf("expected EventEnd terminal event, got %+v", events)
	}
	if tel.TokensEmitted < 2 || tel.ASRBusyMS <= 0 || tel.QwenBusyMS <= 0 || tel.PreviewRevoked < 1 {
		t.Fatalf("unexpected TurnTelemetry: %+v", tel)
	}
	if llm.SlotUncertain() {
		t.Fatalf("expected clean slot state after end-to-end turn")
	}
}

func TestLiveLLM_PriorityPreemptionAndEmitterAbortUnwind(t *testing.T) {
	t.Parallel()

	activeEntered := make(chan struct{})
	releaseActive := make(chan struct{})
	var (
		mu          sync.Mutex
		order       []string
		inFlight    int
		maxInFlight int
		slotBusy    atomic.Bool
	)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == DefaultLiveLLMSlotsPath {
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `[{"id":0,"is_processing":%t}]`, slotBusy.Load())
			return
		}
		turnID := r.Header.Get("X-Ada-Turn-Id")
		_, _ = io.Copy(io.Discard, r.Body)
		slotBusy.Store(true)
		mu.Lock()
		inFlight++
		if inFlight > maxInFlight {
			maxInFlight = inFlight
		}
		order = append(order, turnID)
		mu.Unlock()
		defer func() {
			mu.Lock()
			inFlight--
			mu.Unlock()
		}()

		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)

		if turnID == "llm-active" {
			_, _ = io.WriteString(w, sseDeltaJSON("first ", nil))
			flusher.Flush()
			close(activeEntered)
			<-releaseActive
			<-r.Context().Done()
			time.Sleep(30 * time.Millisecond)
			slotBusy.Store(false)
			return
		}
		stop := "stop"
		_, _ = io.WriteString(w, sseDeltaJSON(turnID, &stop))
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		flusher.Flush()
		slotBusy.Store(false)
	}))
	defer srv.Close()

	llm, err := NewLiveLLM(LiveLLMConfig{
		BaseURL:            srv.URL,
		SlotReleaseMode:    SlotReleasePollSlots,
		SlotPollInterval:   5 * time.Millisecond,
		SlotReleaseTimeout: 2 * time.Second,
	})
	if err != nil {
		t.Fatalf("NewLiveLLM: %v", err)
	}

	errStopEmit := errors.New("emitter stop")
	canAbort := make(chan struct{})
	var (
		errActive error
		resFinal  string
		errFinal  error
		resDraft2 string
		errDraft2 error
		wg        sync.WaitGroup
	)

	wg.Add(1)
	go func() {
		defer wg.Done()
		_, errActive = llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "llm-active",
			IsDraft:    true,
			Transcript: "active",
		}, func(tok string) error {
			<-canAbort
			close(releaseActive)
			return errStopEmit
		})
	}()
	<-activeEntered

	wg.Add(2)
	go func() {
		defer wg.Done()
		_, errDraft2 = llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "llm-draft-queued",
			IsDraft:    true,
			Transcript: "draft2",
		}, func(tok string) error {
			resDraft2 += tok
			return nil
		})
	}()
	go func() {
		defer wg.Done()
		_, errFinal = llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "llm-final-preempt",
			IsDraft:    false,
			Transcript: "final1",
		}, func(tok string) error {
			resFinal += tok
			return nil
		})
	}()

	// Deterministically wait until both waiters are queued before aborting active call.
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		f, d := llm.slot.WaitingCounts()
		if f == 1 && d == 1 {
			break
		}
		time.Sleep(2 * time.Millisecond)
	}
	if f, d := llm.slot.WaitingCounts(); f != 1 || d != 1 {
		t.Fatalf("expected 1 final and 1 draft queued, got finals=%d drafts=%d", f, d)
	}
	close(canAbort)

	wg.Wait()

	if !errors.Is(errActive, errStopEmit) {
		t.Fatalf("errActive=%v, want errStopEmit", errActive)
	}
	if errFinal != nil || resFinal != "llm-final-preempt" {
		t.Fatalf("final failed: res=%q err=%v", resFinal, errFinal)
	}
	if errDraft2 != nil || resDraft2 != "llm-draft-queued" {
		t.Fatalf("draft2 failed: res=%q err=%v", resDraft2, errDraft2)
	}

	mu.Lock()
	gotMax := maxInFlight
	gotOrder := append([]string(nil), order...)
	mu.Unlock()
	if gotMax != 1 {
		t.Fatalf("maxInFlight=%d, want 1", gotMax)
	}
	wantOrder := []string{"llm-active", "llm-final-preempt", "llm-draft-queued"}
	if strings.Join(gotOrder, ",") != strings.Join(wantOrder, ",") {
		t.Fatalf("order=%v, want %v (final must preempt queued draft)", gotOrder, wantOrder)
	}
}

func TestLiveLLM_UnwindEOFTimeoutMarksSlotUncertain(t *testing.T) {
	t.Parallel()

	tokSent := make(chan struct{})
	releaseServer := make(chan struct{})
	var once sync.Once

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == DefaultLiveLLMSlotsPath {
			http.NotFound(w, r)
			return
		}
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		_, _ = io.WriteString(w, sseDeltaJSON("tok", nil))
		flusher.Flush()
		once.Do(func() { close(tokSent) })
		select {
		case <-r.Context().Done():
		case <-releaseServer:
		}
	}))
	defer func() {
		close(releaseServer)
		srv.Close()
	}()

	llm, err := NewLiveLLM(LiveLLMConfig{
		BaseURL:            srv.URL,
		SlotReleaseMode:    SlotReleaseUnwindEOF,
		SlotReleaseTimeout: 60 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("NewLiveLLM: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		<-tokSent
		cancel()
	}()

	res, err := llm.Stream(ctx, turn.LLMRequest{
		TurnID:     "eof-timeout",
		IsDraft:    true,
		Transcript: "hang",
	}, func(tok string) error { return nil })
	if !errors.Is(err, context.Canceled) || !errors.Is(err, ErrSlotReleaseUnconfirmed) {
		t.Fatalf("got err=%v, want context.Canceled + ErrSlotReleaseUnconfirmed", err)
	}
	if res.SlotReleasedNS != 0 || res.CancelLagNS != 0 {
		t.Fatalf("unconfirmed unwind_eof timeout must not report release timestamp: res=%+v", res)
	}
	if !llm.SlotUncertain() {
		t.Fatalf("expected SlotUncertain() == true after unwind_eof timeout")
	}
	_, _, unconf := llm.ReleaseStats()
	if unconf != 1 {
		t.Fatalf("unconfirmed=%d, want 1", unconf)
	}
}

func TestLiveLLM_PreHeaderTimeoutAutoSlotsProbeFailureFailClosedAndReconcile(t *testing.T) {
	t.Parallel()

	// slotsMode: 0 = HTTP 500 error, 1 = busy (is_processing:true), 2 = idle (is_processing:false)
	var (
		slotsMode atomic.Int32
		postCount atomic.Int32
	)
	post1Entered := make(chan struct{})
	var post1Once sync.Once
	releaseStalled := make(chan struct{})

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == DefaultLiveLLMSlotsPath {
			switch slotsMode.Load() {
			case 0:
				http.Error(w, "slots backend fault", http.StatusInternalServerError)
			case 1:
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `[{"id":0,"is_processing":true}]`)
			default:
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `[{"id":0,"is_processing":false}]`)
			}
			return
		}
		n := postCount.Add(1)
		_, _ = io.Copy(io.Discard, r.Body)
		if n == 1 {
			post1Once.Do(func() { close(post1Entered) })
			// Accept POST and delay headers past RequestTimeout without writing headers.
			select {
			case <-r.Context().Done():
			case <-releaseStalled:
			}
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		stop := "stop"
		_, _ = io.WriteString(w, sseDeltaJSON("reconciled-after-probe-err", &stop))
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer func() {
		close(releaseStalled)
		srv.Close()
	}()

	llm, err := NewLiveLLM(LiveLLMConfig{
		BaseURL:            srv.URL,
		SlotReleaseMode:    SlotReleaseAuto,
		RequestTimeout:     150 * time.Millisecond,
		SlotPollInterval:   5 * time.Millisecond,
		SlotReleaseTimeout: 70 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("NewLiveLLM: %v", err)
	}

	// Call 1: pre-header RequestTimeout while /slots returns HTTP 500.
	// Must fail closed: mark uncertain, join ErrSlotReleaseUnconfirmed, and NOT report SlotReleasedNS.
	res1, err1 := llm.Stream(context.Background(), turn.LLMRequest{
		TurnID:     "auto-probe-err-1",
		Transcript: "stalled pre-header",
	}, func(string) error { return nil })
	select {
	case <-post1Entered:
	default:
		t.Fatalf("server never accepted POST #1 before RequestTimeout")
	}
	if !errors.Is(err1, context.DeadlineExceeded) || !errors.Is(err1, ErrSlotReleaseUnconfirmed) {
		t.Fatalf("call 1 err=%v, want DeadlineExceeded + ErrSlotReleaseUnconfirmed", err1)
	}
	if res1.SlotReleasedNS != 0 || res1.CancelLagNS != 0 {
		t.Fatalf("call 1 must not report confirmed SlotReleasedNS: %+v", res1)
	}
	if !llm.SlotUncertain() || postCount.Load() != 1 {
		t.Fatalf("after call 1: uncertain=%t postCount=%d, want true and 1", llm.SlotUncertain(), postCount.Load())
	}

	// Call 2: while /slots still returns 500 -> fail closed with ErrSlotUncertain, ZERO second POST.
	res2, err2 := llm.Stream(context.Background(), turn.LLMRequest{
		TurnID:     "auto-probe-err-2",
		Transcript: "blocked while 500",
	}, func(string) error { return nil })
	if !errors.Is(err2, ErrSlotUncertain) || res2.SlotReleasedNS != 0 || postCount.Load() != 1 {
		t.Fatalf("call 2 got res=%+v err=%v postCount=%d, want ErrSlotUncertain and postCount=1", res2, err2, postCount.Load())
	}

	// Call 3: /slots returns 200 but still busy -> fail closed with ErrSlotUncertain, ZERO second POST.
	slotsMode.Store(1)
	res3, err3 := llm.Stream(context.Background(), turn.LLMRequest{
		TurnID:     "auto-probe-err-3",
		Transcript: "blocked while busy",
	}, func(string) error { return nil })
	if !errors.Is(err3, ErrSlotUncertain) || res3.SlotReleasedNS != 0 || postCount.Load() != 1 {
		t.Fatalf("call 3 got res=%+v err=%v postCount=%d, want ErrSlotUncertain and postCount=1", res3, err3, postCount.Load())
	}

	// Call 4: /slots confirms idle -> reconciles, clears uncertain, issues second POST, and confirms release.
	slotsMode.Store(2)
	var out string
	res4, err4 := llm.Stream(context.Background(), turn.LLMRequest{
		TurnID:     "auto-probe-err-4",
		Transcript: "recover cleanly",
	}, func(tok string) error {
		out += tok
		return nil
	})
	if err4 != nil || out != "reconciled-after-probe-err" || llm.SlotUncertain() || res4.SlotReleasedNS <= 0 || postCount.Load() != 2 {
		t.Fatalf("call 4 recovery failed: out=%q res=%+v err=%v uncertain=%t postCount=%d", out, res4, err4, llm.SlotUncertain(), postCount.Load())
	}
}

func TestLiveLLM_PreHeaderTimeoutEOFOnlyAndAuto404FailClosed(t *testing.T) {
	t.Parallel()

	t.Run("unwind_eof_timeout_blocks_second_post", func(t *testing.T) {
		var postCount atomic.Int32
		post1Entered := make(chan struct{})
		var post1Once sync.Once
		releaseStalled := make(chan struct{})

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			postCount.Add(1)
			_, _ = io.Copy(io.Discard, r.Body)
			post1Once.Do(func() { close(post1Entered) })
			select {
			case <-r.Context().Done():
			case <-releaseStalled:
			}
		}))
		defer func() {
			close(releaseStalled)
			srv.Close()
		}()

		llm, err := NewLiveLLM(LiveLLMConfig{
			BaseURL:            srv.URL,
			SlotReleaseMode:    SlotReleaseUnwindEOF,
			RequestTimeout:     150 * time.Millisecond,
			SlotReleaseTimeout: 70 * time.Millisecond,
		})
		if err != nil {
			t.Fatalf("NewLiveLLM: %v", err)
		}

		res1, err1 := llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "eof-preheader-1",
			Transcript: "stalled eof-only",
		}, func(string) error { return nil })
		select {
		case <-post1Entered:
		default:
			t.Fatalf("server never accepted POST #1 before RequestTimeout")
		}
		if !errors.Is(err1, context.DeadlineExceeded) || !errors.Is(err1, ErrSlotReleaseUnconfirmed) {
			t.Fatalf("call 1 err=%v, want DeadlineExceeded + ErrSlotReleaseUnconfirmed", err1)
		}
		if res1.SlotReleasedNS != 0 || !llm.SlotUncertain() || postCount.Load() != 1 {
			t.Fatalf("call 1 state invalid: res=%+v uncertain=%t postCount=%d", res1, llm.SlotUncertain(), postCount.Load())
		}

		// Subsequent call must fail closed with ErrSlotUncertain and NEVER dispatch a second POST.
		res2, err2 := llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "eof-preheader-2",
			Transcript: "must not post",
		}, func(string) error { return nil })
		if !errors.Is(err2, ErrSlotUncertain) || res2.SlotReleasedNS != 0 || postCount.Load() != 1 {
			t.Fatalf("call 2 got res=%+v err=%v postCount=%d, want ErrSlotUncertain and postCount=1", res2, err2, postCount.Load())
		}
	})

	t.Run("auto_slots_404_timeout_blocks_until_slots_reconciles", func(t *testing.T) {
		var (
			slotsEnabled atomic.Bool
			postCount    atomic.Int32
		)
		post1Entered := make(chan struct{})
		var post1Once sync.Once
		releaseStalled := make(chan struct{})

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == DefaultLiveLLMSlotsPath {
				if !slotsEnabled.Load() {
					http.NotFound(w, r)
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `[{"id":0,"is_processing":false}]`)
				return
			}
			n := postCount.Add(1)
			_, _ = io.Copy(io.Discard, r.Body)
			if n == 1 {
				post1Once.Do(func() { close(post1Entered) })
				select {
				case <-r.Context().Done():
				case <-releaseStalled:
				}
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			stop := "stop"
			_, _ = io.WriteString(w, sseDeltaJSON("after-404-reconcile", &stop))
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		}))
		defer func() {
			close(releaseStalled)
			srv.Close()
		}()

		llm, err := NewLiveLLM(LiveLLMConfig{
			BaseURL:            srv.URL,
			SlotReleaseMode:    SlotReleaseAuto,
			RequestTimeout:     150 * time.Millisecond,
			SlotPollInterval:   5 * time.Millisecond,
			SlotReleaseTimeout: 70 * time.Millisecond,
		})
		if err != nil {
			t.Fatalf("NewLiveLLM: %v", err)
		}

		res1, err1 := llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "auto-404-1",
			Transcript: "stalled with 404 slots",
		}, func(string) error { return nil })
		select {
		case <-post1Entered:
		default:
			t.Fatalf("server never accepted POST #1 before RequestTimeout")
		}
		if !errors.Is(err1, context.DeadlineExceeded) || !errors.Is(err1, ErrSlotReleaseUnconfirmed) || res1.SlotReleasedNS != 0 || !llm.SlotUncertain() {
			t.Fatalf("call 1 unexpected: res=%+v err=%v uncertain=%t", res1, err1, llm.SlotUncertain())
		}

		// While /slots returns 404, no second POST may be dispatched.
		res2, err2 := llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "auto-404-2",
			Transcript: "blocked while 404",
		}, func(string) error { return nil })
		if !errors.Is(err2, ErrSlotUncertain) || res2.SlotReleasedNS != 0 || postCount.Load() != 1 {
			t.Fatalf("call 2 unexpected: res=%+v err=%v postCount=%d", res2, err2, postCount.Load())
		}

		// Once /slots becomes available and confirms idle, reconciliation succeeds and permits the second POST.
		slotsEnabled.Store(true)
		var out string
		res3, err3 := llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "auto-404-3",
			Transcript: "reconciled",
		}, func(tok string) error {
			out += tok
			return nil
		})
		if err3 != nil || out != "after-404-reconcile" || llm.SlotUncertain() || res3.SlotReleasedNS <= 0 || postCount.Load() != 2 {
			t.Fatalf("call 3 reconciliation failed: out=%q res=%+v err=%v uncertain=%t postCount=%d", out, res3, err3, llm.SlotUncertain(), postCount.Load())
		}
	})

	t.Run("unwind_eof_preheader_cancel_abrupt_close_fails_closed", func(t *testing.T) {
		var postCount atomic.Int32
		entered := make(chan struct{})
		dropConn := make(chan struct{})
		var once sync.Once

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			postCount.Add(1)
			once.Do(func() { close(entered) })
			<-dropConn
			if hj, ok := w.(http.Hijacker); ok {
				if conn, _, err := hj.Hijack(); err == nil {
					_ = conn.Close()
					return
				}
			}
		}))
		defer srv.Close()

		llm, err := NewLiveLLM(LiveLLMConfig{
			BaseURL:            srv.URL,
			SlotReleaseMode:    SlotReleaseUnwindEOF,
			SlotReleaseTimeout: 500 * time.Millisecond,
		})
		if err != nil {
			t.Fatalf("NewLiveLLM: %v", err)
		}

		ctx, cancel := context.WithCancel(context.Background())
		var (
			res1 turn.LLMResult
			err1 error
			wg   sync.WaitGroup
		)
		wg.Add(1)
		go func() {
			defer wg.Done()
			res1, err1 = llm.Stream(ctx, turn.LLMRequest{
				TurnID:     "eof-drop-1",
				IsDraft:    true,
				Transcript: "abrupt close",
			}, func(string) error { return nil })
		}()

		<-entered
		cancel()
		time.Sleep(15 * time.Millisecond)
		close(dropConn)
		wg.Wait()

		if !errors.Is(err1, context.Canceled) || !errors.Is(err1, ErrSlotReleaseUnconfirmed) || res1.SlotReleasedNS != 0 || res1.CancelLagNS != 0 || !llm.SlotUncertain() {
			t.Fatalf("abrupt pre-header close unexpected: res=%+v err=%v uncertain=%t", res1, err1, llm.SlotUncertain())
		}

		// Subsequent call must fail closed without a second POST.
		res2, err2 := llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "eof-drop-2",
			Transcript: "must not post",
		}, func(string) error { return nil })
		if !errors.Is(err2, ErrSlotUncertain) || res2.SlotReleasedNS != 0 || postCount.Load() != 1 {
			t.Fatalf("post-drop call unexpected: res=%+v err=%v postCount=%d", res2, err2, postCount.Load())
		}
	})
}

func TestLiveLLM_Non200OversizedStalledAndTruncatedBodiesFailClosed(t *testing.T) {
	t.Parallel()

	t.Run("non200_flushes_4096_then_stalls_auto_404_and_reconciles", func(t *testing.T) {
		var (
			slotsEnabled atomic.Bool
			postCount    atomic.Int32
		)
		releaseStalled := make(chan struct{})

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == DefaultLiveLLMSlotsPath {
				if !slotsEnabled.Load() {
					http.NotFound(w, r)
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `[{"id":0,"is_processing":false}]`)
				return
			}
			_, _ = io.Copy(io.Discard, r.Body)
			if postCount.Add(1) == 1 {
				w.WriteHeader(http.StatusInternalServerError)
				flusher, _ := w.(http.Flusher)
				// Flush exactly 4096 bytes then stall without reaching EOF.
				_, _ = io.WriteString(w, strings.Repeat("E", DefaultMaxNon200SnippetBytes))
				flusher.Flush()
				select {
				case <-r.Context().Done():
				case <-releaseStalled:
				}
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			stop := "stop"
			_, _ = io.WriteString(w, sseDeltaJSON("reconciled-after-stalled-500", &stop))
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		}))
		defer func() {
			close(releaseStalled)
			srv.Close()
		}()

		llm, err := NewLiveLLM(LiveLLMConfig{
			BaseURL:            srv.URL,
			SlotReleaseMode:    SlotReleaseAuto,
			RequestTimeout:     2 * time.Second,
			SlotPollInterval:   5 * time.Millisecond,
			SlotReleaseTimeout: 70 * time.Millisecond,
		})
		if err != nil {
			t.Fatalf("NewLiveLLM: %v", err)
		}

		res1, err1 := llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "stalled-500-1",
			Transcript: "trigger stalled 500",
		}, func(string) error { return nil })
		if !errors.Is(err1, ErrHTTPStatus) || !errors.Is(err1, ErrSlotReleaseUnconfirmed) {
			t.Fatalf("call 1 err=%v, want ErrHTTPStatus + ErrSlotReleaseUnconfirmed", err1)
		}
		if res1.SlotReleasedNS != 0 || res1.CancelLagNS != 0 || !llm.SlotUncertain() || postCount.Load() != 1 {
			t.Fatalf("call 1 unexpected state: res=%+v uncertain=%t postCount=%d", res1, llm.SlotUncertain(), postCount.Load())
		}

		// While /slots is unsupported (404), next call must fail closed with ZERO second POST.
		res2, err2 := llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "stalled-500-2",
			Transcript: "blocked before reconcile",
		}, func(string) error { return nil })
		if !errors.Is(err2, ErrSlotUncertain) || res2.SlotReleasedNS != 0 || postCount.Load() != 1 {
			t.Fatalf("call 2 unexpected: res=%+v err=%v postCount=%d", res2, err2, postCount.Load())
		}

		// Once /slots reports idle, reconciliation succeeds and permits the second POST.
		slotsEnabled.Store(true)
		var out string
		res3, err3 := llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "stalled-500-3",
			Transcript: "after reconcile",
		}, func(tok string) error {
			out += tok
			return nil
		})
		if err3 != nil || out != "reconciled-after-stalled-500" || llm.SlotUncertain() || res3.SlotReleasedNS <= 0 || postCount.Load() != 2 {
			t.Fatalf("call 3 reconcile failed: out=%q res=%+v err=%v uncertain=%t postCount=%d", out, res3, err3, llm.SlotUncertain(), postCount.Load())
		}
	})

	t.Run("non200_oversized_body_eof_only_fails_closed", func(t *testing.T) {
		var postCount atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			postCount.Add(1)
			w.WriteHeader(http.StatusBadGateway)
			flusher, _ := w.(http.Flusher)
			chunk := strings.Repeat("X", 8192)
			for i := 0; i < 16; i++ { // 128 KiB > DefaultMaxNon200DrainBytes (64 KiB)
				select {
				case <-r.Context().Done():
					return
				default:
				}
				if _, err := io.WriteString(w, chunk); err != nil {
					return
				}
				flusher.Flush()
			}
		}))
		defer srv.Close()

		llm, err := NewLiveLLM(LiveLLMConfig{
			BaseURL:            srv.URL,
			SlotReleaseMode:    SlotReleaseUnwindEOF,
			RequestTimeout:     2 * time.Second,
			SlotReleaseTimeout: 500 * time.Millisecond,
		})
		if err != nil {
			t.Fatalf("NewLiveLLM: %v", err)
		}

		res1, err1 := llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "oversized-502-1",
			Transcript: "trigger oversized 502",
		}, func(string) error { return nil })
		if !errors.Is(err1, ErrHTTPStatus) || !errors.Is(err1, ErrSlotReleaseUnconfirmed) {
			t.Fatalf("call 1 err=%v, want ErrHTTPStatus + ErrSlotReleaseUnconfirmed", err1)
		}
		if res1.SlotReleasedNS != 0 || !llm.SlotUncertain() || postCount.Load() != 1 {
			t.Fatalf("call 1 unexpected state: res=%+v uncertain=%t postCount=%d", res1, llm.SlotUncertain(), postCount.Load())
		}

		res2, err2 := llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "oversized-502-2",
			Transcript: "must not post",
		}, func(string) error { return nil })
		if !errors.Is(err2, ErrSlotUncertain) || res2.SlotReleasedNS != 0 || postCount.Load() != 1 {
			t.Fatalf("call 2 unexpected: res=%+v err=%v postCount=%d", res2, err2, postCount.Load())
		}
	})

	t.Run("non200_truncated_body_fails_closed_until_reconciled", func(t *testing.T) {
		var (
			slotsEnabled atomic.Bool
			postCount    atomic.Int32
		)

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == DefaultLiveLLMSlotsPath {
				if !slotsEnabled.Load() {
					http.NotFound(w, r)
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `[{"id":0,"is_processing":false}]`)
				return
			}
			_, _ = io.Copy(io.Discard, r.Body)
			if postCount.Add(1) == 1 {
				// Advertise 512 bytes, write only 32 bytes, then drop TCP connection (unexpected EOF).
				w.Header().Set("Content-Length", "512")
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = io.WriteString(w, "partial-error-body-before-cutoff")
				if flusher, ok := w.(http.Flusher); ok {
					flusher.Flush()
				}
				if hj, ok := w.(http.Hijacker); ok {
					if conn, _, err := hj.Hijack(); err == nil {
						_ = conn.Close()
						return
					}
				}
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			stop := "stop"
			_, _ = io.WriteString(w, sseDeltaJSON("reconciled-after-truncated-503", &stop))
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		}))
		defer srv.Close()

		llm, err := NewLiveLLM(LiveLLMConfig{
			BaseURL:            srv.URL,
			SlotReleaseMode:    SlotReleaseAuto,
			RequestTimeout:     2 * time.Second,
			SlotPollInterval:   5 * time.Millisecond,
			SlotReleaseTimeout: 500 * time.Millisecond,
		})
		if err != nil {
			t.Fatalf("NewLiveLLM: %v", err)
		}

		res1, err1 := llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "truncated-503-1",
			Transcript: "trigger truncated 503",
		}, func(string) error { return nil })
		if !errors.Is(err1, ErrHTTPStatus) || !errors.Is(err1, ErrSlotReleaseUnconfirmed) {
			t.Fatalf("call 1 err=%v, want ErrHTTPStatus + ErrSlotReleaseUnconfirmed", err1)
		}
		if res1.SlotReleasedNS != 0 || !llm.SlotUncertain() || postCount.Load() != 1 {
			t.Fatalf("call 1 unexpected: res=%+v uncertain=%t postCount=%d", res1, llm.SlotUncertain(), postCount.Load())
		}

		// Must refuse second POST until reconciled.
		res2, err2 := llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "truncated-503-2",
			Transcript: "blocked before reconcile",
		}, func(string) error { return nil })
		if !errors.Is(err2, ErrSlotUncertain) || res2.SlotReleasedNS != 0 || postCount.Load() != 1 {
			t.Fatalf("call 2 unexpected: res=%+v err=%v postCount=%d", res2, err2, postCount.Load())
		}

		// Once /slots reports idle, reconciliation clears uncertain state and permits POST #2.
		slotsEnabled.Store(true)
		var out string
		res3, err3 := llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "truncated-503-3",
			Transcript: "after reconcile",
		}, func(tok string) error {
			out += tok
			return nil
		})
		if err3 != nil || out != "reconciled-after-truncated-503" || llm.SlotUncertain() || res3.SlotReleasedNS <= 0 || postCount.Load() != 2 {
			t.Fatalf("call 3 reconcile failed: out=%q res=%+v err=%v uncertain=%t postCount=%d", out, res3, err3, llm.SlotUncertain(), postCount.Load())
		}
	})

	t.Run("non200_clean_8k_body_reaches_eof_and_releases_cleanly", func(t *testing.T) {
		var postCount atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			if postCount.Add(1) == 1 {
				w.WriteHeader(http.StatusBadRequest)
				_, _ = io.WriteString(w, "bad_request:"+strings.Repeat("z", 8192))
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			stop := "stop"
			_, _ = io.WriteString(w, sseDeltaJSON("clean-after-400", &stop))
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		}))
		defer srv.Close()

		llm, err := NewLiveLLM(LiveLLMConfig{
			BaseURL:            srv.URL,
			SlotReleaseMode:    SlotReleaseUnwindEOF,
			RequestTimeout:     2 * time.Second,
			SlotReleaseTimeout: 500 * time.Millisecond,
		})
		if err != nil {
			t.Fatalf("NewLiveLLM: %v", err)
		}

		res1, err1 := llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "clean-400-1",
			Transcript: "clean 8k error",
		}, func(string) error { return nil })
		if !errors.Is(err1, ErrHTTPStatus) || errors.Is(err1, ErrSlotReleaseUnconfirmed) {
			t.Fatalf("call 1 err=%v, want ErrHTTPStatus without ErrSlotReleaseUnconfirmed", err1)
		}
		if res1.SlotReleasedNS <= 0 || llm.SlotUncertain() || postCount.Load() != 1 {
			t.Fatalf("call 1 should confirm release on clean EOF: res=%+v uncertain=%t postCount=%d", res1, llm.SlotUncertain(), postCount.Load())
		}

		var out string
		res2, err2 := llm.Stream(context.Background(), turn.LLMRequest{
			TurnID:     "clean-400-2",
			Transcript: "next turn",
		}, func(tok string) error {
			out += tok
			return nil
		})
		if err2 != nil || out != "clean-after-400" || res2.SlotReleasedNS <= 0 || postCount.Load() != 2 {
			t.Fatalf("call 2 failed: out=%q res=%+v err=%v postCount=%d", out, res2, err2, postCount.Load())
		}
	})
}
