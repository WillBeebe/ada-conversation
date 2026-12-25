package relay_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/WillBeebe/ada-conversation/capture"
	"github.com/WillBeebe/ada-conversation/relay"
	"github.com/WillBeebe/ada-conversation/turn"
)

func makeTestWAV(t *testing.T, durationMS int) []byte {
	t.Helper()
	samples := (capture.CanonicalSampleRate * durationMS) / 1000
	pcm := make([]float32, samples)
	for i := range pcm {
		if i%2 == 0 {
			pcm[i] = 0.05
		} else {
			pcm[i] = -0.05
		}
	}
	wav, err := capture.EncodeWAVPCM16(pcm, capture.CanonicalSampleRate)
	if err != nil {
		t.Fatalf("EncodeWAVPCM16: %v", err)
	}
	return wav
}

func startLoopbackStack(t *testing.T, cfg turn.EngineConfig, token string, mutateRelay func(*relay.Config)) (*httptest.Server, *httptest.Server, *turn.Engine) {
	t.Helper()
	engine, err := turn.NewEngineChecked(cfg)
	if err != nil {
		t.Fatalf("NewEngineChecked: %v", err)
	}
	t.Cleanup(func() { engine.Close() })

	srv := turn.NewServer(engine)
	upstream := httptest.NewServer(relay.BearerAuthMiddleware(token, srv))
	t.Cleanup(upstream.Close)

	rCfg := relay.DefaultConfig(upstream.URL)
	rCfg.UpstreamBearerToken = token
	if mutateRelay != nil {
		mutateRelay(&rCfg)
	}
	hr, err := relay.NewHTTPRelay(rCfg)
	if err != nil {
		t.Fatalf("NewHTTPRelay: %v", err)
	}
	relaySrv := httptest.NewServer(hr)
	t.Cleanup(relaySrv.Close)

	return relaySrv, upstream, engine
}

func postJSON(t *testing.T, client *http.Client, url string, payload any) *http.Response {
	t.Helper()
	b, err := json.Marshal(payload)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	return postRawJSON(t, client, url, b)
}

func postRawJSON(t *testing.T, client *http.Client, url string, raw []byte) *http.Response {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, url, bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("POST %s: %v", url, err)
	}
	return resp
}

func TestHTTPRelaySecurityAllowlistsAndAliases(t *testing.T) {
	var upstreamHits atomic.Int32
	var lastModel atomic.Value
	var lastAuth atomic.Value
	var lastBodyKeys atomic.Value

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamHits.Add(1)
		lastAuth.Store(r.Header.Get("Authorization"))
		if r.URL.Path == "/health" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"ok","protocol_version":"ada07/v1"}`))
			return
		}
		raw, _ := io.ReadAll(r.Body)
		var m map[string]any
		_ = json.Unmarshal(raw, &m)
		if mv, ok := m["model"].(string); ok {
			lastModel.Store(mv)
		}
		keys := make([]string, 0, len(m))
		for k := range m {
			keys = append(keys, k)
		}
		lastBodyKeys.Store(keys)
		w.WriteHeader(http.StatusAccepted)
	}))
	defer upstream.Close()

	rCfg := relay.DefaultConfig(upstream.URL)
	rCfg.UpstreamBearerToken = "secret-token-123"
	rCfg.LocalRouteAliases = map[string]string{
		"private":    "local",
		"edge-local": "local",
	}
	hr, err := relay.NewHTTPRelay(rCfg)
	if err != nil {
		t.Fatalf("NewHTTPRelay: %v", err)
	}
	relaySrv := httptest.NewServer(hr)
	defer relaySrv.Close()

	client := relaySrv.Client()

	// 1. Disallowed Host -> 403, zero upstream calls.
	req, _ := http.NewRequest(http.MethodGet, relaySrv.URL+"/health", nil)
	req.Host = "evil.invalid:8091"
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("host check: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusForbidden {
		t.Fatalf("disallowed host status = %d, want 403", resp.StatusCode)
	}

	// 2. Disallowed Origins (including userinfo/suffix spoofing) -> 403, zero upstream calls.
	for _, badOrigin := range []string{
		"https://untrusted.invalid",
		"http://localhost:@evil.invalid",
		"http://localhost:8091.evil.invalid",
		"http://127.0.0.1:99999",
		"http://127.0.0.1/path",
	} {
		req, _ = http.NewRequest(http.MethodGet, relaySrv.URL+"/health", nil)
		req.Header.Set("Origin", badOrigin)
		resp, err = client.Do(req)
		if err != nil {
			t.Fatalf("origin check %q: %v", badOrigin, err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusForbidden {
			t.Fatalf("disallowed origin %q status = %d, want 403", badOrigin, resp.StatusCode)
		}
	}

	// 3. Allowed Origin with port -> 200.
	req, _ = http.NewRequest(http.MethodGet, relaySrv.URL+"/health", nil)
	req.Header.Set("Origin", "http://127.0.0.1:8091")
	resp, err = client.Do(req)
	if err != nil {
		t.Fatalf("allowed origin check: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("allowed origin status = %d, want 200", resp.StatusCode)
	}

	// 4. Unknown route -> 404.
	resp, err = client.Get(relaySrv.URL + "/admin")
	if err != nil {
		t.Fatalf("unknown route: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("unknown route status = %d, want 404", resp.StatusCode)
	}

	// 5. Hosted model on /preview -> hard 403 WITHOUT contacting upstream.
	beforeHits := upstreamHits.Load()
	resp = postJSON(t, client, relaySrv.URL+"/preview", map[string]any{
		"version":  turn.ProtocolVersion,
		"session":  "s1",
		"id":       "t1",
		"revision": 1,
		"arm":      "P300",
		"model":    "hosted-frontier-model",
		"source":   "mic",
		"wav":      base64.StdEncoding.EncodeToString(makeTestWAV(t, 200)),
	})
	resp.Body.Close()
	if resp.StatusCode != http.StatusForbidden {
		t.Fatalf("hosted /preview status = %d, want 403", resp.StatusCode)
	}
	if upstreamHits.Load() != beforeHits {
		t.Fatalf("hosted /preview contacted upstream (%d -> %d)", beforeHits, upstreamHits.Load())
	}

	// 6. Configurable local-route alias remapping + unknown field stripping + Bearer auth injection.
	resp = postJSON(t, client, relaySrv.URL+"/preview", map[string]any{
		"version":       turn.ProtocolVersion,
		"session":       "s1",
		"id":            "t1",
		"revision":      1,
		"arm":           "P300",
		"model":         "edge-local",
		"source":        "mic",
		"wav":           base64.StdEncoding.EncodeToString(makeTestWAV(t, 200)),
		"injected_evil": "must-be-stripped",
	})
	resp.Body.Close()
	if resp.StatusCode != http.StatusAccepted {
		t.Fatalf("alias /preview status = %d, want 202", resp.StatusCode)
	}
	if got := lastModel.Load(); got != "local" {
		t.Fatalf("remapped model = %v, want local", got)
	}
	if got := lastAuth.Load(); got != "Bearer secret-token-123" {
		t.Fatalf("upstream auth = %v, want Bearer secret-token-123", got)
	}
	if keys, ok := lastBodyKeys.Load().([]string); ok {
		for _, k := range keys {
			if k == "injected_evil" {
				t.Fatalf("unknown field injected_evil was not stripped")
			}
		}
	}
}

func TestHTTPRelayPreviewPermissionsStrictAndAliasSeparation(t *testing.T) {
	var upstreamHits atomic.Int32
	var lastModel atomic.Value

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamHits.Add(1)
		raw, _ := io.ReadAll(r.Body)
		var m map[string]any
		_ = json.Unmarshal(raw, &m)
		if mv, ok := m["model"].(string); ok {
			lastModel.Store(mv)
		}
		w.WriteHeader(http.StatusAccepted)
	}))
	defer upstream.Close()

	// Explicit PrivateModels allowlist strictly permits ONLY "qwen3-1.7b" and "approved-local".
	// Aliases intentionally include:
	//   - "private" -> "hosted-remote" (disallowed alias target even if source were listed!)
	//   - "hop1" -> "hop2" -> "approved-local" (multi-hop must NOT resolve past 1 hop!)
	//   - "ok-alias" -> "approved-local" (valid single-hop to explicitly approved model)
	rCfg := relay.DefaultConfig(upstream.URL)
	rCfg.PrivateModels = []string{"private", "approved-local", turn.DefaultQwenModelID}
	rCfg.LocalRouteAliases = map[string]string{
		"private":  "hosted-remote",
		"edge-bad": "unapproved-target",
		"hop1":     "hop2",
		"hop2":     "approved-local",
		"ok-alias": "approved-local",
	}
	hr, err := relay.NewHTTPRelay(rCfg)
	if err != nil {
		t.Fatalf("NewHTTPRelay: %v", err)
	}
	relaySrv := httptest.NewServer(hr)
	defer relaySrv.Close()

	client := relaySrv.Client()
	wav := base64.StdEncoding.EncodeToString(makeTestWAV(t, 200))

	rejectedCases := []struct {
		name       string
		body       map[string]any
		wantStatus int
	}{
		{
			name: "alias_to_hosted_overrides_source_in_private_models",
			body: map[string]any{
				"version": turn.ProtocolVersion, "session": "s1", "id": "t1",
				"revision": 1, "arm": "P300", "model": "private", "source": "mic", "wav": wav,
			},
			wantStatus: http.StatusForbidden,
		},
		{
			name: "alias_to_unapproved_target",
			body: map[string]any{
				"version": turn.ProtocolVersion, "session": "s1", "id": "t2",
				"revision": 1, "arm": "P300", "model": "edge-bad", "source": "mic", "wav": wav,
			},
			wantStatus: http.StatusForbidden,
		},
		{
			name: "multi_hop_alias_not_followed",
			body: map[string]any{
				"version": turn.ProtocolVersion, "session": "s1", "id": "t3",
				"revision": 1, "arm": "P300", "model": "hop1", "source": "mic", "wav": wav,
			},
			wantStatus: http.StatusForbidden,
		},
		{
			name: "missing_model_field",
			body: map[string]any{
				"version": turn.ProtocolVersion, "session": "s1", "id": "t4",
				"revision": 1, "arm": "P300", "source": "mic", "wav": wav,
			},
			wantStatus: http.StatusForbidden,
		},
		{
			name: "empty_model_string",
			body: map[string]any{
				"version": turn.ProtocolVersion, "session": "s1", "id": "t5",
				"revision": 1, "arm": "P300", "model": "", "source": "mic", "wav": wav,
			},
			wantStatus: http.StatusForbidden,
		},
		{
			name: "whitespace_model_string",
			body: map[string]any{
				"version": turn.ProtocolVersion, "session": "s1", "id": "t6",
				"revision": 1, "arm": "P300", "model": "   \t ", "source": "mic", "wav": wav,
			},
			wantStatus: http.StatusForbidden,
		},
		{
			name: "null_model",
			body: map[string]any{
				"version": turn.ProtocolVersion, "session": "s1", "id": "t7",
				"revision": 1, "arm": "P300", "model": nil, "source": "mic", "wav": wav,
			},
			wantStatus: http.StatusForbidden,
		},
		{
			name: "non_string_model",
			body: map[string]any{
				"version": turn.ProtocolVersion, "session": "s1", "id": "t8",
				"revision": 1, "arm": "P300", "model": 42, "source": "mic", "wav": wav,
			},
			wantStatus: http.StatusBadRequest,
		},
		{
			name: "unlisted_local_rejected_when_not_in_explicit_allowlist",
			body: map[string]any{
				"version": turn.ProtocolVersion, "session": "s1", "id": "t9",
				"revision": 1, "arm": "P300", "model": "local", "source": "mic", "wav": wav,
			},
			wantStatus: http.StatusForbidden,
		},
	}

	for _, tc := range rejectedCases {
		t.Run(tc.name, func(t *testing.T) {
			before := upstreamHits.Load()
			resp := postJSON(t, client, relaySrv.URL+"/preview", tc.body)
			resp.Body.Close()
			if resp.StatusCode != tc.wantStatus {
				t.Fatalf("%s: status = %d, want %d", tc.name, resp.StatusCode, tc.wantStatus)
			}
			if upstreamHits.Load() != before {
				t.Fatalf("%s: contacted upstream unexpectedly (%d -> %d)", tc.name, before, upstreamHits.Load())
			}
		})
	}

	// Single-hop alias targeting an explicitly approved private model succeeds.
	resp := postJSON(t, client, relaySrv.URL+"/preview", map[string]any{
		"version": turn.ProtocolVersion, "session": "s1", "id": "t-ok",
		"revision": 1, "arm": "P300", "model": "ok-alias", "source": "mic", "wav": wav,
	})
	resp.Body.Close()
	if resp.StatusCode != http.StatusAccepted {
		t.Fatalf("approved alias status = %d, want 202", resp.StatusCode)
	}
	if got := lastModel.Load(); got != "approved-local" {
		t.Fatalf("forwarded model = %v, want approved-local", got)
	}
}

func TestHTTPRelayPreservesRaw64BitIntegers(t *testing.T) {
	// Value > 2^53 (9007199254740992) whose low bits are lost if rounded via float64.
	const wantSentAtNS int64 = 1798143726471934123
	const wantEpoch uint64 = 18446744073709551615

	var gotSentAtNS atomic.Int64
	var gotEpoch atomic.Uint64

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		switch r.URL.Path {
		case "/preview":
			var req struct {
				SentAtNS int64 `json:"sent_at_ns"`
			}
			if err := json.Unmarshal(raw, &req); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			gotSentAtNS.Store(req.SentAtNS)
			w.WriteHeader(http.StatusAccepted)
		case "/presented":
			var req struct {
				Epoch uint64 `json:"epoch"`
			}
			if err := json.Unmarshal(raw, &req); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			gotEpoch.Store(req.Epoch)
			w.WriteHeader(http.StatusNoContent)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer upstream.Close()

	hr, err := relay.NewHTTPRelay(relay.DefaultConfig(upstream.URL))
	if err != nil {
		t.Fatalf("NewHTTPRelay: %v", err)
	}
	relaySrv := httptest.NewServer(hr)
	defer relaySrv.Close()

	wav := base64.StdEncoding.EncodeToString(makeTestWAV(t, 200))
	previewRaw := []byte(`{"version":"ada07/v1","session":"s-num","id":"t-num","revision":1,"arm":"P300","model":"private","source":"mic","wav":"` + wav + `","sent_at_ns":1798143726471934123}`)
	resp := postRawJSON(t, relaySrv.Client(), relaySrv.URL+"/preview", previewRaw)
	resp.Body.Close()
	if resp.StatusCode != http.StatusAccepted {
		t.Fatalf("preview status = %d, want 202", resp.StatusCode)
	}
	if got := gotSentAtNS.Load(); got != wantSentAtNS {
		t.Fatalf("sent_at_ns rounded: got %d, want %d", got, wantSentAtNS)
	}

	presentedRaw := []byte(`{"version":"ada07/v1","session":"s-num","id":"t-num","epoch":18446744073709551615,"intent":"final"}`)
	resp = postRawJSON(t, relaySrv.Client(), relaySrv.URL+"/presented", presentedRaw)
	resp.Body.Close()
	if resp.StatusCode != http.StatusNoContent {
		t.Fatalf("presented status = %d, want 204", resp.StatusCode)
	}
	if got := gotEpoch.Load(); got != wantEpoch {
		t.Fatalf("epoch rounded: got %d, want %d", got, wantEpoch)
	}
}

func TestHTTPRelayStreamingNDJSONFlush(t *testing.T) {
	gate := make(chan struct{})
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		flusher, _ := w.(http.Flusher)
		w.Header().Set("Content-Type", "application/x-ndjson")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"type":"delta","text":"first"}` + "\n"))
		if flusher != nil {
			flusher.Flush()
		}
		<-gate
		_, _ = w.Write([]byte(`{"type":"done","text":"first second"}` + "\n"))
		if flusher != nil {
			flusher.Flush()
		}
	}))
	defer upstream.Close()

	hr, err := relay.NewHTTPRelay(relay.DefaultConfig(upstream.URL))
	if err != nil {
		t.Fatalf("NewHTTPRelay: %v", err)
	}
	relaySrv := httptest.NewServer(hr)
	defer relaySrv.Close()

	resp := postJSON(t, relaySrv.Client(), relaySrv.URL+"/ask", map[string]any{
		"version": turn.ProtocolVersion,
		"session": "s-stream",
		"id":      "t-stream",
		"source":  "text",
		"text":    "hello",
	})
	defer resp.Body.Close()

	reader := bufio.NewReader(resp.Body)
	lineCh := make(chan string, 1)
	go func() {
		line, _ := reader.ReadString('\n')
		lineCh <- line
	}()

	select {
	case first := <-lineCh:
		if !strings.Contains(first, `"first"`) {
			t.Fatalf("unexpected first NDJSON line: %q", first)
		}
	case <-time.After(2 * time.Second):
		close(gate)
		t.Fatal("timed out waiting for flushed first NDJSON line before upstream completion")
	}

	close(gate)
	second, err := reader.ReadString('\n')
	if err != nil || !strings.Contains(second, `"done"`) {
		t.Fatalf("second NDJSON line = %q, err=%v", second, err)
	}
}

func TestLoopbackCelloToPiano420msCorrection(t *testing.T) {
	clk := turn.NewRealClock()
	cfg := turn.SpeculativeEngineConfig(capture.ArmP300)
	cfg.Clock = clk
	cfg.ASR = turn.NewFakeWhisper(clk)
	cfg.LLM = turn.NewFakeQwen(clk)

	relaySrv, _, _ := startLoopbackStack(t, cfg, "tok-cello", nil)
	client := relaySrv.Client()
	wav := base64.StdEncoding.EncodeToString(makeTestWAV(t, 420))
	sess := turn.NewUUID()
	turnID := turn.NewUUID()

	// 1. Preview at 420ms with "cello"
	resp := postJSON(t, client, relaySrv.URL+"/preview", map[string]any{
		"version":  turn.ProtocolVersion,
		"session":  sess,
		"id":       turnID,
		"revision": 1,
		"arm":      string(capture.ArmP300),
		"model":    "private",
		"source":   "mic",
		"wav":      wav,
		"hint":     "play the cello",
	})
	resp.Body.Close()
	if resp.StatusCode != http.StatusAccepted && resp.StatusCode != http.StatusNoContent {
		t.Fatalf("preview status = %d", resp.StatusCode)
	}

	// 2. Revoke draft after user continues speaking
	resp = postJSON(t, client, relaySrv.URL+"/revoke", map[string]any{
		"version":  turn.ProtocolVersion,
		"session":  sess,
		"id":       turnID,
		"revision": 1,
	})
	resp.Body.Close()
	if resp.StatusCode != http.StatusNoContent {
		t.Fatalf("revoke status = %d, want 204", resp.StatusCode)
	}

	// 3. Final /ask with "piano"
	rev := 2
	resp = postJSON(t, client, relaySrv.URL+"/ask", map[string]any{
		"version":  turn.ProtocolVersion,
		"session":  sess,
		"id":       turnID,
		"revision": rev,
		"arm":      string(capture.ArmP300),
		"model":    "private",
		"source":   "mic",
		"wav":      wav,
		"hint":     "play the piano",
	})
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("ask status = %d, body=%s", resp.StatusCode, string(body))
	}
	events, err := turn.ParseNDJSON(body)
	if err != nil || len(events) == 0 {
		t.Fatalf("ParseNDJSON: err=%v, events=%d", err, len(events))
	}
	var combined strings.Builder
	for _, ev := range events {
		if strings.Contains(strings.ToLower(ev.Text), "cello") {
			t.Fatalf("stale cello output leaked into final stream: %+v", ev)
		}
		combined.WriteString(ev.Text)
	}
	if !strings.Contains(strings.ToLower(combined.String()), "piano") {
		t.Fatalf("expected piano in final output, got %q", combined.String())
	}

	// 4. Mark presented + playback ack
	resp = postJSON(t, client, relaySrv.URL+"/presented", map[string]any{
		"version": turn.ProtocolVersion,
		"session": sess,
		"id":      turnID,
		"epoch":   0,
		"intent":  "final",
	})
	resp.Body.Close()
	if resp.StatusCode != http.StatusNoContent {
		t.Fatalf("presented status = %d, want 204", resp.StatusCode)
	}

	resp = postJSON(t, client, relaySrv.URL+"/ack", map[string]any{
		"version":     turn.ProtocolVersion,
		"session":     sess,
		"id":          turnID,
		"epoch":       0,
		"playback_ok": true,
	})
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("ack status = %d, want 200", resp.StatusCode)
	}
}

func TestLoopbackDoublePauseAndSessionReset(t *testing.T) {
	clk := turn.NewRealClock()
	cfg := turn.SpeculativeEngineConfig(capture.ArmP300)
	cfg.Clock = clk
	cfg.ASR = turn.NewFakeWhisper(clk)
	cfg.LLM = turn.NewFakeQwen(clk)

	relaySrv, _, _ := startLoopbackStack(t, cfg, "tok-pause", nil)
	client := relaySrv.Client()
	wav := base64.StdEncoding.EncodeToString(makeTestWAV(t, 300))
	sess := turn.NewUUID()
	turnID := turn.NewUUID()

	// Pause 1 -> preview + revoke
	resp := postJSON(t, client, relaySrv.URL+"/preview", map[string]any{
		"version": turn.ProtocolVersion, "session": sess, "id": turnID,
		"revision": 1, "arm": string(capture.ArmP300), "model": "private",
		"source": "mic", "wav": wav, "hint": "pause1",
	})
	resp.Body.Close()
	resp = postJSON(t, client, relaySrv.URL+"/revoke", map[string]any{
		"version": turn.ProtocolVersion, "session": sess, "id": turnID, "revision": 1,
	})
	resp.Body.Close()

	// Pause 2 -> second preview + revoke
	resp = postJSON(t, client, relaySrv.URL+"/preview", map[string]any{
		"version": turn.ProtocolVersion, "session": sess, "id": turnID,
		"revision": 2, "arm": string(capture.ArmP300), "model": "private",
		"source": "mic", "wav": wav, "hint": "pause2",
	})
	resp.Body.Close()
	resp = postJSON(t, client, relaySrv.URL+"/revoke", map[string]any{
		"version": turn.ProtocolVersion, "session": sess, "id": turnID, "revision": 2,
	})
	resp.Body.Close()

	// Final /ask
	resp = postJSON(t, client, relaySrv.URL+"/ask", map[string]any{
		"version": turn.ProtocolVersion, "session": sess, "id": turnID,
		"revision": 3, "arm": string(capture.ArmP300), "model": "private",
		"source": "mic", "wav": wav, "hint": "completed sentence",
	})
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("ask status = %d, body=%s", resp.StatusCode, string(body))
	}
	if !strings.Contains(strings.ToLower(string(body)), "completed sentence") {
		t.Fatalf("expected final transcript in response, got %s", string(body))
	}

	// Session reset via /clear -> epoch increments; a second /clear makes e1 a non-zero stale epoch.
	resp = postJSON(t, client, relaySrv.URL+"/clear", map[string]any{
		"version": turn.ProtocolVersion, "session": sess,
	})
	var clearResp1 struct {
		Epoch uint64 `json:"epoch"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&clearResp1)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || clearResp1.Epoch == 0 {
		t.Fatalf("clear1 status=%d epoch=%d, want 200 and epoch>0", resp.StatusCode, clearResp1.Epoch)
	}

	resp = postJSON(t, client, relaySrv.URL+"/clear", map[string]any{
		"version": turn.ProtocolVersion, "session": sess,
	})
	var clearResp2 struct {
		Epoch uint64 `json:"epoch"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&clearResp2)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || clearResp2.Epoch <= clearResp1.Epoch {
		t.Fatalf("clear2 status=%d epoch=%d, want 200 and epoch>%d", resp.StatusCode, clearResp2.Epoch, clearResp1.Epoch)
	}

	// Stale non-zero epoch /presented must be rejected with 409.
	resp = postJSON(t, client, relaySrv.URL+"/presented", map[string]any{
		"version": turn.ProtocolVersion, "session": sess, "id": turnID,
		"epoch": clearResp1.Epoch, "intent": "final",
	})
	resp.Body.Close()
	if resp.StatusCode != http.StatusConflict {
		t.Fatalf("stale epoch /presented status = %d, want 409", resp.StatusCode)
	}
}

func TestLoopbackLateMessageCancelRacesAndCrossSessionIsolation(t *testing.T) {
	clk := turn.NewRealClock()
	cfg := turn.SpeculativeEngineConfig(capture.ArmP300)
	cfg.Clock = clk
	cfg.ASR = turn.NewFakeWhisper(clk)
	cfg.LLM = turn.NewFakeQwen(clk)

	relaySrv, _, _ := startLoopbackStack(t, cfg, "tok-race", nil)
	client := relaySrv.Client()
	wav := base64.StdEncoding.EncodeToString(makeTestWAV(t, 250))

	sessA := turn.NewUUID()
	sessB := turn.NewUUID()

	// Concurrent cancel/stop/preview/ask race + cross-session isolation check.
	var wg sync.WaitGroup
	wg.Add(3)

	// Goroutine 1: session A final turn
	go func() {
		defer wg.Done()
		tid := turn.NewUUID()
		resp := postJSON(t, client, relaySrv.URL+"/ask", map[string]any{
			"version": turn.ProtocolVersion, "session": sessA, "id": tid,
			"revision": 1, "arm": string(capture.ArmP300), "model": "private",
			"source": "mic", "wav": wav, "hint": "alpha unique phrase",
		})
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Errorf("sessA ask status=%d", resp.StatusCode)
			return
		}
		if strings.Contains(strings.ToLower(string(body)), "bravo") {
			t.Errorf("cross-session leak: sessA received bravo: %s", string(body))
		}
	}()

	// Goroutine 2: session B final turn
	go func() {
		defer wg.Done()
		tid := turn.NewUUID()
		resp := postJSON(t, client, relaySrv.URL+"/ask", map[string]any{
			"version": turn.ProtocolVersion, "session": sessB, "id": tid,
			"revision": 1, "arm": string(capture.ArmP300), "model": "private",
			"source": "mic", "wav": wav, "hint": "bravo unique phrase",
		})
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Errorf("sessB ask status=%d", resp.StatusCode)
			return
		}
		if strings.Contains(strings.ToLower(string(body)), "alpha") {
			t.Errorf("cross-session leak: sessB received alpha: %s", string(body))
		}
	}()

	// Goroutine 3: late cancel + stop race on a third session
	go func() {
		defer wg.Done()
		sessC := turn.NewUUID()
		tid := turn.NewUUID()
		ctx, cancel := context.WithCancel(context.Background())
		b, _ := json.Marshal(map[string]any{
			"version": turn.ProtocolVersion, "session": sessC, "id": tid,
			"revision": 1, "arm": string(capture.ArmP300), "model": "private",
			"source": "mic", "wav": wav, "hint": "alpha unique phrase",
		})
		req, _ := http.NewRequestWithContext(ctx, http.MethodPost, relaySrv.URL+"/ask", bytes.NewReader(b))
		req.Header.Set("Content-Type", "application/json")
		cancel()
		resp, err := client.Do(req)
		if err == nil && resp != nil {
			resp.Body.Close()
		}
		stopResp := postJSON(t, client, relaySrv.URL+"/stop", map[string]any{
			"version": turn.ProtocolVersion, "session": sessC, "id": tid, "epoch": 0,
		})
		stopResp.Body.Close()
	}()

	wg.Wait()
}
