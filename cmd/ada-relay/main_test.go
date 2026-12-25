package main

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestAdaRelayLoopbackEnforcement(t *testing.T) {
	for _, badAddr := range []string{"0.0.0.0:8091", "[::1]:8091", "localhost:8091", "127.0.0.1:abc"} {
		cfg, err := parseFlags([]string{"--listen=" + badAddr, "--upstream=http://127.0.0.1:8090"}, &bytes.Buffer{})
		if err != nil {
			t.Fatalf("parseFlags: %v", err)
		}
		if _, err := buildHandler(cfg); err == nil {
			t.Fatalf("expected non-127.0.0.1 listen %q to fail", badAddr)
		}
	}
}

func TestAdaRelayUIAndUpstreamForwarding(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer relay-tok" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"ok","protocol_version":"ada07/v1"}`))
	}))
	defer upstream.Close()

	// 1. --ui=false (default): / returns 404, /health forwards with Bearer token
	cfg, err := parseFlags([]string{
		"--listen=127.0.0.1:0",
		"--upstream=" + upstream.URL,
		"--upstream-bearer-token=relay-tok",
	}, &bytes.Buffer{})
	if err != nil {
		t.Fatalf("parseFlags: %v", err)
	}
	h, err := buildHandler(cfg)
	if err != nil {
		t.Fatalf("buildHandler: %v", err)
	}

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/", nil)
	req.Host = "127.0.0.1:8091"
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusNotFound {
		t.Fatalf("--ui=false GET / = %d, want 404", rec.Code)
	}

	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodGet, "/health", nil)
	req.Host = "127.0.0.1:8091"
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "ada07/v1") {
		t.Fatalf("GET /health = %d %s, want 200 ada07/v1", rec.Code, rec.Body.String())
	}

	// 2. --ui=true: / serves embedded browser harness HTML, Host/Origin enforced, POST rejected 405, /health forwards
	cfgUI, err := parseFlags([]string{
		"--listen=127.0.0.1:0",
		"--upstream=" + upstream.URL,
		"--upstream-bearer-token=relay-tok",
		"--ui=true",
	}, &bytes.Buffer{})
	if err != nil {
		t.Fatalf("parseFlags(--ui): %v", err)
	}
	hUI, err := buildHandler(cfgUI)
	if err != nil {
		t.Fatalf("buildHandler(--ui): %v", err)
	}

	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodGet, "/", nil)
	req.Host = "127.0.0.1:8091"
	hUI.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || !strings.Contains(strings.ToLower(rec.Body.String()), "<html") {
		t.Fatalf("--ui=true GET / = %d, want 200 HTML", rec.Code)
	}

	// Disallowed Host on UI route -> 403
	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodGet, "/", nil)
	req.Host = "evil.invalid:8091"
	hUI.ServeHTTP(rec, req)
	if rec.Code != http.StatusForbidden {
		t.Fatalf("--ui=true disallowed host GET / = %d, want 403", rec.Code)
	}

	// Non-GET/HEAD on UI route -> 405
	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodPost, "/", nil)
	req.Host = "127.0.0.1:8091"
	hUI.ServeHTTP(rec, req)
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("--ui=true POST / = %d, want 405", rec.Code)
	}

	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodGet, "/health", nil)
	req.Host = "127.0.0.1:8091"
	hUI.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "ada07/v1") {
		t.Fatalf("--ui=true GET /health = %d %s, want 200 ada07/v1", rec.Code, rec.Body.String())
	}
}

func TestAdaRelayAliasDoesNotBypassPrivateModelsFlag(t *testing.T) {
	var hits atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusAccepted)
	}))
	defer upstream.Close()

	cfg, err := parseFlags([]string{
		"--listen=127.0.0.1:0",
		"--upstream=" + upstream.URL,
		"--private-models=qwen3-1.7b",
		"--local-alias=private=hosted-model",
	}, &bytes.Buffer{})
	if err != nil {
		t.Fatalf("parseFlags: %v", err)
	}
	h, err := buildHandler(cfg)
	if err != nil {
		t.Fatalf("buildHandler: %v", err)
	}

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/preview", strings.NewReader(`{"version":"ada07/v1","session":"s1","id":"t1","revision":1,"arm":"P300","model":"private","source":"mic","wav":""}`))
	req.Host = "127.0.0.1:8091"
	req.Header.Set("Content-Type", "application/json")
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusForbidden {
		t.Fatalf("disallowed alias target status = %d, want 403", rec.Code)
	}
	if hits.Load() != 0 {
		t.Fatalf("expected 0 upstream hits, got %d", hits.Load())
	}
}
