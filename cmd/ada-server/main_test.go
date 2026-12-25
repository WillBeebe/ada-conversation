package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/WillBeebe/ada-conversation/capture"
	"github.com/WillBeebe/ada-conversation/controlkit"
	"github.com/WillBeebe/ada-conversation/turn"
)

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func makeValidControlBundle(t *testing.T) (dir string, workerDigest string) {
	t.Helper()
	dir = t.TempDir()
	workerBytes := []byte("reference-worker-js-v1\n")
	modelBytes := []byte("reference-model-weights-v1\n")
	workerDigest = sha256Hex(workerBytes)
	modelDigest := sha256Hex(modelBytes)

	if err := os.WriteFile(filepath.Join(dir, "worker.js"), workerBytes, 0o444); err != nil {
		t.Fatalf("write worker: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.bin"), modelBytes, 0o444); err != nil {
		t.Fatalf("write model: %v", err)
	}
	manifest := controlkit.Manifest{
		SchemaVersion:  controlkit.SchemaVersion,
		BundleID:       "test-bundle-v1",
		ServiceVersion: "ada07/v1",
		RecognizerMode: "resident-http",
		Worker: controlkit.AssetPin{
			Role:     "worker",
			Name:     "voice-worker",
			RelPath:  "worker.js",
			SHA256:   workerDigest,
			Required: true,
		},
		Models: []controlkit.AssetPin{
			{
				Role:     "model",
				Name:     "qwen3-1.7b",
				RelPath:  "model.bin",
				SHA256:   modelDigest,
				Required: true,
			},
		},
	}
	rawManifest, err := json.Marshal(manifest)
	if err != nil {
		t.Fatalf("marshal manifest: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, controlkit.DefaultManifestFile), rawManifest, 0o444); err != nil {
		t.Fatalf("write manifest: %v", err)
	}
	return dir, workerDigest
}

func TestAdaServerLoopbackEnforcement(t *testing.T) {
	t.Setenv(controlkit.EnvControlBundle, "")
	for _, badAddr := range []string{"0.0.0.0:8090", "[::1]:8090", "localhost:8090", ":8090", "127.0.0.1:abc"} {
		cfg, err := parseFlags([]string{"--listen=" + badAddr, "--bearer-token=tok", "--live=false"}, &bytes.Buffer{})
		if err != nil {
			t.Fatalf("parseFlags(%s): %v", badAddr, err)
		}
		_, _, _, code, err := buildHandler(cfg)
		if err == nil || code == 0 {
			t.Fatalf("expected non-127.0.0.1 listen %q to fail, got code=%d err=%v", badAddr, code, err)
		}
	}
}

func TestAdaServerLiveModeNeverFallsBackToFake(t *testing.T) {
	t.Setenv(controlkit.EnvControlBundle, "")
	t.Setenv("ADA_ASR_ENDPOINT", "")
	t.Setenv("ADA_LLM_ENDPOINT", "")
	t.Setenv("ADA_ASR_CLI_BINARY", "")

	// 1. Default --live=true without ASR/LLM endpoints must fail fast.
	cfg, err := parseFlags([]string{"--listen=127.0.0.1:0", "--bearer-token=tok"}, &bytes.Buffer{})
	if err != nil {
		t.Fatalf("parseFlags: %v", err)
	}
	if !cfg.live {
		t.Fatal("expected --live default to be true")
	}
	_, _, _, code, err := buildHandler(cfg)
	if err == nil || code != 1 {
		t.Fatalf("expected live mode without endpoints to fail fast, got code=%d err=%v", code, err)
	}
	if !strings.Contains(err.Error(), "no fake fallback") {
		t.Fatalf("unexpected error: %v", err)
	}

	// 2. Live mode with real loopback HTTP ASR/LLM endpoints fails cleanly on upstream 500 (never fakes reply).
	asrFail := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "asr unavailable", http.StatusInternalServerError)
	}))
	defer asrFail.Close()
	llmStub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/slots" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[{"id":0,"is_processing":false}]`))
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"live reply\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	defer llmStub.Close()

	cfgLive, err := parseFlags([]string{
		"--listen=127.0.0.1:0",
		"--bearer-token=live-tok",
		"--asr-endpoint=" + asrFail.URL,
		"--llm-endpoint=" + llmStub.URL,
	}, &bytes.Buffer{})
	if err != nil {
		t.Fatalf("parseFlags(live): %v", err)
	}
	h, engine, _, code, err := buildHandler(cfgLive)
	if err != nil || code != 0 {
		t.Fatalf("buildHandler(live): code=%d err=%v", code, err)
	}
	defer engine.Close()

	pcm := make([]float32, (capture.CanonicalSampleRate*200)/1000)
	wav, err := capture.EncodeWAVPCM16(pcm, capture.CanonicalSampleRate)
	if err != nil {
		t.Fatalf("EncodeWAVPCM16: %v", err)
	}
	body, _ := json.Marshal(map[string]any{
		"version": turn.ProtocolVersion,
		"session": turn.NewUUID(),
		"id":      turn.NewUUID(),
		"source":  "mic",
		"wav":     base64.StdEncoding.EncodeToString(wav),
	})
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/ask", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer live-tok")
	h.ServeHTTP(rec, req)
	if rec.Code == http.StatusOK && !strings.Contains(rec.Body.String(), `"type":"error"`) {
		t.Fatalf("expected live ASR failure to error (no fake fallback), got %d %s", rec.Code, rec.Body.String())
	}
}

func TestAdaServerS0DefaultBearerAuthAndHealth(t *testing.T) {
	t.Setenv(controlkit.EnvControlBundle, "")
	// Even if --arm=P300 is passed, --speculation=false (default) forces S0 rollback.
	cfg, err := parseFlags([]string{
		"--listen=127.0.0.1:0",
		"--bearer-token=test-secret",
		"--arm=P300",
		"--live=false",
	}, &bytes.Buffer{})
	if err != nil {
		t.Fatalf("parseFlags: %v", err)
	}
	handler, engine, _, code, err := buildHandler(cfg)
	if err != nil || code != 0 {
		t.Fatalf("buildHandler: code=%d err=%v", code, err)
	}
	defer engine.Close()

	// Unauthenticated /health -> 401
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/health", nil)
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("unauthenticated /health = %d, want 401", rec.Code)
	}

	// Wrong Bearer token -> 401
	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodGet, "/health", nil)
	req.Header.Set("Authorization", "Bearer wrong-secret")
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("wrong bearer /health = %d, want 401", rec.Code)
	}

	// Authenticated /health -> 200 with ada07/v1 and S0 default
	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodGet, "/health", nil)
	req.Header.Set("Authorization", "Bearer test-secret")
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("authenticated /health = %d, want 200", rec.Code)
	}
	var health turn.HealthResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &health); err != nil {
		t.Fatalf("decode health: %v", err)
	}
	if health.ProtocolVersion != turn.ProtocolVersion {
		t.Fatalf("protocol_version = %q, want %q", health.ProtocolVersion, turn.ProtocolVersion)
	}
	if health.Speculation {
		t.Fatal("expected speculation=false (S0 default rollback)")
	}
	if health.A3EndpointMS != 560 {
		t.Fatalf("a3_endpoint_ms = %d, want 560", health.A3EndpointMS)
	}
	if health.E4LearningEnabled {
		t.Fatal("expected e4_learning_enabled=false")
	}

	// Deferred A3 adaptive and retired E4 learning remain locked off.
	for _, forbidden := range []string{"A3_ADAPTIVE", "E4_LEARNING"} {
		cfgBad, err := parseFlags([]string{
			"--listen=127.0.0.1:0",
			"--bearer-token=test-secret",
			"--live=false",
			"--features=" + forbidden,
		}, &bytes.Buffer{})
		if err != nil {
			t.Fatalf("parseFlags(%s): %v", forbidden, err)
		}
		if _, _, _, code, err := buildHandler(cfgBad); err == nil || code != 1 {
			t.Fatalf("expected --features=%s to fail closed, got code=%d err=%v", forbidden, code, err)
		}
	}
}

func TestAdaServerControlKitVerification(t *testing.T) {
	t.Setenv(controlkit.EnvControlBundle, "")

	// 1. Pending bundle -> ExitCodeControlPending (3).
	cfgPending, err := parseFlags([]string{
		"--listen=127.0.0.1:0",
		"--bearer-token=tok",
		"--live=false",
		"--verify-control-bundle",
	}, &bytes.Buffer{})
	if err != nil {
		t.Fatalf("parseFlags(pending): %v", err)
	}
	_, _, status, code, err := buildHandler(cfgPending)
	if err == nil || code != controlkit.ExitCodeControlPending || status != controlkit.StatusPending {
		t.Fatalf("pending: got status=%q code=%d err=%v, want pending/%d", status, code, err, controlkit.ExitCodeControlPending)
	}

	// 2. Valid bundle -> verified (exit code 0).
	bundleDir, workerSHA := makeValidControlBundle(t)
	cfgOK, err := parseFlags([]string{
		"--listen=127.0.0.1:0",
		"--bearer-token=tok",
		"--live=false",
		"--control-bundle=" + bundleDir,
		"--control-worker-sha256=" + workerSHA,
	}, &bytes.Buffer{})
	if err != nil {
		t.Fatalf("parseFlags(valid): %v", err)
	}
	_, engine, status, code, err := buildHandler(cfgOK)
	if err != nil || code != 0 || status != controlkit.StatusVerified {
		t.Fatalf("valid bundle: got status=%q code=%d err=%v, want verified/0", status, code, err)
	}
	engine.Close()

	// 3. Mismatched worker SHA-256 -> mismatch (exit code 1).
	cfgBad, err := parseFlags([]string{
		"--listen=127.0.0.1:0",
		"--bearer-token=tok",
		"--live=false",
		"--control-bundle=" + bundleDir,
		"--control-worker-sha256=" + strings.Repeat("0", 64),
	}, &bytes.Buffer{})
	if err != nil {
		t.Fatalf("parseFlags(mismatch): %v", err)
	}
	_, _, status, code, err = buildHandler(cfgBad)
	if err == nil || code != 1 || status != controlkit.StatusMismatch {
		t.Fatalf("mismatch bundle: got status=%q code=%d err=%v, want mismatch/1", status, code, err)
	}
}
