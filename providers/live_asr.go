package providers

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/url"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/WillBeebe/ada-conversation/capture"
	"github.com/WillBeebe/ada-conversation/turn"
)

const (
	// DefaultLiveASRModelID identifies the resident local whisper.cpp HTTP adapter.
	DefaultLiveASRModelID = "whisper.cpp-resident"
	// DefaultLiveASRCLIModelID identifies the serialized whisper-cli fallback adapter.
	DefaultLiveASRCLIModelID = "whisper.cpp-cli"
	// DefaultLiveASRPath is the standard resident whisper.cpp server inference path.
	DefaultLiveASRPath = "/inference"
	// DefaultLiveASRCallTimeout bounds a single non-interruptible active ASR call.
	DefaultLiveASRCallTimeout = 30 * time.Second
	// DefaultMaxASRResponseBytes bounds HTTP/CLI response body reads in RAM (1 MiB).
	DefaultMaxASRResponseBytes = 1 << 20
)

// CLIExecFunc executes a configured local whisper-cli binary in RAM by feeding
// canonical WAV bytes over stdin and returning stdout transcript bytes.
type CLIExecFunc func(ctx context.Context, binary string, args []string, stdinWAV []byte) ([]byte, error)

// LiveASRConfig configures LiveASR for a resident whisper.cpp HTTP server and/or
// an optional serialized local whisper-cli fallback. LiveASR never substitutes
// fake inference when endpoints fail or are unconfigured.
type LiveASRConfig struct {
	// Endpoint is the loopback HTTP URL of the resident whisper.cpp server
	// (e.g. "http://127.0.0.1:8178" or "http://127.0.0.1:8178/inference").
	Endpoint string
	// AuthToken is an optional Bearer token for authenticated loopback endpoints.
	AuthToken string
	// AllowNonLoopback permits non-loopback Endpoint URLs when explicitly true.
	AllowNonLoopback bool

	// CLIBinary is an optional local whisper-cli executable path. Used directly
	// when Endpoint is empty, or as a serialized fallback when CLIFallbackOnHTTPError
	// is true and the HTTP endpoint fails.
	CLIBinary string
	// CLIModelPath is the model weights path passed to CLIBinary via "-m".
	// Required whenever CLIBinary is configured.
	CLIModelPath string
	// CLIExtraArgs appends optional deterministic CLI flags.
	CLIExtraArgs []string
	// CLIFallbackOnHTTPError enables serialized CLI fallback inside the same held
	// single slot when the resident HTTP endpoint returns a transport/5xx error.
	CLIFallbackOnHTTPError bool
	// CLIExec overrides subprocess execution for deterministic contract tests.
	CLIExec CLIExecFunc

	// ModelID labels telemetry records; defaults to DefaultLiveASRModelID (HTTP)
	// or DefaultLiveASRCLIModelID (CLI-only).
	ModelID string
	// Language sets the whisper language hint (default "en").
	Language string
	// MaxWAVBytes bounds canonical 16 kHz mono PCM16 WAV payloads (default 2 MiB).
	MaxWAVBytes int
	// CallTimeout bounds each non-interruptible active inference call (default 30s).
	CallTimeout time.Duration
	// MaxResponseBytes caps response body reads in RAM (default 1 MiB).
	MaxResponseBytes int
	// HTTPClient overrides the HTTP client used for resident HTTP calls.
	HTTPClient *http.Client
	// Clock supplies monotonic nanosecond timestamps (default turn.NewRealClock()).
	Clock turn.Clock
}

// LiveASR implements turn.ASRProvider for a resident local whisper.cpp HTTP
// endpoint (with optional serialized CLI fallback).
//
// Contract invariants:
//   - Canonical 16 kHz mono PCM16 WAV validation executes in RAM before acquiring the slot.
//   - Single-slot prioritySlot admits finals ahead of queued drafts; queuing is cancellable.
//   - Once acquired, the active inference call runs non-interruptibly (bounded by CallTimeout)
//     to match whisper.cpp's resident execution contract; if the caller context canceled while
//     active, the transcript is discarded and full BusyNS/SlotWaitNS/Discarded telemetry is kept.
//   - Zero audio-hash logging and zero raw audio/transcript persistence in stats or errors.
type LiveASR struct {
	endpoint         *url.URL
	authToken        string
	cliBinary        string
	cliModelPath     string
	cliExtraArgs     []string
	cliFallbackHTTP  bool
	cliExec          CLIExecFunc
	modelID          string
	language         string
	maxWAVBytes      int
	callTimeout      time.Duration
	maxResponseBytes int
	client           *http.Client
	clock            turn.Clock
	slot             prioritySlot

	mu          sync.Mutex
	onStart     func(req turn.ASRRequest)
	onFinish    func(rec turn.ASRCallRecord)
	callSeq     int
	calls       []turn.ASRCallRecord
	totalBusy   int64
	discardBusy int64
	totalWait   int64
	draftCalls  int
	finalCalls  int
	discardCnt  int
	cliCalls    int
}

var _ turn.ASRProvider = (*LiveASR)(nil)

// NewLiveASR validates cfg and constructs a device-agnostic LiveASR adapter.
func NewLiveASR(cfg LiveASRConfig) (*LiveASR, error) {
	if err := validateAuthToken(cfg.AuthToken); err != nil {
		return nil, err
	}

	var endpoint *url.URL
	if strings.TrimSpace(cfg.Endpoint) != "" {
		u, err := ValidateEndpointURL(cfg.Endpoint, cfg.AllowNonLoopback)
		if err != nil {
			return nil, err
		}
		if u.Path == "" || u.Path == "/" {
			u.Path = DefaultLiveASRPath
		}
		endpoint = u
	}

	cliBin := strings.TrimSpace(cfg.CLIBinary)
	cliModel := strings.TrimSpace(cfg.CLIModelPath)
	if endpoint == nil && cliBin == "" {
		return nil, fmt.Errorf("%w: configure Endpoint or CLIBinary", ErrMissingEndpoint)
	}
	if cliBin != "" && cliModel == "" {
		return nil, fmt.Errorf("%w: CLIModelPath is required when CLIBinary is set", ErrMissingEndpoint)
	}
	if cfg.MaxWAVBytes < 0 {
		return nil, fmt.Errorf("providers: MaxWAVBytes must be non-negative (got %d)", cfg.MaxWAVBytes)
	}
	if cfg.CallTimeout < 0 {
		return nil, fmt.Errorf("providers: CallTimeout must be non-negative (got %v)", cfg.CallTimeout)
	}
	if cfg.MaxResponseBytes < 0 {
		return nil, fmt.Errorf("providers: MaxResponseBytes must be non-negative (got %d)", cfg.MaxResponseBytes)
	}

	maxWAV := cfg.MaxWAVBytes
	if maxWAV == 0 {
		maxWAV = capture.DefaultMaxWAVBytes
	}
	callTimeout := cfg.CallTimeout
	if callTimeout == 0 {
		callTimeout = DefaultLiveASRCallTimeout
	}
	maxResp := cfg.MaxResponseBytes
	if maxResp == 0 {
		maxResp = DefaultMaxASRResponseBytes
	}
	lang := strings.TrimSpace(cfg.Language)
	if lang == "" {
		lang = "en"
	}
	modelID := strings.TrimSpace(cfg.ModelID)
	if modelID == "" {
		if endpoint != nil {
			modelID = DefaultLiveASRModelID
		} else {
			modelID = DefaultLiveASRCLIModelID
		}
	}
	client := cfg.HTTPClient
	if client == nil {
		client = newDefaultHTTPClient()
	}
	clk := cfg.Clock
	if clk == nil {
		clk = turn.NewRealClock()
	}
	cliExec := cfg.CLIExec
	if cliExec == nil {
		cliExec = defaultRunWhisperCLI(maxResp)
	}

	extraArgs := make([]string, len(cfg.CLIExtraArgs))
	copy(extraArgs, cfg.CLIExtraArgs)

	return &LiveASR{
		endpoint:         endpoint,
		authToken:        cfg.AuthToken,
		cliBinary:        cliBin,
		cliModelPath:     cliModel,
		cliExtraArgs:     extraArgs,
		cliFallbackHTTP:  cfg.CLIFallbackOnHTTPError,
		cliExec:          cliExec,
		modelID:          modelID,
		language:         lang,
		maxWAVBytes:      maxWAV,
		callTimeout:      callTimeout,
		maxResponseBytes: maxResp,
		client:           client,
		clock:            clk,
	}, nil
}

// ModelID returns the configured recognizer model identifier.
func (a *LiveASR) ModelID() string { return a.modelID }

// SetHooks installs optional synchronization/observability hooks around active ASR calls.
func (a *LiveASR) SetHooks(onStart func(req turn.ASRRequest), onFinish func(rec turn.ASRCallRecord)) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.onStart = onStart
	a.onFinish = onFinish
}

// Stats returns a snapshot copy of LiveASR accounting (zero audio hashes or transcripts).
func (a *LiveASR) Stats() turn.ASRStats {
	a.mu.Lock()
	defer a.mu.Unlock()
	cp := make([]turn.ASRCallRecord, len(a.calls))
	copy(cp, a.calls)
	return turn.ASRStats{
		TotalCalls:      len(a.calls),
		DraftCalls:      a.draftCalls,
		FinalCalls:      a.finalCalls,
		DiscardedCalls:  a.discardCnt,
		TotalBusyNS:     a.totalBusy,
		DiscardedBusyNS: a.discardBusy,
		TotalSlotWaitNS: a.totalWait,
		Calls:           cp,
	}
}

// CLIFallbackCalls reports how many active calls executed via the serialized CLI backend.
func (a *LiveASR) CLIFallbackCalls() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.cliCalls
}

// Recognize validates canonical 16 kHz mono PCM16 WAV bytes in RAM, acquires the
// single prioritySlot (finals ahead of queued drafts), runs the resident HTTP
// or serialized CLI recognizer non-interruptibly, and records real timing telemetry.
func (a *LiveASR) Recognize(ctx context.Context, req turn.ASRRequest) (turn.ASRResult, error) {
	if _, _, err := capture.DecodeAndValidateWAVPCM16(req.WAV, a.maxWAVBytes); err != nil {
		return turn.ASRResult{ModelID: a.modelID}, fmt.Errorf("%w: %v", turn.ErrInvalidWAV, err)
	}
	wavCopy := bytes.Clone(req.WAV)

	queuedAt := a.clock.NowNS()
	if err := a.slot.Acquire(ctx, !req.IsDraft); err != nil {
		return turn.ASRResult{
			QueueStartNS: queuedAt,
			Discarded:    true,
			ModelID:      a.modelID,
		}, err
	}
	defer a.slot.Release()

	startNS := a.clock.NowNS()
	slotWaitNS := startNS - queuedAt
	if slotWaitNS < 0 {
		slotWaitNS = 0
	}

	a.mu.Lock()
	onStart := a.onStart
	onFinish := a.onFinish
	a.mu.Unlock()

	if onStart != nil {
		onStart(req)
	}

	// Active call is non-interruptible by caller cancellation to match resident
	// whisper.cpp semantics, while bounded by CallTimeout so a wedged server
	// cannot lock the single slot indefinitely.
	callCtx, cancel := context.WithTimeout(context.Background(), a.callTimeout)
	defer cancel()

	var (
		transcript string
		callErr    error
		usedCLI    bool
	)

	if a.endpoint != nil {
		transcript, callErr = a.callHTTP(callCtx, req, wavCopy)
		if callErr != nil && a.cliFallbackHTTP && a.cliBinary != "" && callCtx.Err() == nil {
			cliText, cliErr := a.callCLI(callCtx, wavCopy)
			if cliErr == nil {
				transcript = cliText
				callErr = nil
				usedCLI = true
			} else {
				callErr = wrapRedactedError("asr http and cli fallback failed", fmt.Errorf("asr http failed (%w); cli fallback failed: %v", callErr, cliErr), a.authToken)
			}
		}
	} else {
		transcript, callErr = a.callCLI(callCtx, wavCopy)
		usedCLI = true
	}

	endNS := a.clock.NowNS()
	busyNS := endNS - startNS
	if busyNS < 0 {
		busyNS = 0
	}

	// If the caller canceled while the non-interruptible call ran, discard the
	// transcript while preserving truthful busy & discarded accounting.
	discarded := ctx.Err() != nil
	if discarded {
		transcript = ""
		callErr = ctx.Err()
	}

	a.mu.Lock()
	a.callSeq++
	rec := turn.ASRCallRecord{
		CallID:     a.callSeq,
		SessionID:  req.SessionID,
		TurnID:     req.TurnID,
		Revision:   req.Revision,
		IsDraft:    req.IsDraft,
		QueuedAtNS: queuedAt,
		StartNS:    startNS,
		EndNS:      endNS,
		SlotWaitNS: slotWaitNS,
		BusyNS:     busyNS,
		Discarded:  discarded,
		InputBytes: len(wavCopy),
	}
	if callErr != nil {
		rec.Err = redactSecrets(callErr.Error(), a.authToken)
	}
	a.calls = append(a.calls, rec)
	a.totalBusy += busyNS
	a.totalWait += slotWaitNS
	if req.IsDraft {
		a.draftCalls++
	} else {
		a.finalCalls++
	}
	if discarded {
		a.discardCnt++
		a.discardBusy += busyNS
	}
	if usedCLI {
		a.cliCalls++
	}
	a.mu.Unlock()

	if onFinish != nil {
		onFinish(rec)
	}

	return turn.ASRResult{
		Transcript:   transcript,
		QueueStartNS: queuedAt,
		StartNS:      startNS,
		EndNS:        endNS,
		SlotWaitNS:   slotWaitNS,
		BusyNS:       busyNS,
		Discarded:    discarded,
		ModelID:      a.modelID,
	}, callErr
}

type whisperHTTPResponse struct {
	Text  string `json:"text"`
	Error string `json:"error,omitempty"`
}

func (a *LiveASR) callHTTP(ctx context.Context, req turn.ASRRequest, wav []byte) (string, error) {
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)

	part, err := mw.CreateFormFile("file", "audio.wav")
	if err != nil {
		return "", fmt.Errorf("asr: build multipart file: %w", err)
	}
	if _, err := part.Write(wav); err != nil {
		return "", fmt.Errorf("asr: write wav multipart: %w", err)
	}
	fields := [][2]string{
		{"response_format", "json"},
		{"temperature", "0.0"},
		{"temperature_inc", "0.0"},
		{"language", a.language},
	}
	for _, kv := range fields {
		if err := mw.WriteField(kv[0], kv[1]); err != nil {
			return "", fmt.Errorf("asr: write multipart field %s: %w", kv[0], err)
		}
	}
	if err := mw.Close(); err != nil {
		return "", fmt.Errorf("asr: close multipart: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, a.endpoint.String(), &body)
	if err != nil {
		return "", fmt.Errorf("asr: build request: %w", err)
	}
	httpReq.Header.Set("Content-Type", mw.FormDataContentType())
	httpReq.Header.Set("Accept", "application/json")
	if a.authToken != "" {
		httpReq.Header.Set("Authorization", "Bearer "+a.authToken)
	}
	if req.SessionID != "" {
		httpReq.Header.Set("X-Ada-Session-Id", req.SessionID)
	}
	if req.TurnID != "" {
		httpReq.Header.Set("X-Ada-Turn-Id", req.TurnID)
	}
	httpReq.Header.Set("X-Ada-Revision", strconv.Itoa(req.Revision))
	httpReq.Header.Set("X-Ada-Draft", strconv.FormatBool(req.IsDraft))

	resp, err := a.client.Do(httpReq)
	if err != nil {
		return "", wrapRedactedError("asr: http request failed", err, a.authToken)
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, int64(a.maxResponseBytes)+1))
	if err != nil {
		return "", wrapRedactedError("asr: read response", err, a.authToken)
	}
	if len(raw) > a.maxResponseBytes {
		return "", fmt.Errorf("%w: asr response exceeded %d bytes", ErrResponseTooLarge, a.maxResponseBytes)
	}
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("%w: asr status %d: %s", ErrHTTPStatus, resp.StatusCode, sanitizeErrorSnippetWithSecrets(raw, a.authToken))
	}

	if !utf8.Valid(raw) {
		return "", fmt.Errorf("%w: non-utf8 asr response", ErrInvalidToken)
	}
	var parsed whisperHTTPResponse
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return "", fmt.Errorf("%w: asr json decode: %v", ErrInvalidResponse, err)
	}
	if parsed.Error != "" {
		return "", fmt.Errorf("%w: asr upstream error: %s", ErrInvalidResponse, sanitizeErrorSnippetWithSecrets([]byte(parsed.Error), a.authToken))
	}
	if err := validateTranscriptText(parsed.Text, string(raw)); err != nil {
		return "", err
	}
	return strings.TrimSpace(parsed.Text), nil
}

func (a *LiveASR) callCLI(ctx context.Context, wav []byte) (string, error) {
	args := []string{
		"-m", a.cliModelPath,
		"-f", "-",
		"-nt",
		"-l", a.language,
		"-tp", "0.0",
	}
	args = append(args, a.cliExtraArgs...)
	out, err := a.cliExec(ctx, a.cliBinary, args, wav)
	if err != nil {
		return "", wrapRedactedError("asr: whisper-cli failed", err, a.authToken)
	}
	if len(out) > a.maxResponseBytes {
		return "", fmt.Errorf("%w: cli output exceeded %d bytes", ErrResponseTooLarge, a.maxResponseBytes)
	}
	text := string(out)
	if err := validateTranscriptText(text, ""); err != nil {
		return "", err
	}
	return strings.TrimSpace(text), nil
}

func defaultRunWhisperCLI(maxResp int) CLIExecFunc {
	return func(ctx context.Context, binary string, args []string, stdinWAV []byte) ([]byte, error) {
		cmd := exec.CommandContext(ctx, binary, args...)
		cmd.Stdin = bytes.NewReader(stdinWAV)
		var stdout, stderr limitedBuffer
		stdout.limit = maxResp + 1
		stderr.limit = 4096
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			if stderr.buf.Len() > 0 {
				return nil, fmt.Errorf("%w: %s", err, sanitizeErrorSnippet(stderr.buf.Bytes()))
			}
			return nil, err
		}
		return stdout.buf.Bytes(), nil
	}
}

type limitedBuffer struct {
	buf   bytes.Buffer
	limit int
}

func (b *limitedBuffer) Write(p []byte) (int, error) {
	if b.limit <= 0 {
		return len(p), nil
	}
	rem := b.limit - b.buf.Len()
	if rem > 0 {
		if len(p) > rem {
			b.buf.Write(p[:rem])
		} else {
			b.buf.Write(p)
		}
	}
	return len(p), nil
}

func validateTranscriptText(s, rawJSON string) error {
	if !utf8.ValidString(s) {
		return fmt.Errorf("%w: invalid utf-8 transcript", ErrInvalidToken)
	}
	if strings.ContainsRune(s, 0) {
		return fmt.Errorf("%w: NUL byte in transcript", ErrInvalidToken)
	}
	if rawJSON != "" && strings.ContainsRune(s, utf8.RuneError) && !strings.Contains(strings.ToLower(rawJSON), `\ufffd`) {
		return fmt.Errorf("%w: invalid utf-8 replacement rune in transcript", ErrInvalidToken)
	}
	return nil
}
