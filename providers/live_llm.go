package providers

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/WillBeebe/ada-conversation/turn"
)

const (
	// DefaultLiveLLMChatPath is the OpenAI/llama-server streaming completions path.
	DefaultLiveLLMChatPath = "/v1/chat/completions"
	// DefaultLiveLLMSlotsPath is the llama-server slot introspection endpoint.
	DefaultLiveLLMSlotsPath = "/slots"
	// DefaultLiveLLMSeed is the deterministic sampling seed used when Seed is unset.
	DefaultLiveLLMSeed = 42
	// DefaultLiveLLMRequestTimeout bounds a single streaming generation request.
	DefaultLiveLLMRequestTimeout = 30 * time.Second
	// DefaultSlotPollInterval controls /slots polling cadence during unwind confirmation.
	DefaultSlotPollInterval = 10 * time.Millisecond
	// DefaultSlotReleaseTimeout bounds waiting for provider-confirmed slot release.
	DefaultSlotReleaseTimeout = 5 * time.Second
	// DefaultMaxSSELineBytes bounds each SSE line read in RAM (64 KiB).
	DefaultMaxSSELineBytes = 64 * 1024
	// DefaultMaxSlotsResponseBytes bounds /slots response payload reads in RAM (256 KiB).
	DefaultMaxSlotsResponseBytes = 256 * 1024
	// DefaultMaxNon200SnippetBytes bounds the error snippet retained from non-200 responses (4 KiB).
	DefaultMaxNon200SnippetBytes = 4096
	// DefaultMaxNon200DrainBytes bounds non-200 response body draining to confirm clean EOF (64 KiB).
	DefaultMaxNon200DrainBytes = 64 * 1024
)

// SlotReleaseMode selects how LiveLLM confirms that the upstream single-slot
// generation server has finished unwinding before releasing the local prioritySlot.
type SlotReleaseMode string

const (
	// SlotReleaseAuto probes /slots on abort/cancellation; if the server supports
	// /slots (HTTP 200), it cancels the SSE HTTP connection and polls /slots until
	// the target slot reports idle. If /slots returns 404/405/501, it drains the
	// server response stream until actual server EOF/unwind.
	SlotReleaseAuto SlotReleaseMode = "auto"
	// SlotReleasePollSlots requires HTTP 200 /slots idle confirmation after every
	// active generation before releasing the single slot.
	SlotReleasePollSlots SlotReleaseMode = "poll_slots"
	// SlotReleaseUnwindEOF keeps the server stream open on caller cancellation
	// (while immediately halting caller token emissions) and waits for actual server
	// stream EOF before releasing the single slot.
	SlotReleaseUnwindEOF SlotReleaseMode = "unwind_eof"
)

// LiveLLMConfig configures LiveLLM for a single-slot OpenAI/llama-server loopback endpoint.
type LiveLLMConfig struct {
	// BaseURL is the loopback base URL (e.g. "http://127.0.0.1:8080").
	BaseURL string
	// ChatPath overrides the chat completions path (default "/v1/chat/completions").
	ChatPath string
	// SlotsPath overrides the llama-server /slots path (default "/slots").
	SlotsPath string
	// SlotID identifies the single slot monitored in /slots responses (default 0).
	SlotID int
	// AuthToken is an optional Bearer token for authenticated loopback endpoints.
	AuthToken string
	// AllowNonLoopback permits non-loopback BaseURL values when explicitly true.
	AllowNonLoopback bool

	// ModelID sets the default model identifier (default turn.DefaultQwenModelID).
	ModelID string
	// SystemPrompt is prepended ahead of ProviderContext.Summary and RetryInstruction.
	SystemPrompt string
	// MaxTokens caps emitted tokens; clamped strictly to <= turn.MaxAnswerTokens (128).
	MaxTokens int
	// Temperature sets deterministic sampling temperature (default 0.0).
	Temperature float64
	// TopP sets deterministic nucleus threshold (default 1.0 when <= 0).
	TopP float64
	// Seed sets deterministic RNG seed (default 42 when 0).
	Seed int

	// RequestTimeout bounds a streaming request (default 30s).
	RequestTimeout time.Duration
	// SlotReleaseMode selects /slots polling, server unwind EOF, or auto (default "auto").
	SlotReleaseMode SlotReleaseMode
	// SlotPollInterval controls /slots polling interval (default 10ms).
	SlotPollInterval time.Duration
	// SlotReleaseTimeout bounds waiting for confirmed slot release (default 5s).
	SlotReleaseTimeout time.Duration
	// MaxSSELineBytes caps a single SSE line length in RAM (default 64 KiB).
	MaxSSELineBytes int
	// HTTPClient overrides the HTTP client used for loopback calls.
	HTTPClient *http.Client
	// Clock supplies monotonic nanosecond timestamps (default turn.NewRealClock()).
	Clock turn.Clock
}

// LiveLLM implements turn.LLMProvider for a single-slot OpenAI/llama-server
// loopback SSE endpoint with a 128-token hard cap, deterministic parameters,
// and measured provider-confirmed slot release (never assuming disconnect frees slot).
type LiveLLM struct {
	chatURL            *url.URL
	slotsURL           *url.URL
	slotID             int
	authToken          string
	modelID            string
	systemPrompt       string
	maxTokens          int
	temperature        float64
	topP               float64
	seed               int
	requestTimeout     time.Duration
	releaseMode        SlotReleaseMode
	slotPollInterval   time.Duration
	slotReleaseTimeout time.Duration
	maxSSELineBytes    int
	client             *http.Client
	clock              turn.Clock
	slot               prioritySlot

	mu               sync.Mutex
	slotUncertain    bool
	onStart          func(req turn.LLMRequest)
	onToken          func(req turn.LLMRequest, idx int, token string)
	onRelease        func(rec turn.LLMCallRecord)
	callSeq          int
	calls            []turn.LLMCallRecord
	draftCalls       int
	finalCalls       int
	canceledCalls    int
	totalBusy        int64
	discardBusy      int64
	totalCancelLag   int64
	totalSlotWait    int64
	totalTokensEmit  int
	slotsPollCount   int
	unwindEOFCount   int
	unconfirmedCount int
}

var _ turn.LLMProvider = (*LiveLLM)(nil)

// NewLiveLLM validates cfg and constructs a single-slot LiveLLM adapter.
func NewLiveLLM(cfg LiveLLMConfig) (*LiveLLM, error) {
	if err := validateAuthToken(cfg.AuthToken); err != nil {
		return nil, err
	}
	base, err := ValidateEndpointURL(cfg.BaseURL, cfg.AllowNonLoopback)
	if err != nil {
		return nil, err
	}
	if cfg.SlotID < 0 {
		return nil, fmt.Errorf("providers: SlotID must be non-negative (got %d)", cfg.SlotID)
	}
	if cfg.Temperature < 0 || cfg.Temperature > 2.0 {
		return nil, fmt.Errorf("providers: Temperature %v out of [0,2]", cfg.Temperature)
	}
	if cfg.TopP < 0 || cfg.TopP > 1.0 {
		return nil, fmt.Errorf("providers: TopP %v out of [0,1]", cfg.TopP)
	}
	if cfg.RequestTimeout < 0 || cfg.SlotPollInterval < 0 || cfg.SlotReleaseTimeout < 0 {
		return nil, errors.New("providers: timeouts and poll intervals must be non-negative")
	}

	mode := cfg.SlotReleaseMode
	if mode == "" {
		mode = SlotReleaseAuto
	}
	switch mode {
	case SlotReleaseAuto, SlotReleasePollSlots, SlotReleaseUnwindEOF:
	default:
		return nil, fmt.Errorf("providers: unsupported SlotReleaseMode %q", mode)
	}

	chatPath := strings.TrimSpace(cfg.ChatPath)
	if chatPath == "" {
		chatPath = DefaultLiveLLMChatPath
	}
	chatURL := joinEndpointPath(base, chatPath)

	slotsPath := strings.TrimSpace(cfg.SlotsPath)
	if slotsPath == "" && mode != SlotReleaseUnwindEOF {
		slotsPath = DefaultLiveLLMSlotsPath
	}
	var slotsURL *url.URL
	if slotsPath != "" {
		slotsURL = joinEndpointPath(base, slotsPath)
	}
	if mode == SlotReleasePollSlots && slotsURL == nil {
		return nil, fmt.Errorf("%w: SlotsPath is required for poll_slots mode", ErrMissingEndpoint)
	}

	maxTok := cfg.MaxTokens
	if maxTok <= 0 || maxTok > turn.MaxAnswerTokens {
		maxTok = turn.MaxAnswerTokens
	}
	topP := cfg.TopP
	if topP == 0 {
		topP = 1.0
	}
	seed := cfg.Seed
	if seed == 0 {
		seed = DefaultLiveLLMSeed
	}
	reqTimeout := cfg.RequestTimeout
	if reqTimeout == 0 {
		reqTimeout = DefaultLiveLLMRequestTimeout
	}
	pollInterval := cfg.SlotPollInterval
	if pollInterval == 0 {
		pollInterval = DefaultSlotPollInterval
	}
	releaseTimeout := cfg.SlotReleaseTimeout
	if releaseTimeout == 0 {
		releaseTimeout = DefaultSlotReleaseTimeout
	}
	maxSSELine := cfg.MaxSSELineBytes
	if maxSSELine <= 0 {
		maxSSELine = DefaultMaxSSELineBytes
	}
	modelID := strings.TrimSpace(cfg.ModelID)
	if modelID == "" {
		modelID = turn.DefaultQwenModelID
	}
	client := cfg.HTTPClient
	if client == nil {
		client = newDefaultHTTPClient()
	}
	clk := cfg.Clock
	if clk == nil {
		clk = turn.NewRealClock()
	}

	return &LiveLLM{
		chatURL:            chatURL,
		slotsURL:           slotsURL,
		slotID:             cfg.SlotID,
		authToken:          cfg.AuthToken,
		modelID:            modelID,
		systemPrompt:       strings.TrimSpace(cfg.SystemPrompt),
		maxTokens:          maxTok,
		temperature:        cfg.Temperature,
		topP:               topP,
		seed:               seed,
		requestTimeout:     reqTimeout,
		releaseMode:        mode,
		slotPollInterval:   pollInterval,
		slotReleaseTimeout: releaseTimeout,
		maxSSELineBytes:    maxSSELine,
		client:             client,
		clock:              clk,
	}, nil
}

func joinEndpointPath(base *url.URL, path string) *url.URL {
	cp := *base
	if !strings.HasPrefix(path, "/") {
		path = "/" + path
	}
	basePath := strings.TrimRight(cp.Path, "/")
	cp.Path = basePath + path
	return &cp
}

// ModelID returns the configured LLM model identifier.
func (l *LiveLLM) ModelID() string { return l.modelID }

// SlotUncertain reports whether the single slot is currently marked uncertain
// following an unconfirmed unwind timeout/error.
func (l *LiveLLM) SlotUncertain() bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.slotUncertain
}

// SetHooks installs optional observability hooks for deterministic concurrency tests.
func (l *LiveLLM) SetHooks(
	onStart func(req turn.LLMRequest),
	onToken func(req turn.LLMRequest, idx int, token string),
	onRelease func(rec turn.LLMCallRecord),
) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.onStart = onStart
	l.onToken = onToken
	l.onRelease = onRelease
}

// Stats returns a snapshot copy of LiveLLM call telemetry.
func (l *LiveLLM) Stats() turn.LLMStats {
	l.mu.Lock()
	defer l.mu.Unlock()
	cp := make([]turn.LLMCallRecord, len(l.calls))
	copy(cp, l.calls)
	return turn.LLMStats{
		TotalCalls:         len(l.calls),
		DraftCalls:         l.draftCalls,
		FinalCalls:         l.finalCalls,
		CanceledCalls:      l.canceledCalls,
		TotalBusyNS:        l.totalBusy,
		DiscardedBusyNS:    l.discardBusy,
		TotalCancelLagNS:   l.totalCancelLag,
		TotalSlotWaitNS:    l.totalSlotWait,
		TotalTokensEmitted: l.totalTokensEmit,
		Calls:              cp,
	}
}

// ReleaseStats reports measured slot confirmation diagnostics.
func (l *LiveLLM) ReleaseStats() (slotsPolls, unwindEOFs, unconfirmed int) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.slotsPollCount, l.unwindEOFCount, l.unconfirmedCount
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatCompletionRequest struct {
	Model       string        `json:"model"`
	Stream      bool          `json:"stream"`
	MaxTokens   int           `json:"max_tokens"`
	NPredict    int           `json:"n_predict"`
	Temperature float64       `json:"temperature"`
	TopP        float64       `json:"top_p"`
	Seed        int           `json:"seed"`
	CachePrompt bool          `json:"cache_prompt"`
	Messages    []chatMessage `json:"messages"`
}

// Stream executes one single-slot loopback SSE completion request, enforcing the
// 128-token hard cap and measuring actual provider-confirmed slot release before
// returning and freeing the local prioritySlot.
func (l *LiveLLM) Stream(ctx context.Context, req turn.LLMRequest, emit func(token string) error) (turn.LLMResult, error) {
	if emit == nil {
		return turn.LLMResult{ModelID: l.modelID}, ErrNilEmitter
	}
	if strings.TrimSpace(req.Transcript) == "" {
		return turn.LLMResult{ModelID: l.modelID}, ErrEmptyPrompt
	}

	queuedAt := l.clock.NowNS()
	if err := l.slot.Acquire(ctx, !req.IsDraft); err != nil {
		now := l.clock.NowNS()
		return turn.LLMResult{
			QueueStartNS:   queuedAt,
			SlotReleasedNS: now,
			Canceled:       true,
			ModelID:        l.modelID,
		}, err
	}
	defer l.slot.Release()

	startNS := l.clock.NowNS()
	slotWaitNS := startNS - queuedAt
	if slotWaitNS < 0 {
		slotWaitNS = 0
	}

	l.mu.Lock()
	uncertain := l.slotUncertain
	onStart := l.onStart
	onToken := l.onToken
	onRelease := l.onRelease
	l.mu.Unlock()

	// Fail closed if the previous call left the upstream slot uncertain until
	// /slots confirms the server is idle again.
	if uncertain {
		reconciled, rErr := l.reconcileUncertainSlot(ctx)
		if !reconciled {
			endNS := l.clock.NowNS()
			busyNS := maxInt64(0, endNS-startNS)
			errOut := fmt.Errorf("%w: %w", ErrSlotUncertain, rErr)
			return l.finishRecord(req, queuedAt, startNS, nil, nil, 0, slotWaitNS, busyNS, 0, 0, false, errOut, onRelease), errOut
		}
		l.mu.Lock()
		l.slotUncertain = false
		l.mu.Unlock()
	}

	capTokens := l.effectiveMaxTokens(req.MaxTokens)
	modelName := strings.TrimSpace(req.Model)
	if modelName == "" {
		modelName = l.modelID
	}

	if onStart != nil {
		onStart(req)
	}

	payload, err := json.Marshal(l.buildRequest(req, modelName, capTokens))
	if err != nil {
		releasedNS := l.clock.NowNS()
		busyNS := maxInt64(0, releasedNS-startNS)
		errOut := fmt.Errorf("llm: marshal request: %w", err)
		return l.finishRecord(req, queuedAt, startNS, nil, nil, releasedNS, slotWaitNS, busyNS, 0, 0, false, errOut, onRelease), errOut
	}

	// Stream request uses an independent timeout context so UnwindEOF mode can
	// observe caller cancellation, halt emissions immediately, and drain until
	// server EOF before freeing the slot.
	reqCtx, reqCancel := context.WithTimeout(context.Background(), l.requestTimeout)
	defer reqCancel()

	httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, l.chatURL.String(), bytes.NewReader(payload))
	if err != nil {
		releasedNS := l.clock.NowNS()
		busyNS := maxInt64(0, releasedNS-startNS)
		errOut := fmt.Errorf("llm: build request: %w", err)
		return l.finishRecord(req, queuedAt, startNS, nil, nil, releasedNS, slotWaitNS, busyNS, 0, 0, false, errOut, onRelease), errOut
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "text/event-stream")
	if l.authToken != "" {
		httpReq.Header.Set("Authorization", "Bearer "+l.authToken)
	}
	if req.SessionID != "" {
		httpReq.Header.Set("X-Ada-Session-Id", req.SessionID)
	}
	if req.TurnID != "" {
		httpReq.Header.Set("X-Ada-Turn-Id", req.TurnID)
	}
	httpReq.Header.Set("X-Ada-Revision", strconv.Itoa(req.Revision))
	httpReq.Header.Set("X-Ada-Draft", strconv.FormatBool(req.IsDraft))

	doCh := make(chan httpDoResult, 1)
	go func() {
		resp, doErr := l.client.Do(httpReq)
		doCh <- httpDoResult{resp: resp, err: doErr}
	}()

	var (
		resp         *http.Response
		firstTokenNS *int64
		canceledAtNS *int64
		cancelLagNS  int64
		tokensEmit   int
		canceled     bool
		streamErr    error
	)

	// Wait for HTTP response headers or caller cancellation before TTFT.
	select {
	case res := <-doCh:
		if res.err != nil {
			if ctx.Err() != nil {
				canceled = true
				cAt := l.clock.NowNS()
				canceledAtNS = &cAt
				streamErr = ctx.Err()
			} else {
				streamErr = wrapRedactedError("llm: http request failed", res.err, l.authToken)
			}
		} else {
			resp = res.resp
		}
	case <-ctx.Done():
		canceled = true
		cAt := l.clock.NowNS()
		canceledAtNS = &cAt
		streamErr = ctx.Err()

		// Caller canceled before headers arrived. Confirm release via /slots or
		// server unwind EOF without assuming disconnect immediately freed the slot.
		releaseErr := l.unwindBeforeHeaders(reqCtx, reqCancel, doCh)
		endNS := l.clock.NowNS()
		busyNS := maxInt64(0, endNS-startNS)
		var releasedNS int64
		if releaseErr != nil {
			streamErr = errors.Join(streamErr, releaseErr)
		} else {
			releasedNS = endNS
			cancelLagNS = maxInt64(0, releasedNS-cAt)
		}
		return l.finishRecord(req, queuedAt, startNS, firstTokenNS, canceledAtNS, releasedNS, slotWaitNS, busyNS, cancelLagNS, tokensEmit, canceled, streamErr, onRelease), streamErr
	}

	if streamErr != nil {
		// Pre-header transport/timeout failure after POST dispatch is ambiguous:
		// never assume the upstream slot is idle without positive confirmation.
		releaseErr := l.confirmPreHeaderFailure()
		endNS := l.clock.NowNS()
		busyNS := maxInt64(0, endNS-startNS)
		var releasedNS int64
		if releaseErr != nil {
			streamErr = errors.Join(streamErr, releaseErr)
		} else {
			releasedNS = endNS
			if canceledAtNS != nil {
				cancelLagNS = maxInt64(0, releasedNS-*canceledAtNS)
			}
		}
		return l.finishRecord(req, queuedAt, startNS, firstTokenNS, canceledAtNS, releasedNS, slotWaitNS, busyNS, cancelLagNS, tokensEmit, canceled, streamErr, onRelease), streamErr
	}

	// Non-200 HTTP status: capture bounded snippet while requiring actual clean EOF
	// (bounded drain) or positive /slots idle confirmation before reporting release.
	if resp.StatusCode != http.StatusOK {
		errBody, releaseErr := l.confirmNon200Release(reqCancel, resp.Body)
		streamErr = fmt.Errorf("%w: llm status %d: %s", ErrHTTPStatus, resp.StatusCode, sanitizeErrorSnippetWithSecrets(errBody, l.authToken))
		endNS := l.clock.NowNS()
		busyNS := maxInt64(0, endNS-startNS)
		var releasedNS int64
		if releaseErr != nil {
			streamErr = errors.Join(streamErr, releaseErr)
		} else {
			releasedNS = endNS
		}
		return l.finishRecord(req, queuedAt, startNS, firstTokenNS, canceledAtNS, releasedNS, slotWaitNS, busyNS, cancelLagNS, tokensEmit, canceled, streamErr, onRelease), streamErr
	}

	// Spawn a single body reader goroutine that exclusively owns resp.Body.
	// Closing resp.Body inside this goroutine ensures zero concurrent Read/Close races.
	lineCh := make(chan sseLineItem, 1)
	readerDone := make(chan struct{})
	go func() {
		defer close(readerDone)
		defer close(lineCh)
		defer resp.Body.Close()

		br := bufio.NewReaderSize(resp.Body, min(l.maxSSELineBytes, 64*1024))
		for {
			line, rErr := readBoundedLine(br, l.maxSSELineBytes)
			if len(line) > 0 || rErr != nil {
				lineCh <- sseLineItem{line: line, err: rErr}
			}
			if rErr != nil {
				return
			}
		}
	}()

	var (
		doneMarkerSeen   bool
		finishReasonSeen bool
		streamEOF        bool
		needUnwind       bool
		readerAborted    bool
	)

readLoop:
	for {
		// Prioritize caller cancellation before reading or emitting another chunk.
		if err := ctx.Err(); err != nil {
			canceled = true
			cAt := l.clock.NowNS()
			canceledAtNS = &cAt
			streamErr = err
			needUnwind = true
			break readLoop
		}

		select {
		case <-ctx.Done():
			canceled = true
			cAt := l.clock.NowNS()
			canceledAtNS = &cAt
			streamErr = ctx.Err()
			needUnwind = true
			break readLoop

		case item, ok := <-lineCh:
			if !ok {
				streamEOF = true
				break readLoop
			}
			// Re-check cancellation if both channels were ready simultaneously.
			if err := ctx.Err(); err != nil {
				canceled = true
				cAt := l.clock.NowNS()
				canceledAtNS = &cAt
				streamErr = err
				needUnwind = true
				break readLoop
			}
			if item.line != "" {
				tok, isDone, hasFinish, parseErr := parseSSELine(item.line)
				if parseErr != nil {
					streamErr = wrapRedactedError("llm", parseErr, l.authToken)
					needUnwind = true
					break readLoop
				}
				if hasFinish {
					finishReasonSeen = true
				}
				if isDone {
					doneMarkerSeen = true
					if item.err == io.EOF {
						streamEOF = true
					}
					break readLoop
				}
				if tok != "" {
					if tokensEmit >= capTokens {
						// Enforce 128-token hard cap: never emit token #129; confirm server unwind!
						needUnwind = true
						break readLoop
					}
					if firstTokenNS == nil {
						t := l.clock.NowNS()
						firstTokenNS = &t
					}
					if err := emit(tok); err != nil {
						if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || ctx.Err() != nil {
							canceled = true
							cAt := l.clock.NowNS()
							canceledAtNS = &cAt
						}
						streamErr = err
						needUnwind = true
						break readLoop
					}
					tokensEmit++
					if onToken != nil {
						onToken(req, tokensEmit-1, tok)
					}
					if tokensEmit >= capTokens {
						// Hard cap reached cleanly after emitting capTokens; wait for server
						// to complete or unwind its slot before returning.
						needUnwind = true
						break readLoop
					}
				}
			}
			if item.err != nil {
				if errors.Is(item.err, io.EOF) {
					streamEOF = true
				} else {
					streamErr = wrapRedactedError("llm: stream read failed", item.err, l.authToken)
					needUnwind = true
					readerAborted = true
				}
				break readLoop
			}
		}
	}

	// Confirm actual server slot release before releasing local prioritySlot.
	var releaseErr error
	if needUnwind {
		releaseErr = l.confirmStreamUnwind(reqCancel, lineCh, readerDone, readerAborted)
	} else {
		// Clean completion ([DONE] or EOF): finish draining to EOF so readerDone
		// exits cleanly, and in strict poll_slots mode (or on truncated EOF)
		// verify /slots idle as well.
		if !streamEOF {
			if drainErr := l.drainReaderToEOF(reqCancel, lineCh, readerDone, false); drainErr != nil {
				releaseErr = drainErr
			}
		} else {
			<-readerDone
		}
		if !doneMarkerSeen && !finishReasonSeen && streamErr == nil {
			streamErr = fmt.Errorf("%w: unexpected EOF before [DONE] or finish_reason", ErrInvalidSSE)
		}
		if releaseErr == nil && l.slotsURL != nil {
			if l.releaseMode == SlotReleasePollSlots {
				releaseErr = l.pollSlotsUntilIdle()
			} else if streamErr != nil && l.releaseMode == SlotReleaseAuto {
				probeCtx, cancel := context.WithTimeout(context.Background(), l.slotReleaseTimeout)
				status, probeErr := l.probeSlotsOnce(probeCtx)
				cancel()
				switch status {
				case slotProbeBusy:
					releaseErr = l.pollSlotsUntilIdle()
				case slotProbeError:
					l.markSlotUncertain()
					releaseErr = fmt.Errorf("%w: /slots probe failed after truncated stream: %v", ErrSlotReleaseUnconfirmed, probeErr)
				}
			}
		}
	}
	if releaseErr != nil {
		if streamErr == nil {
			streamErr = releaseErr
		} else {
			streamErr = errors.Join(streamErr, releaseErr)
		}
	}

	endNS := l.clock.NowNS()
	busyNS := maxInt64(0, endNS-startNS)
	var releasedNS int64
	if releaseErr == nil {
		releasedNS = endNS
		if canceledAtNS != nil {
			cancelLagNS = maxInt64(0, releasedNS-*canceledAtNS)
		}
	}

	return l.finishRecord(req, queuedAt, startNS, firstTokenNS, canceledAtNS, releasedNS, slotWaitNS, busyNS, cancelLagNS, tokensEmit, canceled, streamErr, onRelease), streamErr
}

func (l *LiveLLM) effectiveMaxTokens(reqMax int) int {
	capTok := l.maxTokens
	if reqMax > 0 && reqMax < capTok {
		capTok = reqMax
	}
	if capTok <= 0 || capTok > turn.MaxAnswerTokens {
		capTok = turn.MaxAnswerTokens
	}
	return capTok
}

func (l *LiveLLM) buildRequest(req turn.LLMRequest, modelName string, capTokens int) chatCompletionRequest {
	var sysParts []string
	if l.systemPrompt != "" {
		sysParts = append(sysParts, l.systemPrompt)
	}
	if s := strings.TrimSpace(req.ProviderContext.Summary); s != "" {
		sysParts = append(sysParts, s)
	}
	if r := strings.TrimSpace(req.RetryInstruction); r != "" {
		sysParts = append(sysParts, "Retry instruction: "+r)
	}

	hist := req.History
	if len(hist) > turn.MaxSessionHistory {
		hist = hist[len(hist)-turn.MaxSessionHistory:]
	}

	msgs := make([]chatMessage, 0, 2+len(hist)*2)
	if len(sysParts) > 0 {
		msgs = append(msgs, chatMessage{
			Role:    "system",
			Content: strings.Join(sysParts, "\n\n"),
		})
	}
	for _, ex := range hist {
		if u := strings.TrimSpace(ex.UserText); u != "" {
			msgs = append(msgs, chatMessage{Role: "user", Content: u})
		}
		if a := strings.TrimSpace(ex.AssistantText); a != "" {
			msgs = append(msgs, chatMessage{Role: "assistant", Content: a})
		}
	}
	msgs = append(msgs, chatMessage{
		Role:    "user",
		Content: req.Transcript,
	})

	return chatCompletionRequest{
		Model:       modelName,
		Stream:      true,
		MaxTokens:   capTokens,
		NPredict:    capTokens,
		Temperature: l.temperature,
		TopP:        l.topP,
		Seed:        l.seed,
		CachePrompt: true,
		Messages:    msgs,
	}
}

func (l *LiveLLM) finishRecord(
	req turn.LLMRequest,
	queuedAt, startNS int64,
	firstTokenNS, canceledAtNS *int64,
	releasedNS, slotWaitNS, busyNS, cancelLagNS int64,
	tokensEmit int,
	canceled bool,
	streamErr error,
	onRelease func(rec turn.LLMCallRecord),
) turn.LLMResult {
	l.mu.Lock()
	l.callSeq++
	rec := turn.LLMCallRecord{
		CallID:         l.callSeq,
		SessionID:      req.SessionID,
		TurnID:         req.TurnID,
		Revision:       req.Revision,
		IsDraft:        req.IsDraft,
		QueuedAtNS:     queuedAt,
		StartNS:        startNS,
		FirstTokenNS:   copyInt64Ptr(firstTokenNS),
		CanceledAtNS:   copyInt64Ptr(canceledAtNS),
		SlotReleasedNS: releasedNS,
		SlotWaitNS:     slotWaitNS,
		BusyNS:         busyNS,
		CancelLagNS:    cancelLagNS,
		TokensEmitted:  tokensEmit,
		Canceled:       canceled,
	}
	if streamErr != nil {
		rec.Err = redactSecrets(streamErr.Error(), l.authToken)
	}
	l.calls = append(l.calls, rec)
	l.totalBusy += busyNS
	l.totalSlotWait += slotWaitNS
	l.totalCancelLag += cancelLagNS
	l.totalTokensEmit += tokensEmit
	if req.IsDraft {
		l.draftCalls++
	} else {
		l.finalCalls++
	}
	if canceled {
		l.canceledCalls++
		l.discardBusy += busyNS
	}
	l.mu.Unlock()

	if onRelease != nil {
		onRelease(rec)
	}

	return turn.LLMResult{
		QueueStartNS:   queuedAt,
		StartNS:        startNS,
		FirstTokenNS:   copyInt64Ptr(firstTokenNS),
		CanceledAtNS:   copyInt64Ptr(canceledAtNS),
		SlotReleasedNS: releasedNS,
		SlotWaitNS:     slotWaitNS,
		BusyNS:         busyNS,
		CancelLagNS:    cancelLagNS,
		TokensEmitted:  tokensEmit,
		Canceled:       canceled,
		ModelID:        l.modelID,
	}
}
