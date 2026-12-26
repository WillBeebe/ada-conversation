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
	"strings"
	"time"
	"unicode/utf8"
)

type httpDoResult struct {
	resp *http.Response
	err  error
}

type sseLineItem struct {
	line string
	err  error
}

type sseChunk struct {
	Choices []struct {
		Index int `json:"index"`
		Delta struct {
			Role    string `json:"role,omitempty"`
			Content string `json:"content,omitempty"`
		} `json:"delta"`
		FinishReason *string `json:"finish_reason,omitempty"`
	} `json:"choices"`
	Error *struct {
		Message string `json:"message"`
		Type    string `json:"type,omitempty"`
		Code    any    `json:"code,omitempty"`
	} `json:"error,omitempty"`
}

type slotInfo struct {
	ID           int   `json:"id"`
	IsProcessing *bool `json:"is_processing,omitempty"`
	State        *int  `json:"state,omitempty"`
}

type slotProbeStatus int

const (
	slotProbeIdle slotProbeStatus = iota
	slotProbeBusy
	slotProbeUnsupported
	slotProbeError
)

type non200DrainResult struct {
	snippet  []byte
	cleanEOF bool
	err      error
}

func (l *LiveLLM) confirmNon200Release(reqCancel context.CancelFunc, body io.ReadCloser) ([]byte, error) {
	drainCh := make(chan non200DrainResult, 1)
	go func() {
		defer body.Close()
		var (
			snippet []byte
			total   int64
		)
		buf := make([]byte, 4096)
		for {
			n, rErr := body.Read(buf)
			if n > 0 {
				if len(snippet) < DefaultMaxNon200SnippetBytes {
					rem := DefaultMaxNon200SnippetBytes - len(snippet)
					if n < rem {
						snippet = append(snippet, buf[:n]...)
					} else {
						snippet = append(snippet, buf[:rem]...)
					}
				}
				total += int64(n)
				if total > DefaultMaxNon200DrainBytes {
					drainCh <- non200DrainResult{
						snippet:  snippet,
						cleanEOF: false,
						err:      fmt.Errorf("%w: non-200 response exceeded %d byte drain limit without EOF", ErrResponseTooLarge, DefaultMaxNon200DrainBytes),
					}
					return
				}
			}
			if rErr != nil {
				if errors.Is(rErr, io.EOF) {
					drainCh <- non200DrainResult{snippet: snippet, cleanEOF: true}
					return
				}
				drainCh <- non200DrainResult{snippet: snippet, cleanEOF: false, err: rErr}
				return
			}
		}
	}()

	timer := time.NewTimer(l.slotReleaseTimeout)
	defer timer.Stop()

	var res non200DrainResult
	select {
	case res = <-drainCh:
		if !res.cleanEOF {
			reqCancel()
		}
	case <-timer.C:
		reqCancel()
		res = <-drainCh
		res.cleanEOF = false
		res.err = fmt.Errorf("timed out waiting %v for non-200 response EOF", l.slotReleaseTimeout)
	}

	switch l.releaseMode {
	case SlotReleasePollSlots:
		if l.slotsURL == nil {
			l.markSlotUncertain()
			return res.snippet, fmt.Errorf("%w: non-200 status with no /slots endpoint", ErrSlotReleaseUnconfirmed)
		}
		return res.snippet, l.pollSlotsUntilIdle()

	case SlotReleaseAuto:
		if l.slotsURL != nil {
			probeCtx, cancel := context.WithTimeout(context.Background(), l.slotReleaseTimeout)
			status, probeErr := l.probeSlotsOnce(probeCtx)
			cancel()
			switch status {
			case slotProbeIdle:
				return res.snippet, nil
			case slotProbeBusy:
				return res.snippet, l.pollSlotsUntilIdle()
			case slotProbeUnsupported:
				// Fall through to clean-EOF confirmation when /slots is unsupported.
			default:
				l.markSlotUncertain()
				return res.snippet, fmt.Errorf("%w: /slots probe failed after non-200 status: %v", ErrSlotReleaseUnconfirmed, probeErr)
			}
		}
		if res.cleanEOF {
			return res.snippet, nil
		}
		l.markSlotUncertain()
		return res.snippet, fmt.Errorf("%w: non-200 response did not reach clean EOF: %v", ErrSlotReleaseUnconfirmed, res.err)

	default: // SlotReleaseUnwindEOF
		if res.cleanEOF {
			return res.snippet, nil
		}
		l.markSlotUncertain()
		return res.snippet, fmt.Errorf("%w: non-200 response did not reach clean EOF: %v", ErrSlotReleaseUnconfirmed, res.err)
	}
}

func (l *LiveLLM) confirmPreHeaderFailure() error {
	switch l.releaseMode {
	case SlotReleasePollSlots:
		if l.slotsURL == nil {
			l.markSlotUncertain()
			return fmt.Errorf("%w: pre-header failure with no /slots endpoint", ErrSlotReleaseUnconfirmed)
		}
		return l.pollSlotsUntilIdle()
	case SlotReleaseAuto:
		if l.slotsURL == nil {
			l.markSlotUncertain()
			return fmt.Errorf("%w: pre-header failure with no /slots endpoint", ErrSlotReleaseUnconfirmed)
		}
		probeCtx, cancel := context.WithTimeout(context.Background(), l.slotReleaseTimeout)
		status, probeErr := l.probeSlotsOnce(probeCtx)
		cancel()
		switch status {
		case slotProbeIdle:
			return nil
		case slotProbeBusy:
			return l.pollSlotsUntilIdle()
		case slotProbeUnsupported:
			l.markSlotUncertain()
			return fmt.Errorf("%w: pre-header failure without /slots support: %v", ErrSlotReleaseUnconfirmed, probeErr)
		default:
			l.markSlotUncertain()
			return fmt.Errorf("%w: /slots probe failed after pre-header failure: %v", ErrSlotReleaseUnconfirmed, probeErr)
		}
	default: // SlotReleaseUnwindEOF
		l.markSlotUncertain()
		return fmt.Errorf("%w: pre-header transport failure in unwind_eof mode without response EOF", ErrSlotReleaseUnconfirmed)
	}
}

func (l *LiveLLM) unwindBeforeHeaders(
	reqCtx context.Context,
	reqCancel context.CancelFunc,
	doCh <-chan httpDoResult,
) error {
	useSlots := l.releaseMode == SlotReleasePollSlots
	if l.releaseMode == SlotReleaseAuto && l.slotsURL != nil {
		probeCtx, cancel := context.WithTimeout(context.Background(), l.slotReleaseTimeout)
		status, probeErr := l.probeSlotsOnce(probeCtx)
		cancel()
		switch status {
		case slotProbeIdle, slotProbeBusy:
			useSlots = true
		case slotProbeUnsupported:
			useSlots = false
		default:
			reqCancel()
			res := <-doCh
			if res.resp != nil && res.resp.Body != nil {
				_ = res.resp.Body.Close()
			}
			l.markSlotUncertain()
			return fmt.Errorf("%w: /slots probe failed during pre-header cancel: %v", ErrSlotReleaseUnconfirmed, probeErr)
		}
	}

	if useSlots {
		reqCancel()
		res := <-doCh
		if res.resp != nil && res.resp.Body != nil {
			_ = res.resp.Body.Close()
		}
		return l.pollSlotsUntilIdle()
	}

	// Server unwind EOF mode: wait bounded by SlotReleaseTimeout for headers + body EOF.
	timer := time.NewTimer(l.slotReleaseTimeout)
	defer timer.Stop()

	var resp *http.Response
	select {
	case res := <-doCh:
		if res.err != nil {
			// A transport error or timeout before headers yields no response EOF;
			// fail closed rather than assuming the server released its slot.
			l.markSlotUncertain()
			return fmt.Errorf("%w: pre-header transport failure without server unwind EOF: %v", ErrSlotReleaseUnconfirmed, res.err)
		}
		resp = res.resp
	case <-timer.C:
		reqCancel()
		res := <-doCh
		if res.resp != nil && res.resp.Body != nil {
			_ = res.resp.Body.Close()
		}
		l.markSlotUncertain()
		return fmt.Errorf("%w: timed out waiting for server headers unwind", ErrSlotReleaseUnconfirmed)
	}

	drainDone := make(chan error, 1)
	go func() {
		defer resp.Body.Close()
		_, err := io.Copy(io.Discard, resp.Body)
		drainDone <- err
	}()
	select {
	case err := <-drainDone:
		if err != nil {
			l.markSlotUncertain()
			return fmt.Errorf("%w: server unwind stream error: %v", ErrSlotReleaseUnconfirmed, err)
		}
		l.recordUnwindEOF()
		return nil
	case <-timer.C:
		reqCancel()
		<-drainDone
		l.markSlotUncertain()
		return fmt.Errorf("%w: timed out waiting for server unwind EOF", ErrSlotReleaseUnconfirmed)
	}
}

func (l *LiveLLM) confirmStreamUnwind(
	reqCancel context.CancelFunc,
	lineCh <-chan sseLineItem,
	readerDone <-chan struct{},
	readerAborted bool,
) error {
	useSlots := l.releaseMode == SlotReleasePollSlots
	if l.releaseMode == SlotReleaseAuto && l.slotsURL != nil {
		probeCtx, cancel := context.WithTimeout(context.Background(), l.slotReleaseTimeout)
		status, probeErr := l.probeSlotsOnce(probeCtx)
		cancel()
		switch status {
		case slotProbeIdle, slotProbeBusy:
			useSlots = true
		case slotProbeUnsupported:
			useSlots = false
		default:
			reqCancel()
			drainUntilClosed(lineCh, readerDone)
			l.markSlotUncertain()
			return fmt.Errorf("%w: /slots probe failed: %v", ErrSlotReleaseUnconfirmed, probeErr)
		}
	}

	if useSlots {
		reqCancel()
		drainUntilClosed(lineCh, readerDone)
		return l.pollSlotsUntilIdle()
	}

	if readerAborted {
		// Reader closed the connection early due to a read/framing error without
		// reaching server EOF and no /slots endpoint is available to confirm idle.
		drainUntilClosed(lineCh, readerDone)
		l.markSlotUncertain()
		return fmt.Errorf("%w: reader aborted before server EOF without /slots confirmation", ErrSlotReleaseUnconfirmed)
	}

	return l.drainReaderToEOF(reqCancel, lineCh, readerDone, true)
}

func (l *LiveLLM) drainReaderToEOF(
	reqCancel context.CancelFunc,
	lineCh <-chan sseLineItem,
	readerDone <-chan struct{},
	recordUnwind bool,
) error {
	timer := time.NewTimer(l.slotReleaseTimeout)
	defer timer.Stop()

	for {
		select {
		case item, ok := <-lineCh:
			if !ok {
				<-readerDone
				if recordUnwind {
					l.recordUnwindEOF()
				}
				return nil
			}
			if item.err != nil {
				if errors.Is(item.err, io.EOF) {
					<-readerDone
					if recordUnwind {
						l.recordUnwindEOF()
					}
					return nil
				}
				<-readerDone
				l.markSlotUncertain()
				return fmt.Errorf("%w: stream error before EOF: %v", ErrSlotReleaseUnconfirmed, item.err)
			}
		case <-timer.C:
			reqCancel()
			drainUntilClosed(lineCh, readerDone)
			l.markSlotUncertain()
			return fmt.Errorf("%w: timed out waiting %v for server unwind EOF", ErrSlotReleaseUnconfirmed, l.slotReleaseTimeout)
		}
	}
}

func drainUntilClosed(lineCh <-chan sseLineItem, readerDone <-chan struct{}) {
	for {
		select {
		case _, ok := <-lineCh:
			if !ok {
				<-readerDone
				return
			}
		case <-readerDone:
			return
		}
	}
}

func (l *LiveLLM) pollSlotsUntilIdle() error {
	deadline := time.Now().Add(l.slotReleaseTimeout)
	var lastErr error
	for {
		rem := time.Until(deadline)
		if rem <= 0 {
			l.markSlotUncertain()
			if lastErr != nil {
				return fmt.Errorf("%w: timed out after %v (%v)", ErrSlotReleaseUnconfirmed, l.slotReleaseTimeout, lastErr)
			}
			return fmt.Errorf("%w: slot %d still busy after %v", ErrSlotReleaseUnconfirmed, l.slotID, l.slotReleaseTimeout)
		}
		probeCtx, cancel := context.WithTimeout(context.Background(), rem)
		status, err := l.probeSlotsOnce(probeCtx)
		cancel()

		switch status {
		case slotProbeIdle:
			return nil
		case slotProbeBusy:
			lastErr = nil
		default:
			lastErr = err
		}

		sleepDur := l.slotPollInterval
		if rem := time.Until(deadline); rem <= 0 {
			continue
		} else if sleepDur > rem {
			sleepDur = rem
		}
		_ = sleepReal(context.Background(), sleepDur)
	}
}

func (l *LiveLLM) reconcileUncertainSlot(ctx context.Context) (bool, error) {
	if l.slotsURL == nil {
		return false, errors.New("no /slots endpoint configured to reconcile uncertain slot")
	}
	deadline := time.Now().Add(l.slotReleaseTimeout)
	var lastErr error
	for {
		if err := ctx.Err(); err != nil {
			return false, err
		}
		rem := time.Until(deadline)
		if rem <= 0 {
			if lastErr != nil {
				return false, lastErr
			}
			return false, fmt.Errorf("slot %d still processing after %v", l.slotID, l.slotReleaseTimeout)
		}
		probeCtx, cancel := context.WithTimeout(ctx, rem)
		status, err := l.probeSlotsOnce(probeCtx)
		cancel()
		switch status {
		case slotProbeIdle:
			return true, nil
		case slotProbeBusy:
			lastErr = nil
		default:
			lastErr = err
			if status == slotProbeUnsupported {
				return false, err
			}
		}
		sleepDur := l.slotPollInterval
		if rem := time.Until(deadline); rem <= 0 {
			continue
		} else if sleepDur > rem {
			sleepDur = rem
		}
		if err := sleepReal(ctx, sleepDur); err != nil {
			return false, err
		}
	}
}

func sleepReal(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return ctx.Err()
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (l *LiveLLM) probeSlotsOnce(ctx context.Context) (slotProbeStatus, error) {
	if l.slotsURL == nil {
		return slotProbeUnsupported, errors.New("slots endpoint not configured")
	}
	l.mu.Lock()
	l.slotsPollCount++
	l.mu.Unlock()

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodGet, l.slotsURL.String(), nil)
	if err != nil {
		return slotProbeError, wrapRedactedError("llm: build /slots request", err, l.authToken)
	}
	httpReq.Header.Set("Accept", "application/json")
	if l.authToken != "" {
		httpReq.Header.Set("Authorization", "Bearer "+l.authToken)
	}

	resp, err := l.client.Do(httpReq)
	if err != nil {
		return slotProbeError, wrapRedactedError("llm: /slots request failed", err, l.authToken)
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, DefaultMaxSlotsResponseBytes+1))
	if err != nil {
		return slotProbeError, wrapRedactedError("llm: read /slots response", err, l.authToken)
	}
	if len(raw) > DefaultMaxSlotsResponseBytes {
		return slotProbeError, fmt.Errorf("%w: /slots response exceeded %d bytes", ErrResponseTooLarge, DefaultMaxSlotsResponseBytes)
	}
	if resp.StatusCode == http.StatusNotFound || resp.StatusCode == http.StatusMethodNotAllowed || resp.StatusCode == http.StatusNotImplemented {
		return slotProbeUnsupported, fmt.Errorf("/slots unsupported (status %d)", resp.StatusCode)
	}
	if resp.StatusCode != http.StatusOK {
		return slotProbeError, fmt.Errorf("%w: /slots status %d: %s", ErrHTTPStatus, resp.StatusCode, sanitizeErrorSnippetWithSecrets(raw, l.authToken))
	}

	slots, err := parseSlotsPayload(raw)
	if err != nil {
		return slotProbeError, err
	}
	for _, s := range slots {
		if s.ID != l.slotID {
			continue
		}
		if s.IsProcessing != nil {
			if *s.IsProcessing {
				return slotProbeBusy, nil
			}
			return slotProbeIdle, nil
		}
		if s.State != nil {
			if *s.State != 0 {
				return slotProbeBusy, nil
			}
			return slotProbeIdle, nil
		}
		return slotProbeError, fmt.Errorf("%w: /slots entry %d missing is_processing/state", ErrInvalidResponse, s.ID)
	}
	return slotProbeError, fmt.Errorf("%w: /slots missing slot id %d", ErrInvalidResponse, l.slotID)
}

func parseSlotsPayload(raw []byte) ([]slotInfo, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return nil, fmt.Errorf("%w: empty /slots payload", ErrInvalidResponse)
	}
	if trimmed[0] == '[' {
		var list []slotInfo
		if err := json.Unmarshal(trimmed, &list); err != nil {
			return nil, fmt.Errorf("%w: decode /slots array: %v", ErrInvalidResponse, err)
		}
		return list, nil
	}
	var env struct {
		Slots []slotInfo `json:"slots"`
	}
	if err := json.Unmarshal(trimmed, &env); err != nil {
		return nil, fmt.Errorf("%w: decode /slots object: %v", ErrInvalidResponse, err)
	}
	if len(env.Slots) == 0 {
		return nil, fmt.Errorf("%w: empty slots list", ErrInvalidResponse)
	}
	return env.Slots, nil
}

func (l *LiveLLM) markSlotUncertain() {
	l.mu.Lock()
	l.slotUncertain = true
	l.unconfirmedCount++
	l.mu.Unlock()
}

func (l *LiveLLM) recordUnwindEOF() {
	l.mu.Lock()
	l.unwindEOFCount++
	l.mu.Unlock()
}

func readBoundedLine(br *bufio.Reader, maxBytes int) (string, error) {
	var buf []byte
	for {
		frag, isPrefix, err := br.ReadLine()
		if len(frag) > 0 {
			if len(buf)+len(frag) > maxBytes {
				return "", fmt.Errorf("%w: SSE line exceeded %d bytes", ErrResponseTooLarge, maxBytes)
			}
			buf = append(buf, frag...)
		}
		if err != nil {
			return string(buf), err
		}
		if !isPrefix {
			return string(buf), nil
		}
	}
}

func parseSSELine(line string) (token string, done bool, hasFinish bool, err error) {
	trimmed := strings.TrimSpace(line)
	if trimmed == "" || strings.HasPrefix(trimmed, ":") {
		return "", false, false, nil
	}
	if strings.HasPrefix(trimmed, "event:") || strings.HasPrefix(trimmed, "id:") || strings.HasPrefix(trimmed, "retry:") {
		return "", false, false, nil
	}
	if !strings.HasPrefix(trimmed, "data:") {
		return "", false, false, fmt.Errorf("%w: unexpected SSE field", ErrInvalidSSE)
	}
	payload := strings.TrimSpace(strings.TrimPrefix(trimmed, "data:"))
	if payload == "" {
		return "", false, false, nil
	}
	if payload == "[DONE]" {
		return "", true, true, nil
	}
	if !utf8.ValidString(payload) {
		return "", false, false, fmt.Errorf("%w: non-utf8 SSE payload", ErrInvalidToken)
	}

	var chunk sseChunk
	if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
		return "", false, false, fmt.Errorf("%w: invalid json chunk: %v", ErrInvalidSSE, err)
	}
	if chunk.Error != nil {
		return "", false, false, fmt.Errorf("%w: upstream stream error: %s", ErrInvalidSSE, sanitizeErrorSnippet([]byte(chunk.Error.Message)))
	}
	if len(chunk.Choices) == 0 {
		return "", false, false, nil
	}
	c0 := chunk.Choices[0]
	if c0.FinishReason != nil && strings.TrimSpace(*c0.FinishReason) != "" {
		hasFinish = true
	}
	tok := c0.Delta.Content
	if tok == "" {
		return "", false, hasFinish, nil
	}
	if !utf8.ValidString(tok) || strings.ContainsRune(tok, 0) {
		return "", false, hasFinish, fmt.Errorf("%w: invalid token bytes", ErrInvalidToken)
	}
	if strings.ContainsRune(tok, utf8.RuneError) && !strings.Contains(strings.ToLower(payload), `\ufffd`) {
		return "", false, hasFinish, fmt.Errorf("%w: invalid utf-8 replacement rune in token", ErrInvalidToken)
	}
	return tok, false, hasFinish, nil
}

func maxInt64(a, b int64) int64 {
	if a > b {
		return a
	}
	return b
}

func copyInt64Ptr(p *int64) *int64 {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}
