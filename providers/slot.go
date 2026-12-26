// Package providers implements device-agnostic live ASR (resident whisper.cpp
// HTTP and optional serialized CLI fallback) and single-slot streaming LLM
// (OpenAI/llama-server loopback SSE with measured slot-release confirmation)
// adapters satisfying turn.ASRProvider and turn.LLMProvider.
package providers

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/netip"
	"net/url"
	"regexp"
	"strings"
	"sync"
)

var (
	// ErrMissingEndpoint indicates a required live endpoint or CLI binary was not configured.
	ErrMissingEndpoint = errors.New("providers: live endpoint is required")
	// ErrNonLoopbackEndpoint indicates a non-loopback URL was rejected by the loopback policy.
	ErrNonLoopbackEndpoint = errors.New("providers: non-loopback endpoint rejected")
	// ErrInvalidAuthToken indicates an authorization token contained forbidden header characters.
	ErrInvalidAuthToken = errors.New("providers: invalid authorization token")
	// ErrHTTPStatus indicates the upstream inference server returned a non-200 HTTP status.
	ErrHTTPStatus = errors.New("providers: upstream http error")
	// ErrInvalidResponse indicates the upstream inference server returned malformed JSON or payload.
	ErrInvalidResponse = errors.New("providers: invalid upstream response")
	// ErrResponseTooLarge indicates an upstream response exceeded its bounded RAM limit.
	ErrResponseTooLarge = errors.New("providers: upstream response exceeded size limit")
	// ErrInvalidSSE indicates a malformed Server-Sent Events frame or JSON chunk.
	ErrInvalidSSE = errors.New("providers: malformed SSE frame")
	// ErrInvalidToken indicates an emitted token contained invalid UTF-8 or forbidden NUL bytes.
	ErrInvalidToken = errors.New("providers: invalid token content")
	// ErrEmptyPrompt indicates a live LLM request had an empty transcript.
	ErrEmptyPrompt = errors.New("providers: empty transcript")
	// ErrNilEmitter indicates Stream was invoked with a nil token emitter callback.
	ErrNilEmitter = errors.New("providers: nil token emitter")
	// ErrSlotReleaseUnconfirmed indicates the provider could not confirm server slot release
	// within SlotReleaseTimeout; the slot is marked uncertain until reconciled.
	ErrSlotReleaseUnconfirmed = errors.New("providers: server slot release unconfirmed")
	// ErrSlotUncertain indicates the single slot is still unconfirmed from a prior failed unwind.
	ErrSlotUncertain = errors.New("providers: inference slot uncertain pending server idle confirmation")
)

// prioritySlot implements a single-slot semaphore where final requests preempt
// queued speculative draft requests, while an active holder runs to completion
// (or confirmed unwind) without concurrent overlap.
type prioritySlot struct {
	mu           sync.Mutex
	busy         bool
	finalWaiters []*slotWaiter
	draftWaiters []*slotWaiter
}

type slotWaiter struct {
	ch      chan struct{}
	granted bool
}

func (s *prioritySlot) Acquire(ctx context.Context, isFinal bool) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	s.mu.Lock()
	if err := ctx.Err(); err != nil {
		s.mu.Unlock()
		return err
	}
	if !s.busy {
		s.busy = true
		s.mu.Unlock()
		return nil
	}
	w := &slotWaiter{ch: make(chan struct{}, 1)}
	if isFinal {
		s.finalWaiters = append(s.finalWaiters, w)
	} else {
		s.draftWaiters = append(s.draftWaiters, w)
	}
	s.mu.Unlock()

	select {
	case <-w.ch:
		if err := ctx.Err(); err != nil {
			s.Release()
			return err
		}
		return nil
	case <-ctx.Done():
		s.mu.Lock()
		if w.granted {
			select {
			case <-w.ch:
			default:
			}
			s.releaseLocked()
			s.mu.Unlock()
			return ctx.Err()
		}
		if isFinal {
			s.finalWaiters = removeSlotWaiter(s.finalWaiters, w)
		} else {
			s.draftWaiters = removeSlotWaiter(s.draftWaiters, w)
		}
		s.mu.Unlock()
		return ctx.Err()
	}
}

func (s *prioritySlot) Release() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.releaseLocked()
}

func (s *prioritySlot) releaseLocked() {
	if len(s.finalWaiters) > 0 {
		w := s.finalWaiters[0]
		s.finalWaiters = s.finalWaiters[1:]
		w.granted = true
		w.ch <- struct{}{}
		return
	}
	if len(s.draftWaiters) > 0 {
		w := s.draftWaiters[0]
		s.draftWaiters = s.draftWaiters[1:]
		w.granted = true
		w.ch <- struct{}{}
		return
	}
	s.busy = false
}

func (s *prioritySlot) IsBusy() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.busy
}

func (s *prioritySlot) WaitingCounts() (finals, drafts int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.finalWaiters), len(s.draftWaiters)
}

func removeSlotWaiter(list []*slotWaiter, target *slotWaiter) []*slotWaiter {
	for i, w := range list {
		if w == target {
			return append(list[:i], list[i+1:]...)
		}
	}
	return list
}

// ValidateEndpointURL parses rawURL and verifies http/https scheme, valid host,
// absence of embedded userinfo credentials, and loopback host binding unless
// allowNonLoopback is explicitly true.
func ValidateEndpointURL(rawURL string, allowNonLoopback bool) (*url.URL, error) {
	trimmed := strings.TrimSpace(rawURL)
	if trimmed == "" {
		return nil, ErrMissingEndpoint
	}
	u, err := url.Parse(trimmed)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrMissingEndpoint, err)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return nil, fmt.Errorf("%w: unsupported scheme %q", ErrMissingEndpoint, u.Scheme)
	}
	if u.Host == "" || u.Hostname() == "" {
		return nil, fmt.Errorf("%w: missing host", ErrMissingEndpoint)
	}
	if u.User != nil {
		return nil, fmt.Errorf("%w: embedded credentials forbidden in endpoint URL", ErrInvalidAuthToken)
	}
	if !allowNonLoopback && !isLoopbackHost(u.Hostname()) {
		return nil, fmt.Errorf("%w: host %q is not loopback", ErrNonLoopbackEndpoint, u.Hostname())
	}
	return u, nil
}

func isLoopbackHost(host string) bool {
	if strings.EqualFold(host, "localhost") {
		return true
	}
	addr, err := netip.ParseAddr(host)
	if err != nil {
		return false
	}
	return addr.IsLoopback()
}

func validateAuthToken(token string) error {
	if strings.ContainsAny(token, "\r\n\x00") {
		return ErrInvalidAuthToken
	}
	return nil
}

func newDefaultHTTPClient() *http.Client {
	tr, ok := http.DefaultTransport.(*http.Transport)
	if ok {
		return &http.Client{Transport: tr.Clone()}
	}
	return &http.Client{}
}

var (
	reBearerSecret    = regexp.MustCompile(`(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{4,}`)
	reKeyValueSecret  = regexp.MustCompile(`(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|token|password|passwd|secret|authorization|x-api-key|x-ada-api-key)\s*([:=])\s*("[^"]*"|'[^']*'|[^\s,;}"']+)`)
	reURLCredentials  = regexp.MustCompile(`(?i)(https?://)([^/\s@:]+:[^/\s@]+)@`)
	reBase64WAVHeader = regexp.MustCompile(`UklGR[A-Za-z0-9+/=]{16,}`)
)

type redactedError struct {
	err error
	msg string
}

func (e *redactedError) Error() string { return e.msg }
func (e *redactedError) Unwrap() error { return e.err }

func wrapRedactedError(prefix string, err error, secrets ...string) error {
	if err == nil {
		return nil
	}
	return &redactedError{
		err: err,
		msg: prefix + ": " + redactSecrets(err.Error(), secrets...),
	}
}

func redactSecrets(s string, secrets ...string) string {
	out := s
	for _, sec := range secrets {
		t := strings.TrimSpace(sec)
		if t != "" {
			out = strings.ReplaceAll(out, t, "[REDACTED]")
		}
	}
	out = reURLCredentials.ReplaceAllString(out, `${1}[REDACTED]@`)
	out = reBearerSecret.ReplaceAllString(out, `${1} [REDACTED]`)
	out = reKeyValueSecret.ReplaceAllString(out, `${1}${2}[REDACTED]`)
	out = reBase64WAVHeader.ReplaceAllString(out, `[REDACTED_WAV]`)
	return out
}

func sanitizeErrorSnippet(raw []byte) string {
	return sanitizeErrorSnippetWithSecrets(raw)
}

func sanitizeErrorSnippetWithSecrets(raw []byte, secrets ...string) string {
	s := strings.TrimSpace(string(raw))
	s = strings.ReplaceAll(s, "\r", " ")
	s = strings.ReplaceAll(s, "\n", " ")
	s = redactSecrets(s, secrets...)
	if len(s) > 256 {
		s = s[:256] + "..."
	}
	return s
}
