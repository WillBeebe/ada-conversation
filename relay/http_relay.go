package relay

import (
	"bufio"
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/WillBeebe/ada-conversation/turn"
)

// Config configures the production HTTP reverse-proxy relay between a local
// browser host and an upstream Ada 07 server (loopback or tunneled).
type Config struct {
	// UpstreamURL is the base URL of the upstream ada-server (e.g. "http://127.0.0.1:8090").
	UpstreamURL string
	// AllowNonLoopbackUpstream permits non-loopback UpstreamURL hosts when explicitly true.
	AllowNonLoopbackUpstream bool
	// UpstreamBearerToken is injected as "Authorization: Bearer <token>" on all upstream requests.
	UpstreamBearerToken string
	// ClientBearerToken, when non-empty, requires incoming client requests to present a matching Bearer token.
	ClientBearerToken string

	// AllowedHosts restricts incoming Host headers (default: localhost, 127.0.0.1, [::1]).
	AllowedHosts []string
	// AllowedOrigins restricts incoming Origin headers when present (default: loopback HTTP/HTTPS origins).
	AllowedOrigins []string
	// PrivateModels lists effective model names explicitly permitted on POST /preview
	// after single-step alias resolution (default: "local", turn.DefaultQwenModelID).
	// LocalRouteAliases never grant PrivateModels permission automatically.
	PrivateModels []string
	// LocalRouteAliases maps incoming model aliases to local upstream model names (default: {"private": "local"}).
	// Aliases are resolved at most once and remain strictly separate from PrivateModels permissions.
	LocalRouteAliases map[string]string

	// MaxBodyBytes caps incoming request body size (default: turn.DefaultMaxBodyBytes).
	MaxBodyBytes int64
	// Timeout bounds non-streaming upstream requests; streaming /ask uses request context.
	Timeout time.Duration
	// HTTPClient overrides the underlying http.Client used for upstream requests.
	HTTPClient *http.Client
}

// DefaultConfig returns strict loopback-only defaults for HTTPRelay.
func DefaultConfig(upstreamURL string) Config {
	return Config{
		UpstreamURL:    upstreamURL,
		AllowedHosts:   []string{"localhost", "127.0.0.1", "[::1]"},
		AllowedOrigins: []string{"http://localhost", "http://127.0.0.1", "https://localhost"},
		PrivateModels:  []string{"local", turn.DefaultQwenModelID},
		LocalRouteAliases: map[string]string{
			"private": "local",
		},
		MaxBodyBytes: turn.DefaultMaxBodyBytes,
		Timeout:      30 * time.Second,
	}
}

type parsedOrigin struct {
	scheme string
	host   string
	port   string
}

// HTTPRelay is a production http.Client reverse proxy for the Ada 07 protocol.
// It enforces strict Host, Origin, route, Content-Type, body-size, and JSON field
// allowlists, remaps configured local-route aliases at most once without mutating
// private-model permissions, preserves raw 64-bit JSON numbers, injects Bearer auth
// on upstream requests, streams NDJSON responses with immediate flushing, and
// hard-rejects POST /preview for missing, blank, or non-local/hosted effective models
// with HTTP 403 without contacting upstream.
type HTTPRelay struct {
	upstreamURL       *url.URL
	upstreamBearer    string
	clientBearer      string
	allowedHosts      map[string]bool
	allowedOrigins    []parsedOrigin
	privateModels     map[string]bool
	localRouteAliases map[string]string
	maxBodyBytes      int64
	timeout           time.Duration
	client            *http.Client
}

// NewHTTPRelay validates cfg and constructs an HTTPRelay.
func NewHTTPRelay(cfg Config) (*HTTPRelay, error) {
	rawURL := strings.TrimSpace(cfg.UpstreamURL)
	if rawURL == "" {
		return nil, errors.New("relay: upstream URL is required")
	}
	parsed, err := url.Parse(rawURL)
	if err != nil {
		return nil, fmt.Errorf("relay: parse upstream URL: %w", err)
	}
	if parsed.Scheme != "http" && parsed.Scheme != "https" {
		return nil, fmt.Errorf("relay: unsupported upstream URL scheme %q", parsed.Scheme)
	}
	if parsed.User != nil {
		return nil, errors.New("relay: embedded credentials forbidden in upstream URL")
	}
	host := parsed.Hostname()
	if host == "" {
		return nil, errors.New("relay: upstream URL missing host")
	}
	if !cfg.AllowNonLoopbackUpstream && !IsLoopbackHost(host) {
		return nil, fmt.Errorf("relay: upstream host %q is not loopback", host)
	}
	// Strip trailing slash from base path so route joining is clean.
	parsed.Path = strings.TrimRight(parsed.Path, "/")
	parsed.RawQuery = ""
	parsed.Fragment = ""

	if cfg.MaxBodyBytes <= 0 {
		cfg.MaxBodyBytes = turn.DefaultMaxBodyBytes
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 30 * time.Second
	}
	if len(cfg.AllowedHosts) == 0 {
		cfg.AllowedHosts = []string{"localhost", "127.0.0.1", "[::1]"}
	}
	if len(cfg.AllowedOrigins) == 0 {
		cfg.AllowedOrigins = []string{"http://localhost", "http://127.0.0.1", "https://localhost"}
	}
	if len(cfg.PrivateModels) == 0 {
		cfg.PrivateModels = []string{"local", turn.DefaultQwenModelID}
	}

	hosts := make(map[string]bool, len(cfg.AllowedHosts))
	for _, h := range cfg.AllowedHosts {
		low := strings.ToLower(strings.TrimSpace(strings.Trim(h, "[]")))
		if low != "" {
			hosts[low] = true
		}
	}

	origins := make([]parsedOrigin, 0, len(cfg.AllowedOrigins))
	for _, rawOrigin := range cfg.AllowedOrigins {
		po, ok := parseOrigin(rawOrigin)
		if !ok {
			return nil, fmt.Errorf("relay: invalid allowed origin %q", rawOrigin)
		}
		origins = append(origins, po)
	}

	// Keep aliases strictly separate from privateModels permissions.
	aliases := make(map[string]string)
	if cfg.LocalRouteAliases == nil {
		aliases["private"] = "local"
	} else {
		for k, v := range cfg.LocalRouteAliases {
			lk := strings.ToLower(strings.TrimSpace(k))
			tv := strings.TrimSpace(v)
			if lk != "" && tv != "" {
				aliases[lk] = tv
			}
		}
	}

	pModels := make(map[string]bool, len(cfg.PrivateModels))
	for _, m := range cfg.PrivateModels {
		lm := strings.ToLower(strings.TrimSpace(m))
		if lm != "" {
			pModels[lm] = true
		}
	}

	client := cfg.HTTPClient
	if client == nil {
		client = &http.Client{
			Transport: &http.Transport{
				Proxy:                 nil, // Never route loopback/tunneled traffic through ambient HTTP_PROXY.
				DialContext:           (&net.Dialer{Timeout: 5 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
				ForceAttemptHTTP2:     false,
				MaxIdleConns:          16,
				IdleConnTimeout:       60 * time.Second,
				ResponseHeaderTimeout: cfg.Timeout,
			},
		}
	}

	return &HTTPRelay{
		upstreamURL:       parsed,
		upstreamBearer:    strings.TrimSpace(cfg.UpstreamBearerToken),
		clientBearer:      strings.TrimSpace(cfg.ClientBearerToken),
		allowedHosts:      hosts,
		allowedOrigins:    origins,
		privateModels:     pModels,
		localRouteAliases: aliases,
		maxBodyBytes:      cfg.MaxBodyBytes,
		timeout:           cfg.Timeout,
		client:            client,
	}, nil
}

// IsLoopbackHost reports whether host is a loopback hostname or IP address.
func IsLoopbackHost(host string) bool {
	h := strings.ToLower(strings.TrimSpace(strings.Trim(host, "[]")))
	if h == "localhost" {
		return true
	}
	ip := net.ParseIP(h)
	return ip != nil && ip.IsLoopback()
}

// ValidateLoopbackIPv4Addr verifies that addr is a valid "127.0.0.1:<port>" listen address.
func ValidateLoopbackIPv4Addr(addr string) error {
	host, port, err := net.SplitHostPort(strings.TrimSpace(addr))
	if err != nil {
		return fmt.Errorf("invalid listen address %q: %w", addr, err)
	}
	ip := net.ParseIP(host)
	if ip == nil || !ip.Equal(net.IPv4(127, 0, 0, 1)) {
		return fmt.Errorf("listen address %q must bind loopback 127.0.0.1 only", addr)
	}
	portNum, err := strconv.Atoi(port)
	if err != nil || portNum < 0 || portNum > 65535 {
		return fmt.Errorf("listen address %q has invalid port %q", addr, port)
	}
	return nil
}

// BearerAuthMiddleware wraps next to require "Authorization: Bearer <token>"
// using constant-time comparison.
func BearerAuthMiddleware(token string, next http.Handler) http.Handler {
	expected := "Bearer " + strings.TrimSpace(token)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got := r.Header.Get("Authorization")
		if len(got) != len(expected) || subtle.ConstantTimeCompare([]byte(got), []byte(expected)) != 1 {
			w.Header().Set("WWW-Authenticate", `Bearer realm="ada07"`)
			writeJSONError(w, http.StatusUnauthorized, "unauthorized", "valid bearer token required")
			return
		}
		next.ServeHTTP(w, r)
	})
}

// IsAPIRoute reports whether path is one of the allowlisted Ada 07 API routes.
func IsAPIRoute(path string) bool {
	_, _, ok := routeAllowlist(path)
	return ok
}

// ValidateHostOrigin enforces Host and Origin allowlists on r, writing a 403 JSON
// error and returning false if either check fails.
func (rh *HTTPRelay) ValidateHostOrigin(w http.ResponseWriter, r *http.Request) bool {
	if len(rh.allowedHosts) > 0 && !rh.hostAllowed(r.Host) {
		writeJSONError(w, http.StatusForbidden, "host_not_allowed", "disallowed host")
		return false
	}
	if origin := r.Header.Get("Origin"); origin != "" && !rh.originAllowed(origin) {
		writeJSONError(w, http.StatusForbidden, "origin_not_allowed", "disallowed origin")
		return false
	}
	return true
}

// ServeHTTP validates the incoming request and reverse-proxies it to upstream.
func (rh *HTTPRelay) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	// 1-2. Validate Host and Origin headers.
	if !rh.ValidateHostOrigin(w, r) {
		return
	}
	// 3. Optional client-side Bearer auth.
	if rh.clientBearer != "" {
		expected := "Bearer " + rh.clientBearer
		got := r.Header.Get("Authorization")
		if len(got) != len(expected) || subtle.ConstantTimeCompare([]byte(got), []byte(expected)) != 1 {
			w.Header().Set("WWW-Authenticate", `Bearer realm="ada07-relay"`)
			writeJSONError(w, http.StatusUnauthorized, "unauthorized", "valid bearer token required")
			return
		}
	}

	// 4. Enforce route allowlist.
	allowedFields, isGet, routeOK := routeAllowlist(r.URL.Path)
	if !routeOK {
		writeJSONError(w, http.StatusNotFound, "route_not_allowed", "route not allowlisted on relay")
		return
	}

	var bodyReader io.Reader
	var contentType string

	if isGet {
		if r.Method != http.MethodGet {
			writeJSONError(w, http.StatusMethodNotAllowed, "method_not_allowed", "GET required")
			return
		}
	} else {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method_not_allowed", "POST required")
			return
		}
		if !isJSONContentType(r.Header.Get("Content-Type")) {
			writeJSONError(w, http.StatusUnsupportedMediaType, "unsupported_media_type", "Content-Type must be application/json")
			return
		}

		// 5. Enforce bounded body and decode raw JSON values without float64 rounding.
		limited := http.MaxBytesReader(w, r.Body, rh.maxBodyBytes)
		raw, err := io.ReadAll(limited)
		_ = limited.Close()
		if err != nil {
			var maxErr *http.MaxBytesError
			if errors.As(err, &maxErr) {
				writeJSONError(w, http.StatusRequestEntityTooLarge, "body_too_large", "request body exceeds relay limit")
				return
			}
			writeJSONError(w, http.StatusBadRequest, "invalid_body", err.Error())
			return
		}

		dec := json.NewDecoder(bytes.NewReader(raw))
		var incoming map[string]json.RawMessage
		if err := dec.Decode(&incoming); err != nil || incoming == nil {
			writeJSONError(w, http.StatusBadRequest, "invalid_json", "body must be a JSON object")
			return
		}
		var trailing any
		if err := dec.Decode(&trailing); err != io.EOF {
			writeJSONError(w, http.StatusBadRequest, "trailing_json", "unexpected trailing JSON data")
			return
		}

		filtered := make(map[string]json.RawMessage, len(allowedFields))
		for _, k := range allowedFields {
			if v, ok := incoming[k]; ok {
				filtered[k] = v
			}
		}

		// 6. Single-step local-route alias resolution and fail-closed /preview private model check.
		if r.URL.Path == "/preview" || r.URL.Path == "/ask" {
			var modelStr string
			hasModel := false
			if rawModel, ok := filtered["model"]; ok {
				trimmedRaw := bytes.TrimSpace(rawModel)
				if !bytes.Equal(trimmedRaw, []byte("null")) {
					if err := json.Unmarshal(trimmedRaw, &modelStr); err != nil {
						writeJSONError(w, http.StatusBadRequest, "invalid_model", "model must be a string")
						return
					}
					hasModel = true
				}
			}

			trimmedModel := strings.TrimSpace(modelStr)
			effectiveModel := trimmedModel
			if trimmedModel != "" {
				// Resolve configured alias at most once; alias presence never grants permission.
				if mapped, ok := rh.localRouteAliases[strings.ToLower(trimmedModel)]; ok {
					effectiveModel = mapped
				}
			}

			if r.URL.Path == "/preview" {
				effectiveLow := strings.ToLower(strings.TrimSpace(effectiveModel))
				if !hasModel || effectiveLow == "" || !rh.privateModels[effectiveLow] {
					writeJSONError(w, http.StatusForbidden, "hosted_preview_forbidden", "never forward partial audio without an explicitly approved private local model")
					return
				}
				encodedModel, err := json.Marshal(effectiveModel)
				if err != nil {
					writeJSONError(w, http.StatusInternalServerError, "relay_marshal_error", err.Error())
					return
				}
				filtered["model"] = json.RawMessage(encodedModel)
			} else if hasModel && trimmedModel != "" {
				encodedModel, err := json.Marshal(effectiveModel)
				if err != nil {
					writeJSONError(w, http.StatusInternalServerError, "relay_marshal_error", err.Error())
					return
				}
				filtered["model"] = json.RawMessage(encodedModel)
			}
		}

		reEncoded, err := json.Marshal(filtered)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "relay_marshal_error", err.Error())
			return
		}
		bodyReader = bytes.NewReader(reEncoded)
		contentType = "application/json"
	}

	// 7. Build upstream request with Bearer auth injection.
	ctx := r.Context()
	var cancel context.CancelFunc
	if r.URL.Path != "/ask" && rh.timeout > 0 {
		ctx, cancel = context.WithTimeout(ctx, rh.timeout)
		defer cancel()
	}

	targetURL := rh.upstreamURL.String() + r.URL.Path
	upReq, err := http.NewRequestWithContext(ctx, r.Method, targetURL, bodyReader)
	if err != nil {
		writeJSONError(w, http.StatusBadGateway, "relay_request_error", rh.redactErr(err))
		return
	}
	if contentType != "" {
		upReq.Header.Set("Content-Type", contentType)
	}
	if rh.upstreamBearer != "" {
		upReq.Header.Set("Authorization", "Bearer "+rh.upstreamBearer)
	}
	upReq.Header.Set("Accept", "application/x-ndjson, application/json")

	resp, err := rh.client.Do(upReq)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) || errors.Is(ctx.Err(), context.DeadlineExceeded) {
			writeJSONError(w, http.StatusGatewayTimeout, "relay_timeout", "upstream request timed out")
			return
		}
		if errors.Is(err, context.Canceled) || errors.Is(ctx.Err(), context.Canceled) {
			return
		}
		writeJSONError(w, http.StatusBadGateway, "relay_upstream_error", rh.redactErr(err))
		return
	}
	defer resp.Body.Close()

	// 8. Copy safe response headers and stream body with immediate NDJSON flush.
	copySafeHeaders(w.Header(), resp.Header)
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(resp.StatusCode)

	flusher, _ := w.(http.Flusher)
	if isNDJSONContentType(resp.Header.Get("Content-Type")) {
		streamNDJSON(w, resp.Body, flusher)
		return
	}

	buf := make([]byte, 16*1024)
	for {
		n, readErr := resp.Body.Read(buf)
		if n > 0 {
			if _, writeErr := w.Write(buf[:n]); writeErr != nil {
				return
			}
			if flusher != nil {
				flusher.Flush()
			}
		}
		if readErr != nil {
			return
		}
	}
}

func streamNDJSON(w http.ResponseWriter, body io.Reader, flusher http.Flusher) {
	reader := bufio.NewReaderSize(body, 16*1024)
	for {
		line, err := reader.ReadBytes('\n')
		if len(line) > 0 {
			if _, writeErr := w.Write(line); writeErr != nil {
				return
			}
			if flusher != nil {
				flusher.Flush()
			}
		}
		if err != nil {
			return
		}
	}
}

func copySafeHeaders(dst, src http.Header) {
	for _, k := range []string{"Content-Type", "X-Content-Type-Options"} {
		if vals := src.Values(k); len(vals) > 0 {
			dst.Del(k)
			for _, v := range vals {
				dst.Add(k, v)
			}
		}
	}
}

func (rh *HTTPRelay) hostAllowed(hostport string) bool {
	h := strings.TrimSpace(hostport)
	if h == "" {
		return false
	}
	if parsedHost, port, err := net.SplitHostPort(h); err == nil {
		if portNum, pErr := strconv.Atoi(port); pErr != nil || portNum < 1 || portNum > 65535 {
			return false
		}
		h = parsedHost
	} else if strings.Contains(h, ":") {
		// Only allow bare bracketed IPv6 literal without port (e.g., "[::1]").
		if !strings.HasPrefix(h, "[") || !strings.HasSuffix(h, "]") {
			return false
		}
		if ip := net.ParseIP(strings.Trim(h, "[]")); ip == nil {
			return false
		}
	}
	h = strings.ToLower(strings.Trim(h, "[]"))
	return rh.allowedHosts[h]
}

func parseOrigin(raw string) (parsedOrigin, bool) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return parsedOrigin{}, false
	}
	u, err := url.Parse(s)
	if err != nil {
		return parsedOrigin{}, false
	}
	scheme := strings.ToLower(u.Scheme)
	if scheme != "http" && scheme != "https" {
		return parsedOrigin{}, false
	}
	if u.User != nil || u.Opaque != "" || u.Path != "" || u.RawQuery != "" || u.Fragment != "" {
		return parsedOrigin{}, false
	}
	host := strings.ToLower(strings.Trim(u.Hostname(), "[]"))
	if host == "" {
		return parsedOrigin{}, false
	}
	port := u.Port()
	if port != "" {
		portNum, err := strconv.Atoi(port)
		if err != nil || portNum < 1 || portNum > 65535 {
			return parsedOrigin{}, false
		}
	}
	return parsedOrigin{scheme: scheme, host: host, port: port}, true
}

func (rh *HTTPRelay) originAllowed(origin string) bool {
	if len(rh.allowedOrigins) == 0 {
		return true
	}
	got, ok := parseOrigin(origin)
	if !ok {
		return false
	}
	for _, allowed := range rh.allowedOrigins {
		if got.scheme != allowed.scheme || got.host != allowed.host {
			continue
		}
		if allowed.port == "" || got.port == allowed.port {
			return true
		}
	}
	return false
}

func routeAllowlist(path string) (fields []string, isGet bool, ok bool) {
	switch path {
	case "/health":
		return nil, true, true
	case "/preview":
		return []string{"version", "session", "id", "revision", "arm", "model", "source", "wav", "sent_at_ns", "hint"}, false, true
	case "/revoke":
		return []string{"version", "session", "id", "revision"}, false, true
	case "/ask":
		return []string{"version", "session", "id", "revision", "arm", "model", "source", "wav", "text", "hint"}, false, true
	case "/presented":
		return []string{"version", "session", "id", "epoch", "intent", "is_draft"}, false, true
	case "/stop":
		return []string{"version", "session", "id", "epoch"}, false, true
	case "/clear":
		return []string{"version", "session"}, false, true
	case "/ack":
		return []string{"version", "session", "id", "epoch", "playback_ok"}, false, true
	default:
		return nil, false, false
	}
}

func isJSONContentType(ct string) bool {
	if ct == "" {
		return false
	}
	mt, _, err := mime.ParseMediaType(ct)
	return err == nil && strings.EqualFold(mt, "application/json")
}

func isNDJSONContentType(ct string) bool {
	if ct == "" {
		return false
	}
	mt, _, err := mime.ParseMediaType(ct)
	return err == nil && strings.EqualFold(mt, "application/x-ndjson")
}

type apiError struct {
	Error string `json:"error"`
	Code  string `json:"code"`
}

var (
	reRelayBearer    = regexp.MustCompile(`(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{4,}`)
	reRelayKeyValue  = regexp.MustCompile(`(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|token|password|passwd|secret|authorization|x-api-key|x-ada-api-key)\s*([:=])\s*("[^"]*"|'[^']*'|[^\s,;}"']+)`)
	reRelayCreds     = regexp.MustCompile(`(?i)(https?://)([^/\s@:]+:[^/\s@]+)@`)
	reRelayWAVHeader = regexp.MustCompile(`UklGR[A-Za-z0-9+/=]{16,}`)
)

func (rh *HTTPRelay) redactErr(err error) string {
	if err == nil {
		return ""
	}
	s := err.Error()
	for _, sec := range []string{rh.upstreamBearer, rh.clientBearer} {
		if sec != "" {
			s = strings.ReplaceAll(s, sec, "[REDACTED]")
		}
	}
	s = reRelayCreds.ReplaceAllString(s, `${1}[REDACTED]@`)
	s = reRelayBearer.ReplaceAllString(s, `${1} [REDACTED]`)
	s = reRelayKeyValue.ReplaceAllString(s, `${1}${2}[REDACTED]`)
	s = reRelayWAVHeader.ReplaceAllString(s, `[REDACTED_WAV]`)
	return s
}

func writeJSONError(w http.ResponseWriter, status int, code, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(apiError{Error: msg, Code: code})
}
