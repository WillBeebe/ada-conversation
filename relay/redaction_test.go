package relay_test

import (
	"bytes"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/WillBeebe/ada-conversation/relay"
)

type failingRoundTripper struct {
	err error
}

func (f failingRoundTripper) RoundTrip(*http.Request) (*http.Response, error) {
	return nil, f.err
}

func TestHTTPRelay_RejectsEmbeddedCredentialsAndRedactsTransportErrors(t *testing.T) {
	cfg := relay.DefaultConfig("http://ops:secret-pass@127.0.0.1:8090")
	if _, err := relay.NewHTTPRelay(cfg); err == nil {
		t.Fatal("expected NewHTTPRelay to reject embedded URL credentials")
	}

	const (
		upSecret   = "CANARY_RELAY_UPSTREAM_SECRET_5512"
		apiSecret  = "CANARY_RELAY_API_KEY_9944"
		wavSnippet = "UklGRiQAAABXQVZFZm10IBAAAAABAAEAgD4AAAB9AAACABAAZGF0YQAAAAA="
	)
	cfg2 := relay.DefaultConfig("http://127.0.0.1:8090")
	cfg2.UpstreamBearerToken = upSecret
	cfg2.HTTPClient = &http.Client{
		Transport: failingRoundTripper{
			err: errors.New("dial error with Authorization: Bearer " + upSecret + " api_key=" + apiSecret + " http://u:p@127.0.0.1:8090 wav=" + wavSnippet),
		},
	}
	hr, err := relay.NewHTTPRelay(cfg2)
	if err != nil {
		t.Fatalf("NewHTTPRelay: %v", err)
	}

	req := httptest.NewRequest(http.MethodGet, "http://127.0.0.1/health", bytes.NewReader(nil))
	req.Host = "127.0.0.1:8091"
	rec := httptest.NewRecorder()
	hr.ServeHTTP(rec, req)

	if rec.Code != http.StatusBadGateway {
		t.Fatalf("status=%d, want 502; body=%s", rec.Code, rec.Body.String())
	}
	body := rec.Body.String()
	for _, leaked := range []string{upSecret, apiSecret, "u:p@", "UklGRiQAAABXQVZF"} {
		if strings.Contains(body, leaked) {
			t.Fatalf("relay 502 error body leaked %q: %s", leaked, body)
		}
	}
}
