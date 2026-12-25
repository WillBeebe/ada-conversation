package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/WillBeebe/ada-conversation/browser"
	"github.com/WillBeebe/ada-conversation/relay"
)

type relayDaemonConfig struct {
	listenAddr               string
	upstreamURL              string
	allowNonLoopbackUpstream bool
	upstreamBearerToken      string
	clientBearerToken        string
	allowedHosts             string
	allowedOrigins           string
	privateModels            string
	localAliases             string
	serveUI                  bool
	timeout                  time.Duration
}

func parseFlags(args []string, stderr io.Writer) (relayDaemonConfig, error) {
	cfg := relayDaemonConfig{
		listenAddr:          "127.0.0.1:8091",
		upstreamURL:         strings.TrimSpace(os.Getenv("ADA_UPSTREAM_URL")),
		upstreamBearerToken: strings.TrimSpace(os.Getenv("ADA_BEARER_TOKEN")),
		clientBearerToken:   strings.TrimSpace(os.Getenv("ADA_RELAY_CLIENT_TOKEN")),
		allowedHosts:        "localhost,127.0.0.1,[::1]",
		allowedOrigins:      "http://localhost,http://127.0.0.1,https://localhost",
		localAliases:        "private=local",
		serveUI:             false,
		timeout:             30 * time.Second,
	}
	if cfg.upstreamURL == "" {
		cfg.upstreamURL = "http://127.0.0.1:8090"
	}

	fs := flag.NewFlagSet("ada-relay", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.StringVar(&cfg.listenAddr, "listen", cfg.listenAddr, "loopback listen address (127.0.0.1:<port> only)")
	fs.StringVar(&cfg.upstreamURL, "upstream", cfg.upstreamURL, "upstream ada-server base URL (env ADA_UPSTREAM_URL)")
	fs.BoolVar(&cfg.allowNonLoopbackUpstream, "allow-non-loopback-upstream", false, "permit non-loopback upstream URL")
	fs.StringVar(&cfg.upstreamBearerToken, "upstream-bearer-token", cfg.upstreamBearerToken, "Bearer token injected on upstream requests (env ADA_BEARER_TOKEN)")
	fs.StringVar(&cfg.clientBearerToken, "client-bearer-token", cfg.clientBearerToken, "optional Bearer token required from relay clients (env ADA_RELAY_CLIENT_TOKEN)")
	fs.StringVar(&cfg.allowedHosts, "allowed-hosts", cfg.allowedHosts, "comma-separated Host header allowlist")
	fs.StringVar(&cfg.allowedOrigins, "allowed-origins", cfg.allowedOrigins, "comma-separated Origin header allowlist")
	fs.StringVar(&cfg.privateModels, "private-models", cfg.privateModels, "comma-separated effective models explicitly permitted on /preview (defaults to local,qwen3-1.7b)")
	fs.StringVar(&cfg.localAliases, "local-alias", cfg.localAliases, "comma-separated key=value local model alias mappings (e.g. private=local)")
	fs.BoolVar(&cfg.serveUI, "ui", cfg.serveUI, "serve embedded browser harness UI alongside allowlisted API routes")
	fs.DurationVar(&cfg.timeout, "timeout", cfg.timeout, "non-streaming upstream request timeout")

	if err := fs.Parse(args); err != nil {
		return cfg, err
	}
	return cfg, nil
}

func splitCSV(raw string) []string {
	if strings.TrimSpace(raw) == "" {
		return nil
	}
	parts := strings.Split(raw, ",")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if t := strings.TrimSpace(p); t != "" {
			out = append(out, t)
		}
	}
	return out
}

func parseAliases(raw string) (map[string]string, error) {
	aliases := make(map[string]string)
	for _, entry := range splitCSV(raw) {
		k, v, ok := strings.Cut(entry, "=")
		k = strings.TrimSpace(k)
		v = strings.TrimSpace(v)
		if !ok || k == "" || v == "" {
			return nil, fmt.Errorf("ada-relay: invalid --local-alias entry %q (want key=value)", entry)
		}
		aliases[k] = v
	}
	return aliases, nil
}

func buildHandler(cfg relayDaemonConfig) (http.Handler, error) {
	if err := relay.ValidateLoopbackIPv4Addr(cfg.listenAddr); err != nil {
		return nil, err
	}
	aliases, err := parseAliases(cfg.localAliases)
	if err != nil {
		return nil, err
	}

	rCfg := relay.DefaultConfig(cfg.upstreamURL)
	rCfg.AllowNonLoopbackUpstream = cfg.allowNonLoopbackUpstream
	rCfg.UpstreamBearerToken = cfg.upstreamBearerToken
	rCfg.ClientBearerToken = cfg.clientBearerToken
	if hosts := splitCSV(cfg.allowedHosts); len(hosts) > 0 {
		rCfg.AllowedHosts = hosts
	}
	if origins := splitCSV(cfg.allowedOrigins); len(origins) > 0 {
		rCfg.AllowedOrigins = origins
	}
	if models := splitCSV(cfg.privateModels); len(models) > 0 {
		rCfg.PrivateModels = models
	}
	rCfg.LocalRouteAliases = aliases
	rCfg.Timeout = cfg.timeout

	hr, err := relay.NewHTTPRelay(rCfg)
	if err != nil {
		return nil, err
	}

	if !cfg.serveUI {
		return hr, nil
	}

	uiHandler := browser.AssetHandler()
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if relay.IsAPIRoute(r.URL.Path) {
			hr.ServeHTTP(w, r)
			return
		}
		if !hr.ValidateHostOrigin(w, r) {
			return
		}
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("Cache-Control", "no-store")
			w.WriteHeader(http.StatusMethodNotAllowed)
			_, _ = w.Write([]byte(`{"error":"GET or HEAD required","code":"method_not_allowed"}` + "\n"))
			return
		}
		uiHandler.ServeHTTP(w, r)
	}), nil
}

func run(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	cfg, err := parseFlags(args, stderr)
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	handler, err := buildHandler(cfg)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}

	ln, err := net.Listen("tcp4", cfg.listenAddr)
	if err != nil {
		fmt.Fprintf(stderr, "ada-relay: listen %s: %v\n", cfg.listenAddr, err)
		return 1
	}
	defer ln.Close()

	httpSrv := &http.Server{
		Handler:           handler,
		ReadHeaderTimeout: 10 * time.Second,
	}

	info := map[string]any{
		"status":   "listening",
		"listen":   ln.Addr().String(),
		"upstream": cfg.upstreamURL,
		"ui":       cfg.serveUI,
	}
	_ = json.NewEncoder(stdout).Encode(info)

	errCh := make(chan error, 1)
	go func() {
		if serveErr := httpSrv.Serve(ln); serveErr != nil && !errors.Is(serveErr, http.ErrServerClosed) {
			errCh <- serveErr
		}
		close(errCh)
	}()

	select {
	case <-ctx.Done():
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = httpSrv.Shutdown(shutCtx)
		return 0
	case serveErr := <-errCh:
		if serveErr != nil {
			fmt.Fprintf(stderr, "ada-relay: serve: %v\n", serveErr)
			return 1
		}
		return 0
	}
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	os.Exit(run(ctx, os.Args[1:], os.Stdout, os.Stderr))
}
