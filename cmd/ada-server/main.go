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

	"github.com/WillBeebe/ada-conversation/capture"
	"github.com/WillBeebe/ada-conversation/controlkit"
	"github.com/WillBeebe/ada-conversation/providers"
	"github.com/WillBeebe/ada-conversation/relay"
	"github.com/WillBeebe/ada-conversation/turn"
)

type serverConfig struct {
	listenAddr          string
	bearerToken         string
	speculation         bool
	arm                 string
	featuresCSV         string
	model               string
	live                bool
	asrEndpoint         string
	asrAuthToken        string
	asrCLIBinary        string
	asrCLIModel         string
	llmEndpoint         string
	llmAuthToken        string
	verifyControlBundle bool
	controlOpts         controlkit.Options
}

func parseFlags(args []string, stderr io.Writer) (serverConfig, error) {
	cfg := serverConfig{
		listenAddr:   "127.0.0.1:8090",
		bearerToken:  strings.TrimSpace(os.Getenv("ADA_BEARER_TOKEN")),
		speculation:  false,
		arm:          string(capture.ArmS0),
		model:        turn.DefaultQwenModelID,
		live:         true,
		asrEndpoint:  strings.TrimSpace(os.Getenv("ADA_ASR_ENDPOINT")),
		asrAuthToken: strings.TrimSpace(os.Getenv("ADA_ASR_AUTH_TOKEN")),
		asrCLIBinary: strings.TrimSpace(os.Getenv("ADA_ASR_CLI_BINARY")),
		asrCLIModel:  strings.TrimSpace(os.Getenv("ADA_ASR_CLI_MODEL")),
		llmEndpoint:  strings.TrimSpace(os.Getenv("ADA_LLM_ENDPOINT")),
		llmAuthToken: strings.TrimSpace(os.Getenv("ADA_LLM_AUTH_TOKEN")),
	}
	fs := flag.NewFlagSet("ada-server", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.StringVar(&cfg.listenAddr, "listen", cfg.listenAddr, "loopback listen address (127.0.0.1:<port> only)")
	fs.StringVar(&cfg.bearerToken, "bearer-token", cfg.bearerToken, "required Bearer auth token (env ADA_BEARER_TOKEN)")
	fs.BoolVar(&cfg.speculation, "speculation", cfg.speculation, "enable speculative arm (default false = S0 baseline rollback)")
	fs.StringVar(&cfg.arm, "arm", cfg.arm, "capture arm (forced to S0 when --speculation=false)")
	fs.StringVar(&cfg.featuresCSV, "features", "", "comma-separated optional feature switches (A3 adaptive and E4 learning remain locked off)")
	fs.StringVar(&cfg.model, "model", cfg.model, "default local model identifier")
	fs.BoolVar(&cfg.live, "live", cfg.live, "require real live ASR/LLM providers (never falls back to fake inference)")
	fs.StringVar(&cfg.asrEndpoint, "asr-endpoint", cfg.asrEndpoint, "resident local ASR HTTP endpoint (env ADA_ASR_ENDPOINT)")
	fs.StringVar(&cfg.asrAuthToken, "asr-auth-token", cfg.asrAuthToken, "optional Bearer token for ASR endpoint (env ADA_ASR_AUTH_TOKEN)")
	fs.StringVar(&cfg.asrCLIBinary, "asr-cli", cfg.asrCLIBinary, "optional local whisper-cli executable path (env ADA_ASR_CLI_BINARY)")
	fs.StringVar(&cfg.asrCLIModel, "asr-cli-model", cfg.asrCLIModel, "model weights path for --asr-cli (env ADA_ASR_CLI_MODEL)")
	fs.StringVar(&cfg.llmEndpoint, "llm-endpoint", cfg.llmEndpoint, "single-slot local LLM HTTP base URL (env ADA_LLM_ENDPOINT)")
	fs.StringVar(&cfg.llmAuthToken, "llm-auth-token", cfg.llmAuthToken, "optional Bearer token for LLM endpoint (env ADA_LLM_AUTH_TOKEN)")
	fs.BoolVar(&cfg.verifyControlBundle, "verify-control-bundle", false, "verify external reference control bundle digests before serving")
	controlkit.BindFlags(fs, &cfg.controlOpts)

	if err := fs.Parse(args); err != nil {
		return cfg, err
	}
	return cfg, nil
}

func buildHandler(cfg serverConfig) (http.Handler, *turn.Engine, string, int, error) {
	if err := relay.ValidateLoopbackIPv4Addr(cfg.listenAddr); err != nil {
		return nil, nil, "", 1, err
	}
	if strings.TrimSpace(cfg.bearerToken) == "" {
		return nil, nil, "", 1, errors.New("ada-server: --bearer-token or ADA_BEARER_TOKEN is required")
	}

	controlStatus := "skipped"
	if cfg.verifyControlBundle || strings.TrimSpace(cfg.controlOpts.BundleDir) != "" {
		report, err := controlkit.Verify(cfg.controlOpts)
		if err != nil {
			return nil, nil, report.Status, controlkit.ExitCode(err), fmt.Errorf("ada-server: controlkit verify (%s): %w", report.Status, err)
		}
		controlStatus = report.Status
	}

	engineCfg := turn.DefaultEngineConfig()
	if strings.TrimSpace(cfg.model) != "" {
		engineCfg.Model = strings.TrimSpace(cfg.model)
	}
	if strings.TrimSpace(cfg.featuresCSV) != "" {
		for _, rawID := range strings.Split(cfg.featuresCSV, ",") {
			id := strings.TrimSpace(rawID)
			if id == "" {
				continue
			}
			if err := engineCfg.Features.Set(id, true); err != nil {
				return nil, nil, controlStatus, 1, fmt.Errorf("ada-server: feature switch %q: %w", id, err)
			}
		}
	}
	if cfg.speculation {
		arm := capture.Arm(strings.TrimSpace(cfg.arm))
		if arm == "" || arm == capture.ArmS0 {
			arm = capture.ArmP300
		}
		if !capture.ValidArm(arm) {
			return nil, nil, controlStatus, 1, fmt.Errorf("ada-server: invalid capture arm %q", cfg.arm)
		}
		engineCfg.SpeculationEnabled = true
		engineCfg.Arm = arm
	} else {
		// Explicit S0 rollback default.
		engineCfg.SpeculationEnabled = false
		engineCfg.Arm = capture.ArmS0
	}

	if cfg.live {
		asr, err := providers.NewLiveASR(providers.LiveASRConfig{
			Endpoint:     cfg.asrEndpoint,
			AuthToken:    cfg.asrAuthToken,
			CLIBinary:    cfg.asrCLIBinary,
			CLIModelPath: cfg.asrCLIModel,
		})
		if err != nil {
			return nil, nil, controlStatus, 1, fmt.Errorf("ada-server: live ASR required (no fake fallback): %w", err)
		}
		llm, err := providers.NewLiveLLM(providers.LiveLLMConfig{
			BaseURL:   cfg.llmEndpoint,
			AuthToken: cfg.llmAuthToken,
			ModelID:   engineCfg.Model,
		})
		if err != nil {
			return nil, nil, controlStatus, 1, fmt.Errorf("ada-server: live LLM required (no fake fallback): %w", err)
		}
		engineCfg.ASR = asr
		engineCfg.LLM = llm
	} else {
		// Explicit non-live mode only when --live=false is requested.
		clk := turn.NewRealClock()
		engineCfg.Clock = clk
		engineCfg.ASR = turn.NewFakeWhisper(clk)
		engineCfg.LLM = turn.NewFakeQwen(clk)
	}

	engine, err := turn.NewEngineChecked(engineCfg)
	if err != nil {
		return nil, nil, controlStatus, 1, fmt.Errorf("ada-server: engine init: %w", err)
	}

	srv := turn.NewServer(engine)
	handler := relay.BearerAuthMiddleware(cfg.bearerToken, srv)
	return handler, engine, controlStatus, 0, nil
}

func run(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	cfg, err := parseFlags(args, stderr)
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	handler, engine, controlStatus, exitCode, err := buildHandler(cfg)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return exitCode
	}
	defer engine.Close()

	ln, err := net.Listen("tcp4", cfg.listenAddr)
	if err != nil {
		fmt.Fprintf(stderr, "ada-server: listen %s: %v\n", cfg.listenAddr, err)
		return 1
	}
	defer ln.Close()

	httpSrv := &http.Server{
		Handler:           handler,
		ReadHeaderTimeout: 10 * time.Second,
	}

	info := map[string]any{
		"status":                "listening",
		"listen":                ln.Addr().String(),
		"protocol_version":      turn.ProtocolVersion,
		"speculation":           engine.Config().SpeculationEnabled,
		"arm":                   engine.Config().Arm,
		"live":                  cfg.live,
		"control_bundle_status": controlStatus,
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
			fmt.Fprintf(stderr, "ada-server: serve: %v\n", serveErr)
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
