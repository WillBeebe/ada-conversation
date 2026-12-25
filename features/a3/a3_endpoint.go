package a3

import (
	"errors"

	"github.com/WillBeebe/ada-conversation/features/listen"
	"github.com/WillBeebe/ada-conversation/features/runtime"
)

const (
	// FixedEndpointGateMS is the locked 560 ms silence-gate endpoint contract.
	// The A3 adaptive threshold retest remains deferred and cannot be reopened.
	FixedEndpointGateMS = Gate560MS
)

var (
	// ErrAdaptiveRetestDeferred is returned when any caller attempts to enable
	// adaptive early turn release instead of the fixed 560 ms fallback contract.
	ErrAdaptiveRetestDeferred = errors.New("a3: adaptive threshold retest is deferred; endpoint stays locked at 560 ms")
)

// EndpointDecision is the structured release-gate decision contract exported
// for conversation turn orchestration.
type EndpointDecision struct {
	ReleaseGateMS  int                    `json:"release_gate_ms"`           // Always 560 ms under Fixed560Fallback
	ShadowGateMS   int                    `json:"shadow_gate_ms,omitempty"`  // Counterfactual shadow gate when applicable
	Abstained      bool                   `json:"abstained"`                 // True when fixed fallback is enforced
	EarlyReleased  bool                   `json:"early_released"`            // Always false under Fixed560Fallback
	HeldIncomplete bool                   `json:"held_incomplete,omitempty"` // Always false under Fixed560Fallback
	ShadowMode     bool                   `json:"shadow_mode,omitempty"`
	TransportReady bool                   `json:"transport_ready"`
	Reason         string                 `json:"reason"`
	Prediction     listen.PausePrediction `json:"prediction"`
}

// EndpointController is the clean endpoint control interface.
type EndpointController interface {
	Name() string
	Enabled() bool
	ShadowMode() bool
	Decide(obs listen.PauseObservation, transportReady bool) EndpointDecision
	DecideWithTransport(obs listen.PauseObservation, req runtime.AudioTransferRequest) (EndpointDecision, runtime.AudioTransferResult, error)
}

type fixed560Controller struct {
	fallbackPred *listen.FixedTriggerFallback
	transport    runtime.AudioTransport
}

// Fixed560Fallback returns the mandatory A3 safe fallback controller:
// locks the silence endpoint at 560 ms (verified via Fari 5 EvalSelectReleaseGate
// with enabled=false) and uses runtime.FullWAVFallback() for canonical WAV
// validation.
func Fixed560Fallback() EndpointController {
	return &fixed560Controller{
		fallbackPred: listen.NewFixedTriggerFallback(listen.A2DefaultFallbackTriggerMS),
		transport:    runtime.FullWAVFallback(),
	}
}

// NewEndpointController always returns Fixed560Fallback when adaptiveEnabled is
// false, and fails closed with ErrAdaptiveRetestDeferred if adaptiveEnabled is true.
func NewEndpointController(adaptiveEnabled bool) (EndpointController, error) {
	if adaptiveEnabled {
		return nil, ErrAdaptiveRetestDeferred
	}
	return Fixed560Fallback(), nil
}

func (f *fixed560Controller) Name() string     { return "fixed_560_fallback" }
func (f *fixed560Controller) Enabled() bool    { return false }
func (f *fixed560Controller) ShadowMode() bool { return false }

func (f *fixed560Controller) Decide(obs listen.PauseObservation, transportReady bool) EndpointDecision {
	pred := f.fallbackPred.Predict(obs)
	// Evaluate through the pinned Fari 5 a3policy with enabled=false so the
	// 560 ms fallback contract is enforced directly by the verified policy.
	gate := EvalSelectReleaseGate(
		false,
		false,
		0,
		0,
		true,
		transportReady,
		isIncompleteClause(obs),
	)
	if gate != FixedEndpointGateMS {
		gate = FixedEndpointGateMS
	}
	return EndpointDecision{
		ReleaseGateMS:  gate,
		Abstained:      true,
		EarlyReleased:  false,
		TransportReady: transportReady,
		Reason:         "fixed_560_fallback",
		Prediction:     pred,
	}
}

func (f *fixed560Controller) DecideWithTransport(obs listen.PauseObservation, req runtime.AudioTransferRequest) (EndpointDecision, runtime.AudioTransferResult, error) {
	trRes, ready, err := executeVerifiedTransport(f.transport, f.transport, req)
	if err != nil {
		return f.Decide(obs, false), runtime.AudioTransferResult{}, err
	}
	return f.Decide(obs, ready), trRes, nil
}

func executeVerifiedTransport(primary, fallback runtime.AudioTransport, req runtime.AudioTransferRequest) (runtime.AudioTransferResult, bool, error) {
	if primary == nil {
		primary = runtime.FullWAVFallback()
	}
	if fallback == nil {
		fallback = runtime.FullWAVFallback()
	}

	res, err := primary.Transfer(req)
	if err != nil || !res.Metrics.ByteForByteVerified || res.Metrics.UndetectedDiff {
		fbReq := req
		fbReq.Faults = runtime.NoFaults()
		fbRes, fbErr := fallback.Transfer(fbReq)
		if fbErr != nil {
			return runtime.AudioTransferResult{}, false, fbErr
		}
		fbRes.Metrics.FullWAVFallbackCount = max(1, fbRes.Metrics.FullWAVFallbackCount)
		return fbRes, false, nil
	}

	ready := primary.Mode() == runtime.ModeVerifiedPrefixTail &&
		res.Metrics.ByteForByteVerified &&
		!res.Metrics.UndetectedDiff &&
		res.Metrics.ReuseApproved &&
		res.Metrics.FullWAVFallbackCount == 0
	return res, ready, nil
}

func isIncompleteClause(obs listen.PauseObservation) bool {
	return obs.IncompleteClause || obs.TrailingConjunction || obs.TrailingPreposition
}
