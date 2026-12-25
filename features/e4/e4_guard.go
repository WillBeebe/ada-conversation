package e4

import (
	"errors"
	"sync"

	"github.com/WillBeebe/ada-conversation/features/a3"
	"github.com/WillBeebe/ada-conversation/features/e3"
)

var (
	// ErrLearningRetired is returned when any caller attempts to enable E4
	// online adaptive speculation learning.
	ErrLearningRetired = errors.New("e4: online adaptive speculation learning is retired and permanently off")
)

// ContextRegime is the finite causal context bucket observed strictly before
// choosing an action on a turn.
type ContextRegime string

const (
	RegimeStableIdle          ContextRegime = "stable_idle"
	RegimeHesitantPause       ContextRegime = "hesitant_pause"
	RegimeModerateLoadLongCtx ContextRegime = "moderate_load_long_ctx"
	RegimeHighCPULoad         ContextRegime = "high_cpu_load"
	RegimeIdleLongCtx         ContextRegime = "idle_long_ctx"
	RegimeModerateLoadShort   ContextRegime = "moderate_load_short_ctx"
)

// AllContextRegimes lists every bounded context regime in deterministic order.
var AllContextRegimes = []ContextRegime{
	RegimeStableIdle,
	RegimeHesitantPause,
	RegimeModerateLoadLongCtx,
	RegimeHighCPULoad,
	RegimeIdleLongCtx,
	RegimeModerateLoadShort,
}

// CausalContext bundles strictly pre-decision signals observable at the pause
// checkpoint before any action is chosen and before final evidence arrives.
type CausalContext struct {
	SessionID         string
	TurnID            string
	Load              e3.LoadLevel
	EagerAllowed      bool
	EndpointDecision  a3.EndpointDecision
	RawHistoryTokens  int
	EndpointSafe      bool
	PrivacySafe       bool
	PauseContinuation float64
}

// ClassifyCausalRegime deterministically maps strictly causal pre-turn signals
// into one of the six bounded ContextRegimes.
func ClassifyCausalRegime(ctx CausalContext) ContextRegime {
	if ctx.Load == e3.LoadCPULoad {
		return RegimeHighCPULoad
	}
	longCtx := ctx.RawHistoryTokens >= 280
	hesitant := ctx.EndpointDecision.Abstained ||
		ctx.EndpointDecision.HeldIncomplete ||
		ctx.EndpointDecision.Prediction.ContinuationProb >= 0.35

	if ctx.Load == e3.LoadAnimation {
		if longCtx {
			return RegimeModerateLoadLongCtx
		}
		if hesitant {
			return RegimeHesitantPause
		}
		return RegimeModerateLoadShort
	}
	if hesitant {
		return RegimeHesitantPause
	}
	if longCtx {
		return RegimeIdleLongCtx
	}
	return RegimeStableIdle
}

// LearningOffDecision records the fail-closed E4 guard decision.
type LearningOffDecision struct {
	Regime          ContextRegime `json:"regime"`
	RequestedAction SpecAction    `json:"requested_action"`
	ExecutedAction  SpecAction    `json:"executed_action"`
	LearningEnabled bool          `json:"learning_enabled"`
	Reason          string        `json:"reason"`
}

// ValidateLearningOffAction evaluates Fari 5 e4policy.ValidateAction with
// learning_enabled unconditionally locked to false, guaranteeing fail-closed
// ActionDefer regardless of the requested speculation action.
func ValidateLearningOffAction(ctx CausalContext, requested SpecAction) LearningOffDecision {
	regime := ClassifyCausalRegime(ctx)
	underHighLoad := ctx.Load == e3.LoadCPULoad || !ctx.EagerAllowed
	// learningEnabled is unconditionally false: E4 online learning is retired.
	executed := ValidateAction(false, ctx.EndpointSafe, ctx.PrivacySafe, underHighLoad, requested)
	return LearningOffDecision{
		Regime:          regime,
		RequestedAction: requested,
		ExecutedAction:  executed,
		LearningEnabled: false,
		Reason:          "e4_learning_retired_off",
	}
}

// LearningOffController enforces that E4 online learning stays permanently off
// and cannot be reopened at runtime.
type LearningOffController struct {
	mu             sync.Mutex
	sessionID      string
	evaluatedTurns int
}

// NewLearningOffController constructs a LearningOffController for sessionID.
// Passing enableLearning=true fails closed with ErrLearningRetired.
func NewLearningOffController(sessionID string, enableLearning bool) (*LearningOffController, error) {
	if enableLearning {
		return nil, ErrLearningRetired
	}
	return &LearningOffController{sessionID: sessionID}, nil
}

// LearningEnabled always returns false.
func (c *LearningOffController) LearningEnabled() bool { return false }

// SetLearningEnabled rejects any attempt to enable learning with ErrLearningRetired.
func (c *LearningOffController) SetLearningEnabled(enabled bool) error {
	if enabled {
		return ErrLearningRetired
	}
	return nil
}

// Decide evaluates a turn through Fari 5 ValidateAction with learning off,
// always yielding ActionDefer.
func (c *LearningOffController) Decide(ctx CausalContext, requested SpecAction) LearningOffDecision {
	c.mu.Lock()
	c.evaluatedTurns++
	c.mu.Unlock()
	return ValidateLearningOffAction(ctx, requested)
}

// EvaluatedTurns returns how many turns were guarded under learning-off mode.
func (c *LearningOffController) EvaluatedTurns() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.evaluatedTurns
}
