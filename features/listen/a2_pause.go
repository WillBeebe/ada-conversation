package listen

import (
	"errors"
	"fmt"
	"math"

	"github.com/WillBeebe/ada-conversation/capture"
)

const (
	// A2ExperimentID is the canonical SWARM.md experiment identifier for A2.
	A2ExperimentID = "A2"

	// A2ArmSilence is the elapsed-silence-only baseline arm.
	A2ArmSilence = "A2_SILENCE"

	// A2ArmAcoustics is the acoustics-only online predictor arm.
	A2ArmAcoustics = "A2_ACOUSTICS"

	// A2ArmAcousticsTranscript is the acoustics + available-by-instant transcript arm.
	A2ArmAcousticsTranscript = "A2_ACOUSTICS_TX"

	// A2TrainCount is the SWARM.md required online training set size (60).
	A2TrainCount = 60

	// A2HoldoutCount is the SWARM.md required disjoint holdout set size (40).
	A2HoldoutCount = 40

	// A2MinBrierReductionPct is the SWARM.md gate (>= 10% relative Brier reduction).
	A2MinBrierReductionPct = 10.0

	// A2MinWastedDraftReductionPct is the SWARM.md gate (>= 15% wasted draft reduction).
	A2MinWastedDraftReductionPct = 15.0

	// A2MaxMedianUsefulLeadLossMS is the SWARM.md gate (<= 25 ms median useful lead loss).
	A2MaxMedianUsefulLeadLossMS = 25.0

	// A2DefaultFallbackTriggerMS is the safe fixed preview trigger fallback (400 ms).
	A2DefaultFallbackTriggerMS = 400

	// A2BaselinePreviewTriggerMS is the fixed silence preview trigger baseline (300 ms).
	A2BaselinePreviewTriggerMS = 300

	// A2EndpointMS is the frozen automatic endpoint on the 20 ms frame grid (560 ms).
	A2EndpointMS = 560
)

// A2CheckpointsMS lists the three evaluated pause instants (200, 300, 400 ms).
var A2CheckpointsMS = []int{200, 300, 400}

// ErrModelFrozen is returned when TrainOnline is attempted on a frozen predictor.
var ErrModelFrozen = errors.New("listen: predictor weights are frozen and cannot be mutated")

// ErrInvalidElapsedMS is returned when a pause observation uses an unsupported instant.
var ErrInvalidElapsedMS = errors.New("listen: elapsed_ms must be one of 200, 300, or 400")

// PauseObservation holds ONLY strictly causal acoustic and prefix-transcript
// features available BY ElapsedMS (200, 300, or 400 ms). It structurally never
// includes any eventual suffix or future label.
type PauseObservation struct {
	ObservationID string `json:"observation_id"`
	SpeakerID     string `json:"speaker_id"`
	SourceCluster string `json:"source_cluster"`
	ElapsedMS     int    `json:"elapsed_ms"` // 200, 300, or 400

	// Acoustic features available BY ElapsedMS.
	FadingVowelSlope   float64 `json:"fading_vowel_slope"`    // dB per 100 ms (more negative = fading completion)
	PitchContourDelta  float64 `json:"pitch_contour_delta"`   // semitones at pre-pause tail (>0 rising continuation, <0 falling finality)
	BreathInhaleScore  float64 `json:"breath_inhale_score"`   // [0, 1] audible breath/inhale energy detected by ElapsedMS
	PrePauseSpeechRate float64 `json:"pre_pause_speech_rate"` // syllables/sec immediately preceding pause

	// Transcript features available BY ElapsedMS (strictly prefix-only).
	IncompleteClause     bool   `json:"incomplete_clause"`
	TrailingConjunction  bool   `json:"trailing_conjunction"`
	TrailingPreposition  bool   `json:"trailing_preposition"`
	SyntacticComplete    bool   `json:"syntactic_complete"`
	PrefixWordCount      int    `json:"prefix_word_count"`
	PrefixTranscriptHash string `json:"prefix_transcript_hash"`
}

// PausePrediction is the clean contract exported by A2 for downstream A3 and B3.
type PausePrediction struct {
	ContinuationProb float64     `json:"continuation_prob"` // calibrated P(will_continue | obs) in [0, 1]
	Confidence       float64     `json:"confidence"`        // confidence in [0, 1]
	Abstain          bool        `json:"abstain"`           // true when Action == PauseActionAbstain
	Action           PauseAction `json:"action"`            // continue_wait | speculate | abstain
	ElapsedMS        int         `json:"elapsed_ms"`
	PredictorName    string      `json:"predictor_name"`
}

// PausePredictor is the clean read-only prediction interface consumed by A3 and B3.
type PausePredictor interface {
	Name() string
	Predict(obs PauseObservation) PausePrediction
	Frozen() bool
}

// PauseDecisionThresholds configures the Fari 5 decide_pause_action band.
type PauseDecisionThresholds struct {
	WaitThreshPPM      int // >= this -> ContinueWait
	SpeculateThreshPPM int // <= this -> Speculate
	MinConfidencePPM   int // < this -> Abstain
	MinElapsedMS       int // < this -> ContinueWait
}

// DefaultPauseDecisionThresholds returns the locked A2 continuation decision band.
func DefaultPauseDecisionThresholds() PauseDecisionThresholds {
	return PauseDecisionThresholds{
		WaitThreshPPM:      560_000,
		SpeculateThreshPPM: 420_000,
		MinConfidencePPM:   180_000,
		MinElapsedMS:       200,
	}
}

// FixedTriggerFallback implements the SWARM.md A2 safe fallback:
// use the best fixed preview trigger with the original 560 ms endpoint and early
// playback disabled.
type FixedTriggerFallback struct {
	TriggerMS int
}

// NewFixedTriggerFallback creates a FixedTriggerFallback (defaults to 400 ms).
func NewFixedTriggerFallback(triggerMS int) *FixedTriggerFallback {
	if triggerMS <= 0 {
		triggerMS = A2DefaultFallbackTriggerMS
	}
	return &FixedTriggerFallback{TriggerMS: triggerMS}
}

// Name returns the predictor identifier.
func (f *FixedTriggerFallback) Name() string {
	return fmt.Sprintf("fixed_trigger_%dms", f.TriggerMS)
}

// Frozen always reports true because the fixed fallback has no mutable weights.
func (f *FixedTriggerFallback) Frozen() bool {
	return true
}

// Predict returns PauseActionSpeculate once obs.ElapsedMS reaches TriggerMS.
func (f *FixedTriggerFallback) Predict(obs PauseObservation) PausePrediction {
	action := PauseActionContinueWait
	if obs.ElapsedMS >= f.TriggerMS {
		action = PauseActionSpeculate
	}
	return PausePrediction{
		ContinuationProb: 0.5,
		Confidence:       1.0,
		Abstain:          false,
		Action:           action,
		ElapsedMS:        obs.ElapsedMS,
		PredictorName:    f.Name(),
	}
}

// SilenceOnlyPredictor is the A2 baseline predictor using elapsed silence
// duration alone (empirical smoothed continuation rates per elapsed bucket).
type SilenceOnlyPredictor struct {
	frozen     bool
	thresholds PauseDecisionThresholds
	counts     map[int]int
	pos        map[int]int
}

// NewSilenceOnlyPredictor constructs an unfrozen SilenceOnlyPredictor.
func NewSilenceOnlyPredictor() *SilenceOnlyPredictor {
	return &SilenceOnlyPredictor{
		thresholds: DefaultPauseDecisionThresholds(),
		counts:     make(map[int]int),
		pos:        make(map[int]int),
	}
}

// Name returns the predictor name.
func (p *SilenceOnlyPredictor) Name() string { return "silence_only" }

// Frozen reports whether training updates are locked.
func (p *SilenceOnlyPredictor) Frozen() bool { return p.frozen }

// Freeze permanently locks the empirical counts against further mutation.
func (p *SilenceOnlyPredictor) Freeze() { p.frozen = true }

// TrainOnline updates the elapsed-ms empirical continuation bucket if unfrozen.
func (p *SilenceOnlyPredictor) TrainOnline(obs PauseObservation, willContinue bool) error {
	if p.frozen {
		return ErrModelFrozen
	}
	if !isValidCheckpoint(obs.ElapsedMS) {
		return ErrInvalidElapsedMS
	}
	p.counts[obs.ElapsedMS]++
	if willContinue {
		p.pos[obs.ElapsedMS]++
	}
	return nil
}

// Predict estimates continuation probability strictly from obs.ElapsedMS.
func (p *SilenceOnlyPredictor) Predict(obs PauseObservation) PausePrediction {
	// Laplace-smoothed empirical rate per elapsed silence bucket.
	n := p.counts[obs.ElapsedMS]
	k := p.pos[obs.ElapsedMS]
	prob := float64(k+1) / float64(n+2)
	conf := math.Min(1.0, 2.0*math.Abs(prob-0.5))
	act := EvalPauseAction(
		true,
		ProbToPPM(prob),
		p.thresholds.WaitThreshPPM,
		p.thresholds.SpeculateThreshPPM,
		ProbToPPM(conf),
		p.thresholds.MinConfidencePPM,
		obs.ElapsedMS,
		p.thresholds.MinElapsedMS,
	)
	return PausePrediction{
		ContinuationProb: prob,
		Confidence:       conf,
		Abstain:          act == PauseActionAbstain,
		Action:           act,
		ElapsedMS:        obs.ElapsedMS,
		PredictorName:    p.Name(),
	}
}

// onlineLogisticCore is a small online Cogitamus L2-regularized logistic model
// with explicit Freeze() immutability enforcement.
type onlineLogisticCore struct {
	weights []float64
	lr      float64
	l2      float64
	steps   int
	frozen  bool
}

func newOnlineLogisticCore(dim int, lr, l2 float64) onlineLogisticCore {
	return onlineLogisticCore{
		weights: make([]float64, dim),
		lr:      lr,
		l2:      l2,
	}
}

func (c *onlineLogisticCore) freeze() { c.frozen = true }

func (c *onlineLogisticCore) isFrozen() bool { return c.frozen }

func (c *onlineLogisticCore) weightsCopy() []float64 {
	cp := make([]float64, len(c.weights))
	copy(cp, c.weights)
	return cp
}

func (c *onlineLogisticCore) predictProb(x []float64) float64 {
	var z float64
	for i := 0; i < len(c.weights) && i < len(x); i++ {
		z += c.weights[i] * x[i]
	}
	return sigmoid(z)
}

func (c *onlineLogisticCore) trainStep(x []float64, y bool) error {
	if c.frozen {
		return ErrModelFrozen
	}
	p := c.predictProb(x)
	target := 0.0
	if y {
		target = 1.0
	}
	errGrad := target - p
	c.steps++
	// Gentle learning-rate decay for stable online calibration.
	stepLR := c.lr / (1.0 + 0.002*float64(c.steps))
	for i := 0; i < len(c.weights) && i < len(x); i++ {
		reg := c.l2 * c.weights[i]
		if i == 0 {
			reg = 0 // do not regularize bias
		}
		c.weights[i] += stepLR * (errGrad*x[i] - reg)
	}
	return nil
}

func sigmoid(z float64) float64 {
	if z >= 30 {
		return 1.0 - 1e-13
	}
	if z <= -30 {
		return 1e-13
	}
	return 1.0 / (1.0 + math.Exp(-z))
}

func acousticFeatures(obs PauseObservation) []float64 {
	elapsedNorm := (float64(obs.ElapsedMS) - 300.0) / 100.0
	// Standardize acoustic features to O(1) scale.
	slopeNorm := (obs.FadingVowelSlope + 3.0) / 2.5
	pitchNorm := obs.PitchContourDelta / 2.5
	breathNorm := obs.BreathInhaleScore*2.0 - 0.5
	rateNorm := (obs.PrePauseSpeechRate - 4.0) / 1.2
	return []float64{1.0, elapsedNorm, slopeNorm, pitchNorm, breathNorm, rateNorm}
}

func acousticPlusTranscriptFeatures(obs PauseObservation) []float64 {
	base := acousticFeatures(obs)
	boolToF := func(b bool) float64 {
		if b {
			return 1.0
		}
		return 0.0
	}
	shortPrefix := 0.0
	if obs.PrefixWordCount <= 2 {
		shortPrefix = 1.0
	}
	return append(base,
		boolToF(obs.IncompleteClause),
		boolToF(obs.TrailingConjunction),
		boolToF(obs.TrailingPreposition),
		boolToF(obs.SyntacticComplete),
		shortPrefix,
	)
}

// AcousticsOnlyPredictor is a small online Cogitamus logistic predictor trained
// strictly on causal acoustic features available by ElapsedMS.
type AcousticsOnlyPredictor struct {
	core       onlineLogisticCore
	thresholds PauseDecisionThresholds
}

// NewAcousticsOnlyPredictor constructs an unfrozen AcousticsOnlyPredictor.
func NewAcousticsOnlyPredictor() *AcousticsOnlyPredictor {
	return &AcousticsOnlyPredictor{
		core:       newOnlineLogisticCore(6, 0.22, 0.015),
		thresholds: DefaultPauseDecisionThresholds(),
	}
}

// Name returns the predictor identifier.
func (p *AcousticsOnlyPredictor) Name() string { return "acoustics_only" }

// Frozen reports whether weights are permanently frozen.
func (p *AcousticsOnlyPredictor) Frozen() bool { return p.core.isFrozen() }

// Freeze permanently freezes the predictor weights.
func (p *AcousticsOnlyPredictor) Freeze() { p.core.freeze() }

// Weights returns a defensive copy of the model weights.
func (p *AcousticsOnlyPredictor) Weights() []float64 { return p.core.weightsCopy() }

// TrainOnline performs one online logistic update on causal acoustic features.
func (p *AcousticsOnlyPredictor) TrainOnline(obs PauseObservation, willContinue bool) error {
	if !isValidCheckpoint(obs.ElapsedMS) {
		return ErrInvalidElapsedMS
	}
	return p.core.trainStep(acousticFeatures(obs), willContinue)
}

// Predict produces a calibrated continuation prediction from causal acoustics.
func (p *AcousticsOnlyPredictor) Predict(obs PauseObservation) PausePrediction {
	prob := p.core.predictProb(acousticFeatures(obs))
	conf := math.Min(1.0, 2.0*math.Abs(prob-0.5))
	act := EvalPauseAction(
		true,
		ProbToPPM(prob),
		p.thresholds.WaitThreshPPM,
		p.thresholds.SpeculateThreshPPM,
		ProbToPPM(conf),
		p.thresholds.MinConfidencePPM,
		obs.ElapsedMS,
		p.thresholds.MinElapsedMS,
	)
	return PausePrediction{
		ContinuationProb: prob,
		Confidence:       conf,
		Abstain:          act == PauseActionAbstain,
		Action:           act,
		ElapsedMS:        obs.ElapsedMS,
		PredictorName:    p.Name(),
	}
}

// AcousticsPlusTranscriptPredictor is a small online Cogitamus logistic predictor
// trained on causal acoustics plus prefix-transcript features available by ElapsedMS,
// with an explicit Enabled switch and Abstain state when uncertain.
type AcousticsPlusTranscriptPredictor struct {
	Enabled    bool
	core       onlineLogisticCore
	thresholds PauseDecisionThresholds
}

// NewAcousticsPlusTranscriptPredictor constructs an unfrozen predictor with Enabled=true.
func NewAcousticsPlusTranscriptPredictor() *AcousticsPlusTranscriptPredictor {
	return &AcousticsPlusTranscriptPredictor{
		Enabled:    true,
		core:       newOnlineLogisticCore(11, 0.24, 0.018),
		thresholds: DefaultPauseDecisionThresholds(),
	}
}

// Name returns the predictor identifier.
func (p *AcousticsPlusTranscriptPredictor) Name() string { return "acoustics_plus_transcript" }

// Frozen reports whether weights are permanently frozen.
func (p *AcousticsPlusTranscriptPredictor) Frozen() bool { return p.core.isFrozen() }

// Freeze permanently freezes the predictor weights.
func (p *AcousticsPlusTranscriptPredictor) Freeze() { p.core.freeze() }

// Weights returns a defensive copy of the model weights.
func (p *AcousticsPlusTranscriptPredictor) Weights() []float64 { return p.core.weightsCopy() }

// TrainOnline performs one online logistic update on causal acoustics + prefix transcript features.
func (p *AcousticsPlusTranscriptPredictor) TrainOnline(obs PauseObservation, willContinue bool) error {
	if !isValidCheckpoint(obs.ElapsedMS) {
		return ErrInvalidElapsedMS
	}
	return p.core.trainStep(acousticPlusTranscriptFeatures(obs), willContinue)
}

// Predict produces a calibrated continuation prediction with explicit Abstain
// state via the Fari 5 decide_pause_action pure fn.
func (p *AcousticsPlusTranscriptPredictor) Predict(obs PauseObservation) PausePrediction {
	prob := p.core.predictProb(acousticPlusTranscriptFeatures(obs))
	conf := math.Min(1.0, 2.0*math.Abs(prob-0.5))
	act := EvalPauseAction(
		p.Enabled,
		ProbToPPM(prob),
		p.thresholds.WaitThreshPPM,
		p.thresholds.SpeculateThreshPPM,
		ProbToPPM(conf),
		p.thresholds.MinConfidencePPM,
		obs.ElapsedMS,
		p.thresholds.MinElapsedMS,
	)
	return PausePrediction{
		ContinuationProb: prob,
		Confidence:       conf,
		Abstain:          act == PauseActionAbstain,
		Action:           act,
		ElapsedMS:        obs.ElapsedMS,
		PredictorName:    p.Name(),
	}
}

// LabeledPauseExample pairs strictly causal PauseObservations at 200/300/400 ms
// with ground-truth continuation outcome. EventualSuffixTag is held strictly

func isValidCheckpoint(ms int) bool {
	return ms == 200 || ms == 300 || ms == 400
}

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

var _ = capture.EndpointGateMS
