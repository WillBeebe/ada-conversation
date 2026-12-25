package voice

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"math/rand/v2"
	"time"
)

const (
	// SampleRate is the canonical Ada browser voice synthesis sample rate (16 kHz mono).
	SampleRate = 16000

	// TargetLoudnessDBFS is the exact active-speech RMS loudness target used to
	// level-match all D1 and D2 renderings.
	TargetLoudnessDBFS = -20.0

	// TotalSpecialists is the exact browser voice specialist count preserved from Ada.
	TotalSpecialists = 64

	// SpecialistGroupCount is the number of functional specialist groups.
	SpecialistGroupCount = 8

	// SpecialistsPerGroup is the number of specialists per group (8 * 8 = 64).
	SpecialistsPerGroup = 8

	// D1UtteranceCount is the required 24 two-clause utterance corpus size.
	D1UtteranceCount = 24

	// DefaultMaxJoinF0JumpMilliHz is the D1 join-continuity F0 jump budget (15.0 Hz).
	DefaultMaxJoinF0JumpMilliHz = 15000

	// DefaultMaxJoinEnergyJumpCentiDB is the D1 join-continuity energy jump budget (1.50 dB).
	DefaultMaxJoinEnergyJumpCentiDB = 150
)

// ProsodyMode selects one of the three D1 clause-join strategies.
type ProsodyMode string

const (
	// ModeReset resets prosody state to neutral at every clause boundary.
	ModeReset ProsodyMode = "reset"

	// ModePersistent models existing engine/turn.js end-of-clause state propagation (control).
	ModePersistent ProsodyMode = "persistent"

	// ModeLookahead plans smooth F0/energy continuity using one-clause prosodic lookahead.
	ModeLookahead ProsodyMode = "lookahead"
)

// UtteranceCategory classifies the four D1 dialogue prosody groups (6 utterances each).
type UtteranceCategory string

const (
	CategoryQuestion       UtteranceCategory = "question"
	CategoryCorrection     UtteranceCategory = "correction"
	CategoryGentlePushback UtteranceCategory = "gentle_pushback"
	CategoryExcitedSpeech  UtteranceCategory = "excited_speech"
)

// SpecialistGroup identifies one of the 8 functional browser voice specialist groups.
type SpecialistGroup int

const (
	GroupPitchContour SpecialistGroup = iota
	GroupDurationRhythm
	GroupEnergyEnvelope
	GroupBreathPause
	GroupVoicingGlottal
	GroupFormantTransition
	GroupSibilantFricative
	GroupClauseJoinProsody
)

// String returns the canonical opaque group slug.
func (g SpecialistGroup) String() string {
	switch g {
	case GroupPitchContour:
		return "pitch_contour"
	case GroupDurationRhythm:
		return "duration_rhythm"
	case GroupEnergyEnvelope:
		return "energy_envelope"
	case GroupBreathPause:
		return "breath_pause"
	case GroupVoicingGlottal:
		return "voicing_glottal"
	case GroupFormantTransition:
		return "formant_transition"
	case GroupSibilantFricative:
		return "sibilant_fricative"
	case GroupClauseJoinProsody:
		return "clause_join_prosody"
	default:
		return "unknown"
	}
}

// Specialist describes one of the 64 browser voice specialists (IDs 0..63).
type Specialist struct {
	ID          int             `json:"id"`
	Group       SpecialistGroup `json:"group"`
	GroupName   string          `json:"group_name"`
	Name        string          `json:"name"`
	ControlAxis int             `json:"control_axis"` // 0..7 index into ControlVector
	GainWeight  float64         `json:"gain_weight"`
}

// SpecialistGroupInfo summarizes one of the 8 specialist groups and its 8 member IDs.
type SpecialistGroupInfo struct {
	Group         SpecialistGroup `json:"group"`
	Name          string          `json:"name"`
	SpecialistIDs []int           `json:"specialist_ids"`
	PrimaryAxis   string          `json:"primary_axis"`
}

var specialistNames = [SpecialistGroupCount][SpecialistsPerGroup]string{
	{"f0_baseline", "f0_declination", "f0_question_rise", "f0_continuation_rise", "f0_focal_peak", "f0_reset_recovery", "f0_register_span", "f0_microprosody"},
	{"dur_vowel_nucleus", "dur_consonant_onset", "dur_coda_lengthen", "dur_preboundary", "dur_clause_tempo", "dur_syllabic_stress", "dur_phrase_compress", "dur_speech_rate"},
	{"eng_onset_attack", "eng_syllabic_rms", "eng_nuclear_emphasis", "eng_clause_decay", "eng_breath_support", "eng_boundary_taper", "eng_headroom_guard", "eng_dynamic_range"},
	{"br_inhalation", "br_clause_pause", "br_glottal_stop", "br_boundary_silence", "br_reset_breath", "br_turn_hold", "br_interclause_bridge", "br_soft_release"},
	{"vg_open_quotient", "vg_spectral_tilt", "vg_creak_onset", "vg_breathiness_mix", "vg_jitter_mod", "vg_shimmer_mod", "vg_harmonic_richness", "vg_voicing_edge"},
	{"fm_f1_trajectory", "fm_f2_coarticulate", "fm_f3_clarity", "fm_diphthong_glide", "fm_nasal_coupling", "fm_liquid_color", "fm_vowel_lock", "fm_locus_interp"},
	{"sf_alveolar_s", "sf_postalveolar_sh", "sf_dental_th", "sf_aspiration_burst", "sf_plosive_release", "sf_affricate_edge", "sf_highband_deess", "sf_consonant_clarity"},
	{"cj_f0_bridge", "cj_energy_ramp", "cj_lookahead_slope", "cj_continuation_arc", "cj_correction_pivot", "cj_pushback_cushion", "cj_excitement_carry", "cj_phase_lock"},
}

var groupPrimaryControlAxis = [SpecialistGroupCount]int{
	0, // pitch_contour -> F0Hz
	2, // duration_rhythm -> DurationMS
	3, // energy_envelope -> EnergyDB
	5, // breath_pause -> Breathiness
	4, // voicing_glottal -> SpectralTilt
	1, // formant_transition -> F0Slope
	6, // sibilant_fricative -> VibratoDepth
	7, // clause_join_prosody -> JoinBlend
}

// AllSpecialists returns a deterministic copy of all 64 browser voice specialists (IDs 0..63).
func AllSpecialists() []Specialist {
	out := make([]Specialist, 0, TotalSpecialists)
	for g := 0; g < SpecialistGroupCount; g++ {
		grp := SpecialistGroup(g)
		axis := groupPrimaryControlAxis[g]
		for slot := 0; slot < SpecialistsPerGroup; slot++ {
			id := g*SpecialistsPerGroup + slot
			out = append(out, Specialist{
				ID:          id,
				Group:       grp,
				GroupName:   grp.String(),
				Name:        specialistNames[g][slot],
				ControlAxis: axis,
				GainWeight:  0.85 + 0.04*float64(slot),
			})
		}
	}
	return out
}

// SpecialistGroups returns metadata for all 8 specialist groups covering IDs 0..63.
func SpecialistGroups() []SpecialistGroupInfo {
	axes := AxisSpecs()
	out := make([]SpecialistGroupInfo, 0, SpecialistGroupCount)
	for g := 0; g < SpecialistGroupCount; g++ {
		ids := make([]int, SpecialistsPerGroup)
		for slot := 0; slot < SpecialistsPerGroup; slot++ {
			ids[slot] = g*SpecialistsPerGroup + slot
		}
		out = append(out, SpecialistGroupInfo{
			Group:         SpecialistGroup(g),
			Name:          SpecialistGroup(g).String(),
			SpecialistIDs: ids,
			PrimaryAxis:   axes[groupPrimaryControlAxis[g]].Name,
		})
	}
	return out
}

// PhoneClass categorizes a deterministic acoustic phone unit.
type PhoneClass string

const (
	PhoneVowel     PhoneClass = "vowel"
	PhoneSonorant  PhoneClass = "sonorant"
	PhoneFricative PhoneClass = "fricative"
	PhonePlosive   PhoneClass = "plosive"
	PhonePause     PhoneClass = "pause"
)

// PhoneUnit represents one fixed acoustic unit held constant across D1 modes and D2 precision arms.
type PhoneUnit struct {
	Symbol         string     `json:"symbol"`
	Class          PhoneClass `json:"class"`
	Voiced         bool       `json:"voiced"`
	Formants       [3]float64 `json:"formants_hz"`
	Bandwidths     [3]float64 `json:"bandwidths_hz"`
	BaseDurationMS float64    `json:"base_duration_ms"`
	Stressed       bool       `json:"stressed"`
	CriticalWord   bool       `json:"critical_word"`
	ClauseIndex    int        `json:"clause_index"` // 0 = clause A, 1 = clause B
}

// ClauseJoinSpec defines one synthetic two-clause utterance fixture for D1/D2.

// SynthesizedAudio holds the level-matched 16 kHz mono PCM16 output and acoustic telemetry.
type SynthesizedAudio struct {
	PCM16              []int16
	WAVBytes           []byte
	WAVSHA256          string
	DurationMS         float64
	LoudnessDBFS       float64
	PeakAbs            float64
	ClippedSamples     int
	F0JumpHz           float64
	F0JumpSemitones    float64
	EnergyJumpDB       float64
	CriticalWordErrors int
	SynthWallMS        float64
}

// SynthesizeParametric renders deterministic WORLD-style parametric 16 kHz mono PCM16
// waveforms from fixed phone units and 8-axis ControlVectors, matches active-speech
// RMS loudness to TargetLoudnessDBFS (-20.0 dBFS), audits clipping, and measures
// exact join pitch/energy discontinuities and critical-word acoustic clarity.
func SynthesizeParametric(phones []PhoneUnit, controls []ControlVector, joinPauseIdx int, seed int64) (SynthesizedAudio, error) {
	if len(phones) == 0 || len(phones) != len(controls) {
		return SynthesizedAudio{}, fmt.Errorf("voice synth: mismatched phones (%d) and controls (%d)", len(phones), len(controls))
	}

	t0 := time.Now()
	totalSamples := 0
	phoneSamples := make([]int, len(phones))
	phoneStart := make([]int, len(phones))
	for i, c := range controls {
		n := int(math.Round(c.DurationMS * float64(SampleRate) / 1000.0))
		if n < 32 {
			n = 32
		}
		phoneStart[i] = totalSamples
		phoneSamples[i] = n
		totalSamples += n
	}

	buf := make([]float64, totalSamples)
	rng := rand.New(rand.NewPCG(uint64(seed)^0x574f524c4453594e, uint64(len(phones))*0x9e3779b97f4a7c15+1))

	// Continuous oscillator phases across voiced phones prevent phase pops.
	var phaseF0, phaseF1, phaseF2, phaseF3, phaseVib float64
	var lastNoise float64

	// Track acoustic boundary F0 for join pitch measurement.
	var lastClauseAF0, firstClauseBF0 float64
	haveLastA, haveFirstB := false, false
	criticalErrors := 0

	const frameStep = 16 // 1 ms control interpolation step at 16 kHz

	for i, ph := range phones {
		c := controls[i]
		n := phoneSamples[i]
		start := phoneStart[i]
		durSec := float64(n) / float64(SampleRate)
		amp := math.Pow(10.0, c.EnergyDB/20.0) * 0.14
		tiltLin := math.Pow(10.0, c.SpectralTilt/40.0) // tilt factor for upper formants

		// Determine phone start/end F0 from F0Hz and F0Slope (semitones/sec).
		f0Start := c.F0Hz * math.Pow(2.0, (-0.5*c.F0Slope*durSec)/12.0)
		f0End := c.F0Hz * math.Pow(2.0, (0.5*c.F0Slope*durSec)/12.0)
		f0Start = clampRange(f0Start, 60.0, 460.0)
		f0End = clampRange(f0End, 60.0, 460.0)

		// Record exact terminal Clause A F0 and onset Clause B F0.
		if i < joinPauseIdx && ph.Voiced {
			lastClauseAF0 = f0End
			haveLastA = true
		}
		if i > joinPauseIdx && ph.Voiced && !haveFirstB {
			firstClauseBF0 = f0Start
			haveFirstB = true
		}

		// Audit critical-word acoustic preservation: valid duration, positive amplitude,
		// non-collapsed formant targets, and audible energy.
		if ph.CriticalWord {
			if c.DurationMS < 25.0 || c.EnergyDB < -20.0 || ph.Formants[0] <= 0 || ph.Formants[1] <= ph.Formants[0] {
				criticalErrors++
			}
		}

		fadeSamples := min(n/4, 48) // 3 ms smooth phone edge envelope

		for s := 0; s < n; s += frameStep {
			end := min(s+frameStep, n)
			frac := float64(s) / float64(n)
			instF0 := lerp(f0Start, f0End, frac)
			vibHz := instF0 * (math.Pow(2.0, (c.VibratoDepth*math.Sin(phaseVib))/12.0) - 1.0)
			curF0 := clampRange(instF0+vibHz, 55.0, 480.0)

			w0 := 2.0 * math.Pi * curF0 / float64(SampleRate)
			w1 := 2.0 * math.Pi * ph.Formants[0] / float64(SampleRate)
			w2 := 2.0 * math.Pi * ph.Formants[1] / float64(SampleRate)
			w3 := 2.0 * math.Pi * ph.Formants[2] / float64(SampleRate)
			wVib := 2.0 * math.Pi * 5.4 / float64(SampleRate)

			// Coupled-form oscillators initialized from current phases for this 1 ms frame.
			c0, s0 := math.Cos(w0), math.Sin(w0)
			c1, s1 := math.Cos(w1), math.Sin(w1)
			c2, s2 := math.Cos(w2), math.Sin(w2)
			c3, s3 := math.Cos(w3), math.Sin(w3)

			r0, i0 := math.Cos(phaseF0), math.Sin(phaseF0)
			r1, i1 := math.Cos(phaseF1), math.Sin(phaseF1)
			r2, i2 := math.Cos(phaseF2), math.Sin(phaseF2)
			r3, i3 := math.Cos(phaseF3), math.Sin(phaseF3)

			for k := s; k < end; k++ {
				// Smooth phone boundary envelope.
				env := 1.0
				if k < fadeSamples {
					env = 0.5 - 0.5*math.Cos(math.Pi*float64(k)/float64(fadeSamples))
				} else if n-1-k < fadeSamples {
					env = 0.5 - 0.5*math.Cos(math.Pi*float64(n-1-k)/float64(fadeSamples))
				}

				white := rng.Float64()*2.0 - 1.0
				// Simple high-pass for fricatives / breath aspiration.
				hpNoise := white - 0.72*lastNoise
				lastNoise = white

				var sample float64
				switch ph.Class {
				case PhonePause:
					sample = hpNoise * amp * c.Breathiness * 0.08 * env
				case PhoneFricative, PhonePlosive:
					// Aperiodic sibilant/burst modulated by upper formant resonance.
					sib := (0.55*hpNoise + 0.45*white*i3) * amp * (0.75 + 0.25*tiltLin)
					sample = sib * env
				default:
					// WORLD-style periodic glottal excitation + 3 formant-weighted resonances + aspiration.
					glottal := 0.48*i0 + 0.24*(2.0*r0*i0) // fundamental + 2nd harmonic
					formants := 0.46*i1 + 0.30*tiltLin*i2 + 0.16*tiltLin*tiltLin*i3
					periodic := (0.55*glottal + 0.45*formants) * (1.0 - 0.35*c.Breathiness)
					aperiodic := hpNoise * c.Breathiness * 0.22
					sample = (periodic + aperiodic) * amp * env
				}

				buf[start+k] = sample

				// Advance coupled-form oscillators.
				r0, i0 = c0*r0-s0*i0, s0*r0+c0*i0
				r1, i1 = c1*r1-s1*i1, s1*r1+c1*i1
				r2, i2 = c2*r2-s2*i2, s2*r2+c2*i2
				r3, i3 = c3*r3-s3*i3, s3*r3+c3*i3
			}

			stepN := float64(end - s)
			phaseF0 = math.Mod(phaseF0+w0*stepN, 2.0*math.Pi)
			phaseF1 = math.Mod(phaseF1+w1*stepN, 2.0*math.Pi)
			phaseF2 = math.Mod(phaseF2+w2*stepN, 2.0*math.Pi)
			phaseF3 = math.Mod(phaseF3+w3*stepN, 2.0*math.Pi)
			phaseVib = math.Mod(phaseVib+wVib*stepN, 2.0*math.Pi)
		}
	}

	// Compute active-speech RMS excluding pause regions and normalize to TargetLoudnessDBFS (-20 dBFS).
	var sumSq float64
	activeCount := 0
	for i, ph := range phones {
		if ph.Class == PhonePause {
			continue
		}
		st := phoneStart[i]
		en := st + phoneSamples[i]
		for k := st; k < en; k++ {
			sumSq += buf[k] * buf[k]
			activeCount++
		}
	}
	targetRMS := math.Pow(10.0, TargetLoudnessDBFS/20.0)
	gain := 1.0
	if activeCount > 0 && sumSq > 0 {
		curRMS := math.Sqrt(sumSq / float64(activeCount))
		gain = targetRMS / curRMS
	}

	// Verify peak headroom (must not clip PCM16). Apply gentle ceiling safety only if needed.
	maxAbs := 0.0
	for i := range buf {
		buf[i] *= gain
		if a := math.Abs(buf[i]); a > maxAbs {
			maxAbs = a
		}
	}

	// Quantize to PCM16 and measure exact post-quantization active-speech loudness & clipping.
	pcm := make([]int16, len(buf))
	clipped := 0
	var postSumSq float64
	peakAbs := 0.0
	for i, v := range buf {
		scaled := math.Round(v * 32767.0)
		if scaled >= 32767.0 {
			pcm[i] = 32767
			clipped++
		} else if scaled <= -32768.0 {
			pcm[i] = -32768
			clipped++
		} else {
			pcm[i] = int16(scaled)
		}
		norm := math.Abs(float64(pcm[i]) / 32768.0)
		if norm > peakAbs {
			peakAbs = norm
		}
	}
	for i, ph := range phones {
		if ph.Class == PhonePause {
			continue
		}
		st := phoneStart[i]
		en := st + phoneSamples[i]
		for k := st; k < en; k++ {
			fv := float64(pcm[k]) / 32768.0
			postSumSq += fv * fv
		}
	}
	loudnessDBFS := -120.0
	if activeCount > 0 && postSumSq > 0 {
		loudnessDBFS = 20.0 * math.Log10(math.Sqrt(postSumSq/float64(activeCount)))
	}

	// Measure exact acoustic energy jump across the clause join directly from the
	// normalized PCM16 waveform (last voiced phone of Clause A vs first voiced phone of Clause B).
	energyJumpDB := 0.0
	if joinPauseIdx > 0 && joinPauseIdx+1 < len(phones) {
		rmsA := sliceRMSDBFS(pcm[phoneStart[joinPauseIdx-1] : phoneStart[joinPauseIdx-1]+phoneSamples[joinPauseIdx-1]])
		rmsB := sliceRMSDBFS(pcm[phoneStart[joinPauseIdx+1] : phoneStart[joinPauseIdx+1]+phoneSamples[joinPauseIdx+1]])
		energyJumpDB = math.Abs(rmsB - rmsA)
	}

	f0JumpHz := 0.0
	f0JumpST := 0.0
	if haveLastA && haveFirstB && lastClauseAF0 > 0 && firstClauseBF0 > 0 {
		f0JumpHz = math.Abs(firstClauseBF0 - lastClauseAF0)
		f0JumpST = 12.0 * math.Abs(math.Log2(firstClauseBF0/lastClauseAF0))
	}

	wav := encodeWAVPCM16Mono(pcm, SampleRate)
	sum := sha256.Sum256(wav)

	return SynthesizedAudio{
		PCM16:              pcm,
		WAVBytes:           wav,
		WAVSHA256:          hex.EncodeToString(sum[:]),
		DurationMS:         float64(len(pcm)) * 1000.0 / float64(SampleRate),
		LoudnessDBFS:       loudnessDBFS,
		PeakAbs:            peakAbs,
		ClippedSamples:     clipped,
		F0JumpHz:           f0JumpHz,
		F0JumpSemitones:    f0JumpST,
		EnergyJumpDB:       energyJumpDB,
		CriticalWordErrors: criticalErrors,
		SynthWallMS:        float64(time.Since(t0).Nanoseconds()) / 1e6,
	}, nil
}

func sliceRMSDBFS(samples []int16) float64 {
	if len(samples) == 0 {
		return -120.0
	}
	var sumSq float64
	for _, s := range samples {
		v := float64(s) / 32768.0
		sumSq += v * v
	}
	if sumSq <= 0 {
		return -120.0
	}
	return 20.0 * math.Log10(math.Sqrt(sumSq/float64(len(samples))))
}

func encodeWAVPCM16Mono(pcm []int16, sampleRate int) []byte {
	dataSize := len(pcm) * 2
	wav := make([]byte, 44+dataSize)
	copy(wav[0:4], "RIFF")
	binary.LittleEndian.PutUint32(wav[4:8], uint32(36+dataSize))
	copy(wav[8:12], "WAVE")
	copy(wav[12:16], "fmt ")
	binary.LittleEndian.PutUint32(wav[16:20], 16) // PCM fmt chunk size
	binary.LittleEndian.PutUint16(wav[20:22], 1)  // PCM format
	binary.LittleEndian.PutUint16(wav[22:24], 1)  // mono
	binary.LittleEndian.PutUint32(wav[24:28], uint32(sampleRate))
	binary.LittleEndian.PutUint32(wav[28:32], uint32(sampleRate*2)) // byte rate
	binary.LittleEndian.PutUint16(wav[32:34], 2)                    // block align
	binary.LittleEndian.PutUint16(wav[34:36], 16)                   // bits per sample
	copy(wav[36:40], "data")
	binary.LittleEndian.PutUint32(wav[40:44], uint32(dataSize))
	off := 44
	for _, s := range pcm {
		binary.LittleEndian.PutUint16(wav[off:off+2], uint16(s))
		off += 2
	}
	return wav
}

func lerp(a, b, t float64) float64 {
	return a + (b-a)*t
}

func clampRange(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// clampControlVector ensures a planned vector stays strictly within valid physical axis bounds.
func clampControlVector(v ControlVector) ControlVector {
	specs := AxisSpecs()
	arr := v.ToArray()
	for i := range arr {
		arr[i] = clampRange(arr[i], specs[i].Min, specs[i].Max)
	}
	return ControlVectorFromArray(arr)
}
