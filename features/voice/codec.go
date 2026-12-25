package voice

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"math"

	"github.com/WillBeebe/fari/wire/million"
)

const (
	// AxisCount is the fixed number of per-phone prosody/acoustic controls (8 lanes).
	AxisCount = million.Lanes

	// D2PhraseCount is the required 24-phrase shadow evaluation corpus size.
	D2PhraseCount = 24

	// WireHeaderBytes is the self-describing header size included in EVERY serialized
	// byte count (magic + wire version + 16-bit scale descriptor + scale table ID + phone count).
	WireHeaderBytes = 8

	wireMagicByte       = 0xAD
	wireVersionMillion  = 0x01
	wireVersionBitPack  = 0x02
	scaleTableVersionID = 0x0001
)

// PrecisionLevel is one of the four D2 quantization cardinalities per control axis.
type PrecisionLevel uint32

const (
	Precision64      PrecisionLevel = 64
	Precision1000    PrecisionLevel = 1000
	Precision100000  PrecisionLevel = 100000
	Precision1000000 PrecisionLevel = 1000000
)

// SupportedPrecisionLevels returns the four ordered D2 quantization levels.
func SupportedPrecisionLevels() []PrecisionLevel {
	return []PrecisionLevel{Precision64, Precision1000, Precision100000, Precision1000000}
}

// ControlVector holds the 8 per-phone prosody/acoustic controls intercepted from
// the Ada voice planner. Exported as the shared contract for D2, D3, and E3.
type ControlVector struct {
	F0Hz         float64 `json:"f0_hz"`
	F0Slope      float64 `json:"f0_slope"`
	DurationMS   float64 `json:"duration_ms"`
	EnergyDB     float64 `json:"energy_db"`
	SpectralTilt float64 `json:"spectral_tilt"`
	Breathiness  float64 `json:"breathiness"`
	VibratoDepth float64 `json:"vibrato_depth"`
	JoinBlend    float64 `json:"join_blend"`
}

// ToArray returns the 8 controls in canonical lane order (0..7).
func (v ControlVector) ToArray() [AxisCount]float64 {
	return [AxisCount]float64{
		v.F0Hz,
		v.F0Slope,
		v.DurationMS,
		v.EnergyDB,
		v.SpectralTilt,
		v.Breathiness,
		v.VibratoDepth,
		v.JoinBlend,
	}
}

// ControlVectorFromArray constructs a ControlVector from canonical lane order (0..7).
func ControlVectorFromArray(a [AxisCount]float64) ControlVector {
	return ControlVector{
		F0Hz:         a[0],
		F0Slope:      a[1],
		DurationMS:   a[2],
		EnergyDB:     a[3],
		SpectralTilt: a[4],
		Breathiness:  a[5],
		VibratoDepth: a[6],
		JoinBlend:    a[7],
	}
}

// AxisSpec defines the name, unit, and strict physical bounds [Min, Max] of one control axis.
type AxisSpec struct {
	Index int     `json:"index"`
	Name  string  `json:"name"`
	Unit  string  `json:"unit"`
	Min   float64 `json:"min"`
	Max   float64 `json:"max"`
}

var canonicalAxisSpecs = [AxisCount]AxisSpec{
	{Index: 0, Name: "F0Hz", Unit: "Hz", Min: 60.0, Max: 460.0},
	{Index: 1, Name: "F0Slope", Unit: "st/s", Min: -40.0, Max: 40.0},
	{Index: 2, Name: "DurationMS", Unit: "ms", Min: 20.0, Max: 420.0},
	{Index: 3, Name: "EnergyDB", Unit: "dB", Min: -36.0, Max: 12.0},
	{Index: 4, Name: "SpectralTilt", Unit: "dB/oct", Min: -18.0, Max: 6.0},
	{Index: 5, Name: "Breathiness", Unit: "ratio", Min: 0.0, Max: 1.0},
	{Index: 6, Name: "VibratoDepth", Unit: "st", Min: 0.0, Max: 1.5},
	{Index: 7, Name: "JoinBlend", Unit: "ratio", Min: 0.0, Max: 1.0},
}

// AxisSpecs returns the frozen physical bounds table for all 8 per-phone controls.
func AxisSpecs() [AxisCount]AxisSpec {
	return canonicalAxisSpecs
}

// PrecisionProfile specifies the per-axis quantization cardinality and wire mode.
// Exported for D2, D3, and E3.
type PrecisionProfile struct {
	Name           string                      `json:"name"`
	Levels         [AxisCount]PrecisionLevel   `json:"levels"`
	UseMillionWord bool                        `json:"use_million_word"`
	ScaleVersion   uint16                      `json:"scale_version"`
}

// BitsPerPhone returns the total payload bits per phone under profile.
func (p PrecisionProfile) BitsPerPhone() (int, error) {
	if p.UseMillionWord {
		for _, lv := range p.Levels {
			if lv != Precision1000000 {
				return 0, fmt.Errorf("voice codec: million.Word profile requires 1000000 levels on all axes, got %d", lv)
			}
		}
		return million.Size * 8, nil // 160 bits = 20 bytes
	}
	total := 0
	for i, lv := range p.Levels {
		b, ok := bitsForPrecision(lv)
		if !ok {
			return 0, fmt.Errorf("voice codec: unsupported precision level %d on axis %d", lv, i)
		}
		total += b
	}
	return total, nil
}

// Validate checks that profile uses only supported precision levels and consistent mode flags.
func (p PrecisionProfile) Validate() error {
	if p.ScaleVersion != 0 && p.ScaleVersion != scaleTableVersionID {
		return fmt.Errorf("voice codec: unsupported scale version %d", p.ScaleVersion)
	}
	_, err := p.BitsPerPhone()
	return err
}

// MillionWordFallback returns the frozen 1,000,000 x 8 (million.Word, 20 bytes/word)
// versioned baseline and fallback profile. Exported for D2, D3, and E3.
func MillionWordFallback() PrecisionProfile {
	return PrecisionProfile{
		Name: "million_word_baseline",
		Levels: [AxisCount]PrecisionLevel{
			Precision1000000,
			Precision1000000,
			Precision1000000,
			Precision1000000,
			Precision1000000,
			Precision1000000,
			Precision1000000,
			Precision1000000,
		},
		UseMillionWord: true,
		ScaleVersion:   scaleTableVersionID,
	}
}

// MixedWidthProfile returns the D2 mixed-width candidate profile: high precision
// (100,000 levels, 17 bits) for pitch (F0Hz) and timing (DurationMS), medium precision
// (1,000 levels, 10 bits) for F0Slope, EnergyDB, SpectralTilt, and JoinBlend, and
// compact precision (64 levels, 6 bits) for Breathiness and VibratoDepth (86 bits/phone
// vs 160 bits/phone baseline -> ~45% serialized byte savings including headers).
func MixedWidthProfile() PrecisionProfile {
	return PrecisionProfile{
		Name: "mixed_width",
		Levels: [AxisCount]PrecisionLevel{
			Precision100000, // F0Hz (0.004 Hz step)
			Precision1000,   // F0Slope (0.08 st/s step)
			Precision100000, // DurationMS (0.004 ms step)
			Precision1000,   // EnergyDB (0.048 dB step)
			Precision1000,   // SpectralTilt (0.024 dB/oct step)
			Precision64,     // Breathiness (0.0159 step)
			Precision64,     // VibratoDepth (0.0238 st step)
			Precision1000,   // JoinBlend (0.001 step)
		},
		UseMillionWord: false,
		ScaleVersion:   scaleTableVersionID,
	}
}

// SingleAxisProfile constructs a profile that varies only axisIdx to level while
// holding all other 7 axes frozen at 1,000,000 levels.
func SingleAxisProfile(axisIdx int, level PrecisionLevel) (PrecisionProfile, error) {
	if axisIdx < 0 || axisIdx >= AxisCount {
		return PrecisionProfile{}, fmt.Errorf("voice codec: invalid axis index %d", axisIdx)
	}
	if _, ok := bitsForPrecision(level); !ok {
		return PrecisionProfile{}, fmt.Errorf("voice codec: invalid precision level %d", level)
	}
	levels := [AxisCount]PrecisionLevel{
		Precision1000000, Precision1000000, Precision1000000, Precision1000000,
		Precision1000000, Precision1000000, Precision1000000, Precision1000000,
	}
	levels[axisIdx] = level
	p := PrecisionProfile{
		Name:           fmt.Sprintf("axis_%s_%d", canonicalAxisSpecs[axisIdx].Name, level),
		Levels:         levels,
		UseMillionWord: level == Precision1000000,
		ScaleVersion:   scaleTableVersionID,
	}
	return p, nil
}

// VoiceBuildHash returns a deterministic SHA-256 build fingerprint pinning the
// 64-specialist layout, 8-axis scale table, synthesis parameters, and Fari 5 policy.
// Exported for D3 promotion contract verification and E3 runtime manifests.
func VoiceBuildHash() string {
	h := sha256.New()
	fmt.Fprintf(h, "ada-voice-build/v1\n")
	fmt.Fprintf(h, "policy_sha256=%s\n", PolicySourceSHA256())
	fmt.Fprintf(h, "sample_rate=%d;target_lufs=%.2f;specialists=%d;groups=%d\n",
		SampleRate, TargetLoudnessDBFS, TotalSpecialists, SpecialistGroupCount)
	fmt.Fprintf(h, "scale_table_version=%d;million_profile=%s\n", scaleTableVersionID, million.Profile)
	for _, ax := range canonicalAxisSpecs {
		fmt.Fprintf(h, "axis[%d]=%s:%s:[%.4f,%.4f]\n", ax.Index, ax.Name, ax.Unit, ax.Min, ax.Max)
	}
	for _, sp := range AllSpecialists() {
		fmt.Fprintf(h, "spec[%d]=%s:%s:%d:%.4f\n", sp.ID, sp.GroupName, sp.Name, sp.ControlAxis, sp.GainWeight)
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil))
}

var (
	// ErrControlRange indicates a ControlVector value is NaN, Inf, or outside its physical [Min, Max] bounds.
	ErrControlRange = errors.New("voice codec: control value out of range")

	// ErrDecodeMalformed indicates a truncated, corrupt, or non-canonical encoded control payload.
	ErrDecodeMalformed = errors.New("voice codec: malformed wire payload")
)

func bitsForPrecision(lv PrecisionLevel) (int, bool) {
	switch lv {
	case Precision64:
		return 6, true
	case Precision1000:
		return 10, true
	case Precision100000:
		return 17, true
	case Precision1000000:
		return 20, true
	default:
		return 0, false
	}
}

func codeForPrecision(lv PrecisionLevel) (uint16, bool) {
	switch lv {
	case Precision64:
		return 0, true
	case Precision1000:
		return 1, true
	case Precision100000:
		return 2, true
	case Precision1000000:
		return 3, true
	default:
		return 0, false
	}
}

func precisionForCode(code uint16) (PrecisionLevel, bool) {
	switch code {
	case 0:
		return Precision64, true
	case 1:
		return Precision1000, true
	case 2:
		return Precision100000, true
	case 3:
		return Precision1000000, true
	default:
		return 0, false
	}
}

func encodeScaleDescriptor(levels [AxisCount]PrecisionLevel) (uint16, error) {
	var desc uint16
	for i, lv := range levels {
		code, ok := codeForPrecision(lv)
		if !ok {
			return 0, fmt.Errorf("voice codec: unsupported precision %d on axis %d", lv, i)
		}
		desc |= code << uint(2*(AxisCount-1-i))
	}
	return desc, nil
}

func decodeScaleDescriptor(desc uint16) ([AxisCount]PrecisionLevel, error) {
	var levels [AxisCount]PrecisionLevel
	for i := 0; i < AxisCount; i++ {
		code := (desc >> uint(2*(AxisCount-1-i))) & 0x3
		lv, ok := precisionForCode(code)
		if !ok {
			return levels, fmt.Errorf("%w: invalid precision code %d", ErrDecodeMalformed, code)
		}
		levels[i] = lv
	}
	return levels, nil
}

func quantizeAxis(val float64, ax AxisSpec, levels PrecisionLevel) (uint32, error) {
	if math.IsNaN(val) || math.IsInf(val, 0) || val < ax.Min || val > ax.Max {
		return 0, fmt.Errorf("%w: %s=%.6f outside [%.4f, %.4f]", ErrControlRange, ax.Name, val, ax.Min, ax.Max)
	}
	span := ax.Max - ax.Min
	norm := (val - ax.Min) / span
	maxCode := uint32(levels - 1)
	q := uint32(math.Round(norm * float64(maxCode)))
	if q > maxCode {
		q = maxCode
	}
	return q, nil
}

func dequantizeAxis(q uint32, ax AxisSpec, levels PrecisionLevel) (float64, error) {
	if q >= uint32(levels) {
		return 0, fmt.Errorf("%w: %s code %d >= %d", ErrControlRange, ax.Name, q, levels)
	}
	maxCode := float64(levels - 1)
	return ax.Min + (float64(q)/maxCode)*(ax.Max-ax.Min), nil
}

// EncodeControls serializes a slice of 8-axis ControlVectors with a self-describing
// 8-byte version/scale header so ALL byte counts strictly include framing overhead.
// Exported for D2, D3, and E3.
func EncodeControls(vectors []ControlVector, profile PrecisionProfile) ([]byte, error) {
	if err := profile.Validate(); err != nil {
		return nil, err
	}
	if len(vectors) > math.MaxUint16 {
		return nil, fmt.Errorf("%w: phone count %d exceeds uint16", ErrControlRange, len(vectors))
	}
	scaleDesc, err := encodeScaleDescriptor(profile.Levels)
	if err != nil {
		return nil, err
	}
	scaleVer := profile.ScaleVersion
	if scaleVer == 0 {
		scaleVer = scaleTableVersionID
	}

	if profile.UseMillionWord {
		out := make([]byte, WireHeaderBytes+len(vectors)*million.Size)
		out[0] = wireMagicByte
		out[1] = wireVersionMillion
		binary.BigEndian.PutUint16(out[2:4], scaleDesc)
		binary.BigEndian.PutUint16(out[4:6], scaleVer)
		binary.BigEndian.PutUint16(out[6:8], uint16(len(vectors)))

		off := WireHeaderBytes
		for idx, vec := range vectors {
			arr := vec.ToArray()
			var w million.Word
			for lane := 0; lane < AxisCount; lane++ {
				q, qerr := quantizeAxis(arr[lane], canonicalAxisSpecs[lane], Precision1000000)
				if qerr != nil {
					return nil, fmt.Errorf("phone[%d]: %w", idx, qerr)
				}
				w[lane] = million.ID(q)
			}
			if verr := w.Validate(); verr != nil {
				return nil, fmt.Errorf("phone[%d]: %w: %v", idx, ErrControlRange, verr)
			}
			packed, perr := w.Pack()
			if perr != nil {
				return nil, fmt.Errorf("phone[%d]: %w: %v", idx, ErrControlRange, perr)
			}
			copy(out[off:off+million.Size], packed[:])
			off += million.Size
		}
		return out, nil
	}

	bitsPerPhone, err := profile.BitsPerPhone()
	if err != nil {
		return nil, err
	}
	totalBits := len(vectors) * bitsPerPhone
	payloadBytes := (totalBits + 7) / 8
	out := make([]byte, WireHeaderBytes+payloadBytes)
	out[0] = wireMagicByte
	out[1] = wireVersionBitPack
	binary.BigEndian.PutUint16(out[2:4], scaleDesc)
	binary.BigEndian.PutUint16(out[4:6], scaleVer)
	binary.BigEndian.PutUint16(out[6:8], uint16(len(vectors)))

	var widths [AxisCount]int
	for i, lv := range profile.Levels {
		widths[i], _ = bitsForPrecision(lv)
	}

	bitPos := 0
	payload := out[WireHeaderBytes:]
	for idx, vec := range vectors {
		arr := vec.ToArray()
		for lane := 0; lane < AxisCount; lane++ {
			q, qerr := quantizeAxis(arr[lane], canonicalAxisSpecs[lane], profile.Levels[lane])
			if qerr != nil {
				return nil, fmt.Errorf("phone[%d]: %w", idx, qerr)
			}
			writeBitsMSB(payload, bitPos, widths[lane], q)
			bitPos += widths[lane]
		}
	}
	return out, nil
}

// DecodeControls validates headers, payload length, trailing zero padding, and
// per-axis range bounds, returning the decoded ControlVectors and exact PrecisionProfile.
// Exported for D2, D3, and E3.
func DecodeControls(data []byte) ([]ControlVector, PrecisionProfile, error) {
	if len(data) < WireHeaderBytes {
		return nil, PrecisionProfile{}, fmt.Errorf("%w: truncated header (%d < %d)", ErrDecodeMalformed, len(data), WireHeaderBytes)
	}
	if data[0] != wireMagicByte {
		return nil, PrecisionProfile{}, fmt.Errorf("%w: bad magic 0x%02x", ErrDecodeMalformed, data[0])
	}
	wireVer := data[1]
	scaleDesc := binary.BigEndian.Uint16(data[2:4])
	scaleVer := binary.BigEndian.Uint16(data[4:6])
	count := int(binary.BigEndian.Uint16(data[6:8]))

	if scaleVer != scaleTableVersionID {
		return nil, PrecisionProfile{}, fmt.Errorf("%w: unsupported scale version %d", ErrDecodeMalformed, scaleVer)
	}
	levels, err := decodeScaleDescriptor(scaleDesc)
	if err != nil {
		return nil, PrecisionProfile{}, err
	}

	profile := PrecisionProfile{
		Levels:       levels,
		ScaleVersion: scaleVer,
	}

	payload := data[WireHeaderBytes:]

	switch wireVer {
	case wireVersionMillion:
		profile.UseMillionWord = true
		profile.Name = "million_word_baseline"
		for _, lv := range levels {
			if lv != Precision1000000 {
				return nil, PrecisionProfile{}, fmt.Errorf("%w: million.Word wire version requires 1000000 levels on all axes", ErrDecodeMalformed)
			}
		}
		wantBytes := count * million.Size
		if len(payload) != wantBytes {
			return nil, PrecisionProfile{}, fmt.Errorf("%w: million.Word payload size %d != expected %d", ErrDecodeMalformed, len(payload), wantBytes)
		}
		out := make([]ControlVector, count)
		for i := 0; i < count; i++ {
			chunk := payload[i*million.Size : (i+1)*million.Size]
			w, uerr := million.Unpack(chunk)
			if uerr != nil {
				return nil, PrecisionProfile{}, fmt.Errorf("%w: phone[%d] million.Unpack: %v", ErrDecodeMalformed, i, uerr)
			}
			var arr [AxisCount]float64
			for lane := 0; lane < AxisCount; lane++ {
				v, derr := dequantizeAxis(uint32(w[lane]), canonicalAxisSpecs[lane], Precision1000000)
				if derr != nil {
					return nil, PrecisionProfile{}, fmt.Errorf("phone[%d]: %w", i, derr)
				}
				arr[lane] = v
			}
			out[i] = ControlVectorFromArray(arr)
		}
		return out, profile, nil

	case wireVersionBitPack:
		profile.UseMillionWord = false
		profile.Name = inferProfileName(levels)
		bitsPerPhone, err := profile.BitsPerPhone()
		if err != nil {
			return nil, PrecisionProfile{}, fmt.Errorf("%w: %v", ErrDecodeMalformed, err)
		}
		totalBits := count * bitsPerPhone
		wantBytes := (totalBits + 7) / 8
		if len(payload) != wantBytes {
			return nil, PrecisionProfile{}, fmt.Errorf("%w: bitpack payload size %d != expected %d", ErrDecodeMalformed, len(payload), wantBytes)
		}
		// Reject non-zero trailing padding bits to enforce canonical encoding.
		if rem := totalBits % 8; rem != 0 {
			padBits := 8 - rem
			mask := byte((1 << uint(padBits)) - 1)
			if payload[len(payload)-1]&mask != 0 {
				return nil, PrecisionProfile{}, fmt.Errorf("%w: non-zero trailing padding bits", ErrDecodeMalformed)
			}
		}

		var widths [AxisCount]int
		for i, lv := range levels {
			widths[i], _ = bitsForPrecision(lv)
		}

		out := make([]ControlVector, count)
		bitPos := 0
		for i := 0; i < count; i++ {
			var arr [AxisCount]float64
			for lane := 0; lane < AxisCount; lane++ {
				q := readBitsMSB(payload, bitPos, widths[lane])
				bitPos += widths[lane]
				v, derr := dequantizeAxis(q, canonicalAxisSpecs[lane], levels[lane])
				if derr != nil {
					return nil, PrecisionProfile{}, fmt.Errorf("phone[%d]: %w", i, derr)
				}
				arr[lane] = v
			}
			out[i] = ControlVectorFromArray(arr)
		}
		return out, profile, nil

	default:
		return nil, PrecisionProfile{}, fmt.Errorf("%w: unsupported wire version 0x%02x", ErrDecodeMalformed, wireVer)
	}
}

func inferProfileName(levels [AxisCount]PrecisionLevel) string {
	mw := MixedWidthProfile()
	if levels == mw.Levels {
		return mw.Name
	}
	nonMillion := -1
	for i, lv := range levels {
		if lv != Precision1000000 {
			if nonMillion != -1 {
				return "custom_mixed_width"
			}
			nonMillion = i
		}
	}
	if nonMillion >= 0 {
		return fmt.Sprintf("axis_%s_%d", canonicalAxisSpecs[nonMillion].Name, levels[nonMillion])
	}
	return "bitpack_1000000"
}

func writeBitsMSB(buf []byte, bitPos, width int, val uint32) {
	for i := width - 1; i >= 0; i-- {
		if (val>>uint(i))&1 != 0 {
			byteIdx := bitPos >> 3
			bitOff := 7 - (bitPos & 7)
			buf[byteIdx] |= 1 << uint(bitOff)
		}
		bitPos++
	}
}

func readBitsMSB(buf []byte, bitPos, width int) uint32 {
	var val uint32
	for i := 0; i < width; i++ {
		byteIdx := bitPos >> 3
		bitOff := 7 - (bitPos & 7)
		bit := (buf[byteIdx] >> uint(bitOff)) & 1
		val = (val << 1) | uint32(bit)
		bitPos++
	}
	return val
}

// AxisQuantizationMetric captures exact quantization distortion and wire cost for
// one axis at one precision level (all other 7 axes frozen at 1,000,000).
