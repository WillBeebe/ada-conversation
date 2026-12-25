package voice

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/WillBeebe/ada-conversation/features/voice/internal/voicepolicy"
)

const voicePinnedCompilerDep = "github.com/WillBeebe/fari/wire v0.0.0-20261224061007-f0b860dd2fc2"

func TestFari5VoicePinnedRegeneration(t *testing.T) {
	goModRaw, err := os.ReadFile("../../go.mod")
	if err != nil {
		t.Fatalf("read ../../go.mod: %v", err)
	}
	if !strings.Contains(string(goModRaw), voicePinnedCompilerDep) {
		t.Fatalf("../../go.mod missing pinned compiler requirement %q", voicePinnedCompilerDep)
	}
	if voicepolicy.FariEdition != "fari 5" || voicepolicy.FariTarget != "go_lib" {
		t.Fatalf("unexpected Fari metadata: edition=%q target=%q", voicepolicy.FariEdition, voicepolicy.FariTarget)
	}
	srcRaw, err := os.ReadFile("policy.fari")
	if err != nil {
		t.Fatalf("read policy.fari: %v", err)
	}
	sum := sha256.Sum256(srcRaw)
	srcHex := hex.EncodeToString(sum[:])
	if srcHex != voicepolicy.FariSourceDigest || srcHex != PolicySourceSHA256() {
		t.Fatalf("digest mismatch: disk=%s gen=%s wrapper=%s", srcHex, voicepolicy.FariSourceDigest, PolicySourceSHA256())
	}
	committed, err := os.ReadFile("internal/voicepolicy/policy_gen.go")
	if err != nil {
		t.Fatalf("read policy_gen.go: %v", err)
	}
	cmd := exec.Command("go", "run", "-mod=readonly", "github.com/WillBeebe/fari/wire/cmd/faric", "app", "-experimental-app", "-profile", "go", "-target", "go_lib", "-package", "voicepolicy", "-o", "-", "policy.fari")
	cmd.Env = append(os.Environ(), "GOWORK=off")
	regen, err := cmd.Output()
	if err != nil {
		t.Fatalf("pinned faric regen failed: %v", err)
	}
	if !bytes.Equal(regen, committed) {
		t.Fatal("internal/voicepolicy/policy_gen.go out of sync with policy.fari")
	}
}

func TestFrozen64SpecialistsAndMillionWordCodec(t *testing.T) {
	specs := AllSpecialists()
	if len(specs) != TotalSpecialists {
		t.Fatalf("AllSpecialists len = %d, want %d", len(specs), TotalSpecialists)
	}
	if groups := SpecialistGroups(); len(groups) != SpecialistGroupCount {
		t.Fatalf("SpecialistGroups len = %d, want %d", len(groups), SpecialistGroupCount)
	}
	if !strings.HasPrefix(VoiceBuildHash(), "sha256:") {
		t.Fatalf("unexpected VoiceBuildHash: %q", VoiceBuildHash())
	}

	vecs := []ControlVector{
		{F0Hz: 190, F0Slope: 2.0, DurationMS: 85, EnergyDB: -2.0, SpectralTilt: -6.5, Breathiness: 0.12, VibratoDepth: 0.1, JoinBlend: 0.4},
		{F0Hz: 205, F0Slope: -1.5, DurationMS: 70, EnergyDB: -1.5, SpectralTilt: -7.0, Breathiness: 0.15, VibratoDepth: 0.05, JoinBlend: 0.6},
	}
	for _, prof := range []PrecisionProfile{MillionWordFallback(), MixedWidthProfile()} {
		raw, err := EncodeControls(vecs, prof)
		if err != nil {
			t.Fatalf("EncodeControls(%s): %v", prof.Name, err)
		}
		dec, gotProf, err := DecodeControls(raw)
		if err != nil {
			t.Fatalf("DecodeControls(%s): %v", prof.Name, err)
		}
		if len(dec) != len(vecs) || gotProf.UseMillionWord != prof.UseMillionWord {
			t.Fatalf("DecodeControls(%s) mismatch: len=%d prof=%+v", prof.Name, len(dec), gotProf)
		}
	}

	phones := []PhoneUnit{
		{Symbol: "AA", Class: PhoneVowel, Voiced: true, Formants: [3]float64{730, 1090, 2440}, Bandwidths: [3]float64{90, 110, 170}, BaseDurationMS: 85},
		{Symbol: "N", Class: PhoneSonorant, Voiced: true, Formants: [3]float64{290, 1650, 2550}, Bandwidths: [3]float64{60, 120, 180}, BaseDurationMS: 70},
	}
	a1, err := SynthesizeParametric(phones, vecs, -1, 42)
	if err != nil {
		t.Fatalf("SynthesizeParametric: %v", err)
	}
	a2, err := SynthesizeParametric(phones, vecs, -1, 42)
	if err != nil {
		t.Fatalf("SynthesizeParametric repeat: %v", err)
	}
	if a1.WAVSHA256 != a2.WAVSHA256 || len(a1.PCM16) == 0 {
		t.Fatalf("SynthesizeParametric not deterministic: %s vs %s", a1.WAVSHA256, a2.WAVSHA256)
	}
}
