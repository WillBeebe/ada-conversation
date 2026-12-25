package listen

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"math"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/WillBeebe/ada-conversation/capture"
	"github.com/WillBeebe/ada-conversation/features/listen/internal/listenpolicy"
)

const listenPinnedCompilerDep = "github.com/WillBeebe/fari/wire v0.0.0-20261224061007-f0b860dd2fc2"

func TestFari5ListenPinnedRegeneration(t *testing.T) {
	goModRaw, err := os.ReadFile("../../go.mod")
	if err != nil {
		t.Fatalf("read ../../go.mod: %v", err)
	}
	if !strings.Contains(string(goModRaw), listenPinnedCompilerDep) {
		t.Fatalf("../../go.mod missing pinned compiler requirement %q", listenPinnedCompilerDep)
	}
	if listenpolicy.FariEdition != "fari 5" || listenpolicy.FariTarget != "go_lib" {
		t.Fatalf("unexpected Fari metadata: edition=%q target=%q", listenpolicy.FariEdition, listenpolicy.FariTarget)
	}
	srcRaw, err := os.ReadFile("policy.fari")
	if err != nil {
		t.Fatalf("read policy.fari: %v", err)
	}
	sum := sha256.Sum256(srcRaw)
	srcHex := hex.EncodeToString(sum[:])
	if srcHex != listenpolicy.FariSourceDigest || srcHex != PolicySourceSHA256() {
		t.Fatalf("digest mismatch: disk=%s gen=%s wrapper=%s", srcHex, listenpolicy.FariSourceDigest, PolicySourceSHA256())
	}
	committed, err := os.ReadFile("internal/listenpolicy/policy_gen.go")
	if err != nil {
		t.Fatalf("read policy_gen.go: %v", err)
	}
	cmd := exec.Command("go", "run", "-mod=readonly", "github.com/WillBeebe/fari/wire/cmd/faric", "app", "-experimental-app", "-profile", "go", "-target", "go_lib", "-package", "listenpolicy", "-o", "-", "policy.fari")
	cmd.Env = append(os.Environ(), "GOWORK=off")
	regen, err := cmd.Output()
	if err != nil {
		t.Fatalf("pinned faric regen failed: %v", err)
	}
	if !bytes.Equal(regen, committed) {
		t.Fatal("internal/listenpolicy/policy_gen.go out of sync with policy.fari")
	}
}

func TestA1AdaptiveDetectorAndA2PausePredictor(t *testing.T) {
	baseCfg := capture.Config{
		SampleRate:        16000,
		Arm:               capture.ArmS0,
		Enabled:           true,
		Consented:         true,
		SourceMic:         true,
		PrivateRoute:      true,
		BackendCompatible: true,
	}
	det, err := NewAdaptiveTwoThresholdDetector(AdaptiveConfig{
		Base:    baseCfg,
		Enabled: true,
		Params:  DefaultAdaptiveParams(),
	})
	if err != nil {
		t.Fatalf("NewAdaptiveTwoThresholdDetector: %v", err)
	}
	if !det.Enabled() {
		t.Fatal("expected A1 detector Enabled() == true")
	}
	// Feed a short quiet-speech burst followed by 600 ms silence.
	frame := make([]float32, 320)
	for i := range frame {
		frame[i] = float32(0.08 * math.Sin(2*math.Pi*440*float64(i)/16000))
	}
	for i := 0; i < 8; i++ {
		if _, err := det.ProcessChunk(frame); err != nil {
			t.Fatalf("ProcessChunk speech %d: %v", i, err)
		}
	}
	silence := make([]float32, 320)
	var sawFinal bool
	for i := 0; i < 35; i++ {
		evs, err := det.ProcessChunk(silence)
		if err != nil {
			t.Fatalf("ProcessChunk silence %d: %v", i, err)
		}
		for _, ev := range evs {
			if ev.Kind == capture.EventFinal {
				sawFinal = true
			}
		}
	}
	if !sawFinal {
		t.Fatal("expected A1 detector to emit EventFinal after 560 ms silence")
	}

	// A2 predictor online training + freeze + fallback abstention.
	pred := NewAcousticsPlusTranscriptPredictor()
	obsCont := PauseObservation{ElapsedMS: 300, IncompleteClause: true, TrailingConjunction: true, PitchContourDelta: 2.0, FadingVowelSlope: 0.5}
	obsStop := PauseObservation{ElapsedMS: 300, IncompleteClause: false, SyntacticComplete: true, PitchContourDelta: -2.5, FadingVowelSlope: -6.0}
	for i := 0; i < 10; i++ {
		if err := pred.TrainOnline(obsCont, true); err != nil {
			t.Fatalf("TrainOnline cont: %v", err)
		}
		if err := pred.TrainOnline(obsStop, false); err != nil {
			t.Fatalf("TrainOnline stop: %v", err)
		}
	}
	pred.Freeze()
	if !pred.Frozen() {
		t.Fatal("expected predictor Frozen() == true")
	}
	if err := pred.TrainOnline(obsCont, true); err == nil {
		t.Fatal("frozen predictor must reject further TrainOnline calls")
	}
	pCont := pred.Predict(obsCont)
	pStop := pred.Predict(obsStop)
	if pCont.ContinuationProb <= pStop.ContinuationProb {
		t.Fatalf("expected continuation prob (%f) > stop prob (%f)", pCont.ContinuationProb, pStop.ContinuationProb)
	}
}
