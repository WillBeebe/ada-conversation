package b3

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/WillBeebe/ada-conversation/features/b3/internal/b3policy"
	"github.com/WillBeebe/ada-conversation/features/listen"
)

const b3PinnedCompilerDep = "github.com/WillBeebe/fari/wire v0.0.0-20261224061007-f0b860dd2fc2"

func TestFari5B3PinnedRegeneration(t *testing.T) {
	goModRaw, err := os.ReadFile("../../go.mod")
	if err != nil {
		t.Fatalf("read ../../go.mod: %v", err)
	}
	if !strings.Contains(string(goModRaw), b3PinnedCompilerDep) {
		t.Fatalf("../../go.mod missing pinned compiler requirement %q", b3PinnedCompilerDep)
	}
	if b3policy.FariEdition != "fari 5" || b3policy.FariTarget != "go_lib" {
		t.Fatalf("unexpected Fari metadata: edition=%q target=%q", b3policy.FariEdition, b3policy.FariTarget)
	}
	srcRaw, err := os.ReadFile("policy.fari")
	if err != nil {
		t.Fatalf("read policy.fari: %v", err)
	}
	sum := sha256.Sum256(srcRaw)
	srcHex := hex.EncodeToString(sum[:])
	if srcHex != b3policy.FariSourceDigest || srcHex != PolicySourceSHA256() {
		t.Fatalf("digest mismatch: disk=%s gen=%s wrapper=%s", srcHex, b3policy.FariSourceDigest, PolicySourceSHA256())
	}
	committed, err := os.ReadFile("internal/b3policy/policy_gen.go")
	if err != nil {
		t.Fatalf("read policy_gen.go: %v", err)
	}
	cmd := exec.Command("go", "run", "-mod=readonly", "github.com/WillBeebe/fari/wire/cmd/faric", "app", "-experimental-app", "-profile", "go", "-target", "go_lib", "-package", "b3policy", "-o", "-", "policy.fari")
	cmd.Env = append(os.Environ(), "GOWORK=off")
	regen, err := cmd.Output()
	if err != nil {
		t.Fatalf("pinned faric regen failed: %v", err)
	}
	if !bytes.Equal(regen, committed) {
		t.Fatal("internal/b3policy/policy_gen.go out of sync with policy.fari")
	}
}

func TestB3HypothesisPlannerAndSingleSlotGuard(t *testing.T) {
	guard := NewInferenceSlotGuard()
	if err := guard.Acquire(); err != nil {
		t.Fatalf("first Acquire failed: %v", err)
	}
	if err := guard.Acquire(); err == nil {
		t.Fatal("second concurrent Acquire must fail (strict 1-slot cap)")
	}
	guard.Release()
	if guard.PeakConcurrent() != 1 {
		t.Fatalf("PeakConcurrent = %d, want 1", guard.PeakConcurrent())
	}

	pred := listen.NewAcousticsPlusTranscriptPredictor()
	obs := listen.PauseObservation{ElapsedMS: 300, IncompleteClause: true, TrailingConjunction: true, PitchContourDelta: 2.0}
	for i := 0; i < 6; i++ {
		if err := pred.TrainOnline(obs, true); err != nil {
			t.Fatalf("TrainOnline: %v", err)
		}
	}
	pred.Freeze()
	planner := NewBoundedHypothesisPlanner(pred, true)
	strat, _ := planner.SelectStrategy(obs, false, true)
	if strat != StrategyDualSketch {
		t.Fatalf("SelectStrategy(lateNegation=true) = %q, want DualSketch", strat)
	}

	fb := SingleJobFallback()
	if fbStrat, _ := fb.SelectStrategy(obs, false, true); fbStrat != StrategyDefer {
		t.Fatalf("SingleJobFallback SelectStrategy = %q, want Defer", fbStrat)
	}
}
