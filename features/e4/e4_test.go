package e4

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/WillBeebe/ada-conversation/features/e3"
	"github.com/WillBeebe/ada-conversation/features/e4/internal/e4policy"
)

const e4PinnedCompilerDep = "github.com/WillBeebe/fari/wire v0.0.0-20261224061007-f0b860dd2fc2"

func TestFari5E4PinnedRegeneration(t *testing.T) {
	goModRaw, err := os.ReadFile("../../go.mod")
	if err != nil {
		t.Fatalf("read ../../go.mod: %v", err)
	}
	if !strings.Contains(string(goModRaw), e4PinnedCompilerDep) {
		t.Fatalf("../../go.mod missing pinned compiler requirement %q", e4PinnedCompilerDep)
	}
	if e4policy.FariEdition != "fari 5" || e4policy.FariTarget != "go_lib" {
		t.Fatalf("unexpected Fari metadata: edition=%q target=%q", e4policy.FariEdition, e4policy.FariTarget)
	}
	srcRaw, err := os.ReadFile("policy.fari")
	if err != nil {
		t.Fatalf("read policy.fari: %v", err)
	}
	sum := sha256.Sum256(srcRaw)
	srcHex := hex.EncodeToString(sum[:])
	if srcHex != e4policy.FariSourceDigest || srcHex != PolicySourceSHA256() {
		t.Fatalf("digest mismatch: disk=%s gen=%s wrapper=%s", srcHex, e4policy.FariSourceDigest, PolicySourceSHA256())
	}
	committed, err := os.ReadFile("internal/e4policy/policy_gen.go")
	if err != nil {
		t.Fatalf("read policy_gen.go: %v", err)
	}
	cmd := exec.Command("go", "run", "-mod=readonly", "github.com/WillBeebe/fari/wire/cmd/faric", "app", "-experimental-app", "-profile", "go", "-target", "go_lib", "-package", "e4policy", "-o", "-", "policy.fari")
	cmd.Env = append(os.Environ(), "GOWORK=off")
	regen, err := cmd.Output()
	if err != nil {
		t.Fatalf("pinned faric regen failed: %v", err)
	}
	if !bytes.Equal(regen, committed) {
		t.Fatal("internal/e4policy/policy_gen.go out of sync with policy.fari")
	}
}

func TestE4LearningPermanentlyOffAndNonReopenable(t *testing.T) {
	if _, err := NewLearningOffController("s1", true); !errors.Is(err, ErrLearningRetired) {
		t.Fatalf("NewLearningOffController(enableLearning=true) = %v, want ErrLearningRetired", err)
	}
	ctrl, err := NewLearningOffController("s1", false)
	if err != nil {
		t.Fatalf("NewLearningOffController(false): %v", err)
	}
	if ctrl.LearningEnabled() {
		t.Fatal("LearningEnabled must always be false")
	}
	if err := ctrl.SetLearningEnabled(true); !errors.Is(err, ErrLearningRetired) {
		t.Fatalf("SetLearningEnabled(true) = %v, want ErrLearningRetired", err)
	}
	for _, reqAct := range []SpecAction{ActionDefer, ActionASROnly, ActionPlan, ActionSilentRender} {
		dec := ctrl.Decide(CausalContext{
			SessionID:    "s1",
			TurnID:       "t1",
			Load:         e3.LoadIdle,
			EagerAllowed: true,
			EndpointSafe: true,
			PrivacySafe:  true,
		}, reqAct)
		if dec.LearningEnabled || dec.ExecutedAction != ActionDefer {
			t.Fatalf("Decide(%q) = %+v, want LearningEnabled=false ExecutedAction=defer", reqAct, dec)
		}
	}
	if ctrl.EvaluatedTurns() != 4 {
		t.Fatalf("EvaluatedTurns = %d, want 4", ctrl.EvaluatedTurns())
	}
}
