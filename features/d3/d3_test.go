package d3

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/WillBeebe/ada-conversation/features/d3/internal/d3policy"
	"github.com/WillBeebe/ada-conversation/features/plan"
)

const d3PinnedCompilerDep = "github.com/WillBeebe/fari/wire v0.0.0-20261224061007-f0b860dd2fc2"

func TestFari5D3PinnedRegeneration(t *testing.T) {
	goModRaw, err := os.ReadFile("../../go.mod")
	if err != nil {
		t.Fatalf("read ../../go.mod: %v", err)
	}
	if !strings.Contains(string(goModRaw), d3PinnedCompilerDep) {
		t.Fatalf("../../go.mod missing pinned compiler requirement %q", d3PinnedCompilerDep)
	}
	if d3policy.FariEdition != "fari 5" || d3policy.FariTarget != "go_lib" {
		t.Fatalf("unexpected Fari metadata: edition=%q target=%q", d3policy.FariEdition, d3policy.FariTarget)
	}
	srcRaw, err := os.ReadFile("policy.fari")
	if err != nil {
		t.Fatalf("read policy.fari: %v", err)
	}
	sum := sha256.Sum256(srcRaw)
	srcHex := hex.EncodeToString(sum[:])
	if srcHex != d3policy.FariSourceDigest || srcHex != PolicySourceSHA256() {
		t.Fatalf("digest mismatch: disk=%s gen=%s wrapper=%s", srcHex, d3policy.FariSourceDigest, PolicySourceSHA256())
	}
	committed, err := os.ReadFile("internal/d3policy/policy_gen.go")
	if err != nil {
		t.Fatalf("read policy_gen.go: %v", err)
	}
	cmd := exec.Command("go", "run", "-mod=readonly", "github.com/WillBeebe/fari/wire/cmd/faric", "app", "-experimental-app", "-profile", "go", "-target", "go_lib", "-package", "d3policy", "-o", "-", "policy.fari")
	cmd.Env = append(os.Environ(), "GOWORK=off")
	regen, err := cmd.Output()
	if err != nil {
		t.Fatalf("pinned faric regen failed: %v", err)
	}
	if !bytes.Equal(regen, committed) {
		t.Fatal("internal/d3policy/policy_gen.go out of sync with policy.fari")
	}
}

func TestD3IsolatedPromotionAndMismatchZeroLeak(t *testing.T) {
	ctrl := NewSilentRenderController(ControllerConfig{Enabled: true})
	defer ctrl.Close()

	baseHashBefore := ctrl.Predictor().StateHash()
	dag := plan.NewPlanDAG(true)
	_ = dag.AddNode(plan.Node{ID: "c1", Kind: plan.KindConstraint, Payload: "instrument:cello", Revision: 1})
	_ = dag.AddNode(plan.Node{ID: "cl1", Kind: plan.KindClause, Payload: "Play the cello softly.", Revision: 1})
	_ = dag.AddEdge("c1", "cl1")

	ctrl.BeginTurn("t1", "s1", 1, true)
	rec, err := ctrl.SubmitFromDAG("t1", dag, 1, 0)
	if err != nil || !rec.Admitted {
		t.Fatalf("SubmitFromDAG = (%+v, %v), want admitted", rec, err)
	}
	// Speculative worker MUST NOT have mutated RealPredictor prior to finalization!
	if ctrl.Predictor().StateHash() != baseHashBefore || ctrl.Predictor().MutationCount() != 0 {
		t.Fatal("speculative worker leaked mutation to RealPredictor before FinalizeAndSpeak")
	}

	// Late phrase change must discard silent buffer and synthesize fresh final audio.
	out, err := ctrl.FinalizeAndSpeak(FinalizeRequest{
		TurnID:        "t1",
		FinalPhrase:   "Play the piano softly instead.",
		ContextDigest: dag.ConstraintDigest(),
		Revision:      2,
		TurnIndex:     0,
	})
	if err != nil {
		t.Fatalf("FinalizeAndSpeak mismatch: %v", err)
	}
	if out.Promoted {
		t.Fatal("mismatched phrase/revision must NOT promote silent buffer")
	}
	aud := ctrl.Audits()
	if aud.UnauthorizedAudioCount != 0 || aud.UnauthorizedTextCount != 0 || aud.LeakedPredictorUpdates != 0 {
		t.Fatalf("D3 audit failure: %+v", aud)
	}
}
