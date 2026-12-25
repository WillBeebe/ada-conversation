package plan

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/WillBeebe/ada-conversation/features/plan/internal/planpolicy"
)

const planPinnedCompilerDep = "github.com/WillBeebe/fari/wire v0.0.0-20261224061007-f0b860dd2fc2"

func TestFari5PlanPinnedRegeneration(t *testing.T) {
	goModRaw, err := os.ReadFile("../../go.mod")
	if err != nil {
		t.Fatalf("read ../../go.mod: %v", err)
	}
	if !strings.Contains(string(goModRaw), planPinnedCompilerDep) {
		t.Fatalf("../../go.mod missing pinned compiler requirement %q", planPinnedCompilerDep)
	}
	if planpolicy.FariEdition != "fari 5" || planpolicy.FariTarget != "go_lib" {
		t.Fatalf("unexpected Fari metadata: edition=%q target=%q", planpolicy.FariEdition, planpolicy.FariTarget)
	}
	srcRaw, err := os.ReadFile("policy.fari")
	if err != nil {
		t.Fatalf("read policy.fari: %v", err)
	}
	sum := sha256.Sum256(srcRaw)
	srcHex := hex.EncodeToString(sum[:])
	if srcHex != planpolicy.FariSourceDigest || srcHex != PolicySourceSHA256() {
		t.Fatalf("digest mismatch: disk=%s gen=%s wrapper=%s", srcHex, planpolicy.FariSourceDigest, PolicySourceSHA256())
	}
	committed, err := os.ReadFile("internal/planpolicy/policy_gen.go")
	if err != nil {
		t.Fatalf("read policy_gen.go: %v", err)
	}
	cmd := exec.Command("go", "run", "-mod=readonly", "github.com/WillBeebe/fari/wire/cmd/faric", "app", "-experimental-app", "-profile", "go", "-target", "go_lib", "-package", "planpolicy", "-o", "-", "policy.fari")
	cmd.Env = append(os.Environ(), "GOWORK=off")
	regen, err := cmd.Output()
	if err != nil {
		t.Fatalf("pinned faric regen failed: %v", err)
	}
	if !bytes.Equal(regen, committed) {
		t.Fatal("internal/planpolicy/policy_gen.go out of sync with policy.fari")
	}
}

func TestB1SyntacticSplitterAndB2PlanDAGInvalidation(t *testing.T) {
	sp := NewB1Splitter(true)
	var out []string
	for _, tok := range strings.Split("Set tempo to 120.5 beats per minute, then start on beat one.", " ") {
		out = append(out, sp.Add(tok+" ")...)
	}
	out = append(out, sp.Flush()...)
	joined := strings.Join(out, " ")
	if !strings.Contains(joined, "120.5") {
		t.Fatalf("B1 splitter mangled decimal: %v", out)
	}

	dag := NewPlanDAG(true)
	if err := dag.AddNode(Node{ID: "c1", Kind: KindConstraint, Payload: "instrument:cello", Revision: 1}); err != nil {
		t.Fatalf("AddNode c1: %v", err)
	}
	if err := dag.AddNode(Node{ID: "r1", Kind: KindRetrieval, Payload: "key:Dminor", Revision: 1}); err != nil {
		t.Fatalf("AddNode r1: %v", err)
	}
	if err := dag.AddNode(Node{ID: "cl1", Kind: KindClause, Payload: "Play the cello part.", Revision: 1}); err != nil {
		t.Fatalf("AddNode cl1: %v", err)
	}
	_ = dag.AddEdge("c1", "cl1")

	rep, err := dag.ApplyRevision([]string{"c1"}, 2)
	if err != nil {
		t.Fatalf("ApplyRevision: %v", err)
	}
	if len(rep.ReusedNonverbalIDs) == 0 || rep.ReusedNonverbalIDs[0] != "r1" {
		t.Fatalf("expected unaffected nonverbal retrieval r1 reused, got %+v", rep)
	}
	if len(rep.InvalidatedNodeIDs) < 2 {
		t.Fatalf("expected c1 and dependent speakable clause cl1 invalidated, got %+v", rep)
	}
}
