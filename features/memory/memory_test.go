package memory

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/WillBeebe/ada-conversation/features/memory/internal/mempolicy"
)

const memoryPinnedCompilerDep = "github.com/WillBeebe/fari/wire v0.0.0-20261224061007-f0b860dd2fc2"

func TestFari5MemoryPinnedRegeneration(t *testing.T) {
	goModRaw, err := os.ReadFile("../../go.mod")
	if err != nil {
		t.Fatalf("read ../../go.mod: %v", err)
	}
	if !strings.Contains(string(goModRaw), memoryPinnedCompilerDep) {
		t.Fatalf("../../go.mod missing pinned compiler requirement %q", memoryPinnedCompilerDep)
	}
	if mempolicy.FariEdition != "fari 5" || mempolicy.FariTarget != "go_lib" {
		t.Fatalf("unexpected Fari metadata: edition=%q target=%q", mempolicy.FariEdition, mempolicy.FariTarget)
	}
	srcRaw, err := os.ReadFile("policy.fari")
	if err != nil {
		t.Fatalf("read policy.fari: %v", err)
	}
	sum := sha256.Sum256(srcRaw)
	srcHex := hex.EncodeToString(sum[:])
	if srcHex != mempolicy.FariSourceDigest || srcHex != PolicySHA256() {
		t.Fatalf("digest mismatch: disk=%s gen=%s wrapper=%s", srcHex, mempolicy.FariSourceDigest, PolicySHA256())
	}
	committed, err := os.ReadFile("internal/mempolicy/policy_gen.go")
	if err != nil {
		t.Fatalf("read policy_gen.go: %v", err)
	}
	cmd := exec.Command("go", "run", "-mod=readonly", "github.com/WillBeebe/fari/wire/cmd/faric", "app", "-experimental-app", "-profile", "go", "-target", "go_lib", "-package", "mempolicy", "-o", "-", "policy.fari")
	cmd.Env = append(os.Environ(), "GOWORK=off")
	regen, err := cmd.Output()
	if err != nil {
		t.Fatalf("pinned faric regen failed: %v", err)
	}
	if !bytes.Equal(regen, committed) {
		t.Fatal("internal/mempolicy/policy_gen.go out of sync with policy.fari")
	}
}

func TestC1IntentMatcherAndC2FactIndexGuards(t *testing.T) {
	m := NewIntentMatcher("s-mem", DefaultMatcherConfig())
	m.RecordAsked("t1", "What instrument would you like to play?")
	ev := m.Evaluate("Which instrument do you want to play?")
	if ev.Action != ActionBlock {
		t.Fatalf("expected repeated question ActionBlock, got %+v", ev)
	}
	// Quotations must never be silently blocked.
	quoteEv := m.Evaluate(`He asked "which instrument do you want to play?"`)
	if quoteEv.Action != ActionAllow {
		t.Fatalf("quotation must be allowed, got %+v", quoteEv)
	}

	idx := NewFactIndex("u1", "s-mem")
	// Draft mutations are forbidden.
	if err := idx.StageTurnFact("s-mem", idx.Epoch(), "t1", FactWriteRequest{
		QuestionKey: "instrument", Value: "cello", SourceTurn: 1, IsDraft: true,
	}); !errors.Is(err, ErrDraftMutationForbidden) {
		t.Fatalf("draft fact write err = %v, want ErrDraftMutationForbidden", err)
	}
	// Hypothetical updates must NEVER commit into the FactIndex on AckTurn.
	if err := idx.StageTurnFact("s-mem", idx.Epoch(), "t2", FactWriteRequest{
		QuestionKey: "instrument", Value: "cello", SourceTurn: 2, IsHypothetical: true,
	}); err != nil {
		t.Fatalf("StageTurnFact hypothetical: %v", err)
	}
	if n, err := idx.AckTurn("s-mem", idx.Epoch(), "t2", false); err != nil || n != 0 {
		t.Fatalf("AckTurn hypothetical = (%d, %v), want (0, nil)", n, err)
	}
	if _, ok := idx.Recall("instrument"); ok {
		t.Fatal("hypothetical fact must not commit into FactIndex")
	}
	// Normal staged fact commits ONLY after AckTurn.
	if err := idx.StageTurnFact("s-mem", idx.Epoch(), "t3", FactWriteRequest{
		QuestionKey: "instrument", Topic: "music", Value: "piano", SourceTurn: 3, Status: FactActive,
	}); err != nil {
		t.Fatalf("StageTurnFact: %v", err)
	}
	if _, ok := idx.Recall("instrument"); ok {
		t.Fatal("fact must not be recalled before AckTurn")
	}
	if n, err := idx.AckTurn("s-mem", idx.Epoch(), "t3", false); err != nil || n != 1 {
		t.Fatalf("AckTurn = (%d, %v), want (1, nil)", n, err)
	}
	rec, ok := idx.Recall("instrument")
	if !ok || rec.Value != "piano" {
		t.Fatalf("Recall = (%+v, %v), want piano", rec, ok)
	}
}
