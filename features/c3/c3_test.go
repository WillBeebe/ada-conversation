package c3

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/WillBeebe/ada-conversation/features/c3/internal/c3policy"
	"github.com/WillBeebe/ada-conversation/features/memory"
)

const c3PinnedCompilerDep = "github.com/WillBeebe/fari/wire v0.0.0-20261224061007-f0b860dd2fc2"

func TestFari5C3PinnedRegeneration(t *testing.T) {
	goModRaw, err := os.ReadFile("../../go.mod")
	if err != nil {
		t.Fatalf("read ../../go.mod: %v", err)
	}
	if !strings.Contains(string(goModRaw), c3PinnedCompilerDep) {
		t.Fatalf("../../go.mod missing pinned compiler requirement %q", c3PinnedCompilerDep)
	}
	if c3policy.FariEdition != "fari 5" || c3policy.FariTarget != "go_lib" {
		t.Fatalf("unexpected Fari metadata: edition=%q target=%q", c3policy.FariEdition, c3policy.FariTarget)
	}
	srcRaw, err := os.ReadFile("policy.fari")
	if err != nil {
		t.Fatalf("read policy.fari: %v", err)
	}
	sum := sha256.Sum256(srcRaw)
	srcHex := hex.EncodeToString(sum[:])
	if srcHex != c3policy.FariSourceDigest || srcHex != PolicySHA256() {
		t.Fatalf("digest mismatch: disk=%s gen=%s wrapper=%s", srcHex, c3policy.FariSourceDigest, PolicySHA256())
	}
	committed, err := os.ReadFile("internal/c3policy/policy_gen.go")
	if err != nil {
		t.Fatalf("read policy_gen.go: %v", err)
	}
	cmd := exec.Command("go", "run", "-mod=readonly", "github.com/WillBeebe/fari/wire/cmd/faric", "app", "-experimental-app", "-profile", "go", "-target", "go_lib", "-package", "c3policy", "-o", "-", "policy.fari")
	cmd.Env = append(os.Environ(), "GOWORK=off")
	regen, err := cmd.Output()
	if err != nil {
		t.Fatalf("pinned faric regen failed: %v", err)
	}
	if !bytes.Equal(regen, committed) {
		t.Fatal("internal/c3policy/policy_gen.go out of sync with policy.fari")
	}
}

func TestC3BudgetedSelectorAndSessionEpochIsolation(t *testing.T) {
	facts := memory.NewFactIndex("u1", "s1")
	_ = facts.StageTurnFact("s1", 1, "t1", memory.FactWriteRequest{
		QuestionKey: "instrument", Topic: "music", Value: "piano", SourceTurn: 1, Status: memory.FactActive,
	})
	_, _ = facts.AckTurn("s1", 1, "t1", false)

	sel := NewSelectorBudgeted(Budget128)
	pkt, err := sel.Select(SelectionRequest{
		SessionID:        "s1",
		Epoch:            1,
		CurrentTurnIndex: 3,
		Query:            "What instrument are we using?",
		Facts:            facts,
		History: []ContextTurn{
			{TurnID: "t1", TurnIndex: 1, SessionID: "s1", Epoch: 1, UserText: "Use piano.", AdaText: "Noted piano.", Acknowledged: true},
			{TurnID: "t-other", TurnIndex: 2, SessionID: "s-other", Epoch: 1, UserText: "SECRET CROSS SESSION", AdaText: "LEAK", Acknowledged: true},
			{TurnID: "t-unack", TurnIndex: 2, SessionID: "s1", Epoch: 1, UserText: "UNACKED DRAFT", AdaText: "NO", Acknowledged: false},
		},
	})
	if err != nil {
		t.Fatalf("Select failed: %v", err)
	}
	if pkt.Tokens > Budget128 {
		t.Fatalf("packet tokens %d exceeded budget %d", pkt.Tokens, Budget128)
	}
	if strings.Contains(pkt.Text, "SECRET CROSS SESSION") || strings.Contains(pkt.Text, "UNACKED DRAFT") {
		t.Fatalf("session or ack isolation breached: %s", pkt.Text)
	}
}
