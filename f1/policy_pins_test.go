package f1

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/WillBeebe/ada-conversation/f1/internal/f1policy"
)

const f1PinnedCompilerDep = "github.com/WillBeebe/fari/wire v0.0.0-20261224061007-f0b860dd2fc2"

func TestFari5F1PinnedRegeneration(t *testing.T) {
	goModRaw, err := os.ReadFile("../go.mod")
	if err != nil {
		t.Fatalf("read ../go.mod: %v", err)
	}
	if !strings.Contains(string(goModRaw), f1PinnedCompilerDep) {
		t.Fatalf("../go.mod missing pinned compiler requirement %q", f1PinnedCompilerDep)
	}
	if f1policy.FariABI != "fari.application/1" || f1policy.FariEdition != "fari 5" || f1policy.FariTarget != "go_lib" {
		t.Fatalf("unexpected Fari metadata: abi=%q edition=%q target=%q", f1policy.FariABI, f1policy.FariEdition, f1policy.FariTarget)
	}
	srcRaw, err := os.ReadFile("policy.fari")
	if err != nil {
		t.Fatalf("read policy.fari: %v", err)
	}
	if !strings.HasPrefix(strings.TrimSpace(string(srcRaw)), "fari 5") {
		t.Fatal("policy.fari must start with 'fari 5'")
	}
	srcSum := sha256.Sum256(srcRaw)
	srcHex := hex.EncodeToString(srcSum[:])
	if srcHex != f1policy.FariSourceDigest || srcHex != PolicySourceSHA256() {
		t.Fatalf("policy.fari digest mismatch: disk=%s gen=%s wrapper=%s", srcHex, f1policy.FariSourceDigest, PolicySourceSHA256())
	}
	committed, err := os.ReadFile("internal/f1policy/policy_gen.go")
	if err != nil {
		t.Fatalf("read internal/f1policy/policy_gen.go: %v", err)
	}

	env := append(os.Environ(), "GOWORK=off")
	cmd := exec.Command("go", "run", "-mod=readonly", "github.com/WillBeebe/fari/wire/cmd/faric", "app", "-experimental-app", "-profile", "go", "-target", "go_lib", "-package", "f1policy", "-o", "-", "policy.fari")
	cmd.Env = env
	regen, err := cmd.Output()
	if err != nil {
		t.Fatalf("pinned faric deterministic regeneration failed: %v", err)
	}
	if !bytes.Equal(regen, committed) {
		t.Fatal("internal/f1policy/policy_gen.go out of sync with policy.fari (run go generate ./f1)")
	}
}
