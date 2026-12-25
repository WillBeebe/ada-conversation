package capture

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/WillBeebe/ada-conversation/capture/internal/capolicy"
)

const capturePinnedCompilerDep = "github.com/WillBeebe/fari/wire v0.0.0-20261224061007-f0b860dd2fc2"

func TestFari5CapturePinnedRegeneration(t *testing.T) {
	goModRaw, err := os.ReadFile("../go.mod")
	if err != nil {
		t.Fatalf("read ../go.mod: %v", err)
	}
	if !strings.Contains(string(goModRaw), capturePinnedCompilerDep) {
		t.Fatalf("../go.mod missing pinned compiler requirement %q", capturePinnedCompilerDep)
	}
	if capolicy.FariABI != "fari.application/1" || capolicy.FariEdition != "fari 5" || capolicy.FariTarget != "go_lib" {
		t.Fatalf("unexpected Fari metadata: abi=%q edition=%q target=%q", capolicy.FariABI, capolicy.FariEdition, capolicy.FariTarget)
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
	if srcHex != capolicy.FariSourceDigest || srcHex != PolicySourceSHA256() {
		t.Fatalf("policy.fari digest mismatch: disk=%s gen=%s wrapper=%s", srcHex, capolicy.FariSourceDigest, PolicySourceSHA256())
	}
	committed, err := os.ReadFile("internal/capolicy/policy_gen.go")
	if err != nil {
		t.Fatalf("read internal/capolicy/policy_gen.go: %v", err)
	}

	env := append(os.Environ(), "GOWORK=off")
	cmd := exec.Command("go", "run", "-mod=readonly", "github.com/WillBeebe/fari/wire/cmd/faric", "app", "-experimental-app", "-profile", "go", "-target", "go_lib", "-package", "capolicy", "-o", "-", "policy.fari")
	cmd.Env = env
	regen, err := cmd.Output()
	if err != nil {
		t.Fatalf("pinned faric deterministic regeneration failed: %v", err)
	}
	if !bytes.Equal(regen, committed) {
		t.Fatal("internal/capolicy/policy_gen.go out of sync with policy.fari (run go generate ./capture)")
	}
}
