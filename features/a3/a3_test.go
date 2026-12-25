package a3

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/WillBeebe/ada-conversation/features/a3/internal/a3policy"
	"github.com/WillBeebe/ada-conversation/features/listen"
)

const a3PinnedCompilerDep = "github.com/WillBeebe/fari/wire v0.0.0-20261224061007-f0b860dd2fc2"

func TestFari5A3PinnedRegeneration(t *testing.T) {
	goModRaw, err := os.ReadFile("../../go.mod")
	if err != nil {
		t.Fatalf("read ../../go.mod: %v", err)
	}
	if !strings.Contains(string(goModRaw), a3PinnedCompilerDep) {
		t.Fatalf("../../go.mod missing pinned compiler requirement %q", a3PinnedCompilerDep)
	}
	if a3policy.FariEdition != "fari 5" || a3policy.FariTarget != "go_lib" {
		t.Fatalf("unexpected Fari metadata: edition=%q target=%q", a3policy.FariEdition, a3policy.FariTarget)
	}
	srcRaw, err := os.ReadFile("policy.fari")
	if err != nil {
		t.Fatalf("read policy.fari: %v", err)
	}
	sum := sha256.Sum256(srcRaw)
	srcHex := hex.EncodeToString(sum[:])
	if srcHex != a3policy.FariSourceDigest || srcHex != PolicySourceSHA256() {
		t.Fatalf("digest mismatch: disk=%s gen=%s wrapper=%s", srcHex, a3policy.FariSourceDigest, PolicySourceSHA256())
	}
	committed, err := os.ReadFile("internal/a3policy/policy_gen.go")
	if err != nil {
		t.Fatalf("read policy_gen.go: %v", err)
	}
	cmd := exec.Command("go", "run", "-mod=readonly", "github.com/WillBeebe/fari/wire/cmd/faric", "app", "-experimental-app", "-profile", "go", "-target", "go_lib", "-package", "a3policy", "-o", "-", "policy.fari")
	cmd.Env = append(os.Environ(), "GOWORK=off")
	regen, err := cmd.Output()
	if err != nil {
		t.Fatalf("pinned faric regen failed: %v", err)
	}
	if !bytes.Equal(regen, committed) {
		t.Fatal("internal/a3policy/policy_gen.go out of sync with policy.fari")
	}
}

func TestA3Fixed560FallbackAndDeferredRetestGuard(t *testing.T) {
	if _, err := NewEndpointController(true); !errors.Is(err, ErrAdaptiveRetestDeferred) {
		t.Fatalf("NewEndpointController(true) = %v, want ErrAdaptiveRetestDeferred", err)
	}
	ctrl, err := NewEndpointController(false)
	if err != nil {
		t.Fatalf("NewEndpointController(false) failed: %v", err)
	}
	if ctrl.Enabled() || ctrl.ShadowMode() {
		t.Fatal("Fixed560Fallback must report Enabled=false and ShadowMode=false")
	}
	for _, transportReady := range []bool{false, true} {
		for _, incomplete := range []bool{false, true} {
			dec := ctrl.Decide(listen.PauseObservation{
				ElapsedMS:        300,
				IncompleteClause: incomplete,
			}, transportReady)
			if dec.ReleaseGateMS != FixedEndpointGateMS {
				t.Fatalf("Decide(transport=%v,inc=%v) gate=%d, want %d", transportReady, incomplete, dec.ReleaseGateMS, FixedEndpointGateMS)
			}
			if dec.EarlyReleased || !dec.Abstained {
				t.Fatalf("Decide(transport=%v,inc=%v) unexpected flags: %+v", transportReady, incomplete, dec)
			}
		}
	}
}
