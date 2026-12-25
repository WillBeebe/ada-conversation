package e3

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/WillBeebe/ada-conversation/features/e3/internal/e3policy"
)

const e3PinnedCompilerDep = "github.com/WillBeebe/fari/wire v0.0.0-20261224061007-f0b860dd2fc2"

func TestFari5E3PinnedRegeneration(t *testing.T) {
	goModRaw, err := os.ReadFile("../../go.mod")
	if err != nil {
		t.Fatalf("read ../../go.mod: %v", err)
	}
	if !strings.Contains(string(goModRaw), e3PinnedCompilerDep) {
		t.Fatalf("../../go.mod missing pinned compiler requirement %q", e3PinnedCompilerDep)
	}
	if e3policy.FariEdition != "fari 5" || e3policy.FariTarget != "go_lib" {
		t.Fatalf("unexpected Fari metadata: edition=%q target=%q", e3policy.FariEdition, e3policy.FariTarget)
	}
	srcRaw, err := os.ReadFile("policy.fari")
	if err != nil {
		t.Fatalf("read policy.fari: %v", err)
	}
	sum := sha256.Sum256(srcRaw)
	srcHex := hex.EncodeToString(sum[:])
	if srcHex != e3policy.FariSourceDigest || srcHex != PolicySourceSHA256() {
		t.Fatalf("digest mismatch: disk=%s gen=%s wrapper=%s", srcHex, e3policy.FariSourceDigest, PolicySourceSHA256())
	}
	committed, err := os.ReadFile("internal/e3policy/policy_gen.go")
	if err != nil {
		t.Fatalf("read policy_gen.go: %v", err)
	}
	cmd := exec.Command("go", "run", "-mod=readonly", "github.com/WillBeebe/fari/wire/cmd/faric", "app", "-experimental-app", "-profile", "go", "-target", "go_lib", "-package", "e3policy", "-o", "-", "policy.fari")
	cmd.Env = append(os.Environ(), "GOWORK=off")
	regen, err := cmd.Output()
	if err != nil {
		t.Fatalf("pinned faric regen failed: %v", err)
	}
	if !bytes.Equal(regen, committed) {
		t.Fatal("internal/e3policy/policy_gen.go out of sync with policy.fari")
	}
}

func TestE3BrowserSchedulerPriorityAndLoadShedding(t *testing.T) {
	sched := NewBrowserScheduler(ModeBoundedPriority, Worklet48kProfile(), DefaultLaneCaps())
	sched.SetLoad(LoadCPULoad)
	if sched.EagerAllowed() {
		t.Fatal("eager renders must be disabled under LoadCPULoad")
	}
	if ok, _ := sched.Submit(WorkItem{ID: "eager-1", Lane: LaneAudioRender, IsEagerRender: true, WorkMS: 2.0}); ok {
		t.Fatal("eager render item must be rejected under LoadCPULoad")
	}
	if ok, reason := sched.Submit(WorkItem{ID: "cap-1", Lane: LaneCapture, WorkMS: 0.5}); !ok {
		t.Fatalf("capture frame must be admitted under load: %s", reason)
	}
	item, _, ok := sched.Step(10.0, 2.0)
	if !ok || item == nil || item.Lane != LaneCapture {
		t.Fatalf("Step must prioritize capture lane, got (%+v, %v)", item, ok)
	}
}
