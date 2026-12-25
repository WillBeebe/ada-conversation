package runtime

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"math"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/WillBeebe/ada-conversation/features/runtime/internal/rtpolicy"
)

const runtimePinnedCompilerDep = "github.com/WillBeebe/fari/wire v0.0.0-20261224061007-f0b860dd2fc2"

func TestFari5RuntimePinnedRegeneration(t *testing.T) {
	goModRaw, err := os.ReadFile("../../go.mod")
	if err != nil {
		t.Fatalf("read ../../go.mod: %v", err)
	}
	if !strings.Contains(string(goModRaw), runtimePinnedCompilerDep) {
		t.Fatalf("../../go.mod missing pinned compiler requirement %q", runtimePinnedCompilerDep)
	}
	if rtpolicy.FariEdition != "fari 5" || rtpolicy.FariTarget != "go_lib" {
		t.Fatalf("unexpected Fari metadata: edition=%q target=%q", rtpolicy.FariEdition, rtpolicy.FariTarget)
	}
	srcRaw, err := os.ReadFile("policy.fari")
	if err != nil {
		t.Fatalf("read policy.fari: %v", err)
	}
	sum := sha256.Sum256(srcRaw)
	srcHex := hex.EncodeToString(sum[:])
	if srcHex != rtpolicy.FariSourceDigest || srcHex != PolicySourceSHA256() {
		t.Fatalf("digest mismatch: disk=%s gen=%s wrapper=%s", srcHex, rtpolicy.FariSourceDigest, PolicySourceSHA256())
	}
	committed, err := os.ReadFile("internal/rtpolicy/policy_gen.go")
	if err != nil {
		t.Fatalf("read policy_gen.go: %v", err)
	}
	cmd := exec.Command("go", "run", "-mod=readonly", "github.com/WillBeebe/fari/wire/cmd/faric", "app", "-experimental-app", "-profile", "go", "-target", "go_lib", "-package", "rtpolicy", "-o", "-", "policy.fari")
	cmd.Env = append(os.Environ(), "GOWORK=off")
	regen, err := cmd.Output()
	if err != nil {
		t.Fatalf("pinned faric regen failed: %v", err)
	}
	if !bytes.Equal(regen, committed) {
		t.Fatal("internal/rtpolicy/policy_gen.go out of sync with policy.fari")
	}
}

func TestE1AdmissionGateAndE2ExactWAVParity(t *testing.T) {
	gate := NewE1AdmissionGate(PolicyBoundedFinalPriority, DefaultStageBackpressureLimits())
	okDec := gate.EvaluatePreview(AdmissionSnapshot{SpecEnabled: true, QueueDepth: 0, QueueLimit: 1})
	if !okDec.Admitted {
		t.Fatalf("expected admitted preview, got %+v", okDec)
	}
	gate.SetFinalWaiting(true)
	skipDec := gate.EvaluatePreview(AdmissionSnapshot{SpecEnabled: true, QueueDepth: 0, QueueLimit: 1})
	if skipDec.Admitted || !skipDec.Skipped {
		t.Fatalf("final_waiting must skip preview, got %+v", skipDec)
	}

	// E2 prefix/tail audio transport must reconstruct canonical WAV byte-for-byte.
	srcRate := 48000
	prefix := make([]float32, srcRate/2)
	full := make([]float32, srcRate)
	for i := range full {
		s := float32(0.2 * math.Sin(2*math.Pi*330*float64(i)/float64(srcRate)))
		full[i] = s
		if i < len(prefix) {
			prefix[i] = s
		}
	}
	tr := NewAudioTransport(ModeVerifiedPrefixTail)
	res, err := tr.Transfer(AudioTransferRequest{
		SessionID:      "s-e2",
		TurnID:         "t-e2",
		Revision:       1,
		SrcSampleRate:  srcRate,
		PreviewSamples: prefix,
		FinalSamples:   full,
		Network:        DefaultE2NetworkProfiles()[0],
		Faults:         NoFaults(),
	})
	if err != nil {
		t.Fatalf("E2 Transfer: %v", err)
	}
	if !res.Metrics.ByteForByteVerified || res.Metrics.UndetectedDiff {
		t.Fatalf("E2 WAV byte-for-byte parity failed: %+v", res.Metrics)
	}
}
