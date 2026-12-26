package capture_test

import (
	"math"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/WillBeebe/ada-conversation/capture"
)

func TestContractReplay_SilenceAndSubThresholdEmitZeroEvents(t *testing.T) {
	rates := []int{16000, 44100, 48000}
	modes := []struct {
		mode  capture.CaptureMode
		chunk int
	}{
		{capture.CaptureModeWorklet, 128},
		{capture.CaptureModeScriptProcessor, 2048},
	}

	for _, sr := range rates {
		for _, m := range modes {
			for _, arm := range capture.AllArms {
				det, err := capture.NewDetector(capture.Config{
					SampleRate:        sr,
					Arm:               arm,
					Mode:              m.mode,
					Enabled:           arm != capture.ArmS0,
					Consented:         true,
					SourceMic:         true,
					PrivateRoute:      true,
					BackendCompatible: true,
				})
				if err != nil {
					t.Fatalf("NewDetector(sr=%d arm=%s mode=%s): %v", sr, arm, m.mode, err)
				}

				// 1.2s of pure digital zeros + 1.2s of low sub-threshold ambient hum (RMS < 0.015).
				totalSamples := (sr * 2400) / 1000
				pcm := make([]float32, totalSamples)
				half := totalSamples / 2
				for i := half; i < totalSamples; i++ {
					pcm[i] = float32(0.002 * math.Sin(2*math.Pi*120*float64(i)/float64(sr)))
				}

				var allEvents []capture.Event
				for off := 0; off < len(pcm); off += m.chunk {
					end := min(off+m.chunk, len(pcm))
					evs, err := det.ProcessChunk(pcm[off:end])
					if err != nil {
						t.Fatalf("ProcessChunk(sr=%d arm=%s): %v", sr, arm, err)
					}
					allEvents = append(allEvents, evs...)
				}
				if len(allEvents) != 0 {
					t.Fatalf("silence/ambient emitted %d events for sr=%d arm=%s mode=%s: %+v", len(allEvents), sr, arm, m.mode, allEvents)
				}
				st := det.State()
				if st.SpeechActive || st.Finalized || st.VoicedFrames != 0 || st.PreviewAttempts != 0 {
					t.Fatalf("unexpected detector state after silence: %+v", st)
				}
			}
		}
	}
}

func TestContractReplay_RevisionAndDoublePauseDeterministic(t *testing.T) {
	// Clause 1 (400ms) -> 380ms pause (triggers P300 rev 0 preview) -> Clause 2 (400ms, revokes rev 0 -> rev 1) -> 600ms endpoint.
	pcm := capture.SynthesizeUtterance(48000, [][2]int{{400, 440}, {400, 660}}, []int{380, 600}, 0.25)

	runOnce := func() []capture.Event {
		det, err := capture.NewDetector(capture.Config{
			SampleRate:        48000,
			Arm:               capture.ArmP300,
			Mode:              capture.CaptureModeWorklet,
			Enabled:           true,
			Consented:         true,
			SourceMic:         true,
			PrivateRoute:      true,
			BackendCompatible: true,
		})
		if err != nil {
			t.Fatalf("NewDetector: %v", err)
		}
		var out []capture.Event
		for off := 0; off < len(pcm); off += 128 {
			end := min(off+128, len(pcm))
			evs, err := det.ProcessChunk(pcm[off:end])
			if err != nil {
				t.Fatalf("ProcessChunk: %v", err)
			}
			out = append(out, evs...)
		}
		return out
	}

	evA := runOnce()
	evB := runOnce()
	if len(evA) != 4 || len(evB) != 4 {
		t.Fatalf("expected 4 events [preview0, revoke0->1, preview1, final1], got %d and %d", len(evA), len(evB))
	}
	if evA[0].Kind != capture.EventPreview || evA[0].Revision != 0 || evA[0].Attempt != 1 {
		t.Fatalf("ev[0] = %+v, want preview rev=0 attempt=1", evA[0])
	}
	if evA[1].Kind != capture.EventRevoke || evA[1].Revision != 0 || evA[1].NextRevision != 1 {
		t.Fatalf("ev[1] = %+v, want revoke rev=0 next=1", evA[1])
	}
	if evA[2].Kind != capture.EventPreview || evA[2].Revision != 1 || evA[2].Attempt != 2 {
		t.Fatalf("ev[2] = %+v, want preview rev=1 attempt=2", evA[2])
	}
	if evA[3].Kind != capture.EventFinal || evA[3].Revision != 1 || evA[3].EligibleRevision == nil || *evA[3].EligibleRevision != 1 {
		t.Fatalf("ev[3] = %+v, want final rev=1 eligible=1", evA[3])
	}
	if !capture.EqualPCM16WAV(evA[2].WAV, evA[3].WAV) {
		t.Fatal("rev 1 preview WAV must match final WAV byte-for-byte")
	}
	if !capture.EqualPCM16WAV(evA[3].WAV, evB[3].WAV) {
		t.Fatal("repeated deterministic replay must yield byte-identical final WAV")
	}
}

func TestContractReplay_CaptureWASMPureDependencies(t *testing.T) {
	// 1. Direct imports of capture and its Fari policy package must exclude OS/filesystem/network/exec packages.
	directCmd := exec.Command("go", "list", "-f", "{{join .Imports \"\\n\"}}", "./capture/...")
	directCmd.Dir = ".."
	directCmd.Env = append(os.Environ(), "GOWORK=off", "GOOS=js", "GOARCH=wasm")
	directOut, err := directCmd.CombinedOutput()
	if err != nil {
		t.Fatalf("go list direct imports ./capture/... (js/wasm) failed: %v\n%s", err, directOut)
	}
	for _, line := range strings.Split(string(directOut), "\n") {
		pkg := strings.TrimSpace(line)
		switch pkg {
		case "os", "os/exec", "net", "net/http", "syscall", "io/fs", "path/filepath":
			t.Fatalf("capture package MUST NOT directly import %q under js/wasm", pkg)
		}
	}

	// 2. Transitive closure must exclude network, subprocess, and external host/lab repos.
	depsCmd := exec.Command("go", "list", "-deps", "./capture/...")
	depsCmd.Dir = ".."
	depsCmd.Env = append(os.Environ(), "GOWORK=off", "GOOS=js", "GOARCH=wasm")
	depsOut, err := depsCmd.CombinedOutput()
	if err != nil {
		t.Fatalf("go list -deps ./capture/... (js/wasm) failed: %v\n%s", err, depsOut)
	}
	for _, line := range strings.Split(string(depsOut), "\n") {
		pkg := strings.TrimSpace(line)
		low := strings.ToLower(pkg)
		switch pkg {
		case "os/exec", "net", "net/http":
			t.Fatalf("capture transitive closure MUST NOT include %q under js/wasm", pkg)
		}
		if strings.Contains(low, "catena-labs") || strings.Contains(low, "github.com/willbeebe/nectere") ||
			low == "github.com/willbeebe/ada" || strings.HasPrefix(low, "github.com/willbeebe/ada/") {
			t.Fatalf("capture transitive closure MUST NOT include external repo %q", pkg)
		}
	}

	// 3. Clean js/wasm build check.
	buildCmd := exec.Command("go", "build", "./capture/...")
	buildCmd.Dir = ".."
	buildCmd.Env = append(os.Environ(), "GOWORK=off", "GOOS=js", "GOARCH=wasm")
	if buildOut, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("GOOS=js GOARCH=wasm go build ./capture/... failed: %v\n%s", err, buildOut)
	}
}
