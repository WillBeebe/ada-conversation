package controlkit

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

type testBundleFixture struct {
	dir            string
	manifestBytes  []byte
	manifestSHA256 string
	workerBytes    []byte
	workerSHA256   string
	asrModelSHA256 string
	llmModelSHA256 string
	assetSHA256    string
}

func writeTestBundle(t *testing.T, withChecksums bool) testBundleFixture {
	t.Helper()
	dir := t.TempDir()

	workerBytes := []byte("reference-worker-fixture-v1\n")
	asrModelBytes := []byte("ggml-whisper-fixture-bytes-0123456789")
	llmModelBytes := []byte("gguf-qwen-fixture-bytes-abcdef0123456789")
	assetBytes := []byte("prompt-policy-fixture-v1\n")

	if err := os.MkdirAll(filepath.Join(dir, "models"), 0o755); err != nil {
		t.Fatalf("mkdir models: %v", err)
	}
	if err := os.MkdirAll(filepath.Join(dir, "bin"), 0o755); err != nil {
		t.Fatalf("mkdir bin: %v", err)
	}

	writeFile := func(rel string, data []byte) string {
		full := filepath.Join(dir, rel)
		if err := os.WriteFile(full, data, 0o444); err != nil {
			t.Fatalf("write %s: %v", rel, err)
		}
		return sha256Hex(data)
	}

	workerSum := writeFile("bin/voice_worker.ref", workerBytes)
	asrSum := writeFile("models/whisper-base.bin", asrModelBytes)
	llmSum := writeFile("models/qwen-1.7b.gguf", llmModelBytes)
	assetSum := writeFile("prompt_policy.txt", assetBytes)

	manifest := Manifest{
		SchemaVersion:  SchemaVersion,
		BundleID:       "ref-control-bundle-001",
		ServiceVersion: "v1.0.0",
		RecognizerMode: "resident-http",
		Worker: AssetPin{
			Role:     "worker",
			Name:     "prewarmed-voice-worker",
			RelPath:  "bin/voice_worker.ref",
			SHA256:   workerSum,
			Required: true,
		},
		Models: []AssetPin{
			{
				Role:     "model",
				Name:     "whisper-base",
				RelPath:  "models/whisper-base.bin",
				SHA256:   asrSum,
				Required: true,
			},
			{
				Role:     "model",
				Name:     "qwen-1.7b",
				RelPath:  "models/qwen-1.7b.gguf",
				SHA256:   llmSum,
				Required: true,
			},
		},
		Assets: []AssetPin{
			{
				Role:     "policy",
				Name:     "prompt-policy",
				RelPath:  "prompt_policy.txt",
				SHA256:   assetSum,
				Required: true,
			},
		},
	}

	if withChecksums {
		manifest.ChecksumsFile = "MODELS.sha256"
		checksumBody := "# Pinned model checksums\n" +
			asrSum + "  models/whisper-base.bin\n" +
			llmSum + " *models/qwen-1.7b.gguf\n"
		writeFile("MODELS.sha256", []byte(checksumBody))
	}

	manifestBytes, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		t.Fatalf("marshal manifest: %v", err)
	}
	manifestSum := writeFile(DefaultManifestFile, manifestBytes)

	return testBundleFixture{
		dir:            dir,
		manifestBytes:  manifestBytes,
		manifestSHA256: manifestSum,
		workerBytes:    workerBytes,
		workerSHA256:   workerSum,
		asrModelSHA256: asrSum,
		llmModelSHA256: llmSum,
		assetSHA256:    assetSum,
	}
}

func TestHistoricalPrewarmedWorkerPinFormat(t *testing.T) {
	t.Parallel()
	if !isHexSHA256(HistoricalPrewarmedWorkerSHA256) {
		t.Fatalf("HistoricalPrewarmedWorkerSHA256 is not valid 64-char hex: %q", HistoricalPrewarmedWorkerSHA256)
	}
	if HistoricalPrewarmedWorkerSHA256 != strings.ToLower(HistoricalPrewarmedWorkerSHA256) {
		t.Fatalf("HistoricalPrewarmedWorkerSHA256 must be lowercase hex")
	}
}

func TestVerify_MissingAndAbsentReturnControlPendingExitCode3(t *testing.T) {
	t.Setenv(EnvControlBundle, "")

	rep, err := Verify(Options{})
	if !errors.Is(err, ErrControlPending) {
		t.Fatalf("Verify empty opts err=%v, want ErrControlPending", err)
	}
	if ExitCode(err) != ExitCodeControlPending || ExitCodeControlPending != 3 {
		t.Fatalf("ExitCode=%d, want 3", ExitCode(err))
	}
	if rep.Status != StatusPending || !rep.ReadOnly {
		t.Fatalf("unexpected pending report: %+v", rep)
	}

	absentDir := filepath.Join(t.TempDir(), "does-not-exist")
	t.Setenv(EnvControlBundle, absentDir)
	rep2, err2 := Verify(Options{})
	if !errors.Is(err2, ErrControlPending) || ExitCode(err2) != 3 || rep2.Status != StatusPending {
		t.Fatalf("absent env dir got rep=%+v err=%v exit=%d", rep2, err2, ExitCode(err2))
	}

	rep3, err3 := Verify(Options{BundleDir: absentDir})
	if !errors.Is(err3, ErrControlPending) || ExitCode(err3) != 3 || rep3.Status != StatusPending {
		t.Fatalf("absent flag dir got rep=%+v err=%v exit=%d", rep3, err3, ExitCode(err3))
	}
}

func TestVerify_ReadOnlyBundleAndZeroHostPathLeak(t *testing.T) {
	fix := writeTestBundle(t, true)
	t.Setenv(EnvControlBundle, fix.dir)

	// Make directories read-only (0555) to verify strictly read-only inspection.
	subdirs := []string{filepath.Join(fix.dir, "bin"), filepath.Join(fix.dir, "models"), fix.dir}
	for _, d := range subdirs {
		if err := os.Chmod(d, 0o555); err != nil {
			t.Fatalf("chmod 0555 %s: %v", d, err)
		}
	}
	t.Cleanup(func() {
		for i := len(subdirs) - 1; i >= 0; i-- {
			_ = os.Chmod(subdirs[i], 0o755)
		}
	})

	rep, err := Verify(Options{
		ExpectedManifestSHA256: fix.manifestSHA256,
		ExpectedWorkerSHA256:   fix.workerSHA256,
		ExpectedModelSHA256: map[string]string{
			"whisper-base": fix.asrModelSHA256,
			"qwen-1.7b":    fix.llmModelSHA256,
		},
	})
	if err != nil {
		t.Fatalf("Verify read-only bundle failed: %v", err)
	}
	if ExitCode(err) != 0 {
		t.Fatalf("ExitCode(nil)=%d, want 0", ExitCode(err))
	}
	if rep.Status != StatusVerified || !rep.ReadOnly {
		t.Fatalf("unexpected report status: %+v", rep)
	}
	if rep.ManifestSHA256 != fix.manifestSHA256 {
		t.Fatalf("ManifestSHA256=%q, want %q", rep.ManifestSHA256, fix.manifestSHA256)
	}
	if !rep.Worker.Verified || rep.Worker.Actual != fix.workerSHA256 || rep.Worker.Bytes != int64(len(fix.workerBytes)) {
		t.Fatalf("unexpected worker digest: %+v", rep.Worker)
	}
	if len(rep.Models) != 2 || !rep.Models[0].Verified || !rep.Models[1].Verified {
		t.Fatalf("unexpected models digest: %+v", rep.Models)
	}
	if len(rep.Assets) != 1 || !rep.Assets[0].Verified || rep.Assets[0].Actual != fix.assetSHA256 {
		t.Fatalf("unexpected assets digest: %+v", rep.Assets)
	}

	rawJSON, err := json.Marshal(rep)
	if err != nil {
		t.Fatalf("marshal report: %v", err)
	}
	if strings.Contains(string(rawJSON), fix.dir) {
		t.Fatalf("VerificationReport leaked host filesystem path %q in JSON: %s", fix.dir, string(rawJSON))
	}

	// Verify concurrent read-only invocations under -race.
	var wg sync.WaitGroup
	for i := 0; i < 6; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			r, e := Verify(Options{ExpectedWorkerSHA256: fix.workerSHA256})
			if e != nil || r.Status != StatusVerified {
				t.Errorf("concurrent Verify failed: r=%+v e=%v", r, e)
			}
		}()
	}
	wg.Wait()
}

func TestBindFlags_FlagOverridesEnv(t *testing.T) {
	fixFlag := writeTestBundle(t, false)
	t.Setenv(EnvControlBundle, filepath.Join(t.TempDir(), "absent-env-dir"))

	fs := flag.NewFlagSet("test-controlkit", flag.ContinueOnError)
	var opts Options
	BindFlags(fs, &opts)

	if err := fs.Parse([]string{
		"--" + FlagControlBundle, fixFlag.dir,
		"--control-worker-sha256", fixFlag.workerSHA256,
		"--control-manifest-sha256", fixFlag.manifestSHA256,
	}); err != nil {
		t.Fatalf("Parse flags: %v", err)
	}

	rep, err := Verify(opts)
	if err != nil || rep.Status != StatusVerified {
		t.Fatalf("Verify with flag override failed: rep=%+v err=%v", rep, err)
	}
}

func TestVerify_DigestMismatchesAndTampering(t *testing.T) {
	t.Parallel()

	t.Run("expected_manifest_pin_mismatch", func(t *testing.T) {
		fix := writeTestBundle(t, false)
		_, err := Verify(Options{
			BundleDir:              fix.dir,
			ExpectedManifestSHA256: strings.Repeat("0", 64),
		})
		if !errors.Is(err, ErrDigestMismatch) || ExitCode(err) != 1 {
			t.Fatalf("got err=%v exit=%d, want ErrDigestMismatch (exit 1)", err, ExitCode(err))
		}
	})

	t.Run("expected_worker_pin_mismatch", func(t *testing.T) {
		fix := writeTestBundle(t, false)
		_, err := Verify(Options{
			BundleDir:            fix.dir,
			ExpectedWorkerSHA256: strings.Repeat("a", 64),
		})
		if !errors.Is(err, ErrDigestMismatch) {
			t.Fatalf("got err=%v, want ErrDigestMismatch", err)
		}
	})

	t.Run("expected_model_pin_mismatch_and_missing_name", func(t *testing.T) {
		fix := writeTestBundle(t, false)
		_, err := Verify(Options{
			BundleDir: fix.dir,
			ExpectedModelSHA256: map[string]string{
				"whisper-base": strings.Repeat("f", 64),
			},
		})
		if !errors.Is(err, ErrDigestMismatch) {
			t.Fatalf("got err=%v, want ErrDigestMismatch", err)
		}

		_, err = Verify(Options{
			BundleDir: fix.dir,
			ExpectedModelSHA256: map[string]string{
				"nonexistent-model": strings.Repeat("b", 64),
			},
		})
		if !errors.Is(err, ErrAssetMissing) {
			t.Fatalf("got err=%v, want ErrAssetMissing", err)
		}
	})

	t.Run("tampered_worker_file", func(t *testing.T) {
		fix := writeTestBundle(t, false)
		wPath := filepath.Join(fix.dir, "bin/voice_worker.ref")
		_ = os.Chmod(wPath, 0o644)
		if err := os.WriteFile(wPath, []byte("tampered"), 0o444); err != nil {
			t.Fatalf("tamper worker: %v", err)
		}
		rep, err := Verify(Options{BundleDir: fix.dir})
		if !errors.Is(err, ErrDigestMismatch) || rep.Status != StatusMismatch {
			t.Fatalf("got rep=%+v err=%v, want ErrDigestMismatch", rep, err)
		}
	})

	t.Run("tampered_model_file_caught_by_checksums_and_manifest", func(t *testing.T) {
		fix := writeTestBundle(t, true)
		mPath := filepath.Join(fix.dir, "models/qwen-1.7b.gguf")
		_ = os.Chmod(mPath, 0o644)
		if err := os.WriteFile(mPath, []byte("corrupted weights"), 0o444); err != nil {
			t.Fatalf("tamper model: %v", err)
		}
		_, err := Verify(Options{BundleDir: fix.dir})
		if !errors.Is(err, ErrDigestMismatch) {
			t.Fatalf("got err=%v, want ErrDigestMismatch", err)
		}
	})
}

func TestVerify_SkipModelsAndMissingAssets(t *testing.T) {
	t.Parallel()

	fix := writeTestBundle(t, true)
	// Remove model files to simulate kit-only bundle.
	if err := os.Remove(filepath.Join(fix.dir, "models/whisper-base.bin")); err != nil {
		t.Fatalf("remove whisper model: %v", err)
	}
	if err := os.Remove(filepath.Join(fix.dir, "models/qwen-1.7b.gguf")); err != nil {
		t.Fatalf("remove qwen model: %v", err)
	}

	// Default verification must fail with ErrAssetMissing.
	if _, err := Verify(Options{BundleDir: fix.dir}); !errors.Is(err, ErrAssetMissing) {
		t.Fatalf("missing models err=%v, want ErrAssetMissing", err)
	}

	// Kit-only verification (SkipModels: true) succeeds while still verifying worker & non-model assets.
	rep, err := Verify(Options{BundleDir: fix.dir, SkipModels: true})
	if err != nil || rep.Status != StatusVerified || !rep.Worker.Verified {
		t.Fatalf("SkipModels verify failed: rep=%+v err=%v", rep, err)
	}

	// Missing manifest returns ErrAssetMissing.
	emptyDir := t.TempDir()
	if _, err := Verify(Options{BundleDir: emptyDir}); !errors.Is(err, ErrAssetMissing) {
		t.Fatalf("missing manifest err=%v, want ErrAssetMissing", err)
	}
}

func TestVerify_UnsafePathsSymlinksAndManifestValidation(t *testing.T) {
	t.Parallel()

	t.Run("path_traversal_rejected", func(t *testing.T) {
		dir := t.TempDir()
		manifest := Manifest{
			SchemaVersion: SchemaVersion,
			BundleID:      "bad-traversal",
			Worker: AssetPin{
				Name:     "escape",
				RelPath:  "../outside.bin",
				SHA256:   strings.Repeat("1", 64),
				Required: true,
			},
		}
		raw, _ := json.Marshal(manifest)
		_ = os.WriteFile(filepath.Join(dir, DefaultManifestFile), raw, 0o444)

		if _, err := Verify(Options{BundleDir: dir}); !errors.Is(err, ErrUnsafePath) {
			t.Fatalf("traversal err=%v, want ErrUnsafePath", err)
		}
	})

	t.Run("symlink_escape_rejected", func(t *testing.T) {
		outsideDir := t.TempDir()
		secretFile := filepath.Join(outsideDir, "secret.bin")
		secretBytes := []byte("outside-secret")
		_ = os.WriteFile(secretFile, secretBytes, 0o444)

		dir := t.TempDir()
		if err := os.Symlink(secretFile, filepath.Join(dir, "worker.ref")); err != nil {
			t.Fatalf("symlink: %v", err)
		}
		manifest := Manifest{
			SchemaVersion: SchemaVersion,
			BundleID:      "bad-symlink",
			Worker: AssetPin{
				Name:     "escaped-worker",
				RelPath:  "worker.ref",
				SHA256:   sha256Hex(secretBytes),
				Required: true,
			},
		}
		raw, _ := json.Marshal(manifest)
		_ = os.WriteFile(filepath.Join(dir, DefaultManifestFile), raw, 0o444)

		if _, err := Verify(Options{BundleDir: dir}); !errors.Is(err, ErrUnsafePath) {
			t.Fatalf("symlink escape err=%v, want ErrUnsafePath", err)
		}
	})

	t.Run("dangling_symlink_escape_rejected", func(t *testing.T) {
		dir := t.TempDir()
		if err := os.Symlink("/nonexistent/outside/path", filepath.Join(dir, "worker.ref")); err != nil {
			t.Fatalf("dangling symlink: %v", err)
		}
		manifest := Manifest{
			SchemaVersion: SchemaVersion,
			BundleID:      "bad-dangling-symlink",
			Worker: AssetPin{
				Name:     "dangling-worker",
				RelPath:  "worker.ref",
				SHA256:   strings.Repeat("2", 64),
				Required: true,
			},
		}
		raw, _ := json.Marshal(manifest)
		_ = os.WriteFile(filepath.Join(dir, DefaultManifestFile), raw, 0o444)

		if _, err := Verify(Options{BundleDir: dir}); !errors.Is(err, ErrUnsafePath) {
			t.Fatalf("dangling symlink escape err=%v, want ErrUnsafePath", err)
		}
	})

	t.Run("directory_not_regular_file_rejected", func(t *testing.T) {
		dir := t.TempDir()
		_ = os.MkdirAll(filepath.Join(dir, "worker_dir"), 0o755)
		manifest := Manifest{
			SchemaVersion: SchemaVersion,
			BundleID:      "dir-as-worker",
			Worker: AssetPin{
				Name:     "worker-dir",
				RelPath:  "worker_dir",
				SHA256:   strings.Repeat("3", 64),
				Required: true,
			},
		}
		raw, _ := json.Marshal(manifest)
		_ = os.WriteFile(filepath.Join(dir, DefaultManifestFile), raw, 0o444)

		if _, err := Verify(Options{BundleDir: dir}); !errors.Is(err, ErrUnsafePath) {
			t.Fatalf("directory-as-worker err=%v, want ErrUnsafePath", err)
		}
	})

	t.Run("invalid_manifest_schema_and_unknown_fields", func(t *testing.T) {
		cases := []struct {
			name string
			body string
		}{
			{"malformed_json", `{not-json`},
			{"unknown_field", `{"schema_version":"ada-control-bundle/v1","bundle_id":"x","extra_field":1,"worker":{"name":"w","rel_path":"w","sha256":"` + strings.Repeat("a", 64) + `"}}`},
			{"wrong_schema", `{"schema_version":"v99","bundle_id":"x","worker":{"name":"w","rel_path":"w","sha256":"` + strings.Repeat("a", 64) + `"}}`},
			{"empty_bundle_id", `{"schema_version":"ada-control-bundle/v1","bundle_id":"","worker":{"name":"w","rel_path":"w","sha256":"` + strings.Repeat("a", 64) + `"}}`},
			{"bad_hex", `{"schema_version":"ada-control-bundle/v1","bundle_id":"x","worker":{"name":"w","rel_path":"w","sha256":"not-hex"}}`},
			{"duplicate_model", `{"schema_version":"ada-control-bundle/v1","bundle_id":"x","worker":{"name":"w","rel_path":"w","sha256":"` + strings.Repeat("a", 64) + `"},"models":[{"name":"m1","rel_path":"a","sha256":"` + strings.Repeat("b", 64) + `"},{"name":"m1","rel_path":"b","sha256":"` + strings.Repeat("c", 64) + `"}]}`},
		}
		for _, tc := range cases {
			dir := t.TempDir()
			_ = os.WriteFile(filepath.Join(dir, DefaultManifestFile), []byte(tc.body), 0o444)
			if _, err := Verify(Options{BundleDir: dir}); !errors.Is(err, ErrManifestInvalid) {
				t.Fatalf("case %s: err=%v, want ErrManifestInvalid", tc.name, err)
			}
		}
	})
}

func TestParseChecksumFile(t *testing.T) {
	t.Parallel()

	good := "# comment\n\n" +
		strings.Repeat("a", 64) + "  models/a.bin\n" +
		strings.Repeat("B", 64) + " *models/b.gguf\n"
	got, err := ParseChecksumFile(strings.NewReader(good))
	if err != nil {
		t.Fatalf("ParseChecksumFile good: %v", err)
	}
	if got["models/a.bin"] != strings.Repeat("a", 64) || got["models/b.gguf"] != strings.Repeat("b", 64) {
		t.Fatalf("unexpected parsed map: %+v", got)
	}

	if _, err := ParseChecksumFile(strings.NewReader(strings.Repeat("a", 64) + " ../escape.bin\n")); !errors.Is(err, ErrUnsafePath) {
		t.Fatalf("traversal checksum err=%v, want ErrUnsafePath", err)
	}
	if _, err := ParseChecksumFile(strings.NewReader("short-hex models/a.bin\n")); !errors.Is(err, ErrManifestInvalid) {
		t.Fatalf("short hex err=%v, want ErrManifestInvalid", err)
	}
	dup := strings.Repeat("a", 64) + " models/a.bin\n" + strings.Repeat("b", 64) + " models/a.bin\n"
	if _, err := ParseChecksumFile(strings.NewReader(dup)); !errors.Is(err, ErrManifestInvalid) {
		t.Fatalf("duplicate path err=%v, want ErrManifestInvalid", err)
	}
}
