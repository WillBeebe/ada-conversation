// Package controlkit implements read-only verification of external reference
// control bundles configured via flag or ADA_CONTROL_BUNDLE.
//
// Unavailable bundles never fail silently or substitute synthetic assets:
// Verify returns sentinel ErrControlPending (process exit code 3) and marks
// verification status "pending".
package controlkit

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
)

const (
	// EnvControlBundle is the environment variable pointing to a read-only external
	// reference control bundle directory.
	EnvControlBundle = "ADA_CONTROL_BUNDLE"
	// FlagControlBundle is the canonical CLI flag name overriding EnvControlBundle.
	FlagControlBundle = "control-bundle"
	// DefaultManifestFile is the default relative manifest filename inside a control bundle.
	DefaultManifestFile = "manifest.json"
	// SchemaVersion is the strict manifest schema identifier verified by controlkit.
	SchemaVersion = "ada-control-bundle/v1"
	// ExitCodeControlPending is the standard process exit code returned when a
	// reference control bundle is absent or unavailable.
	ExitCodeControlPending = 3

	// HistoricalPrewarmedWorkerSHA256 is the reference prewarmed voice worker digest
	// documented in the Ada 07 experiment protocol.
	HistoricalPrewarmedWorkerSHA256 = "192417adf0d234547630d4ec8df186829f5b23de3016af1d64e27d41c892c218"

	// StatusVerified reports that manifest, worker, and all required model/asset digests matched.
	StatusVerified = "verified"
	// StatusPending reports that the external control bundle is absent/unavailable.
	StatusPending = "pending"
	// StatusMismatch reports a schema, missing-asset, unsafe-path, or digest verification failure.
	StatusMismatch = "mismatch"

	maxManifestBytes = 1 << 20 // 1 MiB cap for manifest/checksum files
)

var (
	// ErrControlPending indicates the external reference control bundle is unconfigured
	// or absent on disk. Callers map this sentinel to ExitCodeControlPending (3).
	ErrControlPending = errors.New("controlkit: reference control bundle unavailable (pending)")
	// ErrManifestInvalid indicates the bundle manifest could not be parsed or failed schema validation.
	ErrManifestInvalid = errors.New("controlkit: invalid bundle manifest")
	// ErrDigestMismatch indicates a manifest, worker, model, or asset SHA-256 differed from its pin.
	ErrDigestMismatch = errors.New("controlkit: sha256 digest mismatch")
	// ErrUnsafePath indicates a relative asset path attempted traversal or symlink escape outside the bundle.
	ErrUnsafePath = errors.New("controlkit: unsafe or escaping relative path")
	// ErrAssetMissing indicates a required worker, model, or asset file does not exist in the bundle.
	ErrAssetMissing = errors.New("controlkit: required bundle asset missing")
)

// ExitCode maps a verification error to its canonical CLI exit code:
// 0 on success, ExitCodeControlPending (3) when ErrControlPending, and 1 otherwise.
func ExitCode(err error) int {
	if err == nil {
		return 0
	}
	if errors.Is(err, ErrControlPending) {
		return ExitCodeControlPending
	}
	return 1
}

// AssetPin describes one pinned read-only file inside an external reference control bundle.
type AssetPin struct {
	Role     string `json:"role,omitempty"`
	Name     string `json:"name"`
	RelPath  string `json:"rel_path"`
	SHA256   string `json:"sha256"`
	Required bool   `json:"required"`
}

// Manifest is the pinned JSON descriptor checked before trusting any control bundle asset.
type Manifest struct {
	SchemaVersion  string     `json:"schema_version"`
	BundleID       string     `json:"bundle_id"`
	ServiceVersion string     `json:"service_version,omitempty"`
	RecognizerMode string     `json:"recognizer_mode,omitempty"`
	ChecksumsFile  string     `json:"checksums_file,omitempty"`
	Worker         AssetPin   `json:"worker"`
	Models         []AssetPin `json:"models"`
	Assets         []AssetPin `json:"assets,omitempty"`
}

// Options configures read-only external reference bundle verification.
type Options struct {
	// BundleDir is the explicit directory path (e.g. from --control-bundle).
	// When empty, Verify consults the ADA_CONTROL_BUNDLE environment variable.
	BundleDir string
	// ManifestFile is the relative manifest path inside BundleDir (default "manifest.json").
	ManifestFile string
	// ExpectedManifestSHA256 optionally pins the SHA-256 of ManifestFile itself.
	ExpectedManifestSHA256 string
	// ExpectedWorkerSHA256 optionally pins the worker SHA-256 independently of Manifest.Worker.
	ExpectedWorkerSHA256 string
	// ExpectedModelSHA256 optionally pins specific model names to exact SHA-256 digests.
	ExpectedModelSHA256 map[string]string
	// SkipModels allows kit-only verification when true; otherwise all required models are verified.
	SkipModels bool
}

// BindFlags registers standard CLI flags for control bundle verification on fs,
// initializing BundleDir from ADA_CONTROL_BUNDLE.
func BindFlags(fs *flag.FlagSet, opts *Options) {
	if fs == nil || opts == nil {
		return
	}
	if opts.BundleDir == "" {
		opts.BundleDir = strings.TrimSpace(os.Getenv(EnvControlBundle))
	}
	if opts.ManifestFile == "" {
		opts.ManifestFile = DefaultManifestFile
	}
	fs.StringVar(&opts.BundleDir, FlagControlBundle, opts.BundleDir, "read-only external reference control bundle directory (env "+EnvControlBundle+")")
	fs.StringVar(&opts.ManifestFile, "control-manifest", opts.ManifestFile, "relative manifest filename inside the control bundle")
	fs.StringVar(&opts.ExpectedManifestSHA256, "control-manifest-sha256", opts.ExpectedManifestSHA256, "optional expected SHA-256 digest of the bundle manifest")
	fs.StringVar(&opts.ExpectedWorkerSHA256, "control-worker-sha256", opts.ExpectedWorkerSHA256, "optional expected SHA-256 digest of the reference worker")
}

// AssetDigest records the read-only verification outcome for one bundle file.
type AssetDigest struct {
	Role     string `json:"role"`
	Name     string `json:"name"`
	RelPath  string `json:"rel_path"`
	Expected string `json:"expected_sha256"`
	Actual   string `json:"actual_sha256,omitempty"`
	Bytes    int64  `json:"bytes"`
	Verified bool   `json:"verified"`
}

// VerificationReport summarizes a read-only bundle verification without exposing
// raw host filesystem paths.
type VerificationReport struct {
	Status         string        `json:"status"`
	SchemaVersion  string        `json:"schema_version,omitempty"`
	BundleID       string        `json:"bundle_id,omitempty"`
	ServiceVersion string        `json:"service_version,omitempty"`
	RecognizerMode string        `json:"recognizer_mode,omitempty"`
	ManifestSHA256 string        `json:"manifest_sha256,omitempty"`
	Worker         AssetDigest   `json:"worker"`
	Models         []AssetDigest `json:"models,omitempty"`
	Assets         []AssetDigest `json:"assets,omitempty"`
	ReadOnly       bool          `json:"read_only"`
}

// ResolveBundleDir resolves flagDir or ADA_CONTROL_BUNDLE without mutating the
// filesystem. Returns ErrControlPending if unconfigured or absent on disk.
func ResolveBundleDir(flagDir string) (string, error) {
	dir := strings.TrimSpace(flagDir)
	if dir == "" {
		dir = strings.TrimSpace(os.Getenv(EnvControlBundle))
	}
	if dir == "" {
		return "", fmt.Errorf("%w: neither --%s nor %s is set", ErrControlPending, FlagControlBundle, EnvControlBundle)
	}
	fi, err := os.Stat(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return "", fmt.Errorf("%w: configured bundle directory is absent", ErrControlPending)
		}
		return "", fmt.Errorf("%w: stat bundle directory: %v", ErrManifestInvalid, err)
	}
	if !fi.IsDir() {
		return "", fmt.Errorf("%w: configured bundle path is not a directory", ErrManifestInvalid)
	}
	return dir, nil
}

// Verify performs strictly read-only verification of an external reference control
// bundle: it resolves the directory, checks manifest digest and schema, verifies
// the pinned worker digest, verifies all required model and asset SHA-256 digests,
// and optionally verifies a MODELS.sha256-style checksums file.
//
// When the bundle is unconfigured or absent, Verify returns a VerificationReport
// with Status="pending" and ErrControlPending (ExitCode == 3).
func Verify(opts Options) (VerificationReport, error) {
	report := VerificationReport{
		Status:   StatusMismatch,
		ReadOnly: true,
	}

	bundleDir, err := ResolveBundleDir(opts.BundleDir)
	if err != nil {
		if errors.Is(err, ErrControlPending) {
			report.Status = StatusPending
		}
		return report, err
	}

	rootReal, err := filepath.EvalSymlinks(bundleDir)
	if err != nil {
		return report, fmt.Errorf("%w: resolve bundle root: %v", ErrManifestInvalid, err)
	}

	manifestRel := strings.TrimSpace(opts.ManifestFile)
	if manifestRel == "" {
		manifestRel = DefaultManifestFile
	}
	manifestPath, err := resolveSafePath(rootReal, manifestRel)
	if err != nil {
		if os.IsNotExist(err) {
			return report, fmt.Errorf("%w: manifest %q missing", ErrAssetMissing, manifestRel)
		}
		return report, err
	}
	manifestRaw, err := readBoundedRegularFile(manifestPath, maxManifestBytes)
	if err != nil {
		if os.IsNotExist(err) {
			return report, fmt.Errorf("%w: manifest %q missing", ErrAssetMissing, manifestRel)
		}
		if errors.Is(err, ErrUnsafePath) {
			return report, err
		}
		return report, fmt.Errorf("%w: read manifest: %v", ErrManifestInvalid, err)
	}

	manifestSum := sha256.Sum256(manifestRaw)
	manifestHex := hex.EncodeToString(manifestSum[:])
	report.ManifestSHA256 = manifestHex

	if exp := strings.TrimSpace(opts.ExpectedManifestSHA256); exp != "" {
		if !isHexSHA256(exp) {
			return report, fmt.Errorf("%w: expected manifest sha256 pin is invalid hex", ErrManifestInvalid)
		}
		if manifestHex != strings.ToLower(exp) {
			return report, fmt.Errorf("%w: manifest digest %s != expected %s", ErrDigestMismatch, manifestHex, strings.ToLower(exp))
		}
	}

	manifest, err := parseAndValidateManifest(manifestRaw)
	if err != nil {
		return report, err
	}
	report.SchemaVersion = manifest.SchemaVersion
	report.BundleID = manifest.BundleID
	report.ServiceVersion = manifest.ServiceVersion
	report.RecognizerMode = manifest.RecognizerMode

	// Verify optional external checksums list (e.g. MODELS.sha256) if declared.
	if strings.TrimSpace(manifest.ChecksumsFile) != "" {
		skipPaths := make(map[string]bool)
		if opts.SkipModels {
			for _, m := range manifest.Models {
				skipPaths[filepath.Clean(m.RelPath)] = true
			}
		}
		if err := verifyChecksumList(rootReal, manifest.ChecksumsFile, opts.SkipModels, skipPaths); err != nil {
			return report, err
		}
	}

	// Verify pinned reference worker (mandatory).
	workerPin := manifest.Worker
	workerPin.Role = "worker"
	workerPin.Required = true
	if expWorker := strings.TrimSpace(opts.ExpectedWorkerSHA256); expWorker != "" {
		if !isHexSHA256(expWorker) {
			return report, fmt.Errorf("%w: expected worker sha256 pin is invalid hex", ErrManifestInvalid)
		}
		if strings.ToLower(workerPin.SHA256) != strings.ToLower(expWorker) {
			return report, fmt.Errorf("%w: manifest worker pin %s != expected %s", ErrDigestMismatch, workerPin.SHA256, strings.ToLower(expWorker))
		}
	}
	workerDigest, err := verifyAssetPin(rootReal, workerPin)
	report.Worker = workerDigest
	if err != nil {
		return report, err
	}

	// Verify pinned models unless kit-only verification was explicitly requested.
	if !opts.SkipModels {
		seenModels := make(map[string]AssetDigest, len(manifest.Models))
		for _, m := range manifest.Models {
			m.Role = "model"
			if expModel, ok := opts.ExpectedModelSHA256[m.Name]; ok {
				if !isHexSHA256(expModel) {
					return report, fmt.Errorf("%w: expected model %q sha256 pin is invalid hex", ErrManifestInvalid, m.Name)
				}
				if strings.ToLower(m.SHA256) != strings.ToLower(expModel) {
					return report, fmt.Errorf("%w: manifest model %q pin %s != expected %s", ErrDigestMismatch, m.Name, m.SHA256, strings.ToLower(expModel))
				}
			}
			d, mErr := verifyAssetPin(rootReal, m)
			report.Models = append(report.Models, d)
			if mErr != nil {
				return report, mErr
			}
			seenModels[m.Name] = d
		}
		for reqName := range opts.ExpectedModelSHA256 {
			if _, ok := seenModels[reqName]; !ok {
				return report, fmt.Errorf("%w: expected pinned model %q absent from manifest", ErrAssetMissing, reqName)
			}
		}
	}

	// Verify any additional non-model kit assets declared in the manifest.
	for _, a := range manifest.Assets {
		if strings.TrimSpace(a.Role) == "" {
			a.Role = "asset"
		}
		d, aErr := verifyAssetPin(rootReal, a)
		report.Assets = append(report.Assets, d)
		if aErr != nil {
			return report, aErr
		}
	}

	report.Status = StatusVerified
	return report, nil
}

// ParseChecksumFile parses standard "<64-hex>  <rel_path>" lines (such as
// MODELS.sha256), rejecting malformed lines, duplicate paths, or unsafe paths.
func ParseChecksumFile(r io.Reader) (map[string]string, error) {
	out := make(map[string]string)
	sc := bufio.NewScanner(io.LimitReader(r, maxManifestBytes+1))
	lineNum := 0
	for sc.Scan() {
		lineNum++
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) != 2 {
			return nil, fmt.Errorf("%w: checksums line %d must have '<sha256> <relpath>'", ErrManifestInvalid, lineNum)
		}
		digest := strings.ToLower(fields[0])
		rel := strings.TrimPrefix(fields[1], "*")
		if !isHexSHA256(digest) {
			return nil, fmt.Errorf("%w: checksums line %d has invalid sha256", ErrManifestInvalid, lineNum)
		}
		if err := validateRelPath(rel); err != nil {
			return nil, fmt.Errorf("%w: checksums line %d: %v", ErrUnsafePath, lineNum, err)
		}
		if _, exists := out[rel]; exists {
			return nil, fmt.Errorf("%w: checksums duplicate path %q", ErrManifestInvalid, rel)
		}
		out[rel] = digest
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("%w: scan checksums: %v", ErrManifestInvalid, err)
	}
	return out, nil
}

func verifyChecksumList(rootReal, relPath string, skipModels bool, skipPaths map[string]bool) error {
	fullPath, err := resolveSafePath(rootReal, relPath)
	if err != nil {
		if os.IsNotExist(err) {
			if skipModels {
				return nil
			}
			return fmt.Errorf("%w: checksums file %q missing", ErrAssetMissing, relPath)
		}
		return err
	}
	raw, err := readBoundedRegularFile(fullPath, maxManifestBytes)
	if err != nil {
		if os.IsNotExist(err) {
			if skipModels {
				return nil
			}
			return fmt.Errorf("%w: checksums file %q missing", ErrAssetMissing, relPath)
		}
		if errors.Is(err, ErrUnsafePath) {
			return err
		}
		return fmt.Errorf("%w: read checksums file %q: %v", ErrManifestInvalid, relPath, err)
	}
	entries, err := ParseChecksumFile(bytes.NewReader(raw))
	if err != nil {
		return err
	}
	for rel, want := range entries {
		if skipModels && skipPaths[filepath.Clean(rel)] {
			continue
		}
		pin := AssetPin{
			Role:     "checksum_entry",
			Name:     rel,
			RelPath:  rel,
			SHA256:   want,
			Required: true,
		}
		if _, err := verifyAssetPin(rootReal, pin); err != nil {
			return err
		}
	}
	return nil
}

func parseAndValidateManifest(raw []byte) (Manifest, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var m Manifest
	if err := dec.Decode(&m); err != nil {
		return Manifest{}, fmt.Errorf("%w: decode json: %v", ErrManifestInvalid, err)
	}
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return Manifest{}, fmt.Errorf("%w: trailing data after manifest JSON", ErrManifestInvalid)
	}
	if m.SchemaVersion != SchemaVersion {
		return Manifest{}, fmt.Errorf("%w: unsupported schema_version %q (want %q)", ErrManifestInvalid, m.SchemaVersion, SchemaVersion)
	}
	if strings.TrimSpace(m.BundleID) == "" {
		return Manifest{}, fmt.Errorf("%w: bundle_id is required", ErrManifestInvalid)
	}
	if err := validatePinSpec("worker", m.Worker); err != nil {
		return Manifest{}, err
	}
	seenModels := make(map[string]bool, len(m.Models))
	for _, mod := range m.Models {
		if err := validatePinSpec("model", mod); err != nil {
			return Manifest{}, err
		}
		if seenModels[mod.Name] {
			return Manifest{}, fmt.Errorf("%w: duplicate model name %q", ErrManifestInvalid, mod.Name)
		}
		seenModels[mod.Name] = true
	}
	seenAssets := make(map[string]bool, len(m.Assets))
	for _, a := range m.Assets {
		if err := validatePinSpec("asset", a); err != nil {
			return Manifest{}, err
		}
		if seenAssets[a.Name] {
			return Manifest{}, fmt.Errorf("%w: duplicate asset name %q", ErrManifestInvalid, a.Name)
		}
		seenAssets[a.Name] = true
	}
	if strings.TrimSpace(m.ChecksumsFile) != "" {
		if err := validateRelPath(m.ChecksumsFile); err != nil {
			return Manifest{}, fmt.Errorf("%w: checksums_file: %v", ErrUnsafePath, err)
		}
	}
	return m, nil
}

func validatePinSpec(role string, pin AssetPin) error {
	if strings.TrimSpace(pin.Name) == "" {
		return fmt.Errorf("%w: %s pin missing name", ErrManifestInvalid, role)
	}
	if err := validateRelPath(pin.RelPath); err != nil {
		return fmt.Errorf("%w: %s %q: %v", ErrUnsafePath, role, pin.Name, err)
	}
	if !isHexSHA256(pin.SHA256) {
		return fmt.Errorf("%w: %s %q has invalid sha256", ErrManifestInvalid, role, pin.Name)
	}
	return nil
}

func verifyAssetPin(rootReal string, pin AssetPin) (AssetDigest, error) {
	want := strings.ToLower(strings.TrimSpace(pin.SHA256))
	out := AssetDigest{
		Role:     pin.Role,
		Name:     pin.Name,
		RelPath:  pin.RelPath,
		Expected: want,
	}

	targetPath, err := resolveSafePath(rootReal, pin.RelPath)
	if err != nil {
		if os.IsNotExist(err) {
			if !pin.Required {
				return out, nil
			}
			return out, fmt.Errorf("%w: %s %q (%s) not found", ErrAssetMissing, pin.Role, pin.Name, pin.RelPath)
		}
		return out, err
	}

	actual, n, err := sha256RegularFile(targetPath)
	if err != nil {
		if os.IsNotExist(err) {
			if !pin.Required {
				return out, nil
			}
			return out, fmt.Errorf("%w: %s %q (%s) not found", ErrAssetMissing, pin.Role, pin.Name, pin.RelPath)
		}
		if errors.Is(err, ErrUnsafePath) {
			return out, err
		}
		return out, fmt.Errorf("%w: read %s %q: %v", ErrManifestInvalid, pin.Role, pin.Name, err)
	}
	out.Actual = actual
	out.Bytes = n
	if actual != want {
		return out, fmt.Errorf("%w: %s %q (%s) actual=%s expected=%s", ErrDigestMismatch, pin.Role, pin.Name, pin.RelPath, actual, want)
	}
	out.Verified = true
	return out, nil
}

func validateRelPath(rel string) error {
	if rel == "" || strings.ContainsRune(rel, 0) || strings.ContainsRune(rel, '\\') {
		return errors.New("empty or forbidden path characters")
	}
	if filepath.IsAbs(rel) || strings.HasPrefix(rel, "/") {
		return errors.New("absolute path forbidden")
	}
	cleaned := filepath.Clean(rel)
	if cleaned == "." || cleaned == ".." || strings.HasPrefix(cleaned, ".."+string(filepath.Separator)) {
		return errors.New("path traversal forbidden")
	}
	return nil
}

func resolveSafePath(rootReal, relPath string) (string, error) {
	if err := validateRelPath(relPath); err != nil {
		return "", fmt.Errorf("%w: %v", ErrUnsafePath, err)
	}
	joined := filepath.Join(rootReal, filepath.Clean(relPath))
	// Reject symlink escapes outside rootReal while preserving os.ErrNotExist for missing files.
	resolved, err := filepath.EvalSymlinks(joined)
	if err != nil {
		if os.IsNotExist(err) {
			if lfi, lErr := os.Lstat(joined); lErr == nil && lfi.Mode()&os.ModeSymlink != 0 {
				if target, rErr := os.Readlink(joined); rErr == nil {
					cand := target
					if !filepath.IsAbs(cand) {
						cand = filepath.Join(filepath.Dir(joined), target)
					}
					cand = filepath.Clean(cand)
					if rel, relErr := filepath.Rel(rootReal, cand); relErr != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
						return "", fmt.Errorf("%w: dangling symlink escapes bundle root", ErrUnsafePath)
					}
				}
			}
		}
		return "", err
	}
	rel, err := filepath.Rel(rootReal, resolved)
	if err != nil {
		return "", fmt.Errorf("%w: %v", ErrUnsafePath, err)
	}
	if rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
		return "", fmt.Errorf("%w: resolved path escapes bundle root", ErrUnsafePath)
	}
	return resolved, nil
}

func readBoundedRegularFile(path string, maxBytes int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !fi.Mode().IsRegular() {
		return nil, fmt.Errorf("%w: path is not a regular file", ErrUnsafePath)
	}
	raw, err := io.ReadAll(io.LimitReader(f, maxBytes+1))
	if err != nil {
		return nil, err
	}
	if int64(len(raw)) > maxBytes {
		return nil, fmt.Errorf("%w: file exceeds %d byte limit", ErrManifestInvalid, maxBytes)
	}
	return raw, nil
}

func sha256RegularFile(path string) (string, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return "", 0, err
	}
	if !fi.Mode().IsRegular() {
		return "", 0, fmt.Errorf("%w: path is not a regular file", ErrUnsafePath)
	}
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil {
		return "", 0, err
	}
	return hex.EncodeToString(h.Sum(nil)), n, nil
}

func isHexSHA256(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		isDigit := c >= '0' && c <= '9'
		isHexLower := c >= 'a' && c <= 'f'
		isHexUpper := c >= 'A' && c <= 'F'
		if !isDigit && !isHexLower && !isHexUpper {
			return false
		}
	}
	return true
}
