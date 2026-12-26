package turn

import (
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strings"
)

// ErrTelemetryRedactionViolation indicates forbidden speech, transcript, audio
// digest, or credential content was detected in a telemetry or provider stats payload.
var ErrTelemetryRedactionViolation = errors.New("turn: telemetry redaction violation")

var (
	reTelBearer    = regexp.MustCompile(`(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{4,}`)
	reTelKeySecret = regexp.MustCompile(`(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|token|password|passwd|secret|authorization|x-api-key|x-ada-api-key)\s*([:=])\s*("[^"]*"|'[^']*'|[^\s,;}"']+)`)
	reTelURLCreds  = regexp.MustCompile(`(?i)(https?://)([^/\s@:]+:[^/\s@]+)@`)
	reTelWAVBase64 = regexp.MustCompile(`UklGR[A-Za-z0-9+/=]{16,}`)
)

var forbiddenTelemetryKeys = []string{
	"transcript",
	"text",
	"user_text",
	"assistant_text",
	"heard",
	"wav",
	"wav_base64",
	"pcm",
	"audio_hash",
	"wav_sha256",
	"pcm_sha256",
	"authorization",
	"api_key",
	"token",
	"password",
	"secret",
	"ssh_host",
}

// sanitizeTelemetryCode normalizes an internal error/diagnostic reason to a
// bounded ASCII identifier so raw upstream text, transcripts, or credentials
// can never enter TurnTelemetry.Diagnostic or SessionInfo.Diagnostic.
func sanitizeTelemetryCode(raw string) string {
	s := strings.ToLower(strings.TrimSpace(raw))
	if s == "" {
		return "draft_failed"
	}
	var b strings.Builder
	b.Grow(min(len(s), 64))
	for i := 0; i < len(s) && b.Len() < 64; i++ {
		c := s[i]
		if (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-' {
			b.WriteByte(c)
		} else {
			break
		}
	}
	if b.Len() == 0 {
		return "draft_failed"
	}
	return b.String()
}

// AuditTurnTelemetry verifies that tel serializes strictly without forbidden
// speech/transcript/audio/credential keys, secret patterns, or any caller-supplied
// canary strings (such as test transcripts, tokens, or base64 audio).
func AuditTurnTelemetry(tel TurnTelemetry, forbiddenValues ...string) error {
	raw, err := json.Marshal(tel)
	if err != nil {
		return fmt.Errorf("turn: marshal telemetry for audit: %w", err)
	}
	return auditRedactedPayload("turn_telemetry", raw, forbiddenValues...)
}

// AuditASRStats verifies that ASR call accounting records contain zero raw
// speech, transcripts, audio hashes, or credentials.
func AuditASRStats(stats ASRStats, forbiddenValues ...string) error {
	raw, err := json.Marshal(stats)
	if err != nil {
		return fmt.Errorf("turn: marshal asr stats for audit: %w", err)
	}
	return auditRedactedPayload("asr_stats", raw, forbiddenValues...)
}

// AuditLLMStats verifies that LLM call accounting records contain zero raw
// speech, transcripts, audio hashes, or credentials.
func AuditLLMStats(stats LLMStats, forbiddenValues ...string) error {
	raw, err := json.Marshal(stats)
	if err != nil {
		return fmt.Errorf("turn: marshal llm stats for audit: %w", err)
	}
	return auditRedactedPayload("llm_stats", raw, forbiddenValues...)
}

func auditRedactedPayload(scope string, raw []byte, forbiddenValues ...string) error {
	var parsed any
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return fmt.Errorf("turn: unmarshal %s for audit: %w", scope, err)
	}

	var walk func(v any) error
	walk = func(v any) error {
		switch x := v.(type) {
		case map[string]any:
			for k, val := range x {
				low := strings.ToLower(k)
				for _, fk := range forbiddenTelemetryKeys {
					if low == fk {
						return fmt.Errorf("%w: %s contains forbidden key %q", ErrTelemetryRedactionViolation, scope, k)
					}
				}
				if err := walk(val); err != nil {
					return err
				}
			}
		case []any:
			for _, elem := range x {
				if err := walk(elem); err != nil {
					return err
				}
			}
		case string:
			if err := auditRedactedString(scope, x, forbiddenValues...); err != nil {
				return err
			}
		}
		return nil
	}
	return walk(parsed)
}

func auditRedactedString(scope, val string, forbiddenValues ...string) error {
	for _, m := range reTelBearer.FindAllString(val, -1) {
		if !strings.HasSuffix(m, "[REDACTED]") {
			return fmt.Errorf("%w: %s contains unredacted auth header pattern", ErrTelemetryRedactionViolation, scope)
		}
	}
	for _, m := range reTelKeySecret.FindAllString(val, -1) {
		if !strings.HasSuffix(m, "[REDACTED]") && !strings.HasSuffix(m, `"[REDACTED]"`) && !strings.HasSuffix(m, `'[REDACTED]'`) {
			return fmt.Errorf("%w: %s contains unredacted secret key/value pattern", ErrTelemetryRedactionViolation, scope)
		}
	}
	if reTelURLCreds.MatchString(val) {
		return fmt.Errorf("%w: %s contains embedded URL credentials", ErrTelemetryRedactionViolation, scope)
	}
	if reTelWAVBase64.MatchString(val) {
		return fmt.Errorf("%w: %s contains base64 WAV payload", ErrTelemetryRedactionViolation, scope)
	}
	lowVal := strings.ToLower(val)
	for _, canary := range forbiddenValues {
		c := strings.TrimSpace(canary)
		if c == "" {
			continue
		}
		if strings.Contains(lowVal, strings.ToLower(c)) {
			return fmt.Errorf("%w: %s leaked forbidden content", ErrTelemetryRedactionViolation, scope)
		}
	}
	return nil
}
