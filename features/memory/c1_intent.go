package memory

import (
	"strings"
	"sync"
	"unicode"

	"github.com/WillBeebe/ada-conversation/f1"
)

// QuestionKind classifies the high-level semantic role of a session question.
type QuestionKind string

const (
	KindNone            QuestionKind = "none"
	KindOpenTopic       QuestionKind = "open_topic"
	KindPreference      QuestionKind = "preference"
	KindParameter       QuestionKind = "parameter"
	KindIdentity        QuestionKind = "identity"
	KindSchedule        QuestionKind = "schedule"
	KindGeneralQuestion QuestionKind = "general_question"
)

// QuestionSignature is the normalized canonical tuple extracted for a single
// utterance by IntentMatcher.
type QuestionSignature struct {
	QuestionKind          QuestionKind `json:"question_kind"`
	Topic                 string       `json:"topic"`
	MissingSlot           string       `json:"missing_slot"`
	IntentKey             string       `json:"intent_key"`
	OpenTopicPinned       bool         `json:"open_topic_pinned"`
	IsQuoteOrReported     bool         `json:"is_quote_or_reported"`
	IsUserRequestedRepeat bool         `json:"is_user_requested_repeat"`
	IsTopicClarification  bool         `json:"is_topic_clarification"`
	ExtractionScorePPM    uint64       `json:"extraction_score_ppm"`
	AmbiguousTopicOnly    bool         `json:"ambiguous_topic_only"`
	MatchedRule           string       `json:"matched_rule"`
}

// IntentDictEntry defines one canonical (QuestionKind, Topic, MissingSlot) slot
// in the C1 intent dictionary.
type IntentDictEntry struct {
	Key           string       `json:"key"`
	Kind          QuestionKind `json:"kind"`
	Topic         string       `json:"topic"`
	MissingSlot   string       `json:"missing_slot"`
	StrongPhrases []string     `json:"strong_phrases"`
	SlotTokens    []string     `json:"slot_tokens"`
	TopicTokens   []string     `json:"topic_tokens"`
}

// IntentMatchEvaluation records the full deterministic decision for one
// candidate question against session-local history.
type IntentMatchEvaluation struct {
	Signature       QuestionSignature `json:"signature"`
	Action          RepeatAction      `json:"action"`
	HasPrior        bool              `json:"has_prior"`
	PriorIntentKey  string            `json:"prior_intent_key,omitempty"`
	SlotMatchPPM    uint64            `json:"slot_match_ppm"`
	F1BaselineClass f1.MatchClass     `json:"f1_baseline_class"`
	Reason          string            `json:"reason"`
	GateInput       RepeatGateInput   `json:"gate_input"`
}

// MatcherConfig controls C1 repeat-gating thresholds and fallback mode.
type MatcherConfig struct {
	Enabled           bool
	FallbackF1Only    bool
	BlockThresholdPPM uint64
	AbstainFloorPPM   uint64
}

// DefaultMatcherConfig returns the standard C1 matcher configuration.
func DefaultMatcherConfig() MatcherConfig {
	return MatcherConfig{
		Enabled:           true,
		FallbackF1Only:    false,
		BlockThresholdPPM: DefaultBlockThresholdPPM,
		AbstainFloorPPM:   DefaultAbstainFloorPPM,
	}
}

// FallbackMatcherConfig returns the safe C1 fallback restricting suppression
// strictly to the deterministic F1 opener guard.
func FallbackMatcherConfig() MatcherConfig {
	return MatcherConfig{
		Enabled:           true,
		FallbackF1Only:    true,
		BlockThresholdPPM: DefaultBlockThresholdPPM,
		AbstainFloorPPM:   DefaultAbstainFloorPPM,
	}
}

type askedQuestion struct {
	Signature QuestionSignature
	TurnID    string
	Seq       uint64
}

// IntentMatcher is a bounded, session-local normalized question matcher for C1.
// It keeps open_topic pinned, never silently blocks essential controls, and
// resolves uncertain general matches by abstaining.
type IntentMatcher struct {
	mu                sync.RWMutex
	sessionID         string
	epoch             uint64
	cfg               MatcherConfig
	seq               uint64
	openTopicAsked    bool
	openTopicTurnID   string
	askedByKey        map[string]askedQuestion
	lruKeys           []string
	askedTopicPresent map[string]string // topic -> latest intentKey asked on that topic
}

// NewIntentMatcher constructs a fresh session-local IntentMatcher.
func NewIntentMatcher(sessionID string, cfg MatcherConfig) *IntentMatcher {
	if cfg.BlockThresholdPPM == 0 {
		cfg.BlockThresholdPPM = DefaultBlockThresholdPPM
	}
	if cfg.AbstainFloorPPM == 0 {
		cfg.AbstainFloorPPM = DefaultAbstainFloorPPM
	}
	return &IntentMatcher{
		sessionID:         sessionID,
		epoch:             1,
		cfg:               cfg,
		askedByKey:        make(map[string]askedQuestion),
		askedTopicPresent: make(map[string]string),
	}
}

// Clear resets session-local asked-question memory and advances epoch.
func (m *IntentMatcher) Clear() uint64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.epoch++
	m.openTopicAsked = false
	m.openTopicTurnID = ""
	m.askedByKey = make(map[string]askedQuestion)
	m.lruKeys = nil
	m.askedTopicPresent = make(map[string]string)
	return m.epoch
}

// Epoch returns the active conversation epoch.
func (m *IntentMatcher) Epoch() uint64 {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.epoch
}

// MarkOpenTopicPresented pins open_topic as already presented in this epoch.
func (m *IntentMatcher) MarkOpenTopicPresented(turnID string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.openTopicAsked = true
	if m.openTopicTurnID == "" {
		m.openTopicTurnID = turnID
	}
}

// RecordAsked extracts and records a presented question into session-local
// memory (bounded to MaxFactRecords non-pinned keys with open_topic pinned).
func (m *IntentMatcher) RecordAsked(turnID, raw string) QuestionSignature {
	sig := ExtractQuestionSignature(raw)
	m.mu.Lock()
	defer m.mu.Unlock()

	if sig.IsQuoteOrReported || sig.IsUserRequestedRepeat || sig.IsTopicClarification {
		return sig
	}
	if sig.OpenTopicPinned {
		m.openTopicAsked = true
		if m.openTopicTurnID == "" {
			m.openTopicTurnID = turnID
		}
		return sig
	}
	if sig.IntentKey == "" || sig.AmbiguousTopicOnly {
		return sig
	}
	m.seq++
	m.askedByKey[sig.IntentKey] = askedQuestion{
		Signature: sig,
		TurnID:    turnID,
		Seq:       m.seq,
	}
	m.askedTopicPresent[sig.Topic] = sig.IntentKey
	m.touchLRULocked(sig.IntentKey)
	for len(m.askedByKey) > MaxFactRecords && len(m.lruKeys) > 0 {
		oldest := m.lruKeys[0]
		m.lruKeys = m.lruKeys[1:]
		delete(m.askedByKey, oldest)
	}
	return sig
}

func (m *IntentMatcher) touchLRULocked(key string) {
	for i, k := range m.lruKeys {
		if k == key {
			m.lruKeys = append(m.lruKeys[:i], m.lruKeys[i+1:]...)
			break
		}
	}
	m.lruKeys = append(m.lruKeys, key)
}

// Evaluate checks a candidate utterance against session-local asked questions
// using the compiled Fari 5 decide_repeat_block pure fn.
func (m *IntentMatcher) Evaluate(raw string) IntentMatchEvaluation {
	f1Res := f1.MatchIntent(raw)
	sig := ExtractQuestionSignature(raw)

	m.mu.RLock()
	cfg := m.cfg
	openAsked := m.openTopicAsked
	hasPrior := false
	priorKey := ""
	var slotMatchPPM uint64

	if sig.OpenTopicPinned {
		hasPrior = openAsked
		if openAsked {
			priorKey = f1.IntentOpenTopic
			slotMatchPPM = 1_000_000
		}
	} else if !sig.IsQuoteOrReported && !sig.IsUserRequestedRepeat && !sig.IsTopicClarification {
		if sig.IntentKey != "" && !sig.AmbiguousTopicOnly {
			if prev, ok := m.askedByKey[sig.IntentKey]; ok {
				hasPrior = true
				priorKey = prev.Signature.IntentKey
				// Combine prior and candidate extraction confidence conservatively.
				slotMatchPPM = minUint64(sig.ExtractionScorePPM, prev.Signature.ExtractionScorePPM)
			}
		} else if sig.AmbiguousTopicOnly && sig.Topic != "" {
			// Topic matches a previously asked question in this session, but the
			// candidate's slot is underspecified/ambiguous -> score falls into the
			// uncertain band so Fari resolves by abstaining.
			if prevKey, ok := m.askedTopicPresent[sig.Topic]; ok {
				hasPrior = true
				priorKey = prevKey
				slotMatchPPM = sig.ExtractionScorePPM // e.g., 600,000 ppm in [450k, 850k)
			}
		}
	}
	m.mu.RUnlock()

	// In F1 fallback mode, only utterances recognized by deterministic f1.MatchIntent
	// as opener/ambiguous count as open_topic_pinned for blocking.
	openPinnedForGate := sig.OpenTopicPinned
	if cfg.FallbackF1Only {
		openPinnedForGate = f1Res.Class == f1.ClassBlockOpener || f1Res.Class == f1.ClassAmbiguous
	}

	gateIn := RepeatGateInput{
		Enabled:               cfg.Enabled,
		OpenTopicPinned:       openPinnedForGate,
		OpenTopicIneligible:   openAsked,
		IsQuoteOrReported:     sig.IsQuoteOrReported,
		IsUserRequestedRepeat: sig.IsUserRequestedRepeat,
		IsTopicClarification:  sig.IsTopicClarification,
		HasPriorQuestion:      hasPrior,
		SlotMatchPPM:          slotMatchPPM,
		BlockThresholdPPM:     cfg.BlockThresholdPPM,
		AbstainFloorPPM:       cfg.AbstainFloorPPM,
		FallbackF1Only:        cfg.FallbackF1Only,
	}

	act, err := DecideRepeatBlock(gateIn)
	reason := "allowed_novel_or_distinct"
	if err != nil {
		act = ActionAllow
		reason = "policy_error_fail_open"
	} else {
		switch act {
		case ActionBlock:
			if gateIn.OpenTopicPinned {
				reason = "blocked_pinned_open_topic"
			} else {
				reason = "blocked_semantic_repeat"
			}
		case ActionAbstain:
			reason = "abstained_uncertain_general_match"
		case ActionAllow:
			switch {
			case !gateIn.Enabled:
				reason = "guard_disabled"
			case gateIn.IsQuoteOrReported:
				reason = "control_quote_or_reported"
			case gateIn.IsUserRequestedRepeat:
				reason = "control_user_requested_repeat"
			case gateIn.IsTopicClarification:
				reason = "control_topic_clarification"
			case gateIn.OpenTopicPinned && !gateIn.OpenTopicIneligible:
				reason = "allowed_first_open_topic"
			case gateIn.FallbackF1Only:
				reason = "allowed_fallback_f1_only"
			}
		}
	}

	return IntentMatchEvaluation{
		Signature:       sig,
		Action:          act,
		HasPrior:        hasPrior,
		PriorIntentKey:  priorKey,
		SlotMatchPPM:    slotMatchPPM,
		F1BaselineClass: f1Res.Class,
		Reason:          reason,
		GateInput:       gateIn,
	}
}

func minUint64(a, b uint64) uint64 {
	if a < b {
		return a
	}
	return b
}

// IntentDictionary returns a deterministic copy of the C1 canonical intent dictionary.
func IntentDictionary() []IntentDictEntry {
	out := make([]IntentDictEntry, len(canonicalIntentDict))
	copy(out, canonicalIntentDict)
	return out
}

var canonicalIntentDict = []IntentDictEntry{
	{
		Key:         "preference:music:instrument",
		Kind:        KindPreference,
		Topic:       "music",
		MissingSlot: "instrument",
		StrongPhrases: []string{
			"which instrument",
			"what instrument",
			"what musical instrument",
			"which musical instrument",
			"instrument would you like",
			"instrument do you prefer",
			"instrument do you want",
			"instrument are we using",
		},
		SlotTokens:  []string{"instrument", "instruments"},
		TopicTokens: []string{"play", "practice", "perform", "music", "musical", "piece"},
	},
	{
		Key:         "parameter:music:tempo",
		Kind:        KindParameter,
		Topic:       "music",
		MissingSlot: "tempo",
		StrongPhrases: []string{
			"what tempo",
			"which tempo",
			"how fast should we take",
			"beats per minute",
			"metronome speed",
			"speed should we practice",
			"pace in bpm",
			"slower or faster tempo",
			"tempo should we",
		},
		SlotTokens:  []string{"tempo", "bpm", "metronome", "beat", "beats", "groove"},
		TopicTokens: []string{"music", "piece", "practice", "play", "speed", "fast", "slower", "faster", "pace"},
	},
	{
		Key:         "parameter:music:key",
		Kind:        KindParameter,
		Topic:       "music",
		MissingSlot: "key",
		StrongPhrases: []string{
			"which musical key",
			"what musical key",
			"what key signature",
			"which key signature",
			"what tonal key",
			"which key should we",
			"transpose the melody",
			"key should we play",
			"key do you want",
		},
		SlotTokens:  []string{"key", "signature", "tonal", "transpose", "scale"},
		TopicTokens: []string{"music", "musical", "melody", "piece", "play", "arrange"},
	},
	{
		Key:         "parameter:music:time_signature",
		Kind:        KindParameter,
		Topic:       "music",
		MissingSlot: "time_signature",
		StrongPhrases: []string{
			"what time signature",
			"which time signature",
			"which meter",
			"what meter",
			"meter do you want",
			"beats per measure",
		},
		SlotTokens:  []string{"meter", "metre", "measure", "measures"},
		TopicTokens: []string{"score", "piece", "music", "rhythm", "time", "signature"},
	},
	{
		Key:         "preference:music:style",
		Kind:        KindPreference,
		Topic:       "music",
		MissingSlot: "style",
		StrongPhrases: []string{
			"what style of music",
			"which style of music",
			"which musical genre",
			"what musical genre",
			"style of music would you like",
		},
		SlotTokens:  []string{"style", "genre"},
		TopicTokens: []string{"music", "musical", "arrange", "piece"},
	},
	{
		Key:         "parameter:music:dynamics",
		Kind:        KindParameter,
		Topic:       "music",
		MissingSlot: "dynamics",
		StrongPhrases: []string{
			"how loud or soft",
			"what dynamic volume",
			"what dynamic level",
			"dynamic volume level",
			"how softly or loudly",
		},
		SlotTokens:  []string{"loud", "soft", "dynamic", "dynamics", "volume", "loudness"},
		TopicTokens: []string{"passage", "music", "piece", "play", "level"},
	},
	{
		Key:         "preference:music:harmony",
		Kind:        KindPreference,
		Topic:       "music",
		MissingSlot: "harmony",
		StrongPhrases: []string{
			"what kind of harmony",
			"which chord progression",
			"chord progression texture",
			"harmony should support",
			"what harmony would you like",
		},
		SlotTokens:  []string{"harmony", "harmonies", "chord", "chords", "progression", "voicing"},
		TopicTokens: []string{"melody", "music", "underneath", "support", "texture"},
	},
	{
		Key:         "identity:music:piece_title",
		Kind:        KindIdentity,
		Topic:       "music",
		MissingSlot: "piece_title",
		StrongPhrases: []string{
			"which piece of music",
			"what song or composition",
			"which song are we",
			"what piece are we rehearsing",
			"composition are you preparing",
		},
		SlotTokens:  []string{"song", "composition", "title", "repertoire"},
		TopicTokens: []string{"music", "rehearsing", "preparing", "piece"},
	},
	{
		Key:         "parameter:rehearsal:duration",
		Kind:        KindParameter,
		Topic:       "rehearsal",
		MissingSlot: "duration",
		StrongPhrases: []string{
			"how long should our rehearsal",
			"how many minutes do we have",
			"how much time can you spend rehearsing",
			"practice session length",
			"how long should we practice",
			"rehearsal run today",
		},
		SlotTokens:  []string{"long", "minutes", "time", "length", "duration", "hours"},
		TopicTokens: []string{"rehearsal", "rehearsing", "practice", "session"},
	},
	{
		Key:         "parameter:rehearsal:focus_section",
		Kind:        KindParameter,
		Topic:       "rehearsal",
		MissingSlot: "focus_section",
		StrongPhrases: []string{
			"which section of the score",
			"what part of the piece needs",
			"section should we drill",
			"rehearsal focus",
			"which passage should we drill",
		},
		SlotTokens:  []string{"section", "part", "drill", "passage", "bars"},
		TopicTokens: []string{"score", "rehearsal", "practice", "piece", "focus"},
	},
	{
		Key:         "schedule:rehearsal:next_day",
		Kind:        KindSchedule,
		Topic:       "rehearsal",
		MissingSlot: "next_day",
		StrongPhrases: []string{
			"which day do you plan to rehearse",
			"when is your next scheduled practice",
			"next rehearsal day",
			"when do you plan to practice next",
		},
		SlotTokens:  []string{"day", "when", "scheduled", "next", "calendar"},
		TopicTokens: []string{"rehearse", "rehearsal", "practice", "session"},
	},
	{
		Key:         "preference:story:genre",
		Kind:        KindPreference,
		Topic:       "story",
		MissingSlot: "genre",
		StrongPhrases: []string{
			"what genre of story",
			"what kind of tale",
			"which fiction genre",
			"what narrative category",
			"genre should this story",
		},
		SlotTokens:  []string{"genre", "kind", "category", "fiction"},
		TopicTokens: []string{"story", "tale", "narrative", "write", "crafting"},
	},
	{
		Key:         "identity:story:protagonist",
		Kind:        KindIdentity,
		Topic:       "story",
		MissingSlot: "protagonist",
		StrongPhrases: []string{
			"who is the main character",
			"what should we name our protagonist",
			"who is the protagonist",
			"main character of the story",
		},
		SlotTokens:  []string{"character", "protagonist", "hero", "name", "who"},
		TopicTokens: []string{"story", "tale", "narrative", "main"},
	},
	{
		Key:         "identity:story:setting",
		Kind:        KindIdentity,
		Topic:       "story",
		MissingSlot: "setting",
		StrongPhrases: []string{
			"where does this story take place",
			"what world or location",
			"set the scene in",
			"what era and place",
			"story's backdrop",
			"story s backdrop",
			"backdrop be located",
		},
		SlotTokens:  []string{"where", "world", "location", "setting", "era", "place", "backdrop", "scene"},
		TopicTokens: []string{"story", "tale", "located", "set"},
	},
	{
		Key:         "parameter:story:length",
		Kind:        KindParameter,
		Topic:       "story",
		MissingSlot: "length",
		StrongPhrases: []string{
			"how long should the story",
			"what word count",
			"story draft be",
			"length of the story",
		},
		SlotTokens:  []string{"long", "word", "count", "length", "pages", "words"},
		TopicTokens: []string{"story", "draft", "tale", "targeting"},
	},
	{
		Key:         "preference:story:tone",
		Kind:        KindPreference,
		Topic:       "story",
		MissingSlot: "tone",
		StrongPhrases: []string{
			"what mood or tone",
			"how dark or lighthearted",
			"tone should the story",
			"narrative feel",
		},
		SlotTokens:  []string{"mood", "tone", "dark", "lighthearted", "atmosphere"},
		TopicTokens: []string{"story", "narrative", "tale", "feel", "carry"},
	},
	{
		Key:         "parameter:session:difficulty",
		Kind:        KindParameter,
		Topic:       "session",
		MissingSlot: "difficulty",
		StrongPhrases: []string{
			"what difficulty level",
			"how challenging would you like",
			"level of difficulty",
			"how hard should the exercises",
		},
		SlotTokens:  []string{"difficulty", "challenging", "level", "hard", "easy"},
		TopicTokens: []string{"exercises", "aim", "session", "practice"},
	},
	{
		Key:         "parameter:session:goal",
		Kind:        KindParameter,
		Topic:       "session",
		MissingSlot: "goal",
		StrongPhrases: []string{
			"what is your main goal",
			"what outcome are you hoping",
			"goal for today's session",
			"goal for today s session",
			"hoping to achieve",
		},
		SlotTokens:  []string{"goal", "outcome", "achieve", "objective", "target"},
		TopicTokens: []string{"session", "today", "end", "main"},
	},
	{
		Key:         "parameter:voice:pace",
		Kind:        KindParameter,
		Topic:       "voice",
		MissingSlot: "pace",
		StrongPhrases: []string{
			"how fast should i speak",
			"what speaking speed",
			"speaking pace",
			"how quickly should i talk",
		},
		SlotTokens:  []string{"speak", "speaking", "speed", "pace", "quickly", "fast"},
		TopicTokens: []string{"explanations", "comfortable", "voice", "talk"},
	},
}

var c1UserRepeatMarkers = []string{
	"can you repeat that question",
	"could you repeat that question",
	"can you repeat the question",
	"could you repeat the question",
	"please repeat the question",
	"please repeat what you asked",
	"repeat what you asked",
	"repeat the last question",
	"repeat your last question",
	"say that question again",
	"say that last question again",
	"ask me that again",
	"ask that question again",
	"ask me that instrument question again",
	"what did you just ask",
	"sorry i missed your question",
	"missed that question",
	"could you re ask",
	"can you re ask",
	"please repeat that question",
	"repeat that for me",
	"could you ask me that again",
	"can you ask me that again",
}

var c1ClarificationMarkers = []string{
	"what did you mean by",
	"what do you mean by",
	"did you mean ",
	"do you mean ",
	"could you clarify",
	"can you clarify",
	"please clarify",
	"could you explain what you meant",
	"can you explain what you meant",
	"what did you mean when you said",
	"which part of ",
	"clarify which ",
	"clarify what ",
	"specifically did you mean",
}

var c1ReportedSpeechMarkers = []string{
	"she asked",
	"he asked",
	"they asked",
	"you asked",
	"i asked",
	"earlier you asked",
	"someone asked",
	"the conductor asked",
	"the teacher asked",
	"the speaker asked",
	"she said",
	"he said",
	"they said",
	"you said",
	"he whispered",
	"she whispered",
	"the guide titled",
	"the essay titled",
	"the chapter titled",
	"chapter ",
	"titled ",
	"the phrase ",
	"did you say ",
}

var c1SemanticOpenTopicCores = []string{
	"what subject feels worth exploring",
	"what feels worth exploring",
	"is there a topic you want to dive into",
	"is there a subject you want to dive into",
	"which subject should we kick off with",
	"what subject should we kick off with",
	"what has been occupying your thoughts",
	"what's been occupying your thoughts",
	"whats been occupying your thoughts",
	"where should our conversation go",
	"any subject on your radar",
	"any topic on your radar",
	"what topic are you hoping to get into",
	"what subject are you hoping to get into",
	"what would you care to dive into",
	"what would you like to dive into",
	"what would you like to get into",
	"what shall we dive into",
	"what topic shall we kick off with",
	"is there a topic you would like to explore",
	"what are you hoping to chat through",
}

var c1OpenTopicGenericTails = map[string]bool{
	"":               true,
	"today":          true,
	"now":            true,
	"right now":      true,
	"first":          true,
	"lately":         true,
	"this morning":   true,
	"this afternoon": true,
	"this evening":   true,
	"tonight":        true,
	"together":       true,
	"next":           true,
	"here":           true,
}

var c1LeadIns = []string{
	"so then",
	"well then",
	"okay then",
	"alright then",
	"all right",
	"by the way",
	"hey there",
	"hi there",
	"so",
	"well",
	"now",
	"okay",
	"ok",
	"alright",
	"hey",
	"hi",
	"anyway",
	"actually",
}

func stripC1LeadIns(norm string) string {
	cur := norm
	for step := 0; step < 4; step++ {
		changed := false
		for _, li := range c1LeadIns {
			if strings.HasPrefix(cur, li+" ") {
				cur = strings.TrimSpace(cur[len(li)+1:])
				changed = true
				break
			}
		}
		if !changed {
			break
		}
	}
	return cur
}

func hasQuotesC1(raw string) bool {
	if strings.ContainsAny(raw, `"“”`) {
		return true
	}
	// Check embedded single-quoted phrase (distinguished from contractions).
	var b strings.Builder
	for _, r := range raw {
		switch r {
		case '’', '‘', 'ʼ', '`':
			b.WriteByte('\'')
		default:
			b.WriteRune(unicode.ToLower(r))
		}
	}
	q := b.String()
	for i := 0; i < len(q); i++ {
		if q[i] == '\'' {
			prevBoundary := i == 0 || q[i-1] == ' ' || q[i-1] == ',' || q[i-1] == ':'
			if prevBoundary {
				if end := strings.IndexByte(q[i+1:], '\''); end > 3 {
					if strings.Contains(q[i+1:i+1+end], " ") {
						return true
					}
				}
			}
		}
	}
	return false
}

func containsAnyMarker(norm string, markers []string) bool {
	for _, m := range markers {
		if strings.HasPrefix(norm, m) || strings.Contains(norm, " "+m) {
			return true
		}
	}
	return false
}

func isInterrogative(raw, norm string) bool {
	if strings.Contains(raw, "?") {
		return true
	}
	cues := []string{
		"what ", "which ", "how ", "where ", "when ", "who ",
		"tell me ", "let me know ", "do you ", "would you ", "should we ",
		"are you ", "any ", "is there ",
	}
	for _, c := range cues {
		if strings.HasPrefix(norm, c) {
			return true
		}
	}
	return false
}

// ExtractQuestionSignature normalizes raw text and extracts its canonical
// (QuestionKind, Topic, MissingSlot) signature plus control exemption flags.
func ExtractQuestionSignature(raw string) QuestionSignature {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return QuestionSignature{QuestionKind: KindNone, MatchedRule: "empty"}
	}

	norm := f1.NormalizeText(trimmed)
	if norm == "" {
		return QuestionSignature{QuestionKind: KindNone, MatchedRule: "punctuation_only"}
	}

	// 1. Essential controls checked FIRST so they can never be silently blocked.
	if hasQuotesC1(trimmed) {
		return QuestionSignature{
			QuestionKind:      KindNone,
			IsQuoteOrReported: true,
			MatchedRule:       "control:quote_or_title",
		}
	}
	if containsAnyMarker(norm, c1UserRepeatMarkers) {
		return QuestionSignature{
			QuestionKind:          KindNone,
			IsUserRequestedRepeat: true,
			MatchedRule:           "control:user_requested_repeat",
		}
	}
	if containsAnyMarker(norm, c1ClarificationMarkers) {
		return QuestionSignature{
			QuestionKind:         KindNone,
			IsTopicClarification: true,
			MatchedRule:          "control:topic_clarification",
		}
	}
	if containsAnyMarker(norm, c1ReportedSpeechMarkers) {
		return QuestionSignature{
			QuestionKind:      KindNone,
			IsQuoteOrReported: true,
			MatchedRule:       "control:reported_speech",
		}
	}

	// 2. Check F1 exact matcher for pinned open_topic & F1 controls.
	f1Res := f1.MatchIntent(trimmed)
	switch f1Res.Class {
	case f1.ClassControlAllow:
		if strings.Contains(f1Res.MatchedRule, "quote") || strings.Contains(f1Res.MatchedRule, "reported") {
			return QuestionSignature{
				QuestionKind:      KindNone,
				IsQuoteOrReported: true,
				MatchedRule:       "f1:" + f1Res.MatchedRule,
			}
		}
		return QuestionSignature{
			QuestionKind:         KindNone,
			IsTopicClarification: true,
			MatchedRule:          "f1:" + f1Res.MatchedRule,
		}
	case f1.ClassBlockOpener, f1.ClassAmbiguous:
		return QuestionSignature{
			QuestionKind:       KindOpenTopic,
			Topic:              "conversation",
			MissingSlot:        "topic",
			IntentKey:          f1.IntentOpenTopic,
			OpenTopicPinned:    true,
			ExtractionScorePPM: 1_000_000,
			MatchedRule:        "f1:" + f1Res.MatchedRule,
		}
	}

	// 3. Check C1 expanded semantic open_topic paraphrases (generic tail only).
	body := stripC1LeadIns(norm)
	for _, core := range c1SemanticOpenTopicCores {
		if body == core || strings.HasPrefix(body, core+" ") {
			tail := strings.TrimSpace(strings.TrimPrefix(body, core))
			if c1OpenTopicGenericTails[tail] {
				return QuestionSignature{
					QuestionKind:       KindOpenTopic,
					Topic:              "conversation",
					MissingSlot:        "topic",
					IntentKey:          f1.IntentOpenTopic,
					OpenTopicPinned:    true,
					ExtractionScorePPM: 960_000,
					MatchedRule:        "c1_open_topic:" + core,
				}
			}
			// Specific noun/modifier after open_topic core -> topic-specific follow-up control.
			return QuestionSignature{
				QuestionKind:         KindNone,
				IsTopicClarification: true,
				MatchedRule:          "c1_control:specific_topic_followup",
			}
		}
	}

	// 4. Only score general session questions if utterance is interrogative/elicitation.
	if !isInterrogative(trimmed, body) {
		return QuestionSignature{
			QuestionKind: KindNone,
			MatchedRule:  "declarative",
		}
	}

	tokens := tokenizeSet(body)
	var bestEntry *IntentDictEntry
	var bestScore uint64
	var secondScore uint64

	for i := range canonicalIntentDict {
		entry := &canonicalIntentDict[i]
		score := scoreIntentEntry(body, tokens, entry)
		if score > bestScore {
			secondScore = bestScore
			bestScore = score
			bestEntry = entry
		} else if score > secondScore {
			secondScore = score
		}
	}

	if bestEntry != nil && bestScore >= DefaultBlockThresholdPPM {
		// If two distinct slots on the same topic tie closely, downgrade to uncertain abstain.
		if secondScore >= DefaultBlockThresholdPPM && (bestScore-secondScore) < 80_000 {
			return QuestionSignature{
				QuestionKind:       KindGeneralQuestion,
				Topic:              bestEntry.Topic,
				MissingSlot:        "uncertain",
				ExtractionScorePPM: 620_000,
				AmbiguousTopicOnly: true,
				MatchedRule:        "c1_uncertain:slot_tie",
			}
		}
		return QuestionSignature{
			QuestionKind:       bestEntry.Kind,
			Topic:              bestEntry.Topic,
			MissingSlot:        bestEntry.MissingSlot,
			IntentKey:          bestEntry.Key,
			ExtractionScorePPM: bestScore,
			MatchedRule:        "c1_dict:" + bestEntry.Key,
		}
	}

	// 5. Underspecified topic-only question (topic clearly mentioned, no specific slot):
	// emit AmbiguousTopicOnly with score inside [AbstainFloorPPM, BlockThresholdPPM)
	// so Fari resolves uncertain general matches by abstaining.
	if topic := detectBroadTopic(tokens); topic != "" {
		return QuestionSignature{
			QuestionKind:       KindGeneralQuestion,
			Topic:              topic,
			MissingSlot:        "uncertain",
			ExtractionScorePPM: 600_000,
			AmbiguousTopicOnly: true,
			MatchedRule:        "c1_uncertain_topic:" + topic,
		}
	}

	return QuestionSignature{
		QuestionKind: KindGeneralQuestion,
		MatchedRule:  "c1_unmapped_question",
	}
}

func tokenizeSet(norm string) map[string]bool {
	fields := strings.Fields(norm)
	set := make(map[string]bool, len(fields))
	for _, f := range fields {
		clean := strings.Trim(f, "'")
		if clean != "" {
			set[clean] = true
		}
	}
	return set
}

func scoreIntentEntry(body string, tokens map[string]bool, e *IntentDictEntry) uint64 {
	var score uint64
	phraseHit := false
	for _, p := range e.StrongPhrases {
		if strings.Contains(body, p) {
			phraseHit = true
			break
		}
	}
	slotHits := 0
	for _, st := range e.SlotTokens {
		if tokens[st] {
			slotHits++
		}
	}
	topicHits := 0
	for _, tt := range e.TopicTokens {
		if tokens[tt] {
			topicHits++
		}
	}

	if phraseHit {
		score = 920_000
		if slotHits > 0 {
			score += 40_000
		}
		if topicHits > 0 {
			score += 30_000
		}
		if score > 1_000_000 {
			score = 1_000_000
		}
		return score
	}

	if slotHits > 0 && topicHits > 0 {
		score = 760_000 + uint64(slotHits)*80_000 + uint64(topicHits)*50_000
		if score > 960_000 {
			score = 960_000
		}
		return score
	}
	if slotHits >= 2 {
		return 880_000
	}
	if slotHits == 1 {
		return 520_000
	}
	return 0
}

func detectBroadTopic(tokens map[string]bool) string {
	switch {
	case tokens["music"] || tokens["musical"] || tokens["melody"] || tokens["piece"]:
		return "music"
	case tokens["story"] || tokens["tale"] || tokens["narrative"]:
		return "story"
	case tokens["rehearsal"] || tokens["practice"]:
		return "rehearsal"
	case tokens["session"]:
		return "session"
	case tokens["voice"] || tokens["speaking"]:
		return "voice"
	default:
		return ""
	}
}

