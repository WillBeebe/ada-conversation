package plan

import (
	"strings"
	"unicode"
)

const (
	// LegacyFirstClauseWordCap is the historical first-clause word cap.
	LegacyFirstClauseWordCap = 7

	// SyntacticMinClauseWords is the minimum substantive words for a syntactic cut.
	SyntacticMinClauseWords = 3

	// SyntacticMaxClauseWords bounds first-clause length before forcing a safe cut.
	SyntacticMaxClauseWords = 12

	// B1MinMedianOnsetGainMS is the SWARM.md B1 advancement threshold (>= 60 ms).
	B1MinMedianOnsetGainMS = 60.0

	// b1RenderSetupMS is the fixed TTS clause synthesis setup latency held identical
	// across all arms so paired comparisons isolate splitter behavior.
	b1RenderSetupMS = 40.0

	// b1SpokenWordMS is the deterministic spoken duration per word held identical
	// across all arms for computing meaningful word onset and inter-clause underruns.
	b1SpokenWordMS = 180.0
)

// SplitterMode identifies one of the three B1 clause-splitting strategies.
type SplitterMode string

const (
	ModeLegacy7Word       SplitterMode = "clauses_legacy_7w"
	ModePunctuationOnly   SplitterMode = "punctuation_only"
	ModeSyntacticBoundary SplitterMode = "syntactic_boundary"
)

// ClauseSplitter matches the historical provider.py streaming Clauses contract:
// incremental delta ingestion via Add, end-of-stream Flush, and Reset.
type ClauseSplitter interface {
	Name() string
	Add(delta string) []string
	Flush() []string
	Reset()
}

// NewSplitter constructs a deterministic ClauseSplitter for mode.
// Unknown modes fall back safely to ModeLegacy7Word.
func NewSplitter(mode SplitterMode) ClauseSplitter {
	switch mode {
	case ModePunctuationOnly:
		return NewPunctuationOnlySplitter()
	case ModeSyntacticBoundary:
		return NewSyntacticBoundarySplitter()
	default:
		return NewClausesLegacy()
	}
}

// NewB1Splitter provides an explicit feature switch for B1.
// When enabled is false, it returns the tested Ada 07 seven-word legacy fallback.
func NewB1Splitter(enabled bool) ClauseSplitter {
	if !enabled {
		return NewClausesLegacy()
	}
	return NewSyntacticBoundarySplitter()
}

// -----------------------------------------------------------------------------
// 1. ClausesLegacy — historical provider.py 7-word first-clause cap (fallback)
// -----------------------------------------------------------------------------

// ClausesLegacy implements the historical provider.py Clauses behavior:
// cuts on terminal punctuation followed by whitespace (or flush) and enforces
// the legacy seven-word cap on the first emitted clause.
type ClausesLegacy struct {
	buf          string
	emittedCount int
	firstCap     int
}

// NewClausesLegacy returns a ClausesLegacy splitter with the historical 7-word cap.
func NewClausesLegacy() *ClausesLegacy {
	return &ClausesLegacy{firstCap: LegacyFirstClauseWordCap}
}

func (s *ClausesLegacy) Name() string { return string(ModeLegacy7Word) }

func (s *ClausesLegacy) Reset() {
	s.buf = ""
	s.emittedCount = 0
}

func (s *ClausesLegacy) Add(delta string) []string {
	if delta == "" {
		return nil
	}
	s.buf += delta
	var out []string

	for {
		// Check for terminal punctuation followed by whitespace.
		cutIdx := findLegacyPunctCut(s.buf)
		if cutIdx > 0 {
			candidate := strings.TrimSpace(s.buf[:cutIdx])
			wc := countWords(candidate)
			if CanCutLegacyClause(true, wc, s.emittedCount == 0, s.firstCap) {
				out = append(out, candidate)
				s.emittedCount++
				s.buf = strings.TrimLeft(s.buf[cutIdx:], " \t")
				continue
			}
		}

		// On the first clause, enforce the legacy 7-word cap once word 7 is bounded.
		if s.emittedCount == 0 {
			if prefix, rest, ok := splitAtWordCap(s.buf, s.firstCap); ok {
				wc := countWords(prefix)
				if CanCutLegacyClause(false, wc, true, s.firstCap) {
					out = append(out, prefix)
					s.emittedCount++
					s.buf = rest
					continue
				}
			}
		}
		break
	}
	return out
}

func (s *ClausesLegacy) Flush() []string {
	rem := strings.TrimSpace(s.buf)
	s.buf = ""
	if rem == "" {
		return nil
	}
	s.emittedCount++
	return []string{rem}
}

func findLegacyPunctCut(s string) int {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c == '\n' {
			return i + 1
		}
		if c == '.' || c == '!' || c == '?' || c == ';' {
			if i+1 < len(s) && (s[i+1] == ' ' || s[i+1] == '\t' || s[i+1] == '\n') {
				return i + 1
			}
		}
	}
	return -1
}

// splitAtWordCap returns the first cap whitespace-delimited words once a
// whitespace boundary (or end-of-word punctuation) follows the cap-th word.
func splitAtWordCap(s string, capWords int) (string, string, bool) {
	trimmedLeft := strings.TrimLeft(s, " \t\n")
	if trimmedLeft == "" {
		return "", s, false
	}
	words := 0
	inWord := false
	for i := 0; i < len(trimmedLeft); i++ {
		isSpace := trimmedLeft[i] == ' ' || trimmedLeft[i] == '\t' || trimmedLeft[i] == '\n'
		if !isSpace && !inWord {
			inWord = true
			words++
		} else if isSpace && inWord {
			inWord = false
			if words == capWords {
				return strings.TrimSpace(trimmedLeft[:i]), strings.TrimLeft(trimmedLeft[i:], " \t"), true
			}
		}
	}
	return "", s, false
}

// -----------------------------------------------------------------------------
// 2. PunctuationOnlySplitter — naive punctuation boundary splitter
// -----------------------------------------------------------------------------

// PunctuationOnlySplitter cuts immediately on any punctuation mark
// (., !, ?, ;, :, ,, \n) without decimal, honorific, quote, negation,
// conditional, or filler protection.
type PunctuationOnlySplitter struct {
	buf string
}

// NewPunctuationOnlySplitter creates a punctuation-only clause splitter.
func NewPunctuationOnlySplitter() *PunctuationOnlySplitter {
	return &PunctuationOnlySplitter{}
}

func (s *PunctuationOnlySplitter) Name() string { return string(ModePunctuationOnly) }

func (s *PunctuationOnlySplitter) Reset() { s.buf = "" }

func (s *PunctuationOnlySplitter) Add(delta string) []string {
	if delta == "" {
		return nil
	}
	s.buf += delta
	var out []string
	for {
		idx := strings.IndexAny(s.buf, ".!?;:,\n")
		if idx < 0 {
			break
		}
		part := strings.TrimSpace(s.buf[:idx+1])
		s.buf = strings.TrimLeft(s.buf[idx+1:], " \t")
		if part != "" {
			out = append(out, part)
		}
	}
	return out
}

func (s *PunctuationOnlySplitter) Flush() []string {
	rem := strings.TrimSpace(s.buf)
	s.buf = ""
	if rem == "" {
		return nil
	}
	return []string{rem}
}

// -----------------------------------------------------------------------------
// 3. SyntacticBoundarySplitter — Fari-governed syntactic clause splitter
// -----------------------------------------------------------------------------

// SyntacticBoundarySplitter cuts at clean, substantive syntactic boundaries
// governed by the compiled Fari 5 can_cut_clause policy. It protects decimals
// and numbers, proper names/titles, quotations, negations, and conditional
// premises, and strips discourse-filler-only openings on the first clause.
type SyntacticBoundarySplitter struct {
	buf          string
	emittedCount int
	fillerDone   bool
	minWords     int
	maxWords     int
}

// NewSyntacticBoundarySplitter creates a syntactic boundary splitter backed by Fari 5.
func NewSyntacticBoundarySplitter() *SyntacticBoundarySplitter {
	return &SyntacticBoundarySplitter{
		minWords: SyntacticMinClauseWords,
		maxWords: SyntacticMaxClauseWords,
	}
}

func (s *SyntacticBoundarySplitter) Name() string { return string(ModeSyntacticBoundary) }

func (s *SyntacticBoundarySplitter) Reset() {
	s.buf = ""
	s.emittedCount = 0
	s.fillerDone = false
}

var leadingFillerPhrases = map[string]bool{
	"sure":           true,
	"well":           true,
	"okay":           true,
	"ok":             true,
	"certainly":      true,
	"absolutely":     true,
	"alright":        true,
	"of course":      true,
	"good question":  true,
	"great question": true,
}

var honorificTitles = map[string]bool{
	"dr.":   true,
	"mr.":   true,
	"mrs.":  true,
	"ms.":   true,
	"prof.": true,
	"st.":   true,
	"sr.":   true,
	"jr.":   true,
	"mt.":   true,
	"ft.":   true,
}

var negationCues = map[string]bool{
	"not":       true,
	"never":     true,
	"no":        true,
	"cannot":    true,
	"can't":     true,
	"don't":     true,
	"won't":     true,
	"shouldn't": true,
	"mustn't":   true,
	"without":   true,
	"neither":   true,
	"nor":       true,
	"avoid":     true,
}

var conditionalStarters = map[string]bool{
	"if":       true,
	"unless":   true,
	"whenever": true,
	"provided": true,
	"assuming": true,
	"when":     true,
}

var clauseBoundaryStarters = map[string]bool{
	"because":  true,
	"although": true,
	"while":    true,
	"whereas":  true,
	"since":    true,
	"before":   true,
	"after":    true,
	"until":    true,
	"which":    true,
	"where":    true,
	"then":     true,
	"and":      true,
	"but":      true,
	"so":       true,
	"yet":      true,
	"or":       true,
}

var quotativeVerbs = map[string]bool{
	"said":      true,
	"says":      true,
	"whispered": true,
	"warns":     true,
	"warned":    true,
	"writes":    true,
	"wrote":     true,
	"asked":     true,
	"asks":      true,
	"notes":     true,
	"noted":     true,
	"told":      true,
	"replied":   true,
	"shouted":   true,
	"marked":    true,
	"reads":     true,
}

var danglingTailWords = map[string]bool{
	"the": true, "a": true, "an": true, "to": true, "of": true,
	"in": true, "on": true, "at": true, "for": true, "with": true,
	"from": true, "into": true, "by": true, "as": true, "about": true,
	"before": true, "after": true, "because": true, "while": true, "if": true,
	"unless": true, "when": true, "whenever": true, "and": true, "but": true,
	"or": true, "nor": true, "so": true, "yet": true, "that": true,
	"which": true, "who": true, "whose": true, "not": true, "never": true,
	"must": true, "should": true, "would": true, "could": true, "will": true,
	"can": true, "do": true, "does": true, "did": true, "is": true,
	"are": true, "was": true, "were": true, "be": true, "very": true,
	"more": true, "most": true, "every": true, "each": true, "its": true,
	"their": true, "your": true, "our": true, "my": true, "his": true,
	"her": true, "this": true, "these": true, "those": true, "any": true,
}

var unitWords = map[string]bool{
	"hertz": true, "hz": true, "degrees": true, "celsius": true, "fahrenheit": true,
	"beats": true, "bpm": true, "volts": true, "meters": true, "seconds": true,
	"minutes": true, "percent": true, "kilometers": true, "grams": true, "liters": true,
	"measures": true, "bars": true, "inches": true, "feet": true, "watts": true,
}

func (s *SyntacticBoundarySplitter) Add(delta string) []string {
	if delta == "" {
		return nil
	}
	s.buf += delta
	var out []string

	// Strip pure conversational filler prefix before emitting the first clause.
	if s.emittedCount == 0 && !s.fillerDone {
		if stripped, done := stripLeadingFiller(s.buf); done {
			s.buf = stripped
			s.fillerDone = true
		}
	}

	for {
		cutPrefix, cutRest, ok := s.findNextSyntacticCut(s.buf)
		if !ok {
			break
		}
		out = append(out, cutPrefix)
		s.emittedCount++
		s.fillerDone = true
		s.buf = cutRest
	}
	return out
}

func (s *SyntacticBoundarySplitter) Flush() []string {
	if s.emittedCount == 0 && !s.fillerDone {
		if stripped, done := stripLeadingFiller(s.buf); done && strings.TrimSpace(stripped) != "" {
			s.buf = stripped
		}
		s.fillerDone = true
	}
	rem := strings.TrimSpace(s.buf)
	s.buf = ""
	if rem == "" {
		return nil
	}
	s.emittedCount++
	return []string{rem}
}

// stripLeadingFiller strips a leading discourse filler ("Sure,", "Well,",
// "Okay,", "Certainly,", "Of course,") once punctuated and followed by a space.
// Returns (remaining, resolved). If resolved is true, no further filler check is needed.
func stripLeadingFiller(buf string) (string, bool) {
	trimmed := strings.TrimLeft(buf, " \t\n")
	if trimmed == "" {
		return buf, false
	}
	// Check if a punctuation delimiter appears in the first 24 bytes.
	limit := len(trimmed)
	if limit > 24 {
		limit = 24
	}
	for i := 0; i < limit; i++ {
		c := trimmed[i]
		if c == ',' || c == '!' || c == '.' || c == ':' {
			head := strings.ToLower(strings.TrimSpace(trimmed[:i]))
			if leadingFillerPhrases[head] {
				if i+1 < len(trimmed) && (trimmed[i+1] == ' ' || trimmed[i+1] == '\t') {
					return strings.TrimLeft(trimmed[i+1:], " \t"), true
				}
				// Wait for trailing whitespace to confirm end of filler token.
				return buf, false
			}
			return buf, true
		}
	}
	// Once 3 words arrive without a filler delimiter, it is not a filler opener.
	if countWords(trimmed) >= 3 {
		return buf, true
	}
	// Check if first word cannot start any filler phrase.
	fields := strings.Fields(trimmed)
	if len(fields) >= 1 {
		w0 := strings.ToLower(strings.TrimRight(fields[0], ",.!:;"))
		if !leadingFillerPhrases[w0] && w0 != "of" && w0 != "good" && w0 != "great" {
			// If we already have a space after word 0, we know it isn't a filler.
			if strings.ContainsRune(trimmed, ' ') {
				return buf, true
			}
		}
	}
	return buf, false
}

// findNextSyntacticCut evaluates candidate boundaries in buf via Fari CanCutClause.
func (s *SyntacticBoundarySplitter) findNextSyntacticCut(buf string) (string, string, bool) {
	trimmed := strings.TrimLeft(buf, " \t\n")
	if trimmed == "" {
		return "", buf, false
	}

	// Candidate 1: Strong terminal punctuation (., !, ?, ;, \n) followed by whitespace
	// (so decimals like "3.14" and trailing period waiting for digits are never split).
	for i := 0; i < len(trimmed); i++ {
		c := trimmed[i]
		if c == '.' || c == '!' || c == '?' || c == ';' || c == '\n' {
			// Require whitespace after punctuation (except newline) to confirm token end.
			if c != '\n' {
				if i+1 >= len(trimmed) {
					continue
				}
				next := trimmed[i+1]
				if next == '"' {
					if i+2 >= len(trimmed) || (trimmed[i+2] != ' ' && trimmed[i+2] != '\t' && trimmed[i+2] != '\n') {
						continue
					}
					i++ // include closing ASCII quote in the clause
				} else if strings.HasPrefix(trimmed[i+1:], "”") {
					qLen := len("”")
					if i+1+qLen >= len(trimmed) || (trimmed[i+1+qLen] != ' ' && trimmed[i+1+qLen] != '\t' && trimmed[i+1+qLen] != '\n') {
						continue
					}
					i += qLen // include closing curly quote in the clause
				} else if next != ' ' && next != '\t' && next != '\n' {
					continue
				}
			}
			prefix := strings.TrimSpace(trimmed[:i+1])
			rest := strings.TrimLeft(trimmed[i+1:], " \t")
			if s.approveCut(prefix, rest, true) {
				return prefix, rest, true
			}
		}
	}

	// Candidate 2: Clause-level comma followed by whitespace.
	for i := 0; i < len(trimmed); i++ {
		if trimmed[i] != ',' {
			continue
		}
		if i+1 >= len(trimmed) || (trimmed[i+1] != ' ' && trimmed[i+1] != '\t') {
			continue
		}
		prefix := strings.TrimSpace(trimmed[:i+1])
		rest := strings.TrimLeft(trimmed[i+1:], " \t")
		if s.approveCut(prefix, rest, true) {
			return prefix, rest, true
		}
	}

	// Candidate 3: Pre-subordinator / pre-conjunction syntactic boundary.
	// When a new word begins a subordinate/coordinate clause (e.g. "because",
	// "before", "while", "then", "which", "and", "but", "so"), cut cleanly
	// BEFORE that starter word if the preceding prefix satisfies Fari CanCutClause.
	words, spans := scanWordSpans(trimmed)
	if len(words) >= s.minWords+1 {
		for wi := s.minWords; wi < len(words); wi++ {
			nextWordLower := cleanWord(words[wi])
			if !clauseBoundaryStarters[nextWordLower] {
				continue
			}
			// Do not split "X and Y" inside a short paired phrase like "soft and steady"
			// or "bread and butter" unless the preceding clause is already >= 4 words.
			if (nextWordLower == "and" || nextWordLower == "or") && wi < 4 {
				continue
			}
			prefix := strings.TrimSpace(trimmed[:spans[wi].start])
			rest := strings.TrimLeft(trimmed[spans[wi].start:], " \t")
			if s.approveCut(prefix, rest, true) {
				return prefix, rest, true
			}
		}
	}

	// Candidate 4: Bounded max-words safety cap when a long clause exceeds maxWords
	// without punctuation; pick the latest safe boundary <= maxWords.
	if len(words) > s.maxWords {
		for wi := s.maxWords; wi >= s.minWords; wi-- {
			prefix := strings.TrimSpace(trimmed[:spans[wi].start])
			rest := strings.TrimLeft(trimmed[spans[wi].start:], " \t")
			if s.approveCut(prefix, rest, true) {
				return prefix, rest, true
			}
		}
	}

	return "", buf, false
}

// approveCut inspects prefix & lookahead rest to populate ClauseCutInput and
// delegates the final yes/no decision strictly to Fari CanCutClause.
func (s *SyntacticBoundarySplitter) approveCut(prefix, rest string, boundaryCandidate bool) bool {
	words := strings.Fields(prefix)
	wc := len(words)
	if wc == 0 {
		return false
	}

	lastRaw := words[wc-1]
	lastClean := cleanWord(lastRaw)
	nextWords := strings.Fields(rest)
	nextRaw := ""
	nextClean := ""
	if len(nextWords) > 0 {
		nextRaw = nextWords[0]
		nextClean = cleanWord(nextRaw)
	}

	in := ClauseCutInput{
		SyntacticComplete:        boundaryCandidate && !isDanglingBoundary(words, lastRaw, lastClean, nextRaw),
		InsideDecimalOrNumber:    isInsideDecimalOrNumber(lastRaw, nextRaw, nextClean),
		InsideName:               isInsideName(words, lastRaw, nextRaw),
		InsideQuotation:          isInsideQuotation(prefix, lastClean, nextRaw),
		InsideNegation:           isInsideNegation(words, lastRaw, lastClean),
		InsideConditionalPremise: isInsideConditionalPremise(prefix, words),
		FillerOnlyStart:          isFillerOnlyPrefix(prefix),
		WordCount:                wc,
		MinWords:                 s.minWords,
		MaxWords:                 s.maxWords,
	}
	return CanCutClause(in)
}

func isDanglingBoundary(words []string, lastRaw, lastClean, nextRaw string) bool {
	if lastClean == "" {
		return true
	}
	// Do not cut right after a quotative verb+comma ("warns,", "told the players,")
	// when a quotation starts next.
	if strings.HasSuffix(lastRaw, ",") && (strings.HasPrefix(nextRaw, "\"") || strings.HasPrefix(nextRaw, "“")) {
		return true
	}
	if strings.HasSuffix(lastRaw, ",") && quotativeVerbs[lastClean] {
		return true
	}
	// Ending on a dangling function word without terminal sentence punctuation is incomplete.
	if !hasSentenceEndPunct(lastRaw) && danglingTailWords[lastClean] {
		return true
	}
	return false
}

func isInsideDecimalOrNumber(lastRaw, nextRaw, nextClean string) bool {
	// Never cut if last token ends with digit + '.' or digit + ',' (incomplete decimal/thousands).
	if len(lastRaw) >= 2 {
		last := lastRaw[len(lastRaw)-1]
		prev := lastRaw[len(lastRaw)-2]
		if (last == '.' || last == ',') && prev >= '0' && prev <= '9' {
			// If followed by a digit, definitely inside a number.
			if len(nextRaw) > 0 && nextRaw[0] >= '0' && nextRaw[0] <= '9' {
				return true
			}
			// If decimal point ends the token and no clear non-numeric word follows yet.
			if last == '.' && nextRaw == "" {
				return true
			}
		}
	}
	// Never split a bare number from its immediate unit ("261.63" | "hertz", "3.14" | "meters").
	if isNumericToken(strings.TrimRight(lastRaw, ",.")) && unitWords[nextClean] {
		return true
	}
	return false
}

func isInsideName(words []string, lastRaw, nextRaw string) bool {
	lower := strings.ToLower(strings.TrimLeft(lastRaw, "\"“'("))
	if honorificTitles[lower] {
		return true
	}
	// Protect multi-word proper names like "Ada Lovelace" or "Johann Sebastian Bach":
	// if last word is capitalized (not sentence-initial with terminal punct) and next
	// word is also capitalized, do not cut between them unless sentence ended.
	if !hasSentenceEndPunct(lastRaw) && !strings.HasSuffix(lastRaw, ",") &&
		startsUpper(lastRaw) && startsUpper(nextRaw) {
		return true
	}
	return false
}

func isInsideQuotation(prefix, lastClean, nextRaw string) bool {
	// Count straight and curly quotes in prefix.
	straight := 0
	curlyDepth := 0
	for _, r := range prefix {
		switch r {
		case '"':
			straight++
		case '“':
			curlyDepth++
		case '”':
			curlyDepth--
		}
	}
	if straight%2 != 0 || curlyDepth > 0 {
		return true
	}
	// Keep quotative lead-in attached to its quote ("The sign warns, \"do not enter,\"").
	if strings.HasPrefix(nextRaw, "\"") || strings.HasPrefix(nextRaw, "“") {
		if quotativeVerbs[lastClean] || strings.HasSuffix(strings.TrimSpace(prefix), ",") {
			return true
		}
	}
	return false
}

func isInsideNegation(words []string, lastRaw, lastClean string) bool {
	if negationCues[lastClean] {
		return true
	}
	// If the penultimate word is a negation cue and no sentence-ending punctuation
	// closed the clause (e.g. "do not stop" when object "the recording" follows,
	// or "never skip" before "the warmup"), keep at least one object/complement word
	// after the negated verb unless sentence-ending punctuation already terminated it.
	if !hasSentenceEndPunct(lastRaw) && !strings.HasSuffix(lastRaw, ",") && len(words) >= 2 {
		prevClean := cleanWord(words[len(words)-2])
		if negationCues[prevClean] {
			return true
		}
	}
	return false
}

func isInsideConditionalPremise(prefix string, words []string) bool {
	if len(words) == 0 {
		return false
	}
	first := cleanWord(words[0])
	if !conditionalStarters[first] {
		return false
	}
	// If sentence already terminated with ., !, ?, the full conditional is complete.
	if hasSentenceEndPunct(words[len(words)-1]) {
		return false
	}
	commaIdx := strings.IndexByte(prefix, ',')
	if commaIdx < 0 {
		// Still inside the conditional premise before the comma.
		return true
	}
	afterComma := strings.TrimSpace(prefix[commaIdx+1:])
	// Require at least 3 substantive words in the consequence after the comma
	// (e.g. "If it rains, bring a coat" -> "bring a coat" = 3 words).
	if countWords(afterComma) < 3 {
		return true
	}
	return false
}

func isFillerOnlyPrefix(prefix string) bool {
	cleaned := strings.ToLower(strings.TrimSpace(strings.TrimRight(prefix, ",.!?;:—–")))
	if cleaned == "" {
		return true
	}
	return leadingFillerPhrases[cleaned]
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

type wordSpan struct {
	start int
	end   int
}

func scanWordSpans(s string) ([]string, []wordSpan) {
	var words []string
	var spans []wordSpan
	i := 0
	for i < len(s) {
		for i < len(s) && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n') {
			i++
		}
		if i >= len(s) {
			break
		}
		start := i
		for i < len(s) && s[i] != ' ' && s[i] != '\t' && s[i] != '\n' {
			i++
		}
		words = append(words, s[start:i])
		spans = append(spans, wordSpan{start: start, end: i})
	}
	return words, spans
}

func countWords(s string) int {
	return len(strings.Fields(s))
}

func cleanWord(w string) string {
	trimmed := strings.TrimFunc(w, func(r rune) bool {
		return unicode.IsPunct(r) && r != '\''
	})
	return strings.ToLower(trimmed)
}

func hasSentenceEndPunct(w string) bool {
	w = strings.TrimRight(w, "\"”')")
	if w == "" {
		return false
	}
	last := w[len(w)-1]
	return last == '.' || last == '!' || last == '?' || last == ';'
}

func isNumericToken(s string) bool {
	if s == "" {
		return false
	}
	hasDigit := false
	for _, r := range s {
		if r >= '0' && r <= '9' {
			hasDigit = true
		} else if r != '.' && r != ',' && r != '-' && r != '+' && r != '$' && r != '%' {
			return false
		}
	}
	return hasDigit
}

func startsUpper(w string) bool {
	w = strings.TrimLeft(w, "\"“'(")
	for _, r := range w {
		return unicode.IsUpper(r)
	}
	return false
}

// -----------------------------------------------------------------------------
// B1 Corpus, Evaluation, and Experiment Runner
// -----------------------------------------------------------------------------

