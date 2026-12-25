package memory

import (
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/WillBeebe/ada-conversation/f1"
)

// FactStatus labels the lifecycle state of a bounded RAM fact record.
type FactStatus string

const (
	FactActive     FactStatus = "active"
	FactSuperseded FactStatus = "superseded"
	FactUnanswered FactStatus = "unanswered"
	FactRetracted  FactStatus = "retracted"
)

var (
	ErrDraftMutationForbidden = errors.New("memory: private draft cannot mutate fact index")
	ErrStaleEpoch             = errors.New("memory: stale conversation epoch")
	ErrSessionMismatch        = errors.New("memory: session ID mismatch")
	ErrInterruptedTurn        = errors.New("memory: turn was interrupted before playback acknowledgement")
	ErrHypotheticalRejected   = errors.New("memory: temporary hypothetical cannot commit as current fact")
	ErrEmptyQuestionKey       = errors.New("memory: question key is required")
)

// FactRecord is one bounded RAM-only fact entry linked to its source turn,
// lifecycle status, supersession lineage, conversation epoch, and session ID.
type FactRecord struct {
	ID             string     `json:"id"`
	QuestionKey    string     `json:"question_key"`
	Topic          string     `json:"topic"`
	Value          string     `json:"value"`
	SourceTurn     int        `json:"source_turn"`
	Status         FactStatus `json:"status"`
	SupersedesID   string     `json:"supersedes_id,omitempty"`
	SupersededByID string     `json:"superseded_by_id,omitempty"`
	Epoch          uint64     `json:"epoch"`
	SessionID      string     `json:"session_id"`
	UpdatedSeq     uint64     `json:"updated_seq"`
}

// FactWriteRequest describes a candidate fact update staged for a turn before ACK.
type FactWriteRequest struct {
	QuestionKey    string
	Topic          string
	Value          string
	SourceTurn     int
	Status         FactStatus // FactActive (default), FactUnanswered, or FactRetracted
	Utterance      string     // optional utterance checked for hypothetical phrasing
	IsDraft        bool
	IsHypothetical bool
}

// FactSnapshot is an immutable point-in-time view of a FactIndex for diffs and C3 retrieval.
type FactSnapshot struct {
	SessionID         string       `json:"session_id"`
	Epoch             uint64       `json:"epoch"`
	RecordCount       int          `json:"record_count"`
	ActiveFacts       []FactRecord `json:"active_facts"`
	OpenObligations   []FactRecord `json:"open_obligations"`
	LatestCorrections []FactRecord `json:"latest_corrections"`
	AllRecordIDs      []string     `json:"all_record_ids"`
}

// SnapshotDiff records redacted structural changes between two FactSnapshots.
type SnapshotDiff struct {
	SessionID         string   `json:"session_id"`
	EpochBefore       uint64   `json:"epoch_before"`
	EpochAfter        uint64   `json:"epoch_after"`
	RecordsBefore     int      `json:"records_before"`
	RecordsAfter      int      `json:"records_after"`
	AddedActiveKeys   []string `json:"added_active_keys,omitempty"`
	UpdatedActiveKeys []string `json:"updated_active_keys,omitempty"`
	RemovedActiveKeys []string `json:"removed_active_keys,omitempty"`
	AddedObligations  []string `json:"added_obligations,omitempty"`
	ClearedAll        bool     `json:"cleared_all,omitempty"`
}

// DiffSnapshots computes a deterministic redacted diff between before and after snapshots.
func DiffSnapshots(before, after FactSnapshot) SnapshotDiff {
	diff := SnapshotDiff{
		SessionID:     after.SessionID,
		EpochBefore:   before.Epoch,
		EpochAfter:    after.Epoch,
		RecordsBefore: before.RecordCount,
		RecordsAfter:  after.RecordCount,
		ClearedAll:    after.Epoch > before.Epoch && after.RecordCount == 0,
	}

	bAct := make(map[string]FactRecord, len(before.ActiveFacts))
	for _, r := range before.ActiveFacts {
		bAct[r.QuestionKey] = r
	}
	aAct := make(map[string]FactRecord, len(after.ActiveFacts))
	for _, r := range after.ActiveFacts {
		aAct[r.QuestionKey] = r
	}

	for k, ar := range aAct {
		br, existed := bAct[k]
		if !existed {
			diff.AddedActiveKeys = append(diff.AddedActiveKeys, k)
		} else if br.ID != ar.ID || br.Value != ar.Value {
			diff.UpdatedActiveKeys = append(diff.UpdatedActiveKeys, k)
		}
	}
	for k := range bAct {
		if _, ok := aAct[k]; !ok {
			diff.RemovedActiveKeys = append(diff.RemovedActiveKeys, k)
		}
	}

	bObl := make(map[string]bool, len(before.OpenObligations))
	for _, r := range before.OpenObligations {
		bObl[r.QuestionKey] = true
	}
	for _, r := range after.OpenObligations {
		if !bObl[r.QuestionKey] {
			diff.AddedObligations = append(diff.AddedObligations, r.QuestionKey)
		}
	}

	sort.Strings(diff.AddedActiveKeys)
	sort.Strings(diff.UpdatedActiveKeys)
	sort.Strings(diff.RemovedActiveKeys)
	sort.Strings(diff.AddedObligations)
	return diff
}

var hypotheticalMarkers = []string{
	"suppose ",
	"supposing ",
	"what if ",
	"hypothetically",
	"just hypothetically",
	"imagine if ",
	"imagine we ",
	"imagine a ",
	"pretend ",
	"for argument's sake",
	"for arguments sake",
	"just as a thought experiment",
	"say we tried ",
	"if we hypothetically",
	"let's pretend ",
	"lets pretend ",
}

// IsHypotheticalUtterance detects temporary hypothetical framing that must
// never overwrite or commit as a current conversation fact.
func IsHypotheticalUtterance(raw string) bool {
	norm := f1.NormalizeText(raw)
	if norm == "" {
		return false
	}
	for _, m := range hypotheticalMarkers {
		if strings.HasPrefix(norm, m) || strings.Contains(norm, " "+m) {
			return true
		}
	}
	return false
}

// FactIndex is the bounded RAM-only fact index for one isolated conversation
// session (hard cap MaxFactRecords = 32 records per conversation).
// It exposes ActiveFacts(), OpenObligations(), and LatestCorrections() for C3.
type FactIndex struct {
	mu               sync.RWMutex
	userID           string
	sessionID        string
	epoch            uint64
	cleared          bool
	maxRecords       int
	seq              uint64
	idCounter        uint64
	records          map[string]*FactRecord // record ID -> record
	order            []string               // insertion/LRU order of record IDs
	activeByKey      map[string]string      // questionKey -> current FactActive record ID
	unansweredByKey  map[string]string      // questionKey -> current FactUnanswered record ID
	pendingByTurn    map[string][]FactWriteRequest
	ackedTurns       map[string]bool
	interruptedTurns map[string]bool
}

// NewFactIndex constructs a bounded RAM-only FactIndex capped at MaxFactRecords (32).
func NewFactIndex(userID, sessionID string) *FactIndex {
	return &FactIndex{
		userID:           userID,
		sessionID:        sessionID,
		epoch:            1,
		maxRecords:       MaxFactRecords,
		records:          make(map[string]*FactRecord),
		activeByKey:      make(map[string]string),
		unansweredByKey:  make(map[string]string),
		pendingByTurn:    make(map[string][]FactWriteRequest),
		ackedTurns:       make(map[string]bool),
		interruptedTurns: make(map[string]bool),
	}
}

// FactStore isolates RAM-only FactIndex instances by (userID, sessionID).
type FactStore struct {
	mu      sync.RWMutex
	indices map[factSessionKey]*FactIndex
}

type factSessionKey struct {
	userID    string
	sessionID string
}

// NewFactStore creates an empty RAM-only multi-session FactStore.
func NewFactStore() *FactStore {
	return &FactStore{
		indices: make(map[factSessionKey]*FactIndex),
	}
}

// GetOrCreate returns the isolated FactIndex for (userID, sessionID).
func (st *FactStore) GetOrCreate(userID, sessionID string) *FactIndex {
	k := factSessionKey{userID: userID, sessionID: sessionID}
	st.mu.RLock()
	if idx, ok := st.indices[k]; ok {
		st.mu.RUnlock()
		return idx
	}
	st.mu.RUnlock()

	st.mu.Lock()
	defer st.mu.Unlock()
	if idx, ok := st.indices[k]; ok {
		return idx
	}
	idx := NewFactIndex(userID, sessionID)
	st.indices[k] = idx
	return idx
}

// Clear wipes all facts in (userID, sessionID) and advances its epoch.
func (st *FactStore) Clear(userID, sessionID string) uint64 {
	return st.GetOrCreate(userID, sessionID).Clear()
}

// Expire deletes (userID, sessionID) completely from RAM.
func (st *FactStore) Expire(userID, sessionID string) {
	st.mu.Lock()
	defer st.mu.Unlock()
	delete(st.indices, factSessionKey{userID: userID, sessionID: sessionID})
}

func (idx *FactIndex) SessionID() string {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	return idx.sessionID
}

func (idx *FactIndex) Epoch() uint64 {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	return idx.epoch
}

func (idx *FactIndex) RecordCount() int {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	return len(idx.records)
}

// StageTurnFact registers a candidate fact extracted from a turn before playback ACK.
// Private drafts are rejected immediately without mutating state.
// Staged facts are NEVER visible to Recall(), ActiveFacts(), or C3 until AckTurn commits them.
func (idx *FactIndex) StageTurnFact(sessionID string, epoch uint64, turnID string, req FactWriteRequest) error {
	if req.IsDraft {
		return ErrDraftMutationForbidden
	}
	if strings.TrimSpace(req.QuestionKey) == "" {
		return ErrEmptyQuestionKey
	}
	idx.mu.Lock()
	defer idx.mu.Unlock()

	if sessionID != idx.sessionID {
		return ErrSessionMismatch
	}
	if epoch != idx.epoch {
		return ErrStaleEpoch
	}
	if idx.interruptedTurns[turnID] {
		return ErrInterruptedTurn
	}
	if req.Status == "" {
		req.Status = FactActive
	}
	idx.pendingByTurn[turnID] = append(idx.pendingByTurn[turnID], req)
	return nil
}

// InterruptTurn fences an interrupted or aborted turn, discarding any staged
// facts so a late ACK cannot commit unheard or interrupted claims.
func (idx *FactIndex) InterruptTurn(sessionID string, epoch uint64, turnID string) error {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	if sessionID != idx.sessionID {
		return ErrSessionMismatch
	}
	if epoch != idx.epoch {
		return ErrStaleEpoch
	}
	idx.interruptedTurns[turnID] = true
	delete(idx.pendingByTurn, turnID)
	return nil
}

// AckTurn commits staged facts for turnID ONLY when Fari 5 can_commit_fact allows it.
// Duplicate ACKs are idempotent no-ops; drafts, hypotheticals, interrupted turns,
// wrong sessions, and stale epochs never commit.
func (idx *FactIndex) AckTurn(sessionID string, epoch uint64, turnID string, isDraft bool) (int, error) {
	if isDraft {
		return 0, ErrDraftMutationForbidden
	}
	idx.mu.Lock()
	defer idx.mu.Unlock()

	if sessionID != idx.sessionID {
		return 0, ErrSessionMismatch
	}
	if epoch != idx.epoch {
		return 0, ErrStaleEpoch
	}
	if idx.interruptedTurns[turnID] {
		return 0, ErrInterruptedTurn
	}
	if idx.ackedTurns[turnID] {
		return 0, nil
	}

	staged := idx.pendingByTurn[turnID]
	delete(idx.pendingByTurn, turnID)
	idx.ackedTurns[turnID] = true

	committed := 0
	for _, req := range staged {
		isHyp := req.IsHypothetical || IsHypotheticalUtterance(req.Utterance)
		if isHyp {
			// Gate through Fari 5 to confirm denial.
			allowed, _ := CanCommitFact(FactCommitInput{
				TurnAcked:        true,
				IsDraft:          req.IsDraft,
				IsHypothetical:   true,
				IsInterrupted:    false,
				SessionMatch:     sessionID == idx.sessionID,
				EpochMatch:       epoch == idx.epoch,
				ResultingRecords: uint64(len(idx.records) + 1),
				MaxRecords:       uint64(idx.maxRecords),
			})
			if !allowed {
				continue
			}
		}

		// Retraction mutates an existing active fact in place without growing beyond cap.
		if req.Status == FactRetracted {
			if curID, ok := idx.activeByKey[req.QuestionKey]; ok {
				allowed, err := CanCommitFact(FactCommitInput{
					TurnAcked:        true,
					IsDraft:          req.IsDraft,
					IsHypothetical:   false,
					IsInterrupted:    false,
					SessionMatch:     sessionID == idx.sessionID,
					EpochMatch:       epoch == idx.epoch,
					ResultingRecords: uint64(len(idx.records)),
					MaxRecords:       uint64(idx.maxRecords),
				})
				if err == nil && allowed {
					idx.seq++
					if rec, exists := idx.records[curID]; exists {
						rec.Status = FactRetracted
						rec.UpdatedSeq = idx.seq
					}
					delete(idx.activeByKey, req.QuestionKey)
					committed++
				}
			}
			continue
		}

		// Evict oldest inactive/superseded entry first if adding a new record reaches cap 32.
		evict, err := ShouldEvictFact(uint64(len(idx.records)), uint64(idx.maxRecords), true)
		if err == nil && evict {
			idx.evictOneLocked()
		}

		resulting := uint64(len(idx.records) + 1)
		allowed, err := CanCommitFact(FactCommitInput{
			TurnAcked:        true,
			IsDraft:          req.IsDraft,
			IsHypothetical:   isHyp,
			IsInterrupted:    idx.interruptedTurns[turnID],
			SessionMatch:     sessionID == idx.sessionID,
			EpochMatch:       epoch == idx.epoch,
			ResultingRecords: resulting,
			MaxRecords:       uint64(idx.maxRecords),
		})
		if err != nil || !allowed {
			continue
		}

		idx.cleared = false
		idx.seq++
		idx.idCounter++
		newID := fmt.Sprintf("f-%d-%d", idx.epoch, idx.idCounter)

		status := req.Status
		if status == "" {
			status = FactActive
		}
		rec := &FactRecord{
			ID:          newID,
			QuestionKey: req.QuestionKey,
			Topic:       req.Topic,
			Value:       req.Value,
			SourceTurn:  req.SourceTurn,
			Status:      status,
			Epoch:       idx.epoch,
			SessionID:   idx.sessionID,
			UpdatedSeq:  idx.seq,
		}

		if status == FactUnanswered {
			rec.Value = "" // never guess or store an answer for unanswered questions
			// Do not overwrite an already-active answered fact with unanswered.
			if _, hasActive := idx.activeByKey[req.QuestionKey]; hasActive {
				continue
			}
			if prevUnansID, ok := idx.unansweredByKey[req.QuestionKey]; ok {
				if prev, exists := idx.records[prevUnansID]; exists {
					prev.Status = FactSuperseded
					prev.SupersededByID = newID
					rec.SupersedesID = prevUnansID
				}
			}
			idx.records[newID] = rec
			idx.order = append(idx.order, newID)
			idx.unansweredByKey[req.QuestionKey] = newID
			committed++
			continue
		}

		// FactActive: supersede any prior active record for the same QuestionKey,
		// and clear any open unanswered obligation for this key.
		if prevID, ok := idx.activeByKey[req.QuestionKey]; ok {
			if prev, exists := idx.records[prevID]; exists {
				prev.Status = FactSuperseded
				prev.SupersededByID = newID
				prev.UpdatedSeq = idx.seq
				rec.SupersedesID = prevID
			}
		}
		if prevUnansID, ok := idx.unansweredByKey[req.QuestionKey]; ok {
			if prev, exists := idx.records[prevUnansID]; exists && prev.Status == FactUnanswered {
				prev.Status = FactSuperseded
				prev.SupersededByID = newID
				prev.UpdatedSeq = idx.seq
			}
			delete(idx.unansweredByKey, req.QuestionKey)
		}

		idx.records[newID] = rec
		idx.order = append(idx.order, newID)
		idx.activeByKey[req.QuestionKey] = newID
		committed++
	}
	return committed, nil
}

// evictOneLocked evicts the oldest superseded/retracted entry first, then oldest
// unanswered, then oldest active entry, strictly preserving len(records) < maxRecords.
func (idx *FactIndex) evictOneLocked() {
	if len(idx.order) == 0 {
		return
	}
	findVictim := func(match func(FactStatus) bool) int {
		for i, id := range idx.order {
			rec, ok := idx.records[id]
			if !ok {
				return i
			}
			if match(rec.Status) {
				return i
			}
		}
		return -1
	}

	victimPos := findVictim(func(s FactStatus) bool { return s == FactSuperseded || s == FactRetracted })
	if victimPos < 0 {
		victimPos = findVictim(func(s FactStatus) bool { return s == FactUnanswered })
	}
	if victimPos < 0 {
		victimPos = 0
	}

	victimID := idx.order[victimPos]
	idx.order = append(idx.order[:victimPos], idx.order[victimPos+1:]...)
	if rec, ok := idx.records[victimID]; ok {
		if idx.activeByKey[rec.QuestionKey] == victimID {
			delete(idx.activeByKey, rec.QuestionKey)
		}
		if idx.unansweredByKey[rec.QuestionKey] == victimID {
			delete(idx.unansweredByKey, rec.QuestionKey)
		}
		delete(idx.records, victimID)
	}
}

// Clear wipes all records and pending turns in RAM and increments the epoch.
func (idx *FactIndex) Clear() uint64 {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	idx.epoch++
	idx.cleared = true
	idx.records = make(map[string]*FactRecord)
	idx.order = nil
	idx.activeByKey = make(map[string]string)
	idx.unansweredByKey = make(map[string]string)
	idx.pendingByTurn = make(map[string][]FactWriteRequest)
	idx.ackedTurns = make(map[string]bool)
	idx.interruptedTurns = make(map[string]bool)
	return idx.epoch
}

// Recall returns the single current active FactRecord for questionKey gated by
// Fari 5 is_fact_current. Returns (FactRecord{}, false) for unanswered,
// retracted, superseded, cleared, or missing keys.
func (idx *FactIndex) Recall(questionKey string) (FactRecord, bool) {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	id, ok := idx.activeByKey[questionKey]
	if !ok {
		return FactRecord{}, false
	}
	rec, exists := idx.records[id]
	if !exists {
		return FactRecord{}, false
	}
	current, err := IsFactCurrent(FactCurrentInput{
		IsActive:     rec.Status == FactActive,
		IsSuperseded: rec.Status == FactSuperseded || rec.SupersededByID != "",
		IsCleared:    idx.cleared,
		SessionMatch: rec.SessionID == idx.sessionID,
		EpochMatch:   rec.Epoch == idx.epoch,
	})
	if err != nil || !current {
		return FactRecord{}, false
	}
	return *rec, true
}

// ActiveFacts returns all current active facts in this session and epoch,
// sorted deterministically by (SourceTurn, UpdatedSeq). Consumed by C3.
func (idx *FactIndex) ActiveFacts() []FactRecord {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	return idx.activeFactsLocked()
}

func (idx *FactIndex) activeFactsLocked() []FactRecord {
	out := make([]FactRecord, 0, len(idx.activeByKey))
	for _, id := range idx.activeByKey {
		rec, ok := idx.records[id]
		if !ok {
			continue
		}
		current, err := IsFactCurrent(FactCurrentInput{
			IsActive:     rec.Status == FactActive,
			IsSuperseded: rec.Status == FactSuperseded || rec.SupersededByID != "",
			IsCleared:    idx.cleared,
			SessionMatch: rec.SessionID == idx.sessionID,
			EpochMatch:   rec.Epoch == idx.epoch,
		})
		if err == nil && current {
			out = append(out, *rec)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].SourceTurn != out[j].SourceTurn {
			return out[i].SourceTurn < out[j].SourceTurn
		}
		return out[i].UpdatedSeq < out[j].UpdatedSeq
	})
	return out
}

// OpenObligations returns all currently unanswered question records in this
// session and epoch, sorted deterministically by (SourceTurn, UpdatedSeq).
// Consumed by C3 to pin open obligations within tight context budgets.
func (idx *FactIndex) OpenObligations() []FactRecord {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	return idx.openObligationsLocked()
}

func (idx *FactIndex) openObligationsLocked() []FactRecord {
	if idx.cleared {
		return nil
	}
	out := make([]FactRecord, 0, len(idx.unansweredByKey))
	for _, id := range idx.unansweredByKey {
		rec, ok := idx.records[id]
		if !ok {
			continue
		}
		if rec.Status == FactUnanswered && rec.SessionID == idx.sessionID && rec.Epoch == idx.epoch {
			out = append(out, *rec)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].SourceTurn != out[j].SourceTurn {
			return out[i].SourceTurn < out[j].SourceTurn
		}
		return out[i].UpdatedSeq < out[j].UpdatedSeq
	})
	return out
}

// LatestCorrections returns all current active facts that superseded an earlier
// fact (SupersedesID != ""), ordered most-recent first. Consumed by C3 to pin
// latest corrections ahead of rolling context truncation.
func (idx *FactIndex) LatestCorrections() []FactRecord {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	return idx.latestCorrectionsLocked()
}

func (idx *FactIndex) latestCorrectionsLocked() []FactRecord {
	actives := idx.activeFactsLocked()
	var corr []FactRecord
	for _, r := range actives {
		if r.SupersedesID != "" {
			corr = append(corr, r)
		}
	}
	sort.Slice(corr, func(i, j int) bool {
		if corr[i].UpdatedSeq != corr[j].UpdatedSeq {
			return corr[i].UpdatedSeq > corr[j].UpdatedSeq
		}
		return corr[i].SourceTurn > corr[j].SourceTurn
	})
	return corr
}

// AllRecords returns a deterministic copy of every record currently retained in
// RAM (including superseded/retracted lineage entries up to the 32-record cap).
func (idx *FactIndex) AllRecords() []FactRecord {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	out := make([]FactRecord, 0, len(idx.order))
	for _, id := range idx.order {
		if rec, ok := idx.records[id]; ok {
			out = append(out, *rec)
		}
	}
	return out
}

// Snapshot returns an immutable point-in-time view of FactIndex.
func (idx *FactIndex) Snapshot() FactSnapshot {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	ids := make([]string, len(idx.order))
	copy(ids, idx.order)
	return FactSnapshot{
		SessionID:         idx.sessionID,
		Epoch:             idx.epoch,
		RecordCount:       len(idx.records),
		ActiveFacts:       idx.activeFactsLocked(),
		OpenObligations:   idx.openObligationsLocked(),
		LatestCorrections: idx.latestCorrectionsLocked(),
		AllRecordIDs:      ids,
	}
}

// RollingHistoryBaseline models the current 5-exchange rolling RAM history
// window (f1.MaxAcknowledgedHistory = 5) where facts established more than 5
// acknowledged exchanges ago roll out of RAM.
type RollingHistoryBaseline struct {
	sessionID string
	epoch     uint64
	window    int
	exchanges []baselineExchange
}

type baselineExchange struct {
	Turn  int
	Facts map[string]FactRecord
}

// NewRollingHistoryBaseline constructs a 5-exchange rolling RAM baseline.
func NewRollingHistoryBaseline(sessionID string) *RollingHistoryBaseline {
	return &RollingHistoryBaseline{
		sessionID: sessionID,
		epoch:     1,
		window:    f1.MaxAcknowledgedHistory,
	}
}

// CommitExchange appends one acknowledged exchange to the 5-turn rolling window.
func (b *RollingHistoryBaseline) CommitExchange(turn int, writes []FactWriteRequest) {
	facts := make(map[string]FactRecord)
	for _, w := range writes {
		if w.IsDraft || w.IsHypothetical || IsHypotheticalUtterance(w.Utterance) {
			continue
		}
		if w.Status == FactUnanswered || w.Status == FactRetracted {
			facts[w.QuestionKey] = FactRecord{
				QuestionKey: w.QuestionKey,
				Topic:       w.Topic,
				SourceTurn:  turn,
				Status:      w.Status,
				Epoch:       b.epoch,
				SessionID:   b.sessionID,
			}
			continue
		}
		facts[w.QuestionKey] = FactRecord{
			QuestionKey: w.QuestionKey,
			Topic:       w.Topic,
			Value:       w.Value,
			SourceTurn:  turn,
			Status:      FactActive,
			Epoch:       b.epoch,
			SessionID:   b.sessionID,
		}
	}
	b.exchanges = append(b.exchanges, baselineExchange{Turn: turn, Facts: facts})
	if len(b.exchanges) > b.window {
		b.exchanges = b.exchanges[len(b.exchanges)-b.window:]
	}
}

// Clear wipes rolling history and bumps epoch.
func (b *RollingHistoryBaseline) Clear() uint64 {
	b.epoch++
	b.exchanges = nil
	return b.epoch
}

// Recall scans the 5-exchange rolling window from newest to oldest.
func (b *RollingHistoryBaseline) Recall(questionKey string) (FactRecord, bool) {
	for i := len(b.exchanges) - 1; i >= 0; i-- {
		if rec, ok := b.exchanges[i].Facts[questionKey]; ok {
			if rec.Status == FactActive {
				return rec, true
			}
			return FactRecord{}, false
		}
	}
	return FactRecord{}, false
}

