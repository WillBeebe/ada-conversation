package runtime

import (
	"bytes"
	"errors"
	"fmt"

	"github.com/WillBeebe/ada-conversation/capture"
)

const (
	// NexumAudioPacketSchemaV1 is the versioned schema tag for NexumAudioPacketV1 fixtures.
	NexumAudioPacketSchemaV1 = "nexum-audio-packet/v1"

	// DefaultChunkPCMBytes is the default binary PCM16 chunk payload size (3,200 B = 100 ms @ 16 kHz).
	DefaultChunkPCMBytes = 3200

	// nexumPacketHeaderBytes models compact fixed framing + digest metadata per packet on the wire.
	nexumPacketHeaderBytes = 88

	// E2MinStableByteReductionPct is the E2 gate minimum reduction in median transmitted
	// bytes on stable previews (>= 30%).
	E2MinStableByteReductionPct = 30.0

	// E2MaxP95LatencyRegressionMS is the E2 gate ceiling for p95 latency regression (<= 25 ms).
	E2MaxP95LatencyRegressionMS = 25.0

	// E2ShortClipCount and E2LongClipCount define the canonical 20 short + 20 long corpus.
	E2ShortClipCount = 20
	E2LongClipCount  = 20
)

// TransportMode identifies an E2 audio upload protocol arm.
type TransportMode string

const (
	// ModeFullWAV uploads a full canonical 16 kHz PCM16 WAV on preview and again on final.
	// It serves as both control arm and the explicit single-shot fallback.
	ModeFullWAV TransportMode = "full_wav"

	// ModeSequencedChunks uploads binary PCM16 chunks with sequence numbers and selective
	// ACK/retransmit recovery without prefix deduplication across preview and final.
	ModeSequencedChunks TransportMode = "sequenced_chunks"

	// ModeVerifiedPrefixTail uploads sequenced preview chunks, retains exact Blackman-windowed
	// sinc join state, sends only verified prefix digest + corrected tail on final, and falls
	// back to requesting the full final WAV exactly once on any mismatch.
	ModeVerifiedPrefixTail TransportMode = "verified_prefix_tail"
)

// NexumAudioPacketV1 is the versioned packet fixture for Nexum audio transport,
// byte ledgers, and loss/reorder/duplicate/truncation recovery tests.
type NexumAudioPacketV1 struct {
	SchemaVersion      string `json:"schema_version"`
	SessionID          string `json:"session_id"`
	TurnID             string `json:"turn_id"`
	Revision           int    `json:"revision"`
	Seq                uint32 `json:"seq"`
	IsPreview          bool   `json:"is_preview"`
	IsTail             bool   `json:"is_tail"`
	IsFullWAVFallback  bool   `json:"is_full_wav_fallback,omitempty"`
	SrcSampleRate      int    `json:"src_sample_rate"`
	SafePrefixSamples  int    `json:"safe_prefix_samples,omitempty"`
	TotalOutSamples    int    `json:"total_out_samples,omitempty"`
	PrefixSHA256       string `json:"prefix_sha256,omitempty"`
	FinalWAVSHA256     string `json:"final_wav_sha256,omitempty"`
	ChunkSHA256        string `json:"chunk_sha256,omitempty"`
	ExpectedPayloadLen int    `json:"expected_payload_len"`
	Payload            []byte `json:"payload,omitempty"`
}

// Validate checks schema version, required identifiers, and payload length/digest integrity.
func (p NexumAudioPacketV1) Validate() error {
	if p.SchemaVersion != NexumAudioPacketSchemaV1 {
		return fmt.Errorf("packet schema mismatch: got %q want %q", p.SchemaVersion, NexumAudioPacketSchemaV1)
	}
	if p.SessionID == "" || p.TurnID == "" {
		return errors.New("packet missing session_id or turn_id")
	}
	if p.Revision < 0 {
		return fmt.Errorf("packet negative revision %d", p.Revision)
	}
	if p.SrcSampleRate <= 0 {
		return fmt.Errorf("packet invalid src_sample_rate %d", p.SrcSampleRate)
	}
	if p.ExpectedPayloadLen < 0 || len(p.Payload) != p.ExpectedPayloadLen {
		return fmt.Errorf("packet seq=%d truncated or malformed payload: got %d bytes want %d", p.Seq, len(p.Payload), p.ExpectedPayloadLen)
	}
	if p.ChunkSHA256 != "" {
		sum := sha256Hex(p.Payload)
		if sum != p.ChunkSHA256 {
			return fmt.Errorf("packet seq=%d chunk sha256 mismatch", p.Seq)
		}
	}
	return nil
}

// WireBytes returns the deterministic wire size of this packet.
func (p NexumAudioPacketV1) WireBytes() int64 {
	return int64(nexumPacketHeaderBytes + len(p.Payload))
}

// NetworkProfile configures one-way network delay and uplink bandwidth.
type NetworkProfile struct {
	Name         string  `json:"name"`
	OneWayDelayMS float64 `json:"one_way_delay_ms"`
	BandwidthBPS float64 `json:"bandwidth_bps"`
}

// DefaultE2NetworkProfiles returns the two canonical E2 network delay profiles:
// 15 ms LAN/local-hop and 80 ms WAN/relay.
func DefaultE2NetworkProfiles() []NetworkProfile {
	return []NetworkProfile{
		{Name: "lan_15ms", OneWayDelayMS: 15.0, BandwidthBPS: 2_500_000.0},
		{Name: "wan_80ms", OneWayDelayMS: 80.0, BandwidthBPS: 500_000.0},
	}
}

// FaultProfile injects deterministic packet reordering, loss, duplication, truncation,
// or persistent prefix/context mismatch into a transport exchange.
type FaultProfile struct {
	ReorderPackets     bool `json:"reorder_packets"`
	DropSeqIndex       int  `json:"drop_seq_index"`       // >= 0 drops that packet index once (recoverable via retransmit)
	DuplicateSeqIndex  int  `json:"duplicate_seq_index"`  // >= 0 duplicates that packet index
	TruncateSeqIndex   int  `json:"truncate_seq_index"`   // >= 0 truncates that packet index once (detected & retransmitted)
	PersistentMismatch bool `json:"persistent_mismatch"`  // forces reuse rejection -> single full-WAV fallback
	CorruptContext     bool `json:"corrupt_context"`      // marks resampling context invalid -> single full-WAV fallback
}

// NoFaults returns a clean FaultProfile with all fault indexes disabled.
func NoFaults() FaultProfile {
	return FaultProfile{
		DropSeqIndex:      -1,
		DuplicateSeqIndex: -1,
		TruncateSeqIndex:  -1,
	}
}

// TransportMetrics summarizes byte accounting, fault recovery, latency, and
// byte-for-byte verification outcomes for one transfer.
type TransportMetrics struct {
	Mode                 TransportMode `json:"mode"`
	PreviewBytesSent     int64         `json:"preview_bytes_sent"`
	FinalBytesSent       int64         `json:"final_bytes_sent"`
	TotalBytesSent       int64         `json:"total_bytes_sent"`
	RetransmitBytes      int64         `json:"retransmit_bytes"`
	PacketsSent          int           `json:"packets_sent"`
	PacketsRetransmitted int           `json:"packets_retransmitted"`
	PacketsReordered     int           `json:"packets_reordered"`
	PacketsDuplicated    int           `json:"packets_duplicated"`
	PacketsLost          int           `json:"packets_lost"`
	PacketsTruncated     int           `json:"packets_truncated"`
	ReuseApproved        bool          `json:"reuse_approved"`
	FullWAVFallbackCount int           `json:"full_wav_fallback_count"`
	ByteForByteVerified  bool          `json:"byte_for_byte_verified"`
	UndetectedDiff       bool          `json:"undetected_diff"`
	FinalUploadLatencyMS float64       `json:"final_upload_latency_ms"`
	TotalUploadLatencyMS float64       `json:"total_upload_latency_ms"`
}

// AudioTransferRequest carries one paired preview + final audio upload through an AudioTransport.
type AudioTransferRequest struct {
	SessionID      string
	TurnID         string
	Revision       int
	SrcSampleRate  int
	PreviewSamples []float32
	FinalSamples   []float32
	Network        NetworkProfile
	Faults         FaultProfile
}

// AudioTransferResult returns the reconstructed canonical 16 kHz PCM16 WAV,
// packet fixtures, and detailed TransportMetrics.
type AudioTransferResult struct {
	CanonicalFinalWAV []byte
	ReconstructedWAV  []byte
	Packets           []NexumAudioPacketV1
	Metrics           TransportMetrics
}

// AudioTransport is the clean transport interface exported for downstream A3 and E3.
type AudioTransport interface {
	Mode() TransportMode
	SendPreview(sessionID, turnID string, revision int, samples []float32, srcRate int) ([]NexumAudioPacketV1, error)
	SendFinal(sessionID, turnID string, revision int, samples []float32, srcRate int) ([]NexumAudioPacketV1, error)
	ReconstructFinal(packets []NexumAudioPacketV1) (wav []byte, metrics TransportMetrics, err error)
	Transfer(req AudioTransferRequest) (AudioTransferResult, error)
}

// ---------------------------------------------------------------------------
// AudioTransport implementation + FullWAVFallback
// ---------------------------------------------------------------------------

type adaAudioTransport struct {
	mode      TransportMode
	chunkSize int

	lastSessionID string
	lastTurnID    string
	lastCtx       ResampleJoinContext
	lastPreview   []byte
	hasPreview    bool
}

// NewAudioTransport constructs an AudioTransport for the specified mode.
func NewAudioTransport(mode TransportMode) AudioTransport {
	switch mode {
	case ModeFullWAV, ModeSequencedChunks, ModeVerifiedPrefixTail:
	default:
		mode = ModeFullWAV
	}
	return &adaAudioTransport{
		mode:      mode,
		chunkSize: DefaultChunkPCMBytes,
	}
}

// FullWAVFallback returns the explicit tested ModeFullWAV fallback AudioTransport
// preserving full canonical final WAV validation when incremental transport is off.
func FullWAVFallback() AudioTransport {
	return NewAudioTransport(ModeFullWAV)
}

func (t *adaAudioTransport) Mode() TransportMode { return t.mode }

func (t *adaAudioTransport) SendPreview(sessionID, turnID string, revision int, samples []float32, srcRate int) ([]NexumAudioPacketV1, error) {
	if sessionID == "" || turnID == "" {
		return nil, errors.New("sessionID and turnID are required")
	}
	if t.mode == ModeFullWAV {
		wav, err := capture.BuildCanonicalWAV(samples, srcRate)
		if err != nil {
			return nil, err
		}
		pkt := NexumAudioPacketV1{
			SchemaVersion:      NexumAudioPacketSchemaV1,
			SessionID:          sessionID,
			TurnID:             turnID,
			Revision:           revision,
			Seq:                0,
			IsPreview:          true,
			IsTail:             true,
			SrcSampleRate:      srcRate,
			TotalOutSamples:    (len(wav) - capture.WAVHeaderBytes) / 2,
			FinalWAVSHA256:     sha256Hex(wav),
			ChunkSHA256:        sha256Hex(wav),
			ExpectedPayloadLen: len(wav),
			Payload:            wav,
		}
		return []NexumAudioPacketV1{pkt}, nil
	}

	pcm, ctx, err := IncrementalSincPreview(samples, srcRate)
	if err != nil {
		return nil, err
	}
	t.lastSessionID = sessionID
	t.lastTurnID = turnID
	t.lastCtx = ctx
	t.lastPreview = pcm
	t.hasPreview = true

	pkts := chunkPCMToPackets(sessionID, turnID, revision, srcRate, pcm, true, 0, ctx.SafePrefixOutLen, ctx.PreviewOutLen, ctx.SafePrefixSHA256, "")
	return pkts, nil
}

func (t *adaAudioTransport) SendFinal(sessionID, turnID string, revision int, samples []float32, srcRate int) ([]NexumAudioPacketV1, error) {
	if sessionID == "" || turnID == "" {
		return nil, errors.New("sessionID and turnID are required")
	}
	canonicalWAV, err := capture.BuildCanonicalWAV(samples, srcRate)
	if err != nil {
		return nil, err
	}
	return t.sendFinalWithCanonical(sessionID, turnID, revision, samples, srcRate, canonicalWAV)
}

func (t *adaAudioTransport) sendFinalWithCanonical(sessionID, turnID string, revision int, samples []float32, srcRate int, canonicalWAV []byte) ([]NexumAudioPacketV1, error) {
	finalWAVHash := sha256Hex(canonicalWAV)
	totalOutSamples := (len(canonicalWAV) - capture.WAVHeaderBytes) / 2

	if t.mode == ModeFullWAV {
		pkt := NexumAudioPacketV1{
			SchemaVersion:      NexumAudioPacketSchemaV1,
			SessionID:          sessionID,
			TurnID:             turnID,
			Revision:           revision,
			Seq:                0,
			IsPreview:          false,
			IsTail:             true,
			SrcSampleRate:      srcRate,
			TotalOutSamples:    totalOutSamples,
			FinalWAVSHA256:     finalWAVHash,
			ChunkSHA256:        finalWAVHash,
			ExpectedPayloadLen: len(canonicalWAV),
			Payload:            canonicalWAV,
		}
		return []NexumAudioPacketV1{pkt}, nil
	}

	if t.mode == ModeSequencedChunks {
		pcm := canonicalWAV[capture.WAVHeaderBytes:]
		return chunkPCMToPackets(sessionID, turnID, revision, srcRate, pcm, false, 0, 0, totalOutSamples, "", finalWAVHash), nil
	}

	// ModeVerifiedPrefixTail: check if final shares the exact preview prefix.
	prefixMatch := t.hasPreview &&
		t.lastSessionID == sessionID &&
		t.lastTurnID == turnID &&
		t.lastCtx.Valid &&
		t.lastCtx.SrcRate == srcRate &&
		len(samples) >= t.lastCtx.PrefixSrcLen &&
		hashFloat32Slice(samples[:t.lastCtx.PrefixSrcLen]) == t.lastCtx.PrefixSrcHash

	if !prefixMatch {
		// Emit a zero-payload mismatch probe so the receiver evaluates DecideAudioReuse -> false
		// and requests the full final WAV once via ShouldRequestFullWAVOnce.
		probe := NexumAudioPacketV1{
			SchemaVersion:      NexumAudioPacketSchemaV1,
			SessionID:          sessionID,
			TurnID:             turnID,
			Revision:           revision,
			Seq:                0,
			IsPreview:          false,
			IsTail:             true,
			SrcSampleRate:      srcRate,
			SafePrefixSamples:  0,
			TotalOutSamples:    totalOutSamples,
			PrefixSHA256:       "mismatch_" + sha256Hex(canonicalWAV[:min(len(canonicalWAV), 64)])[:16],
			FinalWAVSHA256:     finalWAVHash,
			ChunkSHA256:        sha256Hex(nil),
			ExpectedPayloadLen: 0,
		}
		return []NexumAudioPacketV1{probe}, nil
	}

	// Stable preview (exact length & sample match): send only 1 tiny tail-commit packet!
	if len(samples) == t.lastCtx.PrefixSrcLen {
		commit := NexumAudioPacketV1{
			SchemaVersion:      NexumAudioPacketSchemaV1,
			SessionID:          sessionID,
			TurnID:             turnID,
			Revision:           revision,
			Seq:                0,
			IsPreview:          false,
			IsTail:             true,
			SrcSampleRate:      srcRate,
			SafePrefixSamples:  t.lastCtx.PreviewOutLen,
			TotalOutSamples:    totalOutSamples,
			PrefixSHA256:       t.lastCtx.FullPreviewHash,
			FinalWAVSHA256:     finalWAVHash,
			ChunkSHA256:        sha256Hex(nil),
			ExpectedPayloadLen: 0,
		}
		return []NexumAudioPacketV1{commit}, nil
	}

	// Extended utterance: compute exact boundary-corrected tail PCM16 using carried-over sinc state!
	tailPCM, computedOutLen, err := IncrementalSincTail(t.lastCtx, samples[t.lastCtx.PrefixSrcLen:])
	if err != nil {
		return nil, err
	}
	return chunkPCMToPackets(
		sessionID, turnID, revision, srcRate, tailPCM, false, 0,
		t.lastCtx.SafePrefixOutLen, computedOutLen, t.lastCtx.SafePrefixSHA256, finalWAVHash,
	), nil
}

func chunkPCMToPackets(
	sessionID, turnID string,
	revision, srcRate int,
	pcm []byte,
	isPreview bool,
	startSeq uint32,
	safePrefixSamples, totalOutSamples int,
	prefixSHA, finalWAVSHA string,
) []NexumAudioPacketV1 {
	chunkSize := DefaultChunkPCMBytes
	if len(pcm) == 0 {
		return []NexumAudioPacketV1{{
			SchemaVersion:      NexumAudioPacketSchemaV1,
			SessionID:          sessionID,
			TurnID:             turnID,
			Revision:           revision,
			Seq:                startSeq,
			IsPreview:          isPreview,
			IsTail:             true,
			SrcSampleRate:      srcRate,
			SafePrefixSamples:  safePrefixSamples,
			TotalOutSamples:    totalOutSamples,
			PrefixSHA256:       prefixSHA,
			FinalWAVSHA256:     finalWAVSHA,
			ChunkSHA256:        sha256Hex(nil),
			ExpectedPayloadLen: 0,
		}}
	}
	var pkts []NexumAudioPacketV1
	seq := startSeq
	for off := 0; off < len(pcm); off += chunkSize {
		end := off + chunkSize
		if end > len(pcm) {
			end = len(pcm)
		}
		chunk := make([]byte, end-off)
		copy(chunk, pcm[off:end])
		isTail := end == len(pcm)
		pkts = append(pkts, NexumAudioPacketV1{
			SchemaVersion:      NexumAudioPacketSchemaV1,
			SessionID:          sessionID,
			TurnID:             turnID,
			Revision:           revision,
			Seq:                seq,
			IsPreview:          isPreview,
			IsTail:             isTail,
			SrcSampleRate:      srcRate,
			SafePrefixSamples:  safePrefixSamples,
			TotalOutSamples:    totalOutSamples,
			PrefixSHA256:       prefixSHA,
			FinalWAVSHA256:     finalWAVSHA,
			ChunkSHA256:        sha256Hex(chunk),
			ExpectedPayloadLen: len(chunk),
			Payload:            chunk,
		})
		seq++
	}
	return pkts
}

// ReconstructFinal reassembles a sequence of NexumAudioPacketV1 packets (including
// out-of-order and duplicate packets) into a validated canonical 16 kHz PCM16 WAV.
func (t *adaAudioTransport) ReconstructFinal(packets []NexumAudioPacketV1) ([]byte, TransportMetrics, error) {
	m := TransportMetrics{Mode: t.mode}
	if len(packets) == 0 {
		return nil, m, errors.New("no packets provided")
	}

	// Separate preview chunks vs final/tail chunks vs full-WAV fallback.
	previewMap := make(map[uint32]NexumAudioPacketV1)
	finalMap := make(map[uint32]NexumAudioPacketV1)
	truncatedPrevSeqs := make(map[uint32]struct{})
	truncatedFinalSeqs := make(map[uint32]struct{})
	var fallbackPkt *NexumAudioPacketV1
	var tailMeta NexumAudioPacketV1
	hasTailMeta := false

	for _, pkt := range packets {
		if err := pkt.Validate(); err != nil {
			m.PacketsTruncated++
			if pkt.IsPreview {
				truncatedPrevSeqs[pkt.Seq] = struct{}{}
			} else {
				truncatedFinalSeqs[pkt.Seq] = struct{}{}
			}
			continue
		}
		if pkt.IsFullWAVFallback {
			cp := pkt
			fallbackPkt = &cp
			continue
		}
		if pkt.IsPreview {
			if _, dup := previewMap[pkt.Seq]; dup {
				m.PacketsDuplicated++
				continue
			}
			previewMap[pkt.Seq] = pkt
		} else {
			if _, dup := finalMap[pkt.Seq]; dup {
				m.PacketsDuplicated++
				continue
			}
			finalMap[pkt.Seq] = pkt
			if pkt.IsTail {
				tailMeta = pkt
				hasTailMeta = true
			}
		}
	}

	// Count only unresolved truncated chunks (not repaired by a valid retransmission).
	unresolvedTruncated := 0
	for seq := range truncatedPrevSeqs {
		if _, ok := previewMap[seq]; !ok {
			unresolvedTruncated++
		}
	}
	for seq := range truncatedFinalSeqs {
		if _, ok := finalMap[seq]; !ok {
			unresolvedTruncated++
		}
	}

	if fallbackPkt != nil {
		if _, _, err := capture.DecodeAndValidateWAVPCM16(fallbackPkt.Payload, capture.DefaultMaxWAVBytes); err != nil {
			return nil, m, fmt.Errorf("invalid fallback full WAV: %w", err)
		}
		m.FullWAVFallbackCount = 1
		m.ByteForByteVerified = true
		return append([]byte(nil), fallbackPkt.Payload...), m, nil
	}

	if t.mode == ModeFullWAV {
		pkt, ok := finalMap[0]
		if !ok {
			return nil, m, errors.New("missing full final WAV packet")
		}
		if _, _, err := capture.DecodeAndValidateWAVPCM16(pkt.Payload, capture.DefaultMaxWAVBytes); err != nil {
			return nil, m, fmt.Errorf("invalid canonical final WAV: %w", err)
		}
		m.ByteForByteVerified = true
		return append([]byte(nil), pkt.Payload...), m, nil
	}

	reassembleOrdered := func(mp map[uint32]NexumAudioPacketV1) ([]byte, int, bool) {
		if len(mp) == 0 {
			return nil, 0, false
		}
		var maxSeq uint32
		foundTail := false
		for seq, p := range mp {
			if seq > maxSeq {
				maxSeq = seq
			}
			if p.IsTail {
				foundTail = true
			}
		}
		missing := 0
		var buf bytes.Buffer
		for s := uint32(0); s <= maxSeq; s++ {
			p, ok := mp[s]
			if !ok {
				missing++
				continue
			}
			buf.Write(p.Payload)
		}
		return buf.Bytes(), missing, foundTail
	}

	if t.mode == ModeSequencedChunks {
		pcm, missing, foundTail := reassembleOrdered(finalMap)
		if missing > 0 || !foundTail || unresolvedTruncated > 0 {
			return nil, m, fmt.Errorf("incomplete sequenced chunks: missing=%d truncated=%d tail=%t", missing, unresolvedTruncated, foundTail)
		}
		wav, err := wrapCanonicalWAV(pcm)
		if err != nil {
			return nil, m, err
		}
		if _, _, err := capture.DecodeAndValidateWAVPCM16(wav, capture.DefaultMaxWAVBytes); err != nil {
			return nil, m, err
		}
		if hasTailMeta && tailMeta.FinalWAVSHA256 != "" && sha256Hex(wav) != tailMeta.FinalWAVSHA256 {
			return nil, m, errors.New("sequenced chunks final WAV SHA-256 mismatch")
		}
		m.ByteForByteVerified = true
		return wav, m, nil
	}

	// ModeVerifiedPrefixTail: reassemble preview prefix + final tail and verify via Fari DecideAudioReuse.
	previewPCM, prevMissing, prevTail := reassembleOrdered(previewMap)
	tailPCM, tailMissing, finalTail := reassembleOrdered(finalMap)
	missingChunks := prevMissing + tailMissing
	if !prevTail || !finalTail || !hasTailMeta {
		missingChunks++
	}

	prefixBytesNeeded := tailMeta.SafePrefixSamples * 2
	prefixMatch := false
	var candidateWAV []byte
	wavValid := false
	wavExactMatch := false
	resampleCtxValid := tailMeta.SrcSampleRate > 0 && prefixBytesNeeded >= 0 && prefixBytesNeeded <= len(previewPCM)

	if resampleCtxValid && missingChunks == 0 && unresolvedTruncated == 0 {
		prefixSlice := previewPCM[:prefixBytesNeeded]
		prefixMatch = sha256Hex(prefixSlice) == tailMeta.PrefixSHA256
		combined := make([]byte, len(prefixSlice)+len(tailPCM))
		copy(combined, prefixSlice)
		copy(combined[len(prefixSlice):], tailPCM)
		if wav, err := wrapCanonicalWAV(combined); err == nil {
			if _, _, err := capture.DecodeAndValidateWAVPCM16(wav, capture.DefaultMaxWAVBytes); err == nil {
				wavValid = true
				wavExactMatch = tailMeta.FinalWAVSHA256 != "" && sha256Hex(wav) == tailMeta.FinalWAVSHA256
				candidateWAV = wav
			}
		}
	}

	reuseOK := DecideAudioReuse(prefixMatch, wavExactMatch, missingChunks, unresolvedTruncated, resampleCtxValid, wavValid)
	m.ReuseApproved = reuseOK
	if !reuseOK {
		return nil, m, errors.New("audio reuse rejected by Fari policy; full final WAV fallback required")
	}
	m.ByteForByteVerified = true
	return candidateWAV, m, nil
}

// Transfer executes a full simulated preview + final transfer over req.Network
// with req.Faults (reordering, loss, duplicates, truncation, mismatch) and verifies
// byte-for-byte reconstruction against capture.BuildCanonicalWAV.
func (t *adaAudioTransport) Transfer(req AudioTransferRequest) (AudioTransferResult, error) {
	if req.Network.BandwidthBPS <= 0 {
		req.Network = DefaultE2NetworkProfiles()[0]
	}
	canonicalFinalWAV, err := capture.BuildCanonicalWAV(req.FinalSamples, req.SrcSampleRate)
	if err != nil {
		return AudioTransferResult{}, err
	}

	// Use fresh transport state for this transfer so calls never bleed across turns.
	local := NewAudioTransport(t.mode).(*adaAudioTransport)

	previewPkts, err := local.SendPreview(req.SessionID, req.TurnID, req.Revision, req.PreviewSamples, req.SrcSampleRate)
	if err != nil {
		return AudioTransferResult{}, err
	}
	finalPkts, err := local.sendFinalWithCanonical(req.SessionID, req.TurnID, req.Revision, req.FinalSamples, req.SrcSampleRate, canonicalFinalWAV)
	if err != nil {
		return AudioTransferResult{}, err
	}

	// Simulate preview phase delivery (with optional packet faults on preview chunks).
	prevDeliver, prevStats := simulateChannelDelivery(previewPkts, req.Network, NoFaults())

	// Simulate final phase delivery with injected faults.
	finalDeliver, finalStats := simulateChannelDelivery(finalPkts, req.Network, req.Faults)

	// Apply persistent mismatch or context corruption faults if requested.
	if req.Faults.PersistentMismatch && t.mode == ModeVerifiedPrefixTail && len(finalDeliver) > 0 {
		for i := range finalDeliver {
			if finalDeliver[i].IsTail {
				finalDeliver[i].PrefixSHA256 = "corrupted_prefix_digest_mismatch"
			}
		}
	}
	if req.Faults.CorruptContext && t.mode == ModeVerifiedPrefixTail && len(finalDeliver) > 0 {
		for i := range finalDeliver {
			if finalDeliver[i].IsTail {
				finalDeliver[i].SafePrefixSamples = len(req.PreviewSamples)*2 + 999999
			}
		}
	}

	combinedPkts := append(append([]NexumAudioPacketV1(nil), prevDeliver...), finalDeliver...)
	reconstructed, recMetrics, recErr := local.ReconstructFinal(combinedPkts)

	metrics := TransportMetrics{
		Mode:                 t.mode,
		PreviewBytesSent:     prevStats.wireBytes,
		FinalBytesSent:       finalStats.wireBytes,
		TotalBytesSent:       prevStats.wireBytes + finalStats.wireBytes,
		RetransmitBytes:      prevStats.retransmitBytes + finalStats.retransmitBytes,
		PacketsSent:          prevStats.packetsSent + finalStats.packetsSent,
		PacketsRetransmitted: prevStats.retransmits + finalStats.retransmits,
		PacketsReordered:     finalStats.reordered,
		PacketsDuplicated:    finalStats.duplicated,
		PacketsLost:          finalStats.lost,
		PacketsTruncated:     finalStats.truncated,
		ReuseApproved:        recMetrics.ReuseApproved,
		FinalUploadLatencyMS: finalStats.latencyMS,
		TotalUploadLatencyMS: prevStats.latencyMS + finalStats.latencyMS,
	}

	// On reuse rejection or mismatch, evaluate Fari ShouldRequestFullWAVOnce and request
	// the full final WAV EXACTLY ONCE.
	fullWAVRequested := false
	if recErr != nil && ShouldRequestFullWAVOnce(false, fullWAVRequested) {
		fullWAVRequested = true
		fbPkt := NexumAudioPacketV1{
			SchemaVersion:      NexumAudioPacketSchemaV1,
			SessionID:          req.SessionID,
			TurnID:             req.TurnID,
			Revision:           req.Revision,
			Seq:                0,
			IsPreview:          false,
			IsTail:             true,
			IsFullWAVFallback:  true,
			SrcSampleRate:      req.SrcSampleRate,
			TotalOutSamples:    (len(canonicalFinalWAV) - capture.WAVHeaderBytes) / 2,
			FinalWAVSHA256:     sha256Hex(canonicalFinalWAV),
			ChunkSHA256:        sha256Hex(canonicalFinalWAV),
			ExpectedPayloadLen: len(canonicalFinalWAV),
			Payload:            append([]byte(nil), canonicalFinalWAV...),
		}
		fbWire := fbPkt.WireBytes()
		fbLatencyMS := (2.0 * req.Network.OneWayDelayMS) + (float64(fbWire)/req.Network.BandwidthBPS)*1000.0
		metrics.FinalBytesSent += fbWire
		metrics.TotalBytesSent += fbWire
		metrics.PacketsSent++
		metrics.FullWAVFallbackCount++
		metrics.FinalUploadLatencyMS += fbLatencyMS
		metrics.TotalUploadLatencyMS += fbLatencyMS
		combinedPkts = append(combinedPkts, fbPkt)

		reconstructed, _, recErr = local.ReconstructFinal([]NexumAudioPacketV1{fbPkt})
		if recErr != nil {
			return AudioTransferResult{}, fmt.Errorf("full WAV fallback failed: %w", recErr)
		}
		// Verify Fari refuses a second full WAV request.
		if ShouldRequestFullWAVOnce(false, fullWAVRequested) {
			return AudioTransferResult{}, errors.New("policy bug: allowed duplicate full WAV fallback")
		}
	} else if recErr != nil {
		return AudioTransferResult{}, recErr
	}

	// Confirm byte-for-byte identity against canonical final WAV before ASR reuse!
	exact := capture.EqualPCM16WAV(reconstructed, canonicalFinalWAV)
	metrics.ByteForByteVerified = exact
	metrics.UndetectedDiff = !exact

	return AudioTransferResult{
		CanonicalFinalWAV: canonicalFinalWAV,
		ReconstructedWAV:  reconstructed,
		Packets:           combinedPkts,
		Metrics:           metrics,
	}, nil
}

type channelDeliveryStats struct {
	wireBytes       int64
	retransmitBytes int64
	packetsSent     int
	retransmits     int
	reordered       int
	duplicated      int
	lost            int
	truncated       int
	latencyMS       float64
}

func simulateChannelDelivery(pkts []NexumAudioPacketV1, net NetworkProfile, faults FaultProfile) ([]NexumAudioPacketV1, channelDeliveryStats) {
	var st channelDeliveryStats
	if len(pkts) == 0 {
		return nil, st
	}

	var onWire []NexumAudioPacketV1
	var needRetransmit []NexumAudioPacketV1

	for i, p := range pkts {
		st.wireBytes += p.WireBytes()
		st.packetsSent++

		if faults.DropSeqIndex >= 0 && i == faults.DropSeqIndex%len(pkts) {
			st.lost++
			needRetransmit = append(needRetransmit, p)
			continue
		}
		if faults.TruncateSeqIndex >= 0 && i == faults.TruncateSeqIndex%len(pkts) && len(p.Payload) > 4 {
			st.truncated++
			bad := p
			bad.Payload = append([]byte(nil), p.Payload[:len(p.Payload)/2]...)
			onWire = append(onWire, bad)
			needRetransmit = append(needRetransmit, p)
			continue
		}
		onWire = append(onWire, p)
		if faults.DuplicateSeqIndex >= 0 && i == faults.DuplicateSeqIndex%len(pkts) {
			st.duplicated++
			dup := p
			dup.Payload = append([]byte(nil), p.Payload...)
			onWire = append(onWire, dup)
			st.wireBytes += dup.WireBytes()
			st.packetsSent++
		}
	}

	// Apply deterministic packet reordering if requested and >= 2 packets arrived.
	if faults.ReorderPackets && len(onWire) >= 2 {
		for i := 0; i+1 < len(onWire); i += 2 {
			onWire[i], onWire[i+1] = onWire[i+1], onWire[i]
			st.reordered++
		}
	}

	// Compute pipelined initial flight latency: one-way delay + total serialization time.
	st.latencyMS = net.OneWayDelayMS + (float64(st.wireBytes)/net.BandwidthBPS)*1000.0

	// Selective ACK/retransmit for any lost or truncated packets (1 RTT + retransmit serialization).
	if len(needRetransmit) > 0 {
		var retxBytes int64
		for _, p := range needRetransmit {
			cp := p
			cp.Payload = append([]byte(nil), p.Payload...)
			onWire = append(onWire, cp)
			retxBytes += cp.WireBytes()
			st.retransmits++
			st.packetsSent++
		}
		st.retransmitBytes += retxBytes
		st.wireBytes += retxBytes
		st.latencyMS += (2.0 * net.OneWayDelayMS) + (float64(retxBytes)/net.BandwidthBPS)*1000.0
	}

	return onWire, st
}

// ---------------------------------------------------------------------------
// E2 study runner: 20 short + 20 long recordings x 2 delays + fault injection + 100%-miss
// ---------------------------------------------------------------------------

