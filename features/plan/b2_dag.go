package plan

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"
)

const (
	// B2MinDiscardedWorkReductionPct is the SWARM.md B2 advancement threshold (>= 20%).
	B2MinDiscardedWorkReductionPct = 20.0
)

// NodeKind classifies the four typed node layers in a PlanDAG.
type NodeKind string

const (
	KindConstraint NodeKind = "constraint"
	KindRetrieval  NodeKind = "retrieval"
	KindFact       NodeKind = "fact"
	KindClause     NodeKind = "clause"
)

// IsValid reports whether k is one of the four defined NodeKinds.
func (k NodeKind) IsValid() bool {
	return k == KindConstraint || k == KindRetrieval || k == KindFact || k == KindClause
}

// IsNonverbalReadOnly reports whether k is eligible for nonverbal reuse across
// revisions when its source constraints and parent versions remain unchanged.
func (k NodeKind) IsNonverbalReadOnly() bool {
	return k == KindConstraint || k == KindRetrieval || k == KindFact
}

// IsSpeakableClause reports whether k is a speakable output clause (never reused
// across constraint changes; always regenerated from final input).
func (k NodeKind) IsSpeakableClause() bool {
	return k == KindClause
}

// Node represents one versioned node inside a PlanDAG.
type Node struct {
	ID             string         `json:"id"`
	Kind           NodeKind       `json:"kind"`
	Revision       int            `json:"revision"`
	ParentIDs      []string       `json:"parent_ids,omitempty"`
	ParentVersions map[string]int `json:"parent_versions,omitempty"`
	Invalidated    bool           `json:"invalidated"`
	ComputeCostMS  float64        `json:"compute_cost_ms"`
	Payload        string         `json:"payload"`
}

func cloneNode(n *Node) Node {
	cp := *n
	if len(n.ParentIDs) > 0 {
		cp.ParentIDs = make([]string, len(n.ParentIDs))
		copy(cp.ParentIDs, n.ParentIDs)
	}
	if len(n.ParentVersions) > 0 {
		cp.ParentVersions = make(map[string]int, len(n.ParentVersions))
		for k, v := range n.ParentVersions {
			cp.ParentVersions[k] = v
		}
	}
	return cp
}

// DraftClause is the revision-scoped speakable first-clause contract exported
// for downstream D3 (silent first buffer) and B3/C3 consumers.
type DraftClause struct {
	ClauseID                   string         `json:"clause_id"`
	Revision                   int            `json:"revision"`
	Text                       string         `json:"text"`
	ConstraintDigest           string         `json:"constraint_digest"`
	ParentVersions             map[string]int `json:"parent_versions"`
	NonverbalOnlyReuseVerified bool           `json:"nonverbal_only_reuse_verified"`
}

// InvalidationReport summarizes one ApplyRevision pass on a PlanDAG.
type InvalidationReport struct {
	PreviousRevision      int      `json:"previous_revision"`
	NewRevision           int      `json:"new_revision"`
	DAGEnabled            bool     `json:"dag_enabled"`
	ChangedConstraintIDs  []string `json:"changed_constraint_ids"`
	InvalidatedNodeIDs    []string `json:"invalidated_node_ids"`
	ReusedNonverbalIDs    []string `json:"reused_nonverbal_ids"`
	InvalidatedClauseIDs  []string `json:"invalidated_clause_ids"`
	ReusedSpeakableCount  int      `json:"reused_speakable_count"`
	TotalPriorWorkMS      float64  `json:"total_prior_work_ms"`
	DiscardedWorkMS       float64  `json:"discarded_work_ms"`
	ReusedWorkMS          float64  `json:"reused_work_ms"`
	OverheadUS            float64  `json:"overhead_us"`
	OverheadMS            float64  `json:"overhead_ms"`
	TopologicalVisitOrder []string `json:"topological_visit_order"`
}

// DAGSnapshot captures the serializable state of a PlanDAG for diffing and audits.
type DAGSnapshot struct {
	Label            string            `json:"label"`
	Revision         int               `json:"revision"`
	Enabled          bool              `json:"enabled"`
	ConstraintDigest string            `json:"constraint_digest"`
	Nodes            []Node            `json:"nodes"`
	NodeStatus       map[string]string `json:"node_status"`
}

// PlanDAG is an explicit typed dependency DAG linking user constraints,
// read-only retrievals, proposed nonverbal facts, and speakable clauses.
// Exported for direct consumption by B3 (branching), C3 (context budget), and
// D3 (revision-scoped draft clause transport).
type PlanDAG struct {
	Enabled         bool
	Revision        int
	nodes           map[string]*Node
	children        map[string][]string
	lastChangedSet  map[string]bool
	lastReusedSet   map[string]bool
	constraintMoved bool
}

// NewPlanDAG constructs an empty PlanDAG at revision 1.
// Setting enabled=false activates the safe Ada 07 fallback (discard entire draft on every revision).
func NewPlanDAG(enabled bool) *PlanDAG {
	return &PlanDAG{
		Enabled:        enabled,
		Revision:       1,
		nodes:          make(map[string]*Node),
		children:       make(map[string][]string),
		lastChangedSet: make(map[string]bool),
		lastReusedSet:  make(map[string]bool),
	}
}

// Clone creates an independent deep copy of g (useful for B3 two-hypothesis branching).
func (g *PlanDAG) Clone() *PlanDAG {
	cp := &PlanDAG{
		Enabled:         g.Enabled,
		Revision:        g.Revision,
		nodes:           make(map[string]*Node, len(g.nodes)),
		children:        make(map[string][]string, len(g.children)),
		lastChangedSet:  make(map[string]bool, len(g.lastChangedSet)),
		lastReusedSet:   make(map[string]bool, len(g.lastReusedSet)),
		constraintMoved: g.constraintMoved,
	}
	for id, n := range g.nodes {
		nc := cloneNode(n)
		cp.nodes[id] = &nc
	}
	for pid, ch := range g.children {
		chCopy := make([]string, len(ch))
		copy(chCopy, ch)
		cp.children[pid] = chCopy
	}
	for k, v := range g.lastChangedSet {
		cp.lastChangedSet[k] = v
	}
	for k, v := range g.lastReusedSet {
		cp.lastReusedSet[k] = v
	}
	return cp
}

// NodeCount returns the number of nodes currently registered in the DAG.
func (g *PlanDAG) NodeCount() int {
	return len(g.nodes)
}

// GetNode returns a deep copy of node id if present.
func (g *PlanDAG) GetNode(id string) (Node, bool) {
	n, ok := g.nodes[id]
	if !ok {
		return Node{}, false
	}
	return cloneNode(n), true
}

// AddNode inserts a new typed node into the DAG, rejecting missing parents,
// duplicate IDs, self-dependencies, invalid kinds, or cycles.
func (g *PlanDAG) AddNode(n Node) error {
	if strings.TrimSpace(n.ID) == "" {
		return errors.New("plan dag: node ID must not be empty")
	}
	if !n.Kind.IsValid() {
		return fmt.Errorf("plan dag: invalid node kind %q", n.Kind)
	}
	if _, exists := g.nodes[n.ID]; exists {
		return fmt.Errorf("plan dag: duplicate node ID %q", n.ID)
	}
	if n.ComputeCostMS < 0 {
		return fmt.Errorf("plan dag: negative compute cost for %q", n.ID)
	}
	if n.Revision <= 0 {
		n.Revision = g.Revision
	}

	// Deduplicate and sort ParentIDs deterministically.
	parentSet := make(map[string]bool, len(n.ParentIDs))
	cleanParents := make([]string, 0, len(n.ParentIDs))
	for _, pid := range n.ParentIDs {
		if pid == n.ID {
			return fmt.Errorf("plan dag: cycle detected (self-dependency on %q)", n.ID)
		}
		if _, ok := g.nodes[pid]; !ok {
			return fmt.Errorf("plan dag: node %q references unknown parent %q", n.ID, pid)
		}
		if !parentSet[pid] {
			parentSet[pid] = true
			cleanParents = append(cleanParents, pid)
		}
	}
	slices.Sort(cleanParents)
	n.ParentIDs = cleanParents

	// Populate or validate ParentVersions.
	pv := make(map[string]int, len(cleanParents))
	for _, pid := range cleanParents {
		if n.ParentVersions != nil {
			if v, ok := n.ParentVersions[pid]; ok && v > 0 {
				pv[pid] = v
				continue
			}
		}
		pv[pid] = g.nodes[pid].Revision
	}
	n.ParentVersions = pv

	// Tentatively insert and verify cycle-freedom via TopologicalOrder.
	nc := cloneNode(&n)
	g.nodes[n.ID] = &nc
	for _, pid := range cleanParents {
		g.children[pid] = append(g.children[pid], n.ID)
		slices.Sort(g.children[pid])
	}
	if _, err := g.TopologicalOrder(); err != nil {
		// Roll back on cycle.
		delete(g.nodes, n.ID)
		for _, pid := range cleanParents {
			g.children[pid] = removeString(g.children[pid], n.ID)
		}
		return err
	}
	return nil
}

// AddEdge adds a directed dependency parentID -> childID while rejecting cycles.
func (g *PlanDAG) AddEdge(parentID, childID string) error {
	parent, ok := g.nodes[parentID]
	if !ok {
		return fmt.Errorf("plan dag: unknown parent %q", parentID)
	}
	child, ok := g.nodes[childID]
	if !ok {
		return fmt.Errorf("plan dag: unknown child %q", childID)
	}
	if parentID == childID {
		return fmt.Errorf("plan dag: cycle detected (self-edge %q -> %q)", parentID, childID)
	}
	if slices.Contains(child.ParentIDs, parentID) {
		return nil
	}
	child.ParentIDs = append(child.ParentIDs, parentID)
	slices.Sort(child.ParentIDs)
	if child.ParentVersions == nil {
		child.ParentVersions = make(map[string]int)
	}
	child.ParentVersions[parentID] = parent.Revision
	g.children[parentID] = append(g.children[parentID], childID)
	slices.Sort(g.children[parentID])

	if _, err := g.TopologicalOrder(); err != nil {
		// Roll back cycle-inducing edge.
		child.ParentIDs = removeString(child.ParentIDs, parentID)
		delete(child.ParentVersions, parentID)
		g.children[parentID] = removeString(g.children[parentID], childID)
		return err
	}
	return nil
}

// UpdateNode refreshes an existing node's payload, revision, and parent versions,
// clearing its Invalidated flag (used after recomputing invalidated nodes).
func (g *PlanDAG) UpdateNode(id string, newPayload string, newRevision int, computeCostMS float64) error {
	n, ok := g.nodes[id]
	if !ok {
		return fmt.Errorf("plan dag: cannot update unknown node %q", id)
	}
	if newRevision <= 0 {
		return fmt.Errorf("plan dag: invalid revision %d", newRevision)
	}
	n.Payload = newPayload
	n.Revision = newRevision
	if computeCostMS >= 0 {
		n.ComputeCostMS = computeCostMS
	}
	n.Invalidated = false
	if n.ParentVersions == nil && len(n.ParentIDs) > 0 {
		n.ParentVersions = make(map[string]int, len(n.ParentIDs))
	}
	for _, pid := range n.ParentIDs {
		n.ParentVersions[pid] = g.nodes[pid].Revision
	}
	return nil
}

// TopologicalOrder returns a deterministic Kahn topological ordering of all node IDs.
// Returns an error if the graph contains a cycle.
func (g *PlanDAG) TopologicalOrder() ([]string, error) {
	inDegree := make(map[string]int, len(g.nodes))
	for id, n := range g.nodes {
		inDegree[id] = len(n.ParentIDs)
	}
	var ready []string
	for id, deg := range inDegree {
		if deg == 0 {
			ready = append(ready, id)
		}
	}
	slices.Sort(ready)

	order := make([]string, 0, len(g.nodes))
	for len(ready) > 0 {
		cur := ready[0]
		ready = ready[1:]
		order = append(order, cur)
		for _, ch := range g.children[cur] {
			inDegree[ch]--
			if inDegree[ch] == 0 {
				ready = append(ready, ch)
				slices.Sort(ready)
			}
		}
	}
	if len(order) != len(g.nodes) {
		return nil, errors.New("plan dag: cycle detected in dependency graph")
	}
	return order, nil
}

// ApplyRevision advances the DAG to newRevision for the given changedConstraintIDs.
//   - When Enabled is true: marks changed constraints and transitively invalidates
//     EVERY affected descendant in exact topological order, always invalidates all
//     speakable clauses (KindClause), and approves reuse ONLY for still-valid
//     nonverbal nodes via Fari CanReuseNode.
//   - When Enabled is false (Ada 07 safe fallback): discards/invalidates every
//     node in the draft on every revision.
func (g *PlanDAG) ApplyRevision(changedConstraintIDs []string, newRevision int) (InvalidationReport, error) {
	start := time.Now()
	if newRevision <= g.Revision {
		return InvalidationReport{}, fmt.Errorf("plan dag: new revision %d must exceed current revision %d", newRevision, g.Revision)
	}
	if len(changedConstraintIDs) == 0 {
		return InvalidationReport{}, errors.New("plan dag: changedConstraintIDs must not be empty")
	}

	changedSet := make(map[string]bool, len(changedConstraintIDs))
	sortedChanged := make([]string, 0, len(changedConstraintIDs))
	for _, cid := range changedConstraintIDs {
		n, ok := g.nodes[cid]
		if !ok {
			return InvalidationReport{}, fmt.Errorf("plan dag: unknown changed constraint %q", cid)
		}
		if n.Kind != KindConstraint {
			return InvalidationReport{}, fmt.Errorf("plan dag: changed ID %q has kind %q, want %q", cid, n.Kind, KindConstraint)
		}
		if !changedSet[cid] {
			changedSet[cid] = true
			sortedChanged = append(sortedChanged, cid)
		}
	}
	slices.Sort(sortedChanged)

	topo, err := g.TopologicalOrder()
	if err != nil {
		return InvalidationReport{}, err
	}

	rep := InvalidationReport{
		PreviousRevision:      g.Revision,
		NewRevision:           newRevision,
		DAGEnabled:            g.Enabled,
		ChangedConstraintIDs:  sortedChanged,
		TopologicalVisitOrder: topo,
	}

	// Sum prior compute cost across all work nodes (retrievals, facts, clauses).
	for _, id := range topo {
		n := g.nodes[id]
		if n.Kind != KindConstraint {
			rep.TotalPriorWorkMS += n.ComputeCostMS
		}
	}

	g.Revision = newRevision
	g.constraintMoved = true
	g.lastChangedSet = changedSet
	g.lastReusedSet = make(map[string]bool)

	// Safe fallback (Enabled == false): discard whole draft on every revision.
	if !g.Enabled {
		for _, id := range topo {
			n := g.nodes[id]
			n.Invalidated = true
			if changedSet[id] {
				n.Revision = newRevision
			}
			rep.InvalidatedNodeIDs = append(rep.InvalidatedNodeIDs, id)
			if n.Kind == KindClause {
				rep.InvalidatedClauseIDs = append(rep.InvalidatedClauseIDs, id)
			}
			if n.Kind != KindConstraint {
				rep.DiscardedWorkMS += n.ComputeCostMS
			}
		}
		elapsed := time.Since(start)
		rep.OverheadUS = float64(elapsed.Nanoseconds()) / 1e3
		rep.OverheadMS = float64(elapsed.Nanoseconds()) / 1e6
		return rep, nil
	}

	// Exact topological dependency invalidation (Enabled == true).
	// Step 1: Mark changed constraints invalidated and bump their revision.
	for _, cid := range sortedChanged {
		cn := g.nodes[cid]
		cn.Invalidated = true
		cn.Revision = newRevision
	}

	// Step 2: Walk in topological order; any node with an invalidated parent or
	// parent version mismatch is invalidated; every speakable clause is always
	// invalidated by Fari must_regenerate_clause.
	for _, id := range topo {
		n := g.nodes[id]
		if !n.Invalidated {
			for _, pid := range n.ParentIDs {
				p := g.nodes[pid]
				if p.Invalidated || n.ParentVersions[pid] != p.Revision {
					n.Invalidated = true
					break
				}
			}
		}
		if MustRegenerateClause(n.Kind.IsSpeakableClause(), len(sortedChanged) > 0, n.Invalidated, g.Enabled) {
			n.Invalidated = true
		}
	}

	// Step 3: Classify every node strictly through Fari CanReuseNode.
	for _, id := range topo {
		n := g.nodes[id]
		reusable := CanReuseNode(NodeReuseInput{
			DAGEnabled:              g.Enabled,
			SourceRevUnchanged:      !changedSet[id] && !n.Invalidated,
			ParentVersionsUnchanged: g.parentVersionsMatch(n),
			Invalidated:             n.Invalidated,
			IsNonverbalReadOnly:     n.Kind.IsNonverbalReadOnly(),
			IsSpeakableClause:       n.Kind.IsSpeakableClause(),
			ConstraintChanged:       len(sortedChanged) > 0,
		})
		if reusable {
			g.lastReusedSet[id] = true
			rep.ReusedNonverbalIDs = append(rep.ReusedNonverbalIDs, id)
			if n.Kind.IsSpeakableClause() {
				rep.ReusedSpeakableCount++
			}
			if n.Kind != KindConstraint {
				rep.ReusedWorkMS += n.ComputeCostMS
			}
		} else {
			n.Invalidated = true
			rep.InvalidatedNodeIDs = append(rep.InvalidatedNodeIDs, id)
			if n.Kind.IsSpeakableClause() {
				rep.InvalidatedClauseIDs = append(rep.InvalidatedClauseIDs, id)
			}
			if n.Kind != KindConstraint {
				rep.DiscardedWorkMS += n.ComputeCostMS
			}
		}
	}

	slices.Sort(rep.InvalidatedNodeIDs)
	slices.Sort(rep.ReusedNonverbalIDs)
	slices.Sort(rep.InvalidatedClauseIDs)

	elapsed := time.Since(start)
	rep.OverheadUS = float64(elapsed.Nanoseconds()) / 1e3
	rep.OverheadMS = float64(elapsed.Nanoseconds()) / 1e6
	return rep, nil
}

func (g *PlanDAG) parentVersionsMatch(n *Node) bool {
	for _, pid := range n.ParentIDs {
		p, ok := g.nodes[pid]
		if !ok || p.Invalidated || n.ParentVersions[pid] != p.Revision {
			return false
		}
	}
	return true
}

// OracleAffectedDescendants computes the ground-truth transitive closure of
// changedConstraintIDs via independent BFS reachability, plus all speakable
// clauses (which must always regenerate on any constraint revision).
func (g *PlanDAG) OracleAffectedDescendants(changedConstraintIDs []string) []string {
	visited := make(map[string]bool)
	queue := make([]string, 0, len(changedConstraintIDs))
	for _, id := range changedConstraintIDs {
		if _, ok := g.nodes[id]; ok && !visited[id] {
			visited[id] = true
			queue = append(queue, id)
		}
	}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		for _, ch := range g.children[cur] {
			if !visited[ch] {
				visited[ch] = true
				queue = append(queue, ch)
			}
		}
	}
	// Speakable clauses always regenerate when any constraint changes.
	if len(changedConstraintIDs) > 0 {
		for id, n := range g.nodes {
			if n.Kind == KindClause {
				visited[id] = true
			}
		}
	}
	out := make([]string, 0, len(visited))
	for id := range visited {
		out = append(out, id)
	}
	slices.Sort(out)
	return out
}

// -----------------------------------------------------------------------------
// Downstream Consumer Interfaces for B3, C3, and D3
// -----------------------------------------------------------------------------

// ActiveConstraints returns ID-sorted deep copies of all currently active
// (non-invalidated) user constraints for B3 and C3 consumers.
func (g *PlanDAG) ActiveConstraints() []Node {
	var out []Node
	for _, n := range g.nodes {
		if n.Kind == KindConstraint && !n.Invalidated {
			out = append(out, cloneNode(n))
		}
	}
	slices.SortFunc(out, func(a, b Node) int { return strings.Compare(a.ID, b.ID) })
	return out
}

// ValidNonverbalNodes returns ID-sorted deep copies of all nonverbal read-only
// nodes (KindConstraint, KindRetrieval, KindFact) currently approved for reuse
// by Fari CanReuseNode. Never returns any KindClause node.
func (g *PlanDAG) ValidNonverbalNodes() []Node {
	var out []Node
	for _, n := range g.nodes {
		ok := CanReuseNode(NodeReuseInput{
			DAGEnabled:              true,
			SourceRevUnchanged:      !n.Invalidated,
			ParentVersionsUnchanged: g.parentVersionsMatch(n),
			Invalidated:             n.Invalidated,
			IsNonverbalReadOnly:     n.Kind.IsNonverbalReadOnly(),
			IsSpeakableClause:       n.Kind.IsSpeakableClause(),
			ConstraintChanged:       g.constraintMoved,
		})
		if ok {
			out = append(out, cloneNode(n))
		}
	}
	slices.SortFunc(out, func(a, b Node) int { return strings.Compare(a.ID, b.ID) })
	return out
}

// ConstraintDigest returns a deterministic SHA-256 hex digest over all active
// constraints (ID, revision, payload) so D3 can verify exact match before promotion.
func (g *PlanDAG) ConstraintDigest() string {
	cs := g.ActiveConstraints()
	h := sha256.New()
	for _, c := range cs {
		fmt.Fprintf(h, "%s@r%d=%s\n", c.ID, c.Revision, c.Payload)
	}
	return hex.EncodeToString(h.Sum(nil))
}

// DraftClauseForRevision returns the primary speakable clause bound strictly to
// revision (for D3 silent first buffer transport). Returns (zero, false) if no
// non-invalidated KindClause exists at that exact revision or if any parent
// version is stale.
func (g *PlanDAG) DraftClauseForRevision(revision int) (DraftClause, bool) {
	var clauses []*Node
	for _, n := range g.nodes {
		if n.Kind == KindClause && !n.Invalidated && n.Revision == revision && g.parentVersionsMatch(n) {
			clauses = append(clauses, n)
		}
	}
	if len(clauses) == 0 {
		return DraftClause{}, false
	}
	slices.SortFunc(clauses, func(a, b *Node) int { return strings.Compare(a.ID, b.ID) })
	first := clauses[0]
	pv := make(map[string]int, len(first.ParentVersions))
	for k, v := range first.ParentVersions {
		pv[k] = v
	}
	return DraftClause{
		ClauseID:                   first.ID,
		Revision:                   first.Revision,
		Text:                       first.Payload,
		ConstraintDigest:           g.ConstraintDigest(),
		ParentVersions:             pv,
		NonverbalOnlyReuseVerified: true,
	}, true
}

// Snapshot returns a serializable JSON-friendly snapshot of the current DAG.
func (g *PlanDAG) Snapshot(label string) DAGSnapshot {
	ids := make([]string, 0, len(g.nodes))
	for id := range g.nodes {
		ids = append(ids, id)
	}
	slices.Sort(ids)

	nodes := make([]Node, 0, len(ids))
	status := make(map[string]string, len(ids))
	for _, id := range ids {
		n := g.nodes[id]
		nodes = append(nodes, cloneNode(n))
		switch {
		case n.Invalidated:
			status[id] = "invalidated"
		case g.lastReusedSet[id]:
			status[id] = "reused"
		case n.Revision == g.Revision && g.Revision > 1:
			status[id] = "regenerated"
		default:
			status[id] = "active"
		}
	}
	return DAGSnapshot{
		Label:            label,
		Revision:         g.Revision,
		Enabled:          g.Enabled,
		ConstraintDigest: g.ConstraintDigest(),
		Nodes:            nodes,
		NodeStatus:       status,
	}
}

// FormatReversalASCII renders a concise ASCII DAG diff between a pre-revision
// snapshot and a post-regeneration snapshot.
func FormatReversalASCII(before, after DAGSnapshot) string {
	var b strings.Builder
	fmt.Fprintf(&b, "DAG Diff: %s (rev %d) -> %s (rev %d)\n", before.Label, before.Revision, after.Label, after.Revision)
	beforeMap := make(map[string]Node, len(before.Nodes))
	for _, n := range before.Nodes {
		beforeMap[n.ID] = n
	}
	for _, n := range after.Nodes {
		st := after.NodeStatus[n.ID]
		prev := beforeMap[n.ID]
		marker := "[REUSED]"
		switch st {
		case "regenerated":
			marker = "[REGEN ]"
		case "invalidated":
			marker = "[INVAL ]"
		case "active":
			marker = "[ACTIVE]"
		}
		parents := "root"
		if len(n.ParentIDs) > 0 {
			parents = strings.Join(n.ParentIDs, ",")
		}
		fmt.Fprintf(&b, "  %s %-22s (%-10s) r%d->r%d  parents=[%s]\n",
			marker, n.ID, string(n.Kind), prev.Revision, n.Revision, parents)
	}
	return b.String()
}

func removeString(xs []string, target string) []string {
	out := xs[:0]
	for _, x := range xs {
		if x != target {
			out = append(out, x)
		}
	}
	return out
}

// containsPhrase reports whether phrase appears in text on alphanumeric word boundaries.
func containsPhrase(text, phrase string) bool {
	t := strings.ToLower(text)
	p := strings.ToLower(strings.TrimSpace(phrase))
	if p == "" {
		return false
	}
	isWordByte := func(b byte) bool {
		return (b >= 'a' && b <= 'z') || (b >= '0' && b <= '9')
	}
	for offset := 0; offset <= len(t)-len(p); {
		idx := strings.Index(t[offset:], p)
		if idx < 0 {
			return false
		}
		start := offset + idx
		end := start + len(p)
		leftOK := start == 0 || !isWordByte(t[start-1])
		rightOK := end == len(t) || !isWordByte(t[end])
		if leftOK && rightOK {
			return true
		}
		offset = start + 1
	}
	return false
}

// -----------------------------------------------------------------------------
// B2 24-Case Suffix-Change Corpus, Mock Regenerator, and Study Runner
// -----------------------------------------------------------------------------

