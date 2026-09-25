"""
Core evaluator for Mermaid diagram comparison.
Implements node matching, edge F1, coverage-weighted metrics,
graph edit distance, and subgraph metrics.
"""

import io
import math
from typing import Optional

import networkx as nx
from rapidfuzz import fuzz

from parser import parse_mermaid, MermaidGraph, MermaidNode, MermaidEdge, MermaidSubgraph
from metrics import DiagramMetrics


# ---------------------------------------------------------------------------
# String similarity (Levenshtein-based edit similarity, as in the paper)
# ---------------------------------------------------------------------------

def edit_similarity(s1: str, s2: str) -> float:
    """
    ES(S1, S2) = 1 - EditDistance(S1, S2) / max(|S1|, |S2|)
    Uses rapidfuzz for speed.
    """
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    # rapidfuzz.fuzz.ratio returns 0-100 scaled similarity
    return fuzz.ratio(s1.lower(), s2.lower()) / 100.0


def node_similar(a: str, b: str, threshold: float) -> bool:
    return edit_similarity(a, b) >= threshold


# ---------------------------------------------------------------------------
# Node matching
# ---------------------------------------------------------------------------

def match_nodes(
    gt_nodes: dict,        # id → MermaidNode
    pred_nodes: dict,      # id → MermaidNode
    threshold: float = 0.90,
):
    """
    Greedy bipartite matching of GT nodes to pred nodes by label similarity.
    Returns:
        matched_pairs: list of (gt_node, pred_node, label_error, shape_error)
        missing_nodes: gt nodes with no match
        extra_nodes:   pred nodes with no match
    """
    gt_list = list(gt_nodes.values())
    pred_list = list(pred_nodes.values())

    # Build similarity matrix
    used_pred = set()
    matched_pairs = []
    missing = []

    # Sort GT nodes; for each, find best unmatched pred node
    for gt_node in gt_list:
        best_score = -1.0
        best_pred = None
        for pred_node in pred_list:
            if pred_node.id in used_pred:
                continue
            score = edit_similarity(gt_node.label, pred_node.label)
            if score > best_score:
                best_score = score
                best_pred = pred_node

        if best_pred is not None and best_score >= threshold:
            label_error = best_score < 1.0   # labels differ but close enough
            shape_error = gt_node.shape != best_pred.shape
            matched_pairs.append((gt_node, best_pred, label_error, shape_error))
            used_pred.add(best_pred.id)
        else:
            missing.append(gt_node)

    extra = [p for p in pred_list if p.id not in used_pred]
    return matched_pairs, missing, extra


# ---------------------------------------------------------------------------
# Edge matching helpers
# ---------------------------------------------------------------------------

def _node_label_to_matched_label(
    node_label: str,
    gt_to_pred_label: dict,    # gt_label → pred_label
) -> Optional[str]:
    return gt_to_pred_label.get(node_label)


def _build_label_maps(matched_pairs):
    """
    Returns:
        gt_label_to_pred_label: dict mapping GT node label → pred node label
        pred_label_to_gt_label: reverse
    """
    gt_to_pred = {}
    pred_to_gt = {}
    for gt_node, pred_node, _, _ in matched_pairs:
        gt_to_pred[gt_node.label] = pred_node.label
        pred_to_gt[pred_node.label] = gt_node.label
    return gt_to_pred, pred_to_gt


def _edge_key_strict(src_label: str, rel: str, dst_label: str) -> tuple:
    return (src_label.lower().strip(), rel.lower().strip(), dst_label.lower().strip())


def _edge_key_struct(src_label: str, dst_label: str) -> tuple:
    return (src_label.lower().strip(), dst_label.lower().strip())


def build_edge_triplets(graph: MermaidGraph):
    """
    Convert MermaidGraph edges into (src_label, rel, dst_label) triplets.
    src/dst use node labels (not ids).
    """
    triplets = []
    for edge in graph.edges:
        src_label = graph.nodes[edge.src].label if edge.src in graph.nodes else edge.src
        dst_label = graph.nodes[edge.dst].label if edge.dst in graph.nodes else edge.dst
        rel = edge.label.strip() if edge.label else 'connectedTo'
        triplets.append((src_label, rel, dst_label))
    return triplets


def build_subgraph_triplets(graph: MermaidGraph):
    """(member_label, partOf, subgraph_label) triplets."""
    triplets = []
    for sg in graph.subgraphs:
        for member_id in sg.members:
            member_label = graph.nodes[member_id].label if member_id in graph.nodes else member_id
            triplets.append((member_label, 'partOf', sg.label))
    return triplets


# ---------------------------------------------------------------------------
# F1 computation helpers
# ---------------------------------------------------------------------------

def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _prf(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f = _f1(p, r)
    return p, r, f


# ---------------------------------------------------------------------------
# Edge F1 — strict and structural
# ---------------------------------------------------------------------------

def compute_edge_f1(
    gt_triplets: list,
    pred_triplets: list,
    gt_to_pred: dict,     # gt_node_label → pred_node_label (for translation)
    pred_to_gt: dict,
    fuzzy_threshold: float = 0.90,
):
    """
    Compute strict and structural edge F1.

    Strict: (src, rel, dst) must all match (fuzzy for labels, exact for rel).
    Structural: only (src, dst) must match (edge labels ignored).

    We translate GT triplets to pred label space for fair comparison.
    Returns:
        strict (p, r, f1), struct (p, r, f1), edge_label_errors, missing_connections, extra_connections
    """
    # Translate GT triplets to pred label space
    def translate_triplet(src, rel, dst):
        t_src = gt_to_pred.get(src, src)
        t_dst = gt_to_pred.get(dst, dst)
        return t_src, rel, t_dst

    gt_translated = [translate_triplet(*t) for t in gt_triplets]

    # --- Strict matching ---
    # For each GT triplet, find best matching pred triplet (fuzzy on src/dst, exact on rel)
    pred_used_strict = set()
    strict_tp = 0
    edge_label_errors = 0
    struct_matches_with_label_error = 0

    pred_struct_keys = {}  # (src, dst) → list of indices
    for idx, (s, r, d) in enumerate(pred_triplets):
        key = _edge_key_struct(s, d)
        pred_struct_keys.setdefault(key, []).append(idx)

    pred_used_struct = set()
    struct_tp = 0

    for gt_idx, (gs, gr, gd) in enumerate(gt_translated):
        # Try to find a matching pred triplet
        best_strict = None
        best_struct = None

        for pred_idx, (ps, pr, pd) in enumerate(pred_triplets):
            if pred_idx in pred_used_strict:
                continue
            src_sim = edit_similarity(gs, ps)
            dst_sim = edit_similarity(gd, pd)
            if src_sim >= fuzzy_threshold and dst_sim >= fuzzy_threshold:
                # Structure matches — check relation
                if pred_idx not in pred_used_struct:
                    best_struct = pred_idx
                rel_sim = edit_similarity(gr, pr)
                if rel_sim >= fuzzy_threshold:
                    best_strict = pred_idx
                    break

        if best_strict is not None:
            strict_tp += 1
            pred_used_strict.add(best_strict)
            if best_struct is not None and best_struct not in pred_used_struct:
                pred_used_struct.add(best_struct)
            struct_tp += 1
        elif best_struct is not None:
            pred_used_struct.add(best_struct)
            struct_tp += 1
            edge_label_errors += 1

    gt_n = len(gt_translated)
    pred_n = len(pred_triplets)

    strict_fp = pred_n - strict_tp
    strict_fn = gt_n - strict_tp
    struct_fp = pred_n - struct_tp
    struct_fn = gt_n - struct_tp

    missing_connections = strict_fn
    extra_connections = strict_fp

    sp, sr, sf = _prf(strict_tp, strict_fp, strict_fn)
    stp, str_, stf = _prf(struct_tp, struct_fp, struct_fn)

    return (sp, sr, sf), (stp, str_, stf), edge_label_errors, missing_connections, extra_connections


# ---------------------------------------------------------------------------
# Coverage-weighted edge metrics
# ---------------------------------------------------------------------------

def compute_cw_edge_metrics(
    gt_triplets: list,
    pred_triplets: list,
    node_coverage: float,
    gt_to_pred: dict,
    fuzzy_threshold: float = 0.90,
):
    """
    Coverage-weighted F1.
    Precision = structural_precision × node_coverage  (rewards finding more nodes)
    Recall    = structural_recall × node_coverage
    """
    _, (stp, str_, stf), _, _, _ = compute_edge_f1(
        gt_triplets, pred_triplets, gt_to_pred, {}, fuzzy_threshold
    )
    cw_p = stp * node_coverage
    cw_r = str_ * node_coverage
    cw_f = _f1(cw_p, cw_r)
    return cw_p, cw_r, cw_f


# ---------------------------------------------------------------------------
# Graph Edit Distance
# ---------------------------------------------------------------------------

def compute_ged(
    gt_graph: MermaidGraph,
    pred_graph: MermaidGraph,
    matched_pairs: list,
) -> tuple:
    """
    Approximate graph edit distance using NetworkX.
    We build simple directed graphs from labels and use optimize_graph_edit_distance.
    Falls back to a size-based estimate if GX times out.
    Returns (ged, similarity).
    """
    def build_nx(mmd_graph: MermaidGraph) -> nx.DiGraph:
        G = nx.DiGraph()
        for node in mmd_graph.nodes.values():
            G.add_node(node.label)
        for edge in mmd_graph.edges:
            src_label = mmd_graph.nodes[edge.src].label if edge.src in mmd_graph.nodes else edge.src
            dst_label = mmd_graph.nodes[edge.dst].label if edge.dst in mmd_graph.nodes else edge.dst
            rel = edge.label or 'connectedTo'
            G.add_edge(src_label, dst_label, label=rel)
        return G

    G1 = build_nx(gt_graph)
    G2 = build_nx(pred_graph)

    # For large graphs GED is intractable; use approximation
    n1, n2 = G1.number_of_nodes(), G2.number_of_nodes()
    e1, e2 = G1.number_of_edges(), G2.number_of_edges()

    # Use NetworkX's optimize_ged with a timeout via generator
    try:
        gen = nx.optimize_graph_edit_distance(
            G1, G2,
            node_match=lambda a, b: a == b,
            timeout=2.0,   # seconds
        )
        ged = next(gen)
    except Exception:
        # Fallback: |ΔV| + |ΔE|
        ged = abs(n1 - n2) + abs(e1 - e2)

    max_size = max(n1 + e1, n2 + e2, 1)
    similarity = max(0.0, 1.0 - ged / max_size)
    return float(ged), float(similarity)


# ---------------------------------------------------------------------------
# Subgraph metrics
# ---------------------------------------------------------------------------

def compute_subgraph_metrics(
    gt_graph: MermaidGraph,
    pred_graph: MermaidGraph,
    fuzzy_threshold: float = 0.90,
):
    """
    Match GT subgraphs to pred subgraphs by label similarity.
    Compute detection P/R/F1 and member F1.
    """
    gt_sgs = gt_graph.subgraphs
    pred_sgs = pred_graph.subgraphs

    if not gt_sgs and not pred_sgs:
        return {
            'gt_count': 0, 'pred_count': 0,
            'missing': 0, 'extra': 0, 'label_errors': 0,
            'precision': None, 'recall': None, 'f1': None,
            'member_f1': None,
        }

    used_pred = set()
    matched = []   # (gt_sg, pred_sg)
    label_errors = 0

    for gt_sg in gt_sgs:
        best_score = -1.0
        best_pred = None
        for i, pred_sg in enumerate(pred_sgs):
            if i in used_pred:
                continue
            score = edit_similarity(gt_sg.label, pred_sg.label)
            if score > best_score:
                best_score = score
                best_pred = (i, pred_sg)

        if best_pred is not None and best_score >= fuzzy_threshold:
            matched.append((gt_sg, best_pred[1]))
            used_pred.add(best_pred[0])
            if best_score < 1.0:
                label_errors += 1

    tp = len(matched)
    missing = len(gt_sgs) - tp
    extra = len(pred_sgs) - tp

    p, r, f = _prf(tp, extra, missing)

    # Member F1: for each matched pair, compute member overlap
    member_f1s = []
    for gt_sg, pred_sg in matched:
        # Normalize member labels
        gt_members = set()
        for mid in gt_sg.members:
            lbl = gt_graph.nodes[mid].label if mid in gt_graph.nodes else mid
            gt_members.add(lbl.lower().strip())

        pred_members = set()
        for mid in pred_sg.members:
            lbl = pred_graph.nodes[mid].label if mid in pred_graph.nodes else mid
            pred_members.add(lbl.lower().strip())

        if not gt_members and not pred_members:
            member_f1s.append(1.0)
            continue

        # Fuzzy member matching
        member_tp = 0
        used_pred_m = set()
        for gm in gt_members:
            for pm in pred_members:
                if pm in used_pred_m:
                    continue
                if edit_similarity(gm, pm) >= fuzzy_threshold:
                    member_tp += 1
                    used_pred_m.add(pm)
                    break

        m_p = member_tp / len(pred_members) if pred_members else 0.0
        m_r = member_tp / len(gt_members) if gt_members else 0.0
        member_f1s.append(_f1(m_p, m_r))

    avg_member_f1 = sum(member_f1s) / len(member_f1s) if member_f1s else None

    return {
        'gt_count': len(gt_sgs),
        'pred_count': len(pred_sgs),
        'missing': missing,
        'extra': extra,
        'label_errors': label_errors,
        'precision': p if gt_sgs or pred_sgs else None,
        'recall': r if gt_sgs or pred_sgs else None,
        'f1': f if gt_sgs or pred_sgs else None,
        'member_f1': avg_member_f1,
    }


# ---------------------------------------------------------------------------
# Diff writer
# ---------------------------------------------------------------------------

def write_diff(
    diff_file,
    name: str,
    gt_graph: MermaidGraph,
    pred_graph: MermaidGraph,
    matched_pairs: list,
    missing_nodes: list,
    extra_nodes: list,
    metrics: DiagramMetrics,
):
    sep = "=" * 70
    diff_file.write(f"\n{sep}\n")
    diff_file.write(f"DIAGRAM: {name}\n")
    diff_file.write(f"{sep}\n")

    diff_file.write(f"\nNODE MATCHING:\n")
    diff_file.write(f"  Matched: {len(matched_pairs)}\n")
    for gt_n, pred_n, le, se in matched_pairs:
        flags = []
        if le:
            flags.append(f"label_error: '{gt_n.label}' vs '{pred_n.label}'")
        if se:
            flags.append(f"shape_error: {gt_n.shape} vs {pred_n.shape}")
        flag_str = f"  [{', '.join(flags)}]" if flags else ""
        diff_file.write(f"    GT '{gt_n.label}' ↔ PRED '{pred_n.label}'{flag_str}\n")

    diff_file.write(f"  Missing nodes ({len(missing_nodes)}): "
                    f"{[n.label for n in missing_nodes]}\n")
    diff_file.write(f"  Extra nodes ({len(extra_nodes)}): "
                    f"{[n.label for n in extra_nodes]}\n")

    diff_file.write(f"\nMETRICS SUMMARY:\n")
    diff_file.write(f"  Node coverage:  {metrics.node_coverage:.3f}\n")
    diff_file.write(f"  Strict F1:      {metrics.f1:.4f}  "
                    f"(P={metrics.precision:.4f}, R={metrics.recall:.4f})\n")
    diff_file.write(f"  Struct F1:      {metrics.f1_struct:.4f}  "
                    f"(P={metrics.precision_struct:.4f}, R={metrics.recall_struct:.4f})\n")
    diff_file.write(f"  CW F1:          {metrics.cw_f1:.4f}\n")
    diff_file.write(f"  Conn F1:        {metrics.f1_connections:.4f}\n")
    diff_file.write(f"  GED:            {metrics.ged:.2f}  Sim: {metrics.similarity:.4f}\n")
    diff_file.write(f"  Errors — missing_conn: {metrics.missing_connections}  "
                    f"extra_conn: {metrics.extra_connections}  "
                    f"edge_label: {metrics.edge_label_errors}\n")
    if metrics.gt_subgraph_count > 0 or metrics.pred_subgraph_count > 0:
        diff_file.write(f"  Subgraphs — GT: {metrics.gt_subgraph_count}  "
                        f"Pred: {metrics.pred_subgraph_count}  "
                        f"Member F1: {metrics.subgraph_member_f1}\n")


# ---------------------------------------------------------------------------
# Main evaluate function
# ---------------------------------------------------------------------------

def evaluate_diagram(
    name: str,
    gt_mermaid: str,
    pred_mermaid: str,
    diff_file,
    fuzzy_threshold: float = 0.90,
) -> DiagramMetrics:
    """
    Evaluate a predicted Mermaid diagram against its ground truth.
    Writes diffs to diff_file, returns DiagramMetrics.
    """
    m = DiagramMetrics()

    # Parse both diagrams
    try:
        gt_graph = parse_mermaid(gt_mermaid)
    except Exception as e:
        diff_file.write(f"\n[ERROR parsing GT for {name}]: {e}\n")
        return m

    try:
        pred_graph = parse_mermaid(pred_mermaid)
    except Exception as e:
        diff_file.write(f"\n[ERROR parsing PRED for {name}]: {e}\n")
        return m

    # ------------------------------------------------------------------ #
    # 1. Node matching
    # ------------------------------------------------------------------ #
    matched_pairs, missing_nodes, extra_nodes = match_nodes(
        gt_graph.nodes, pred_graph.nodes, fuzzy_threshold
    )

    m.missing_nodes = len(missing_nodes)
    m.extra_nodes = len(extra_nodes)
    m.node_label_errors = sum(1 for _, _, le, _ in matched_pairs if le)
    m.shape_errors = sum(1 for _, _, _, se in matched_pairs if se)

    gt_n = len(gt_graph.nodes)
    m.node_coverage = len(matched_pairs) / gt_n if gt_n > 0 else 1.0

    gt_to_pred, pred_to_gt = _build_label_maps(matched_pairs)

    # ------------------------------------------------------------------ #
    # 2. Edge metrics
    # ------------------------------------------------------------------ #
    gt_triplets = build_edge_triplets(gt_graph)
    pred_triplets = build_edge_triplets(pred_graph)

    (sp, sr, sf), (stp, str_, stf), edge_label_errors, missing_conn, extra_conn = \
        compute_edge_f1(gt_triplets, pred_triplets, gt_to_pred, pred_to_gt, fuzzy_threshold)

    m.precision = sp
    m.recall = sr
    m.f1 = sf
    m.precision_struct = stp
    m.recall_struct = str_
    m.f1_struct = stf
    m.edge_label_errors = edge_label_errors
    m.missing_connections = missing_conn
    m.extra_connections = extra_conn

    # Coverage-weighted
    cw_p, cw_r, cw_f = compute_cw_edge_metrics(
        gt_triplets, pred_triplets, m.node_coverage, gt_to_pred, fuzzy_threshold
    )
    m.cw_edge_precision = cw_p
    m.cw_edge_recall = cw_r
    m.cw_f1 = cw_f

    # Connection F1 = f1_struct × node_coverage
    m.f1_connections = m.f1_struct * m.node_coverage

    # Total errors
    m.total_errors = (
        m.missing_nodes + m.extra_nodes + m.node_label_errors + m.shape_errors
        + m.missing_connections + m.extra_connections + m.edge_label_errors
    )

    # ------------------------------------------------------------------ #
    # 3. Graph Edit Distance
    # ------------------------------------------------------------------ #
    try:
        m.ged, m.similarity = compute_ged(gt_graph, pred_graph, matched_pairs)
    except Exception:
        m.ged = float(m.total_errors)
        m.similarity = 0.0

    # ------------------------------------------------------------------ #
    # 4. Subgraph metrics
    # ------------------------------------------------------------------ #
    sg_metrics = compute_subgraph_metrics(gt_graph, pred_graph, fuzzy_threshold)
    m.gt_subgraph_count = sg_metrics['gt_count']
    m.pred_subgraph_count = sg_metrics['pred_count']
    m.missing_subgraphs = sg_metrics['missing']
    m.extra_subgraphs = sg_metrics['extra']
    m.subgraph_label_errors = sg_metrics['label_errors']
    m.subgraph_precision = sg_metrics['precision']
    m.subgraph_recall = sg_metrics['recall']
    m.subgraph_f1 = sg_metrics['f1']
    m.subgraph_member_f1 = sg_metrics['member_f1']

    # ------------------------------------------------------------------ #
    # 5. Write diff
    # ------------------------------------------------------------------ #
    write_diff(diff_file, name, gt_graph, pred_graph,
               matched_pairs, missing_nodes, extra_nodes, m)

    return m