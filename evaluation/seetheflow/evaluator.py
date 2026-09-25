"""
Core evaluation logic for comparing Mermaid diagrams.
"""
from typing import TextIO
from parser import parse_nodes_and_edges, parse_subgraphs
from matcher import find_best_node_mapping, remap_edges, get_robust_similarity
from metrics import EvaluationMetrics, calculate_ged
from utils import edge_key

# Minimum label similarity to consider two subgraphs a match
_SUBGRAPH_MATCH_THRESHOLD = 0.5


def evaluate_diagram(
    name: str,
    gt_mermaid: str,
    pred_mermaid: str,
    diff_file: TextIO,
    fuzzy_threshold: float = 0.90,
) -> EvaluationMetrics:

    metrics = EvaluationMetrics()

    # -- Parse both diagrams -------------------------------------------------
    gt_nodes,   gt_edges,   gt_shapes   = parse_nodes_and_edges(gt_mermaid)
    pred_nodes, pred_edges_raw, pred_shapes = parse_nodes_and_edges(pred_mermaid)

    # -- Node mapping --------------------------------------------------------
    id_map = find_best_node_mapping(
        gt_nodes, pred_nodes, gt_shapes, pred_shapes, threshold=0.7
    )

    # -- Node evaluation -----------------------------------------------------
    _evaluate_nodes(
        name, gt_nodes, pred_nodes, gt_shapes, pred_shapes,
        id_map, diff_file, metrics, fuzzy_threshold,
    )

    metrics.gt_nodes_count   = len(gt_nodes)
    metrics.pred_nodes_count = len(pred_nodes)
    metrics.mapped_nodes_count = len(id_map)

    _report_unmapped_warnings(name, pred_nodes, pred_edges_raw, id_map, diff_file)

    pred_edges = remap_edges(pred_edges_raw, id_map)

    # -- Edge evaluation -----------------------------------------------------
    _evaluate_edges(name, gt_edges, pred_edges, diff_file, metrics, fuzzy_threshold)

    # -- Graph edit distance -------------------------------------------------
    gt_to_pred_map = {gt: pred for pred, gt in id_map.items()}
    metrics.ged        = calculate_ged(gt_edges, pred_edges_raw, gt_to_pred_map)
    metrics.similarity = 1.0 - metrics.ged   # guaranteed [0,1] by new GED normalisation

    metrics.pred_edges_count = len(pred_edges)
    metrics.gt_edges_count   = len(gt_edges)

    # -- Subgraph evaluation -------------------------------------------------
    _evaluate_subgraphs(
        name, gt_mermaid, pred_mermaid,
        gt_nodes, pred_nodes, id_map,
        diff_file, metrics, fuzzy_threshold,
    )

    return metrics


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _evaluate_nodes(
    name, gt_nodes, pred_nodes, gt_shapes, pred_shapes,
    id_map, diff_file, metrics, fuzzy_threshold,
):
    # Reverse map: gt_id -> pred_id
    gt_to_pred = {gt: pred for pred, gt in id_map.items()}

    for gt_id, gt_label in gt_nodes.items():
        pred_id = gt_to_pred.get(gt_id)

        if pred_id is None:
            metrics.missing_nodes += 1
            diff_file.write(f"[{name}] Missing node: {gt_id} ('{gt_label}')\n")
        else:
            pred_label = pred_nodes[pred_id]
            sim = get_robust_similarity(gt_label, pred_label)
            if sim < fuzzy_threshold:
                metrics.node_label_errors += 1
                diff_file.write(
                    f"[{name}] Node label mismatch {gt_id}: "
                    f"GT='{gt_label}' PRED='{pred_label}' (sim: {sim:.2f})\n"
                )

            g_shape = gt_shapes.get(gt_id, 'unknown')
            p_shape = pred_shapes.get(pred_id, 'unknown')
            if g_shape != 'unknown' and p_shape != 'unknown' and g_shape != p_shape:
                metrics.shape_errors += 1
                diff_file.write(
                    f"[{name}] Shape mismatch for {gt_id}: "
                    f"GT='{g_shape}' PRED='{p_shape}'\n"
                )

    for pred_id in pred_nodes:
        if pred_id not in id_map:
            metrics.extra_nodes += 1
            diff_file.write(
                f"[{name}] Extra node in prediction: "
                f"{pred_id} ('{pred_nodes[pred_id]}')\n"
            )


def _report_unmapped_warnings(name, pred_nodes, pred_edges_raw, id_map, diff_file):
    unmapped_pred  = set(pred_nodes.keys()) - set(id_map.keys())
    unmapped_edges = sum(
        1 for e in pred_edges_raw
        if e[0] not in id_map or e[1] not in id_map
    )
    if unmapped_pred:
        diff_file.write(
            f"[{name}] WARNING: {len(unmapped_pred)}/{len(pred_nodes)} unmapped nodes.\n"
        )
    if unmapped_edges:
        diff_file.write(
            f"[{name}] WARNING: {unmapped_edges}/{len(pred_edges_raw)} unmapped edges.\n"
        )


def _evaluate_edges(name, gt_edges, pred_edges, diff_file, metrics, fuzzy_threshold):
    gt_dict   = {edge_key(e): e[2] for e in gt_edges}
    pred_dict = {edge_key(e): e[2] for e in pred_edges}

    for gt_edge in gt_edges:
        gt_k = edge_key(gt_edge)
        if gt_k in pred_dict:
            metrics.structure_correct += 1
            sim = get_robust_similarity(gt_edge[2], pred_dict[gt_k])
            if sim >= fuzzy_threshold:
                metrics.exact_edge_matches += 1
            else:
                metrics.edge_label_errors += 1
                diff_file.write(
                    f"[{name}] Edge label mismatch {gt_edge[0]} -> {gt_edge[1]} | "
                    f"GT='{gt_edge[2]}' PRED='{pred_dict[gt_k]}'\n"
                )
        else:
            metrics.missing_connections += 1
            diff_file.write(
                f"[{name}] Missing connection: "
                f"{gt_edge[0]} -> {gt_edge[1]} ('{gt_edge[2]}')\n"
            )

    for pred_edge in pred_edges:
        if edge_key(pred_edge) not in gt_dict:
            metrics.extra_connections += 1
            diff_file.write(
                f"[{name}] Extra connection: "
                f"{pred_edge[0]} -> {pred_edge[1]} ('{pred_edge[2]}')\n"
            )


def _evaluate_subgraphs(
    name, gt_mermaid, pred_mermaid,
    gt_nodes, pred_nodes, id_map,
    diff_file, metrics, fuzzy_threshold,
):
    """
    Compare subgraph structure between GT and prediction.

    Matching strategy
    -----------------
    Subgraphs are matched greedily by label similarity (highest first).
    For each matched pair we report:
      - label correctness  (sim < fuzzy_threshold → label error)
      - member-set F1      (which nodes were correctly grouped)

    Unmatched GT subgraphs → missing; unmatched pred subgraphs → extra.
    """
    gt_sgs   = parse_subgraphs(gt_mermaid,   known_nodes=set(gt_nodes.keys()))
    pred_sgs = parse_subgraphs(pred_mermaid, known_nodes=set(pred_nodes.keys()))

    metrics.gt_subgraph_count   = len(gt_sgs)
    metrics.pred_subgraph_count = len(pred_sgs)

    if not gt_sgs and not pred_sgs:
        return   # nothing to do

    # Build gt_id -> pred_id node map for member remapping
    gt_to_pred_nodes = {gt: pred for pred, gt in id_map.items()}

    # --- Match subgraphs by label similarity --------------------------------
    candidates = []
    for gt_id, gt_sg in gt_sgs.items():
        for pred_id, pred_sg in pred_sgs.items():
            sim = get_robust_similarity(gt_sg['label'], pred_sg['label'])
            candidates.append((gt_id, pred_id, sim))
    candidates.sort(key=lambda x: x[2], reverse=True)

    matched_gt   = set()
    matched_pred = set()
    matches      = []

    for gt_id, pred_id, sim in candidates:
        if gt_id in matched_gt or pred_id in matched_pred:
            continue
        if sim >= _SUBGRAPH_MATCH_THRESHOLD:
            matches.append((gt_id, pred_id, sim))
            matched_gt.add(gt_id)
            matched_pred.add(pred_id)

    # --- Unmatched ----------------------------------------------------------
    for gt_id in gt_sgs:
        if gt_id not in matched_gt:
            metrics.missing_subgraphs += 1
            diff_file.write(
                f"[{name}] Missing subgraph: '{gt_sgs[gt_id]['label']}'\n"
            )

    for pred_id in pred_sgs:
        if pred_id not in matched_pred:
            metrics.extra_subgraphs += 1
            diff_file.write(
                f"[{name}] Extra subgraph in prediction: "
                f"'{pred_sgs[pred_id]['label']}'\n"
            )

    # --- Matched pairs ------------------------------------------------------
    for gt_id, pred_id, label_sim in matches:
        gt_sg   = gt_sgs[gt_id]
        pred_sg = pred_sgs[pred_id]

        # Label check
        if label_sim < fuzzy_threshold:
            metrics.subgraph_label_errors += 1
            diff_file.write(
                f"[{name}] Subgraph label mismatch: "
                f"GT='{gt_sg['label']}' PRED='{pred_sg['label']}' "
                f"(sim: {label_sim:.2f})\n"
            )

        # Member F1 — remap GT member IDs to pred ID space before comparing
        gt_members_remapped = {
            gt_to_pred_nodes.get(n, n) for n in gt_sg['members']
        }
        pred_members = pred_sg['members']

        correct   = len(gt_members_remapped & pred_members)
        precision = correct / len(pred_members)        if pred_members        else 0.0
        recall    = correct / len(gt_members_remapped) if gt_members_remapped else 1.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)

        metrics._subgraph_member_f1s.append(f1)

        if f1 < 1.0:
            wrong_in_pred = pred_members - gt_members_remapped
            missing_from_pred = gt_members_remapped - pred_members
            if wrong_in_pred:
                diff_file.write(
                    f"[{name}] Subgraph '{gt_sg['label']}': "
                    f"extra members {wrong_in_pred}\n"
                )
            if missing_from_pred:
                diff_file.write(
                    f"[{name}] Subgraph '{gt_sg['label']}': "
                    f"missing members {missing_from_pred}\n"
                )