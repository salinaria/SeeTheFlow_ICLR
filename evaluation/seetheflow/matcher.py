"""
Node matching and edge remapping utilities.
Maps predicted nodes to ground truth nodes based on label similarity.
"""
from typing import Dict, Set, Tuple
from utils import similarity_ratio


def get_robust_similarity(s1: str, s2: str) -> float:
    """Calculates similarity robust to word reordering."""
    if not s1 and not s2: return 1.0 # Both empty = match
    if not s1 or not s2: return 0.0
    
    sim_standard = similarity_ratio(s1, s2)
    t1 = " ".join(sorted(s1.split()))
    t2 = " ".join(sorted(s2.split()))
    sim_token = similarity_ratio(t1, t2)
    
    return max(sim_standard, sim_token)

def find_best_node_mapping(gt_nodes, pred_nodes, gt_shapes, pred_shapes, threshold=0.7):
    mapping = {}
    gt_used = set()
    matches = []
    
    for pred_id, pred_label in pred_nodes.items():
        for gt_id, gt_label in gt_nodes.items():
            if gt_id in gt_used: continue
            
            sim = get_robust_similarity(pred_label, gt_label)
            
            # Tie-breaker: If text similarity is high, give a small bonus if shapes match perfectly
            shape_bonus = 0.05 if pred_shapes.get(pred_id, "unknown") == gt_shapes.get(gt_id, "unknown") else 0.0
            
            if sim >= threshold:
                matches.append((pred_id, gt_id, sim + shape_bonus, sim))
    
    # Sort by total score (similarity + shape bonus)
    matches.sort(key=lambda x: x[2], reverse=True)
    
    for pred_id, gt_id, total_score, raw_sim in matches:
        if pred_id not in mapping and gt_id not in gt_used:
            mapping[pred_id] = gt_id
            gt_used.add(gt_id)
            
    return mapping

def remap_edges(
    edges: Set[Tuple[str, str, str]], 
    id_map: Dict[str, str]
) -> Set[Tuple[str, str, str]]:
    remapped = set()
    for src, dst, label in edges:
        if src in id_map and dst in id_map:
            remapped.add((id_map[src], id_map[dst], label))
    return remapped