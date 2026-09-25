"""
pairing_utils.py
----------------
Spatial pairing, diamond-merge (with edge collection), sub-shape splitting,
and debug-image drawing.
Used by local_runner.py, flowprompt.py, and erdprompt.py.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    _BIDI_AVAILABLE = True
except ImportError:
    _BIDI_AVAILABLE = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _dist_to_segment(p, a, b):
    """Calculates the distance from point p to the line segment ab."""
    px, py = p
    ax, ay = a
    bx, by = b
    l2 = (ax - bx)**2 + (ay - by)**2
    if l2 == 0: return ((px - ax)**2 + (py - ay)**2)**0.5
    # Project point onto line, clamped to segment [0, 1]
    t = max(0, min(1, ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / l2))
    proj = (ax + t * (bx - ax), ay + t * (by - ay))
    return ((px - proj[0])**2 + (py - proj[1])**2)**0.5


def _point_to_bbox_distance(point: tuple[float, float], bbox: tuple[float, float, float, float]) -> float:
    """Returns Euclidean distance from a point to a bbox (0 if inside)."""
    px, py = point
    x1, y1, x2, y2 = bbox
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return (dx * dx + dy * dy) ** 0.5


def _is_text_cluster_near_any_node(
    cluster_center: tuple[float, float],
    node_lookup: dict[str, dict],
    min_border_gap: float = 6.0,
) -> bool:
    """
    Reject edge-label candidates that are too close to node interiors/borders.
    This reduces false edge labels from regular node text.
    """
    for node in node_lookup.values():
        if _point_to_bbox_distance(cluster_center, node["bbox"]) <= min_border_gap:
            return True
    return False


def _resolve_edge_direction(
    cv_edge,
    node_lookup: dict[str, dict],
    fallback_from: str,
    fallback_to: str,
) -> tuple[str, str]:
    """
    Uses arrow_path endpoints to preserve direction when geometry is consistent.
    Falls back to extractor-provided direction when ambiguous.
    """
    path = getattr(cv_edge, "arrow_path", None)
    if not path or len(path) < 2:
        return fallback_from, fallback_to

    p_start = (float(path[0][0]), float(path[0][1]))
    p_end = (float(path[-1][0]), float(path[-1][1]))

    d_from_start = _point_to_bbox_distance(p_start, node_lookup[fallback_from]["bbox"])
    d_to_start = _point_to_bbox_distance(p_start, node_lookup[fallback_to]["bbox"])
    d_from_end = _point_to_bbox_distance(p_end, node_lookup[fallback_from]["bbox"])
    d_to_end = _point_to_bbox_distance(p_end, node_lookup[fallback_to]["bbox"])

    start_prefers_from = d_from_start <= d_to_start
    end_prefers_to = d_to_end <= d_from_end

    if start_prefers_from and end_prefers_to:
        return fallback_from, fallback_to
    if (not start_prefers_from) and (not end_prefers_to):
        return fallback_to, fallback_from
    return fallback_from, fallback_to


def _avg_word_height(word_list: list[dict]) -> float:
    heights = []
    for w in word_list:
        b = w.get("bbox")
        if b is not None:
            try:
                h = abs(b[2][1] - b[0][1]) if isinstance(b[0], (list, tuple)) else abs(b[2] - b[0])
                if h > 0:
                    heights.append(h)
            except Exception:
                pass
    return float(np.mean(heights)) if heights else 20.0


def _cluster_centroid(words: list[dict]) -> tuple[float, float]:
    return (
        sum(w["center"][0] for w in words) / len(words),
        sum(w["center"][1] for w in words) / len(words),
    )


def _cluster_words_by_gap(word_list: list[dict], gap_multiplier: float = 1.5) -> list[list[dict]]:
    """
    Split words into spatial clusters using adaptive Euclidean gap threshold.

    Real (photographed / screenshotted) diagrams have tighter horizontal packing
    than Graphviz renders: we also refuse to keep growing a cluster when its
    horizontal span exceeds ~max_span_mult × mean word width, which breaks the
    classic glued multi-node OCR bag (mode D).
    """
    if not word_list:
        return []
    threshold = gap_multiplier * _avg_word_height(word_list)
    widths = []
    for w in word_list:
        b = w.get("bbox")
        try:
            if b is not None and not isinstance(b[0], (list, tuple)):
                widths.append(abs(float(b[2]) - float(b[0])))
        except Exception:
            pass
    mean_w = float(np.mean(widths)) if widths else threshold
    max_span = max(4.0 * mean_w, 2.5 * threshold)

    sorted_words = sorted(word_list, key=lambda w: (w["center"][1], w["center"][0]))
    clusters: list[list[dict]] = [[sorted_words[0]]]
    for w in sorted_words[1:]:
        ccx, ccy = _cluster_centroid(clusters[-1])
        wx, wy = w["center"]
        dist = ((wx - ccx) ** 2 + (wy - ccy) ** 2) ** 0.5
        # Current cluster horizontal span if we add this word
        xs = [c["center"][0] for c in clusters[-1]] + [wx]
        span = max(xs) - min(xs)
        # Don't glue tokens that are roughly side-by-side on the same row but
        # far apart horizontally (two node titles next to each other).
        same_row = abs(wy - ccy) <= 0.8 * threshold
        if dist > threshold or (same_row and span > max_span):
            clusters.append([w])
        else:
            clusters[-1].append(w)
    return clusters


def _bbox_1_4(word_list: list[dict]) -> tuple:
    """Build a bbox from the first word in the list, expanded 1.4x."""
    b = word_list[0]["bbox"]
    x1 = b[0] - (b[2] - b[0]) * 0.4
    x2 = b[2] + (b[2] - b[0]) * 0.4
    y1 = b[1] - (b[3] - b[1]) * 0.4
    y2 = b[3] + (b[3] - b[1]) * 0.4
    return (x1, y1, x2, y2)


def _make_dummy_metrics():
    class _DM:
        ok = True
        issues: list = []
        warnings: list = []
    return _DM()


def _bbox_area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _intersection_area(a, b) -> float:
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

def _get_nearest_node_id(point: tuple[float, float], surviving_nodes: list) -> str | None:
    """Finds the ID of the node in surviving_nodes closest to the given point."""
    if not surviving_nodes:
        return None
    
    def dist_sq(node):
        return (node.center[0] - point[0])**2 + (node.center[1] - point[1])**2
    
    nearest = min(surviving_nodes, key=dist_sq)
    return nearest.id

def _reassign_edges_after_ghost_removal(cv_result, surviving_nodes, ghost_overlaps):
    """
    Fix edges after ghost node removal:
    1. Reassign edges connected to ghosts → nearest real node
    2. Create edges between nodes that were connected via ghost overlaps
    """
    surviving_ids = {n.id for n in surviving_nodes}
    new_edges = []

    # --- STEP 1: Reassign existing edges ---
    for edge in cv_result.edges:
        from_id = edge.from_id
        to_id = edge.to_id

        # Case: both nodes still exist → keep edge
        if from_id in surviving_ids and to_id in surviving_ids:
            new_edges.append(edge)
            continue

        # Case: edge involves ghost → reassign
        new_from = from_id
        new_to = to_id

        if from_id not in surviving_ids:
            ghost_center = None
            for n in cv_result.nodes:
                if n.id == from_id:
                    ghost_center = n.center
                    break
            if ghost_center:
                new_from = _get_nearest_node_id(ghost_center, surviving_nodes)

        if to_id not in surviving_ids:
            ghost_center = None
            for n in cv_result.nodes:
                if n.id == to_id:
                    ghost_center = n.center
                    break
            if ghost_center:
                new_to = _get_nearest_node_id(ghost_center, surviving_nodes)

        if new_from and new_to and new_from != new_to:
            edge.from_id = new_from
            edge.to_id = new_to
            new_edges.append(edge)

    # --- STEP 2: Create edges from ghost overlaps ---
    existing_pairs = {(e.from_id, e.to_id) for e in new_edges}

    for ghost_id, overlap_ids in ghost_overlaps.items():
        # Only keep overlaps that survived
        overlap_ids = [nid for nid in overlap_ids if nid in surviving_ids]

        for i in range(len(overlap_ids)):
            for j in range(i + 1, len(overlap_ids)):
                a, b = overlap_ids[i], overlap_ids[j]

                if (a, b) not in existing_pairs and (b, a) not in existing_pairs:
                    dummy_edge = type("Edge", (), {})()
                    dummy_edge.from_id = a
                    dummy_edge.to_id = b
                    new_edges.append(dummy_edge)

    cv_result.edges = new_edges
    return cv_result

# ---------------------------------------------------------------------------
# FIX 1: Filter ghost nodes (line artifacts AND ghost diamonds/rectangles)
#
# Ghost nodes have TWO observable signals (both must be true to drop):
#   Signal 1 — Spatial overlap: the ghost sits on top of or between real nodes,
#              so ≥ min_overlap_count neighbours each overlap ≥ overlap_threshold
#              fraction of the candidate's OWN area.
#   Signal 2 — No connectivity: no edge in cv_result.edges has this node as
#              from_id or to_id.  Real nodes always participate in at least one
#              edge; ghost detections from line crossings / arrowheads do not.
#
# Requiring BOTH signals together makes the filter precise:
#   • A real isolated node (no edges yet assigned) won't be dropped because it
#     usually doesn't overlap multiple neighbours.
#   • A real node that happens to be drawn touching another won't be dropped
#     because it does have edges.
#   • Only the spurious ghost — overlapping AND unconnected — is removed.
#
# Separate check (single signal, no edge required):
#   Check A — extreme aspect ratio + thin short side → line segment artifact.
#             These are so obviously wrong they don't need the edge signal.
# ---------------------------------------------------------------------------

def _filter_edge_impostor_nodes(
    nodes: list,
    cv_edges: list | None = None,
    overlap_threshold: float = 0.1,  # fraction of candidate's OWN area overlapping each neighbour
    min_overlap_count: int = 2,       # number of overlapping neighbours required
    aspect_threshold: float = 6.0,   # long/short ratio for line-artifact check
    thin_side_max: float = 30.0,     # short side (px) cap for line-artifact check
) -> tuple[list, dict[str, list[str]]]:
    """
    Remove CV-detected nodes that are line artifacts or ghost shapes.

    Returns
    -------
    kept_nodes    : nodes that survived filtering
    ghost_overlaps: mapping of  dropped_ghost_id -> [list of overlapping node ids]
                    Used by the caller to inject synthetic edges between every
                    pair of real nodes the ghost was sitting between.
    """
    # Build set of node IDs that appear in at least one edge
    connected_ids: set[str] = set()
    for edge in (cv_edges or []):
        connected_ids.add(edge.from_id)
        connected_ids.add(edge.to_id)

    keep = []
    ghost_overlaps: dict[str, list[str]] = {}   # ghost_id -> [overlapping real node ids]

    for i, node in enumerate(nodes):
        x1, y1, x2, y2 = node.bbox
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            keep.append(node)
            continue

        long_side  = max(w, h)
        short_side = min(w, h)
        aspect     = long_side / short_side

        # --- Check A: thin/elongated shape → line artifact (no edge signal needed) ---
        #if aspect >= aspect_threshold and short_side <= thin_side_max:
        #    print(f"  [FILTER-LINE] Dropping line-artifact node {node.id} "
        #          f"(aspect={aspect:.1f}, short_side={short_side:.0f}px)")
        #    # Line artifacts get empty overlap list — no synthetic edges needed
        #    ghost_overlaps[node.id] = []
        #    continue

        # --- Signal 2: is this node connected to any edge? -------------------
        has_edge = node.id in connected_ids

        # --- Signal 1: collect overlapping neighbours + overlap count ---------
        node_area = _bbox_area(node.bbox)
        overlapping_ids: list[str] = []
        if node_area > 0:
            for j, other in enumerate(nodes):
                if i == j:
                    continue
                inter = _intersection_area(node.bbox, other.bbox)
                if inter == 0:
                    continue
                if (inter / node_area) >= overlap_threshold:
                    overlapping_ids.append(other.id)

        # Drop only when BOTH signals fire: overlapping neighbours AND no edges
        if not has_edge and len(overlapping_ids) >= min_overlap_count:
            print(f"  [FILTER-GHOST] Dropping ghost node {node.id} "
                  f"(shape={getattr(node, 'shape', '?')}, aspect={aspect:.1f}, "
                  f"overlapping_neighbours={len(overlapping_ids)}, connected=False)")
            ghost_overlaps[node.id] = overlapping_ids
        else:
            keep.append(node)

    return keep, ghost_overlaps


# ---------------------------------------------------------------------------
# FIX 2: Remove nodes that are fully nested inside a larger sibling node
#
# Strategy:
#   For every pair of nodes, if the smaller node's bbox is almost entirely
#   contained within the larger node's bbox (containment_ratio ≥ threshold),
#   AND the smaller node has no unique OCR words that the larger node doesn't
#   already cover, it is a redundant sub-region — drop it.
#
#   We keep the smaller node only when it has a *distinct* shape class
#   (e.g. a diamond inside a rectangle is intentional in ERDs), or when
#   its text is entirely absent from the parent's word coverage.
# ---------------------------------------------------------------------------

def _filter_nested_nodes(
    nodes: list,
    all_words: list[dict],
    containment_ratio: float = 0.90,  # Increased for stricter final cleanup
    pad: int = 6,
    allow_distinct_shapes: bool = True,
) -> list:
    """
    Drop nodes whose bbox is largely inside a larger node's bbox.
    Handles both CV objects and pairing dictionaries.
    """
    def get_v(item, key, attr):
        return item.get(key) if isinstance(item, dict) else getattr(item, attr, None)

    if not nodes:
        return []

    # Sort by area descending so we check large nodes against small ones
    sorted_nodes = sorted(nodes, key=lambda x: _bbox_area(get_v(x, "bbox", "bbox")), reverse=True)
    n = len(sorted_nodes)
    drop: set[int] = set()

    for i in range(n):
        if i in drop:
            continue
        for j in range(i + 1, n):
            if j in drop:
                continue

            large = sorted_nodes[i]
            small = sorted_nodes[j]
            
            l_bbox = get_v(large, "bbox", "bbox")
            s_bbox = get_v(small, "bbox", "bbox")

            inter = _intersection_area(s_bbox, l_bbox)
            small_area = _bbox_area(s_bbox)
            
            if small_area == 0:
                drop.add(j)
                continue

            if inter / small_area < containment_ratio:
                continue

            # Allow distinct shapes if enabled
            if allow_distinct_shapes:
                s_shape = get_v(small, "shape", "shape")
                l_shape = get_v(large, "shape", "shape")
                if s_shape != l_shape:
                    continue

            # Check if small node has unique OCR words NOT covered by large
            sx1, sy1, sx2, sy2 = s_bbox
            lx1, ly1, lx2, ly2 = l_bbox
            unique_words = [
                w for w in all_words
                if (sx1 - pad) <= w["center"][0] <= (sx2 + pad)
                and (sy1 - pad) <= w["center"][1] <= (sy2 + pad)
                and not (
                    (lx1 - pad) <= w["center"][0] <= (lx2 + pad)
                    and (ly1 - pad) <= w["center"][1] <= (ly2 + pad)
                )
            ]
            
            if not unique_words:
                print(f"  [FILTER-NESTED] Dropping redundant node {get_v(small, 'id', 'id')} "
                      f"inside {get_v(large, 'id', 'id')}")
                drop.add(j)

    return [node for idx, node in enumerate(sorted_nodes) if idx not in drop]


# ---------------------------------------------------------------------------
# Step A: initial word -> node pairing
# ---------------------------------------------------------------------------

def _initial_pair(cv_result, all_words: list[dict], pad: int = 10) -> list[dict]:
    """
    Assigns each word to the SINGLE best-fitting node to prevent 
    distinct nodes from 'sharing' words and triggering accidental merges.
    """
    # 1. Map each word to the closest node that contains it (with pad)
    word_to_node_assignment = {} 
    
    for word in all_words:
        wx, wy = word["center"]
        best_node_id = None
        min_dist_sq = float('inf')
        
        for node in cv_result.nodes:
            nx1, ny1, nx2, ny2 = node.bbox
            # Is the word inside the node's padded area?
            if (nx1 - pad) <= wx <= (nx2 + pad) and (ny1 - pad) <= wy <= (ny2 + pad):
                # Tie-breaker: which node center is the word closer to?
                dist_sq = (wx - node.center[0])**2 + (wy - node.center[1])**2
                if dist_sq < min_dist_sq:
                    min_dist_sq = dist_sq
                    best_node_id = node.id
        
        if best_node_id:
            word_to_node_assignment[id(word)] = best_node_id

    # 2. Build raw_nodes using exclusive assignments
    raw_nodes = []
    for node in cv_result.nodes:
        # Only take words that were explicitly assigned to THIS node
        node_words = sorted(
            [w for w in all_words if word_to_node_assignment.get(id(w)) == node.id],
            key=lambda w: (w["center"][1], w["center"][0]),
        )
        
        raw_nodes.append({
            "id":             node.id,
            "shape":          node.shape,
            "bbox":           node.bbox,
            "center":         node.center,
            "text_extracted": " ".join(w["text"] for w in node_words).strip(),
            "_word_list":     node_words,
            "_word_centers":  [tuple(w["center"]) for w in node_words],
        })
    return raw_nodes

# ---------------------------------------------------------------------------
# Step B: diamond merge — merges nodes sharing OCR words, collects all edges,
#         sets edge_origin to the text cluster centre.
# ---------------------------------------------------------------------------
def _merge_cylinders(raw_nodes: list[dict], cv_result) -> list[dict]:
    """
    Identifies 'cylinder' patterns by spatial overlap OR proximity.
    Merges rectangle + oval into 'cylinder' and transfers all edges.
    """
    rects = [n for n in raw_nodes if n["shape"] == "rectangle"]
    ovals = [n for n in raw_nodes if n["shape"] == "oval"]
    
    if not rects or not ovals:
        return raw_nodes

    merge_map: dict[str, str] = {}  # oval_id -> rect_id
    node_lookup = {n["id"]: n for n in raw_nodes}
    
    for r in rects:
        rx1, ry1, rx2, ry2 = r["bbox"]
        for o in ovals:
            if o["id"] in merge_map:
                continue
            
            ox1, oy1, ox2, oy2 = o["bbox"]
            o_width = ox2 - ox1
            o_area = _bbox_area(o["bbox"])
            if o_area <= 0: continue

            # --- 1. OVERLAP CHECK (Your 0.2 threshold) ---
            inter = _intersection_area(r["bbox"], o["bbox"])
            overlap_ratio = inter / o_area
            
            # --- 2. PROXIMITY CHECK (Close but not touching) ---
            # Calculate vertical gap between the rectangle and the oval
            v_gap = min(abs(ry1 - oy2), abs(ry2 - oy1))
            
            # Check horizontal alignment: does the oval sit "within" the rect's width?
            h_inter = max(0, min(rx2, ox2) - max(rx1, ox1))
            h_align_ratio = h_inter / o_width if o_width > 0 else 0
            
            # Merge if they overlap OR if they are very close (<40px) and aligned
            if overlap_ratio > 0.2 or (v_gap < 40 and h_align_ratio > 0.5):
                merge_map[o["id"]] = r["id"]

    if not merge_map:
        return raw_nodes

    # --- EDGE MERGE ---
    # Reroute all edges connected to ovals to the new cylinder (rectangle)
    for edge in cv_result.edges:
        if edge.from_id in merge_map:
            edge.from_id = merge_map[edge.from_id]
        if edge.to_id in merge_map:
            edge.to_id = merge_map[edge.to_id]

    # --- NODE MERGE ---
    final_nodes = []
    merged_away = set(merge_map.keys())
    
    for node in raw_nodes:
        node_id = node["id"]
        if node_id in merged_away:
            target_id = merge_map[node_id]
            target = node_lookup[target_id]
            
            # Transfer OCR words
            seen_centers = {tuple(w["center"]) for w in target["_word_list"]}
            for w in node["_word_list"]:
                if tuple(w["center"]) not in seen_centers:
                    target["_word_list"].append(w)
            
            # Expand the Cylinder BBox to cover the cap, even if there was a gap
            tx1, ty1, tx2, ty2 = target["bbox"]
            ox1, oy1, ox2, oy2 = node["bbox"]
            target["bbox"] = (min(tx1, ox1), min(ty1, oy1), max(tx2, ox2), max(ty2, oy2))
            
            # Update metadata
            target["_word_centers"] = [tuple(w["center"]) for w in target["_word_list"]]
            target["text_extracted"] = " ".join(
                w["text"] for w in sorted(target["_word_list"], key=lambda x: (x["center"][1], x["center"][0]))
            ).strip()
            
            target["center"] = (
                (target["bbox"][0] + target["bbox"][2]) / 2,
                (target["bbox"][1] + target["bbox"][3]) / 2
            )
            target["shape"] = "cylinder"
            continue
            
        final_nodes.append(node)
        
    return final_nodes

def _merge_diamonds(raw_nodes: list[dict], cv_result) -> list[dict]:
    """
    Merge pairs of CV nodes that share OCR words, but only if they 
    spatially overlap significantly. This prevents ghosts from "clumping" 
    nearby distinct nodes.
    """
    node_map = {n["id"]: n for n in raw_nodes}
    word_to_nodes = defaultdict(list)
    for pnode in raw_nodes:
        for center in pnode["_word_centers"]:
            word_to_nodes[center].append(pnode["id"])

    shared_pairs: set = set()
    for node_ids in word_to_nodes.values():
        if len(node_ids) >= 2:
            # Check all pairs in this cluster
            ids = sorted(list(set(node_ids)))
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    id_a, id_b = ids[i], ids[j]
                    node_a, node_b = node_map[id_a], node_map[id_b]
                    
                    # --- NEW: Strict Spatial Check ---
                    inter = _intersection_area(node_a["bbox"], node_b["bbox"])
                    area_a = _bbox_area(node_a["bbox"])
                    area_b = _bbox_area(node_b["bbox"])
                    
                    if area_a == 0 or area_b == 0:
                        continue
                        
                    # Calculate how much they overlap relative to the smaller node
                    overlap_ratio = inter / min(area_a, area_b)
                    
                    # Only merge if they share a word AND overlap by at least 50%
                    if overlap_ratio > 0.5:
                        shared_pairs.add((id_a, id_b))

    if not shared_pairs:
        return raw_nodes

    # Simplify merge map (handle chain merges A->B, B->C)
    merge_into: dict[str, str] = {}
    for id_a, id_b in shared_pairs:
        merge_into[id_b] = id_a

    # Build edge lookup
    edge_index: dict[str, list] = defaultdict(list)
    for edge in cv_result.edges:
        edge_index[edge.from_id].append(edge)
        edge_index[edge.to_id].append(edge)

    for dropped_id, survivor_id in merge_into.items():
        if survivor_id not in node_map or dropped_id not in node_map:
            continue
            
        survivor = node_map[survivor_id]
        dropped  = node_map[dropped_id]

        # Merge word lists
        seen = {tuple(w["center"]) for w in survivor["_word_list"]}
        for w in dropped["_word_list"]:
            if tuple(w["center"]) not in seen:
                survivor["_word_list"].append(w)
        survivor["_word_centers"] = [tuple(w["center"]) for w in survivor["_word_list"]]

        # Text logic: keep existing cluster logic
        sx, sy = survivor["center"]
        avg_h = _avg_word_height(survivor["_word_list"])
        threshold = 2.5 * avg_h
        clusters: list[list[dict]] = []
        for w in survivor["_word_list"]:
            placed = False
            for c in clusters:
                cx, cy = _cluster_centroid(c)
                if ((w["center"][0] - cx)**2 + (w["center"][1] - cy)**2)**0.5 < threshold:
                    c.append(w)
                    placed = True
                    break
            if not placed: clusters.append([w])

        if clusters:
            best_cluster = min(clusters, key=lambda c: ((_cluster_centroid(c)[0]-sx)**2 + (_cluster_centroid(c)[1]-sy)**2))
            survivor["text_extracted"] = " ".join(w["text"] for w in best_cluster)
            survivor["edge_origin"] = _cluster_centroid(best_cluster)

        # Union edges
        survivor_edges = list(edge_index.get(survivor_id, []))
        existing_pairs = {(e.from_id, e.to_id) for e in survivor_edges}
        for edge in edge_index.get(dropped_id, []):
            if (edge.from_id, edge.to_id) not in existing_pairs:
                survivor_edges.append(edge)
        survivor["_edges"] = survivor_edges

        # --- FIX: Don't force "diamond" unless it's appropriate ---
        # If one was a cylinder or rectangle, keep that shape. 
        # Only set to diamond if the CV originally thought it was a diamond.
        if dropped["shape"] == "diamond" or survivor["shape"] == "diamond":
            survivor["shape"] = "diamond"
        
        # Expand bbox
        s_bbox, d_bbox = survivor["bbox"], dropped["bbox"]
        survivor["bbox"] = (min(s_bbox[0], d_bbox[0]), min(s_bbox[1], d_bbox[1]), 
                            max(s_bbox[2], d_bbox[2]), max(s_bbox[3], d_bbox[3]))

    dropped_ids = set(merge_into.keys())
    return [n for n in raw_nodes if n["id"] not in dropped_ids]


# ---------------------------------------------------------------------------
# Step C: sub-shape splitting for bloated nodes
# ---------------------------------------------------------------------------

def _crop_and_rerun_cv(image_path: Path, bbox: tuple, cv_extractor, metrics) -> Any:
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    x1, y1, x2, y2 = [int(v) for v in bbox]
    mx = int(max(10, min(40, (x2 - x1) * 0.10)))
    my = int(max(10, min(40, (y2 - y1) * 0.10)))
    x1m, y1m = max(0, x1 - mx), max(0, y1 - my)
    x2m, y2m = min(img.shape[1], x2 + mx), min(img.shape[0], y2 + my)
    crop = img[y1m:y2m, x1m:x2m]
    if crop.size == 0:
        return None
    tmp = Path("/tmp/_pairing_crop_tmp.png")
    cv2.imwrite(str(tmp), crop)
    try:
        result = cv_extractor.extract(tmp, metrics=metrics)
        if result and result.ok:
            for node in result.nodes:
                nx1, ny1, nx2, ny2 = node.bbox
                node.bbox   = (nx1 + x1m, ny1 + y1m, nx2 + x1m, ny2 + y1m)
                node.center = (node.center[0] + x1m, node.center[1] + y1m)
        return result
    except Exception:
        return None


def _split_bloated_nodes(
    nodes: list[dict],
    all_words: list[dict],
    image_path: Path,
    cv_extractor,
    gap_multiplier: float = 1.5,
    pad: int = 10,
) -> list[dict]:
    metrics = _make_dummy_metrics()
    result_nodes: list[dict] = []
    split_counter = 0

    for node in nodes:
        if len(_cluster_words_by_gap(node["_word_list"], gap_multiplier)) < 2:
            result_nodes.append(node)
            continue

        sub_cv = _crop_and_rerun_cv(image_path, node["bbox"], cv_extractor, metrics)
        if sub_cv is None or not sub_cv.ok or len(sub_cv.nodes) < 2:
            result_nodes.append(node)
            continue

        print(f"  [SPLIT] Node {node['id']} -> {len(sub_cv.nodes)} sub-shapes")
        for sub_node in sub_cv.nodes:
            split_counter += 1
            snx1, sny1, snx2, sny2 = sub_node.bbox
            sub_words = sorted(
                [w for w in all_words
                 if (snx1 - pad) <= w["center"][0] <= (snx2 + pad)
                 and (sny1 - pad) <= w["center"][1] <= (sny2 + pad)],
                key=lambda w: (w["center"][1], w["center"][0]),
            )
            result_nodes.append({
                "id":             f"{node['id']}_s{split_counter}",
                "shape":          sub_node.shape,
                "bbox":           sub_node.bbox,
                "center":         sub_node.center,
                "text_extracted": " ".join(w["text"] for w in sub_words).strip(),
                "_word_list":     sub_words,
                "_word_centers":  [tuple(w["center"]) for w in sub_words],
            })

    return result_nodes


# ---------------------------------------------------------------------------
# Subgraph detection
#
# A subgraph is a RECTANGLE whose bbox contains the centers of ≥2 other nodes.
# Title is recovered from OCR near the top-left corner of the container.
# ---------------------------------------------------------------------------

_SUBGRAPH_CONTAINER_SHAPES = {"rectangle", "rect", "box", "rounded_rectangle", "square"}
_NEVER_SUBGRAPH_SHAPES = {
    "diamond", "oval", "ellipse", "circle", "parallelogram",
    "cylinder", "hexagon", "terminal",
}
_MIN_CHILDREN_FOR_SUBGRAPH = 2
_TITLE_SEARCH_FRAC = 0.30
_LAYER_TITLE_RE = re.compile(
    r"(?i)\b(layer|middleware|pipeline|stack|module|phase|stage|region|"
    r"collection|execution|decision|reflection|handlers?|services?)\b"
)


def _find_subgraph_title(sg_bbox, all_words, child_word_centers, pad=6):
    x1, y1, x2, y2 = sg_bbox
    band_bottom = y1 + (y2 - y1) * _TITLE_SEARCH_FRAC
    candidates = [
        w for w in all_words
        if (x1 - pad) <= w["center"][0] <= (x2 + pad)
        and (y1 - pad) <= w["center"][1] <= band_bottom
        and tuple(w["center"]) not in child_word_centers
    ]
    if not candidates:
        return ""
    # Tighter clustering for titles (real screenshots: close layer labels)
    clusters = _cluster_words_by_gap(candidates, gap_multiplier=1.05)
    best = min(clusters, key=lambda c: (
        (_cluster_centroid(c)[0] - x1) ** 2 + (_cluster_centroid(c)[1] - y1) ** 2
    ))
    return " ".join(w["text"] for w in sorted(best, key=lambda w: w["center"][0])).strip()


def _looks_like_container(candidate, children, all_nodes) -> bool:
    """
    Real diagrams often paint layer boxes as large rounded rectangles that CV
    mis-labels. Accept those by geometry when they clearly enclose siblings.
    """
    shape = getattr(candidate, "shape", "rectangle").lower()
    if shape in _NEVER_SUBGRAPH_SHAPES:
        return False
    if shape in _SUBGRAPH_CONTAINER_SHAPES:
        return True
    # Geometry fallback: large area vs median child, ≥2 fully interior children
    c_area = _bbox_area(candidate.bbox)
    if not children:
        return False
    child_areas = [_bbox_area(c.bbox) for c in children]
    med_child = float(sorted(child_areas)[len(child_areas) // 2])
    return c_area >= 2.5 * max(med_child, 1.0) and len(children) >= _MIN_CHILDREN_FOR_SUBGRAPH


def _detect_subgraphs(cv_nodes, all_words, pad=8):
    """
    Detect subgraph container nodes. Returns (pruned_nodes, subgraph_list).
    Containers are removed from the node list so they don't appear as regular nodes.

    Important: call this *before* aggressive nested-node pruning so large
    layer boxes (RealWorld layers) are still present.
    """
    subgraph_list = []
    subgraph_ids: set[str] = set()

    sorted_nodes = sorted(cv_nodes, key=lambda n: _bbox_area(n.bbox), reverse=True)

    for candidate in sorted_nodes:
        if candidate.id in subgraph_ids:
            continue

        x1, y1, x2, y2 = candidate.bbox
        # Slightly tighter pad so sibling layers don't steal each other's kids
        children = [
            o for o in cv_nodes
            if o.id != candidate.id
            and o.id not in subgraph_ids
            and (x1 + pad * 0.25) <= o.center[0] <= (x2 - pad * 0.25)
            and (y1 + pad * 0.25) <= o.center[1] <= (y2 - pad * 0.25)
        ]
        if len(children) < _MIN_CHILDREN_FOR_SUBGRAPH:
            continue
        if not _looks_like_container(candidate, children, cv_nodes):
            continue

        # Prefer non-nested: drop children that are themselves large containers
        # to be claimed later (smaller first by processing large→small above).
        child_word_centers: set = set()
        for w in all_words:
            for child in children:
                cx1, cy1, cx2, cy2 = child.bbox
                wx, wy = w["center"]
                if (cx1 - pad) <= wx <= (cx2 + pad) and (cy1 - pad) <= wy <= (cy2 + pad):
                    child_word_centers.add(tuple(w["center"]))
                    break

        title = _find_subgraph_title(candidate.bbox, all_words, child_word_centers, pad)
        child_ids = [c.id for c in children]
        print(f"  [SUBGRAPH] Detected {candidate.id!r} (title={title!r}, children={child_ids})")
        subgraph_list.append({"id": candidate.id, "title": title,
                               "bbox": candidate.bbox, "child_ids": child_ids})
        subgraph_ids.add(candidate.id)

    pruned = [n for n in cv_nodes if n.id not in subgraph_ids]
    return pruned, subgraph_list


def _detect_subgraphs_from_titles(cv_nodes, all_words, pad=8):
    """
    Fallback hierarchy: group process boxes under OCR titles with layer keywords
    when painted containers are not standalone CV contours.
    """
    if not cv_nodes or not all_words:
        return list(cv_nodes), []

    title_words = []
    for w in all_words:
        t = (w.get("text") or "").strip()
        if not t:
            continue
        if _LAYER_TITLE_RE.search(t) or t.endswith("Layer") or t.endswith("layer"):
            title_words.append(w)
    if not title_words:
        return list(cv_nodes), []

    title_clusters = _cluster_words_by_gap(title_words, gap_multiplier=1.1)
    subgraphs: list[dict] = []
    assigned: set[str] = set()
    max_y = max(n.center[1] for n in cv_nodes)

    for i, cl in enumerate(title_clusters):
        title = " ".join(
            w["text"] for w in sorted(cl, key=lambda x: x["center"][0])
        ).strip()
        if len(title) < 3:
            continue
        xs = [w["center"][0] for w in cl]
        ys = [w["center"][1] for w in cl]
        tcx = sum(xs) / len(xs)
        tcy = sum(ys) / len(ys)
        y_top = tcy - 15
        y_bot = min(max_y + 40, tcy + max(160.0, 0.22 * max_y))
        x_left = min(xs) - 100
        x_right = max(xs) + 220
        children = [
            n
            for n in cv_nodes
            if n.id not in assigned
            and x_left <= n.center[0] <= x_right
            and y_top <= n.center[1] <= y_bot
            and n.center[1] >= tcy - 8
            and not (abs(n.center[1] - tcy) < 28 and abs(n.center[0] - tcx) < 90)
        ]
        if len(children) < 2:
            continue
        sg_id = f"sg_title_{i}"
        for c in children:
            assigned.add(c.id)
        print(
            f"  [SUBGRAPH-TITLE] {sg_id!r} title={title!r} "
            f"children={[c.id for c in children]}"
        )
        subgraphs.append(
            {
                "id": sg_id,
                "title": title,
                "bbox": (x_left, y_top, x_right, y_bot),
                "child_ids": [c.id for c in children],
            }
        )
    return list(cv_nodes), subgraphs


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def pair_nodes(
    cv_result,
    all_words: list[dict],
    image_path: Path | None = None,
    diagram_type: str = "erd",
    cv_extractor=None,
    pad: int = 10,
    gap_multiplier: float = 1.5,
    debug_dir: Path = Path("debug/"),
    language: str = "english",
    has_terminals: bool = True,
    has_cylinders: bool = True,
    has_subgraphs: bool = True,
) -> tuple[list[dict], set, list[dict], list[dict]]:
    """
    Full pairing pipeline.

    Feature flags (set to False to skip the corresponding detection/merging):
      has_terminals  : promote empty ovals → 'terminal' (Start/End nodes)
      has_cylinders  : merge oval+rectangle pairs → 'cylinder' (database shapes)
      has_subgraphs  : detect rectangle containers enclosing ≥2 child nodes

    Returns (paired_nodes, valid_node_ids, derived_edges, subgraph_info).
    """
    if debug_dir is not None and image_path is not None:
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)
        save_cv_debug_image(image_path, cv_result, all_words, language,
                            debug_dir / f"{image_path.stem}_cv_debug.png")

    # --- Step 1: Filter Ghost and Nested Nodes ---
    ghost_edge_neighbours: dict[str, set[str]] = defaultdict(set)
    for e in cv_result.edges:
        ghost_edge_neighbours[e.from_id].add(e.to_id)
        ghost_edge_neighbours[e.to_id].add(e.from_id)

    cv_result.nodes, ghost_overlaps = _filter_edge_impostor_nodes(
        cv_result.nodes, cv_edges=cv_result.edges
    )
    _reassign_edges_after_ghost_removal(cv_result, cv_result.nodes, ghost_overlaps)

    # --- Step 1b: Subgraph detection BEFORE nested prune so layer containers live ---
    subgraph_info: list[dict] = []
    if has_subgraphs and diagram_type == "flowchart":
        cv_result.nodes, subgraph_info = _detect_subgraphs(cv_result.nodes, all_words, pad=pad)
        # Fallback title-based layers when painted containers were never contours
        if len(subgraph_info) == 0:
            _, title_sgs = _detect_subgraphs_from_titles(cv_result.nodes, all_words, pad=pad)
            subgraph_info = title_sgs

    cv_result.nodes = _filter_nested_nodes(cv_result.nodes, all_words, pad=pad)

    # --- Step 2: Shape Merging and Splitting ---
    raw_nodes = _initial_pair(cv_result, all_words, pad)
    raw_nodes = _merge_diamonds(raw_nodes, cv_result)
    if has_cylinders:
        raw_nodes = _merge_cylinders(raw_nodes, cv_result)

    if image_path is not None and cv_extractor is not None:
        # Slightly tighter gap for real screenshots (default 1.5 glued multi-titles)
        raw_nodes = _split_bloated_nodes(
            raw_nodes,
            all_words,
            image_path,
            cv_extractor,
            gap_multiplier=min(gap_multiplier, 1.25),
            pad=pad,
        )

    raw_nodes = _filter_nested_nodes(raw_nodes, all_words, containment_ratio=0.9, pad=pad)

    # --- Step 3: Handle Unclassified Text (Edge Labels vs Nodes) ---
    paired_centers = {tuple(w["center"]) for n in raw_nodes for w in n["_word_list"]}
    unpaired = [w for w in all_words if tuple(w["center"]) not in paired_centers]

    node_lookup = {n["id"]: n for n in raw_nodes}
    node_ids = list(node_lookup.keys())
    edge_labels: dict[tuple[str, str], str] = {}
    remaining_unclassified: list[dict] = []

    for cluster in _cluster_words_by_gap(unpaired, gap_multiplier):
        if not cluster:
            continue
        text = " ".join(
            w["text"] for w in sorted(cluster, key=lambda w: (w["center"][1], w["center"][0]))
        ).strip()
        if not text:
            continue

        c_pt = _cluster_centroid(cluster)
        if _is_text_cluster_near_any_node(c_pt, node_lookup, min_border_gap=8.0):
            remaining_unclassified.append({
                "id": f"u{len(remaining_unclassified)}",
                "shape": "unclassified",
                "bbox": _bbox_1_4(cluster),
                "text_extracted": text,
            })
            continue

        best_pair = None
        best_score = float("inf")

        for i in range(len(node_ids)):
            for j in range(i + 1, len(node_ids)):
                id_a, id_b = node_ids[i], node_ids[j]
                node_a, node_b = node_lookup[id_a], node_lookup[id_b]

                ax, ay = node_a["center"]
                bx, by = node_b["center"]
                seg_len = ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5
                if seg_len < 20:
                    continue

                dist = _dist_to_segment(c_pt, node_a["center"], node_b["center"])
                dist_th = max(12.0, min(36.0, 0.08 * seg_len))
                if dist > dist_th:
                    continue

                v_ab = (bx - ax, by - ay)
                v_at = (c_pt[0] - ax, c_pt[1] - ay)
                denom = (v_ab[0] * v_ab[0] + v_ab[1] * v_ab[1])
                if denom <= 0:
                    continue
                t = (v_ab[0] * v_at[0] + v_ab[1] * v_at[1]) / denom
                if t < 0.15 or t > 0.85:
                    continue

                score = dist + (30.0 / seg_len)
                if score < best_score:
                    best_score = score
                    best_pair = tuple(sorted((id_a, id_b)))

        if best_pair:
            if best_pair in edge_labels:
                edge_labels[best_pair] += " " + text
            else:
                edge_labels[best_pair] = text
        else:
            remaining_unclassified.append({
                "id": f"u{len(remaining_unclassified)}",
                "shape": "unclassified",
                "bbox": _bbox_1_4(cluster),
                "text_extracted": text,
            })

    # --- Terminal promotion: empty ovals → 'terminal' BEFORE the text filter ---
    if has_terminals:
        for n in raw_nodes:
            if n["shape"] == "oval" and not n["text_extracted"].strip():
                n["shape"] = "terminal"
                print(f"  [TERMINAL] Promoted {n['id']} (empty oval) -> terminal")

    # Combine shape nodes + unclassified text nodes.
    # Keep terminals even though they have no text.
    paired_nodes = [
        {k: v for k, v in n.items() if not k.startswith("_")}
        for n in raw_nodes
        if n["text_extracted"].strip() or n["shape"] == "terminal"
    ]
    paired_nodes.extend(remaining_unclassified)
    valid_node_ids = {n["id"] for n in paired_nodes}

    # --- Tag nodes that belong to a subgraph ---
    if subgraph_info:
        node_to_subgraph: dict[str, str] = {}
        for sg in subgraph_info:
            for child_id in sg["child_ids"]:
                for pn in paired_nodes:
                    pid = pn["id"]
                    if pid == child_id or pid.startswith(child_id + "_s"):
                        node_to_subgraph[pid] = sg["id"]
        for pn in paired_nodes:
            sg_id = node_to_subgraph.get(pn["id"])
            if sg_id:
                pn["subgraph_id"] = sg_id

    # --- Step 4: Collect and Enrich Edges ---
    seen_edges: set[tuple[str, str, str]] = set()
    derived_edges: list[dict] = []
    merged_ids = {n["id"] for n in raw_nodes if "edge_origin" in n}

    def _add_edge(
        f: str,
        t: str,
        label_override: str = "",
        direction_confidence: float | None = None,
        arrow_path: list | None = None,
    ) -> None:
        if f in valid_node_ids and t in valid_node_ids and f != t:
            undirected_pair = tuple(sorted((f, t)))
            label = label_override or edge_labels.get(undirected_pair, "")
            dedup_key = (f, t, label.strip().lower())
            if dedup_key not in seen_edges:
                edge_obj = {"from_id": f, "to_id": t}
                if label:
                    edge_obj["label"] = label
                if direction_confidence is not None:
                    edge_obj["direction_confidence"] = float(direction_confidence)
                if arrow_path:
                    edge_obj["arrow_path"] = arrow_path
                derived_edges.append(edge_obj)
                seen_edges.add(dedup_key)

    for node in raw_nodes:
        for edge in node.get("_edges", []):
            fid = edge.from_id if edge.from_id in node_lookup else node["id"]
            tid = edge.to_id if edge.to_id in node_lookup else node["id"]
            _add_edge(fid, tid)

    for edge in cv_result.edges:
        if edge.from_id not in merged_ids and edge.to_id not in merged_ids:
            if edge.from_id in node_lookup and edge.to_id in node_lookup:
                f_id, t_id = _resolve_edge_direction(
                    edge, node_lookup, edge.from_id, edge.to_id
                )
            else:
                f_id, t_id = edge.from_id, edge.to_id
            _add_edge(
                f_id,
                t_id,
                direction_confidence=getattr(edge, "direction_confidence", None),
                arrow_path=getattr(edge, "arrow_path", None),
            )

    for pair, label in edge_labels.items():
        if not any(
            (f == pair[0] and t == pair[1]) or (f == pair[1] and t == pair[0])
            for f, t, _ in seen_edges
        ):
            print(f"  [INFERRED-EDGE] Creating edge {pair[0]} <-> {pair[1]} for label '{label}'")
            _add_edge(pair[0], pair[1])

    if debug_dir is not None and image_path is not None:
        try:
            save_debug_image(
                image_path=image_path,
                cv_result=cv_result,
                paired_nodes=paired_nodes,
                language=language,
                out_path=debug_dir / f"{image_path.stem}_final_paired.png",
                derived_edges=derived_edges,
            )
        except Exception as exc:  # noqa: BLE001 — debug drawing must not abort pairing
            print(f"  [WARN] save_debug_image failed for {image_path.name}: {exc}")

    return paired_nodes, valid_node_ids, derived_edges, subgraph_info

# ---------------------------------------------------------------------------
# Debug: raw CV extractor + shape classifier output (BEFORE pairing)
# ---------------------------------------------------------------------------

def save_cv_debug_image(
    image_path: Path,
    cv_result,
    all_words: list[dict],
    language: str,
    out_path: Path,
) -> None:
    """Draw raw CV nodes (blue), OCR words (orange), and edges (red) before pairing."""
    img_cv = cv2.imread(str(image_path))
    if img_cv is None:
        print(f"[save_cv_debug_image] Could not read: {image_path}")
        return

    node_center_map = {n.id: (int(n.center[0]), int(n.center[1])) for n in cv_result.nodes}
    for edge in cv_result.edges:
        pt1, pt2 = node_center_map.get(edge.from_id), node_center_map.get(edge.to_id)
        if pt1 and pt2:
            cv2.arrowedLine(img_cv, pt1, pt2, (0, 0, 200), 2, tipLength=0.1)

    for word in all_words:
        b = word.get("bbox")
        if b is None:
            continue
        try:
            if isinstance(b[0], (list, tuple)):
                pts = np.array([[int(p[0]), int(p[1])] for p in b], dtype=np.int32)
                cv2.polylines(img_cv, [pts], isClosed=True, color=(0, 165, 255), thickness=1)
            else:
                cv2.rectangle(img_cv, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 165, 255), 1)
        except Exception:
            pass

    img_pil = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    try:
        font    = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
    except IOError:
        font = font_sm = ImageFont.load_default()

    for node in cv_result.nodes:
        x1, y1, x2, y2 = [int(v) for v in node.bbox]
        draw.rectangle([x1, y1, x2, y2], outline=(30, 144, 255), width=2)
        label = f"{node.id} [{node.shape}]"
        if _BIDI_AVAILABLE and language in ("arabic", "persian"):
            label = get_display(arabic_reshaper.reshape(label))
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, y1 - th - 4)
        draw.rectangle([x1, ty, x1 + tw, y1], fill=(30, 144, 255))
        draw.text((x1, ty), label, font=font, fill=(255, 255, 255))

    for word in all_words:
        cx, cy = int(word["center"][0]), int(word["center"][1])
        txt = word.get("text", "")
        if _BIDI_AVAILABLE and language in ("arabic", "persian"):
            txt = get_display(arabic_reshaper.reshape(txt))
        draw.text((cx, cy), txt, font=font_sm, fill=(0, 120, 255))

    legend = [
        ("Blue  box = CV node (shape classifier)", (30, 144, 255)),
        ("Orange    = raw OCR word bbox / text",   (255, 140, 0)),
        ("Red arrow = raw directed edge",          (200, 0, 0)),
    ]
    lx, ly = 8, 8
    for line, color in legend:
        tb = draw.textbbox((0, 0), line, font=font_sm)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        draw.rectangle([lx - 2, ly - 2, lx + tw + 2, ly + th + 2], fill=(255, 255, 220))
        draw.text((lx, ly), line, font=font_sm, fill=color)
        ly += th + 5

    cv2.imwrite(str(out_path), cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR))
    print(f"[DEBUG] Raw CV+OCR debug image saved -> {out_path}")


# ---------------------------------------------------------------------------
# Debug: post-pairing result
# ---------------------------------------------------------------------------

def save_debug_image(
    image_path: Path,
    cv_result,
    paired_nodes: list[dict],
    language: str,
    out_path: Path,
    derived_edges: list[dict] | None = None,
) -> None:
    """Draw green bboxes + labels for paired nodes, with edges."""
    img_cv = cv2.imread(str(image_path))
    if img_cv is None:
        return

    node_center_map: dict = {
        n["id"]: (int((n["bbox"][0] + n["bbox"][2]) / 2),
                  int((n["bbox"][1] + n["bbox"][3]) / 2))
        for n in paired_nodes
    }

    if derived_edges is not None:
        edges_to_draw = [(e["from_id"], e["to_id"]) for e in derived_edges]
    else:
        node_center_map.update({n.id: (int(n.center[0]), int(n.center[1])) for n in cv_result.nodes})
        edges_to_draw = [(e.from_id, e.to_id) for e in cv_result.edges]

    for from_id, to_id in edges_to_draw:
        pt1, pt2 = node_center_map.get(from_id), node_center_map.get(to_id)
        if pt1 and pt2:
            cv2.arrowedLine(img_cv, pt1, pt2, (0, 0, 255), 2, tipLength=0.1)

    img_pil = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except IOError:
        font = ImageFont.load_default()

    for pn in paired_nodes:
        x1, y1, x2, y2 = pn["bbox"]
        # Normalize inverted / out-of-order CV boxes so PIL never crashes debug draws.
        x1, x2 = sorted((float(x1), float(x2)))
        y1, y2 = sorted((float(y1), float(y2)))
        draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)
        snippet = pn["text_extracted"][:25] + ("..." if len(pn["text_extracted"]) > 25 else "")
        label = f"{pn['id']} {pn['shape']}: {snippet or '(empty)'}"
        if _BIDI_AVAILABLE and language in ("arabic", "persian"):
            label = get_display(arabic_reshaper.reshape(label))
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0.0, y1 - th - 5)
        # Label band must have bottom >= top (PIL ValueError otherwise).
        label_bottom = max(ty + 1.0, y1 if y1 > ty else ty + th + 1.0)
        draw.rectangle([x1, ty, x1 + max(tw, 1.0), label_bottom], fill=(255, 255, 255))
        draw.text((x1, ty), label, font=font, fill=(0, 0, 255))

    cv2.imwrite(str(out_path), cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR))