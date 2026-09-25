"""
flowchart_generator.py
Generates Mermaid flowchart (.mmd) from paired_nodes + derived_edges.

Two outputs per image:
  - <stem>_flow_raw.mmd   : direct translation, no post-processing
  - <stem>_flow_clean.mmd : after applying structural rules

Mermaid shape mapping:
  rectangle / box       →  node[Text]
  rounded / stadium     →  node(Text)
  diamond               →  node{Text}
  parallelogram         →  node[/Text/]
  cylinder              →  node[(Text)]
  oval / ellipse        →  node([Text])
  double_rectangle      →  node[[Text]]
  hexagon               →  node{{Text}}

Subgraph support:
  Nodes carrying a 'subgraph_id' key are grouped inside
      subgraph <title>
          ...
      end
  blocks.  Subgraph metadata comes from the subgraph_info list produced by
  pairing.pair_nodes().

Rules applied in clean pass:
  R1. Disconnected node (no edges at all) → connect to spatially closest
      upstream node (lowest y-center above it; if none, closest overall).
  R2. Self-loop edges are removed.
  R3. Duplicate edges (same src→tgt+label) are deduplicated.
  R4. Nodes with empty text get a placeholder label "node_<id>".
  R5. Edge labels that are just whitespace are cleared.
"""

from __future__ import annotations
import re
import math
import copy
from pathlib import Path
from typing import Optional


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _bbox_center(bbox: list) -> tuple[float, float]:
    if bbox and isinstance(bbox[0], list):
        x1, y1 = bbox[0]; x2, y2 = bbox[1]
    else:
        x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def _euclidean(c1: tuple, c2: tuple) -> float:
    return math.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2)


def _safe_id(node_id: str) -> str:
    """Make a Mermaid-safe node identifier."""
    return re.sub(r'[^a-zA-Z0-9_]', '_', str(node_id))


def _escape_text(text: str) -> str:
    """Escape quotes inside Mermaid node labels."""
    return text.replace('"', "'")


_SHAPE_MAP = {
    # shape → (open_delim, close_delim)
    "rectangle":        ("[", "]"),
    "rect":             ("[", "]"),
    "box":              ("[", "]"),
    "double_rectangle": ("[[", "]]"),
    "weak_entity":      ("[[", "]]"),
    "rounded":          ("(", ")"),
    "stadium":          ("([", "])"),
    "oval":             ("([", "])"),
    "ellipse":          ("([", "])"),
    "circle":           ("((", "))"),
    "double_ellipse":   ("(((", ")))"),
    "diamond":          ("{", "}"),
    "double_diamond":   ("{{", "}}"),
    "parallelogram":    ("[/", "/]"),
    "parallelogram_alt":("[\\", "\\]"),
    "cylinder":         ("[(", ")]"),
    "hexagon":          ("{{", "}}"),
    "trapezoid":        ("[/", "\\]"),
}


def _mermaid_node_line(node_id: str, text: str, shape: str, indent: str = "    ") -> str:
    safe = _safe_id(node_id)
    escaped = _escape_text(text) if text else f"node_{safe}"
    o, c = _SHAPE_MAP.get(shape.lower(), ("[", "]"))
    return f'{indent}{safe}{o}"{escaped}"{c}'


def _node_shape(node: dict) -> str:
    return (node.get("shape") or node.get("node_type") or "rectangle").lower()


def _node_text(node: dict) -> str:
    return (node.get("text_extracted") or node.get("text") or "").strip()


# ──────────────────────────────────────────────
# Subgraph helpers
# ──────────────────────────────────────────────

def _safe_subgraph_id(sg_id: str) -> str:
    """Mermaid subgraph IDs follow the same rules as node IDs."""
    return "sg_" + re.sub(r'[^a-zA-Z0-9_]', '_', str(sg_id))


def _build_subgraph_blocks(
    paired_nodes: list[dict],
    subgraph_info: list[dict],
    indent: str = "    ",
) -> tuple[list[str], set[str]]:
    """
    Build Mermaid subgraph blocks for nodes that carry a 'subgraph_id'.

    Returns
    -------
    lines        : list of Mermaid lines for all subgraph blocks
    grouped_ids  : set of node ids that were placed inside a subgraph
                   (the caller skips these in the top-level node list)
    """
    if not subgraph_info:
        return [], set()

    # Index subgraph metadata by its original CV id
    sg_meta: dict[str, dict] = {sg["id"]: sg for sg in subgraph_info}

    # Group paired_nodes by their subgraph_id
    groups: dict[str, list[dict]] = {}
    for node in paired_nodes:
        sg_id = node.get("subgraph_id")
        if sg_id:
            groups.setdefault(sg_id, []).append(node)

    lines: list[str] = []
    grouped_ids: set[str] = set()

    for sg_cv_id, members in groups.items():
        meta = sg_meta.get(sg_cv_id, {})
        title = meta.get("title", "") or f"group_{_safe_subgraph_id(sg_cv_id)}"
        safe_sg = _safe_subgraph_id(sg_cv_id)

        lines.append(f"{indent}subgraph {safe_sg} [\"{_escape_text(title)}\"]")
        for node in members:
            nid   = node["id"]
            text  = _node_text(node)
            shape = _node_shape(node)
            lines.append(_mermaid_node_line(nid, text, shape, indent=indent + "    "))
            grouped_ids.add(nid)
        lines.append(f"{indent}end")
        lines.append("")  # blank line after each subgraph block

    return lines, grouped_ids


# ──────────────────────────────────────────────
# Core builder (raw)
# ──────────────────────────────────────────────

def build_flow_raw(
    paired_nodes: list[dict],
    derived_edges: list[dict],
    subgraph_info: list[dict] | None = None,
) -> str:
    """
    Direct translation of paired_nodes + derived_edges → Mermaid string.
    No rule fixes applied.
    """
    subgraph_info = subgraph_info or []
    lines = ["flowchart TD"]

    # --- Subgraph blocks (nodes grouped inside them) ---
    sg_lines, grouped_ids = _build_subgraph_blocks(paired_nodes, subgraph_info)
    lines.extend(sg_lines)

    # --- Top-level node definitions (not inside any subgraph) ---
    for node in paired_nodes:
        if node["id"] in grouped_ids:
            continue
        nid   = node["id"]
        text  = _node_text(node)
        shape = _node_shape(node)
        lines.append(_mermaid_node_line(nid, text, shape))

    lines.append("")  # blank separator before edges

    # --- Edges ---
    seen_edges: set[tuple] = set()
    for edge in derived_edges:
        src = edge.get("source") or edge.get("from_id")
        tgt = edge.get("target") or edge.get("to_id")
        if not src or not tgt:
            continue
        label = (edge.get("label") or "").strip()
        key = (_safe_id(src), _safe_id(tgt), label)
        if key in seen_edges:
            continue
        seen_edges.add(key)

        arrow = "-->" if not label else f'-->|"{_escape_text(label)}"|'
        lines.append(f"    {_safe_id(src)} {arrow} {_safe_id(tgt)}")

    return "\n".join(lines)


# ──────────────────────────────────────────────
# Post-processing rules
# ──────────────────────────────────────────────

def apply_flow_rules(
    raw_mmd: str,
    paired_nodes: list[dict],
    derived_edges: list[dict],
    subgraph_info: list[dict] | None = None,
) -> str:
    """
    Apply structural clean-up rules on the raw Mermaid string.
    Works on the data structures (not string-parsing) for reliability.
    Returns cleaned Mermaid string.
    """
    subgraph_info = subgraph_info or []
    nodes_by_id = {n["id"]: n for n in paired_nodes}

    # ── Build adjacency + edge list ──────────────
    adj: dict[str, set[str]] = {n["id"]: set() for n in paired_nodes}
    edges: list[dict] = []

    for edge in derived_edges:
        src = edge.get("source") or edge.get("from_id")
        tgt = edge.get("target") or edge.get("to_id")
        if not src or not tgt or src == tgt:   # R2: drop self-loops
            continue
        label = (edge.get("label") or "").strip()  # R5: clean whitespace labels
        adj.setdefault(src, set()).add(tgt)
        adj.setdefault(tgt, set()).add(src)
        edges.append({"source": src, "target": tgt, "label": label})

    # ── R3: Deduplicate edges ────────────────────
    seen: set[tuple] = set()
    deduped_edges: list[dict] = []
    for e in edges:
        key = (e["source"], e["target"], e["label"])
        if key not in seen:
            seen.add(key)
            deduped_edges.append(e)
    edges = deduped_edges

    # ── R1: Connect orphan nodes ─────────────────
    connected_ids = set()
    for e in edges:
        connected_ids.add(e["source"])
        connected_ids.add(e["target"])

    orphans = [n for n in paired_nodes if n["id"] not in connected_ids]

    for orphan in orphans:
        if not paired_nodes or len(paired_nodes) == 1:
            break
        ox, oy = _bbox_center(orphan.get("bbox", [0, 0, 1, 1]))

        candidates_above = [
            n for n in paired_nodes
            if n["id"] != orphan["id"]
            and _bbox_center(n.get("bbox", [0, 0, 1, 1]))[1] < oy
        ]
        pool = candidates_above if candidates_above else [
            n for n in paired_nodes if n["id"] != orphan["id"]
        ]

        nearest = min(
            pool,
            key=lambda n: _euclidean(
                (ox, oy), _bbox_center(n.get("bbox", [0, 0, 1, 1]))
            )
        )
        new_edge = {"source": nearest["id"], "target": orphan["id"], "label": ""}
        edges.append(new_edge)
        adj.setdefault(nearest["id"], set()).add(orphan["id"])
        adj.setdefault(orphan["id"], set()).add(nearest["id"])

    # ── Rebuild Mermaid ──────────────────────────
    lines = ["flowchart TD"]

    # Subgraph blocks
    sg_lines, grouped_ids = _build_subgraph_blocks(paired_nodes, subgraph_info)
    lines.extend(sg_lines)

    # Top-level nodes
    for node in paired_nodes:
        if node["id"] in grouped_ids:
            continue
        nid   = node["id"]
        text  = _node_text(node)
        shape = _node_shape(node)
        lines.append(_mermaid_node_line(nid, text, shape))

    lines.append("")

    for e in edges:
        src, tgt, label = e["source"], e["target"], e["label"]
        arrow = "-->" if not label else f'-->|"{_escape_text(label)}"|'
        lines.append(f"    {_safe_id(src)} {arrow} {_safe_id(tgt)}")

    return "\n".join(lines)


# ──────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────

def generate_flowchart(
    paired_nodes: list[dict],
    derived_edges: list[dict],
    image_path,
    output_dir,
    subgraph_info: list[dict] | None = None,
) -> tuple[str, str]:
    """
    Build raw + clean Mermaid, save both to output_dir, return (raw_mmd, clean_mmd).

    Parameters
    ----------
    paired_nodes   : nodes from pairing.pair_nodes()
    derived_edges  : edges from pairing.pair_nodes()
    image_path     : source image (used for output filename stem)
    output_dir     : parent dir; raw/ and clean/ subdirs must exist
    subgraph_info  : list of subgraph dicts from pairing.pair_nodes() ← NEW
    """
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    subgraph_info = subgraph_info or []

    raw   = build_flow_raw(paired_nodes, derived_edges, subgraph_info)
    clean = apply_flow_rules(raw, paired_nodes, derived_edges, subgraph_info)

    raw_path   = output_dir / "raw"   / f"{image_path.stem}.mmd"
    clean_path = output_dir / "clean" / f"{image_path.stem}.mmd"

    raw_path.write_text(raw,   encoding="utf-8")
    clean_path.write_text(clean, encoding="utf-8")

    print(f"  [FLOW] raw  → {raw_path.name}")
    print(f"  [FLOW] clean→ {clean_path.name}")

    return raw, clean