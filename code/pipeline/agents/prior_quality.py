"""
Prior-quality repair for structure-conditioned flowchart decoding.

Intervenes on the CV/OCR scaffold *before* it is shown to the VLM, targeting
failure modes documented in Results/ICLR/realworld_error_catalog.md:

  A/B  connectivity  — edge-budget prune or drop (E/N outside band)
  C    hierarchy     — keep subgraph titles; emit them in the prior
  D    glued OCR     — split multi-title / over-wide text spans
  E    empty prior   — flag perception collapse → skip conditioning

Legacy pairing lives in ``agents._snapshots_prior_v0/`` if we need to roll back.
"""
from __future__ import annotations

import math
import os
import re
from typing import Any


# Plausible flowchart edge density from hand-audited real priors (325 under-sat,
# 174 over-sat) and typical GT density on RealWorldHard (~0.9).
_DENSITY_LO = 0.35
_DENSITY_HI = 1.25
_MIN_NODES_FOR_EDGES = 3
# Empty / near-empty CV → perception collapse
_MIN_USABLE_NODES = 2
# Soft-size / hierarchy defaults (deployable offline using CV counts only).
_DEFAULT_SIZE_K = 20
# When ≥ this many layer containers are present and density is high, edges are
# almost always multipartite soup on real hierarchical screenshots.
_HIERARCHY_MESH_SUBGRAPHS = 2
_HIERARCHY_MESH_DENSITY = 0.90
# Skip soft inventory when OCR labels look like gibberish (real-world poison).
_GARBAGE_LABEL_FRAC = 0.45
_MIN_LABELS_FOR_GARBAGE = 4
# Drop CV edges when the graph looks like a mesh even if E/N is in-band.
_MAX_MEAN_DEGREE = 2.6
_MAX_NODE_DEGREE = 6
_LONG_EDGE_FRAC = 0.35


def _vowel_ratio(text: str) -> float:
    """Fraction of alphabetic chars that are vowels (OCR gibberish proxy)."""
    letters = [c for c in text.lower() if c.isalpha()]
    if len(letters) < 3:
        return 1.0
    vowels = sum(1 for c in letters if c in "aeiou")
    return vowels / float(len(letters))


def label_looks_garbage(text: str) -> bool:
    """
    Heuristic: OCR bag that is unlikely to be a real flowchart label.

    Fires on consonant soup / keyboard smash (e.g. 'FMcra', 'Gbeurd Runimi')
    while keeping normal English/code identifiers.
    """
    t = (text or "").strip()
    if len(t) < 4:
        return False
    # Mostly non-letters
    letters = [c for c in t if c.isalpha()]
    if len(letters) < 3:
        return False
    # CamelCase / snake identifiers are OK
    if "_" in t or re.search(r"[a-z][A-Z]", t):
        if _vowel_ratio(t) >= 0.18:
            return False
    vr = _vowel_ratio(t)
    # Very few vowels relative to length → gibberish
    if vr < 0.18 and len(letters) >= 5:
        return True
    # High digit/punct mix in short tokens
    weird = sum(1 for c in t if not (c.isalnum() or c.isspace() or c in "-_/."))
    if weird >= 2 and len(t) <= 16:
        return True
    return False


def garbage_label_fraction(nodes: list[dict]) -> float:
    """Fraction of non-empty labels that look like OCR gibberish."""
    labels = [(n.get("text_extracted") or "").strip() for n in nodes]
    labels = [t for t in labels if t]
    if len(labels) < _MIN_LABELS_FOR_GARBAGE:
        return 0.0
    bad = sum(1 for t in labels if label_looks_garbage(t))
    return bad / float(len(labels))


def short_token_soup_fraction(nodes: list[dict]) -> float:
    """
    Fraction of labels that are a single short alphabetic token.

    Real OCR collapses often produce many 4–14 letter nonsense tokens
    (fs_363) instead of multi-word titles; that inventory poisons light priors.
    """
    labels = [(n.get("text_extracted") or "").strip() for n in nodes]
    labels = [t for t in labels if t]
    if len(labels) < 8:
        return 0.0
    short = 0
    for t in labels:
        if len(t.split()) != 1:
            continue
        letters = re.sub(r"[^A-Za-z]", "", t)
        if 4 <= len(letters) <= 14:
            short += 1
    return short / float(len(labels))


def edge_mesh_risk(
    nodes: list[dict],
    edges: list[dict],
) -> tuple[bool, str]:
    """
    Detect edge soup that still sits inside the E/N band (common on real screenshots).

    Uses degree + long-edge fraction; no ground truth required.
    """
    if len(nodes) < _MIN_NODES_FOR_EDGES or len(edges) < 3:
        return False, ""
    deg: dict[str, int] = {}
    nodes_by_id = {nd["id"]: nd for nd in nodes if "id" in nd}
    lengths: list[float] = []
    for e in edges:
        a = e.get("from_id") or e.get("from")
        b = e.get("to_id") or e.get("to")
        if not a or not b or a == b:
            continue
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
        lengths.append(_edge_length(nodes_by_id, e))
    if not deg:
        return False, ""
    mean_deg = sum(deg.values()) / float(len(nodes))
    max_deg = max(deg.values())
    if mean_deg >= _MAX_MEAN_DEGREE:
        return True, "high_mean_degree"
    if max_deg >= _MAX_NODE_DEGREE:
        return True, "hub_degree"
    if lengths:
        # Long relative to median node width
        widths = []
        for nd in nodes:
            w = _bbox_width(nd.get("bbox"))
            if w > 0:
                widths.append(w)
        med_w = sorted(widths)[len(widths) // 2] if widths else 80.0
        long_thr = max(2.5 * med_w, 120.0)
        long_frac = sum(1 for L in lengths if L >= long_thr) / float(len(lengths))
        if long_frac >= _LONG_EDGE_FRAC and len(edges) >= len(nodes):
            return True, "long_edge_mesh"
    return False, ""


def edge_node_density(n_nodes: int, n_edges: int) -> float:
    """Return E/N with a safe zero denomiator."""
    return float(n_edges) / float(max(n_nodes, 1))


def _bbox_width(bbox) -> float:
    try:
        return float(bbox[2]) - float(bbox[0])
    except Exception:
        return 0.0


def _bbox_height(bbox) -> float:
    try:
        return float(bbox[3]) - float(bbox[1])
    except Exception:
        return 0.0


def _split_glued_label(text: str) -> list[str]:
    """
    Heuristic split of multi-title OCR bags without assuming GT.

    Examples that fire:
      "TrendSubAgent OscillatorSubAgent Quant Signals"
      "HTTP Middleware Router Handler"
    """
    t = (text or "").strip()
    if not t or len(t) < 12:
        return [t] if t else []

    # CamelCase boundaries: SubAgentName → tokens
    camel = re.sub(r"([a-z])([A-Z])", r"\1 \2", t)
    camel = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", camel)

    # Prefer splitting on multi-word agent/layer titles jammed in one bag
    parts = re.split(r"\s{2,}|\s*\|\s*|\s*/\s*", camel)
    if len(parts) == 1:
        tokens = camel.split()
        # Many TitleCase tokens → keep as single node if short
        if len(tokens) >= 4:
            # Group into 2-word chunks when majority look like titlecase words
            titleish = sum(1 for w in tokens if w[:1].isupper())
            if titleish >= max(3, len(tokens) // 2):
                chunks = []
                i = 0
                while i < len(tokens):
                    if i + 1 < len(tokens) and (
                        tokens[i].endswith("Agent")
                        or tokens[i + 1].endswith("Agent")
                        or tokens[i].endswith("Layer")
                        or tokens[i + 1].endswith("Layer")
                    ):
                        chunks.append(tokens[i] + " " + tokens[i + 1])
                        i += 2
                    elif i + 1 < len(tokens) and titleish >= 4:
                        chunks.append(tokens[i] + " " + tokens[i + 1])
                        i += 2
                    else:
                        chunks.append(tokens[i])
                        i += 1
                parts = [c for c in chunks if c.strip()]
    cleaned = [p.strip() for p in parts if p and p.strip()]
    # Only accept split if we get ≥2 useful fragments
    if len(cleaned) >= 2 and all(len(c) >= 2 for c in cleaned):
        return cleaned
    return [t]


def hygiene_node_labels(
    nodes: list[dict],
    image_width: float | None = None,
) -> tuple[list[dict], list[str]]:
    """
    Cap over-wide glued text and flag multi-title bags.

    Does not invent new CV boxes (avoids id chaos in repair); instead trims the
    label to the first coherent title chunk and records ``ocr_glued_parts`` for
    the prompt so the VLM can re-expand from the image.
    """
    notes: list[str] = []
    out: list[dict] = []
    for n in nodes:
        node = dict(n)
        text = (node.get("text_extracted") or "").strip()
        if not text:
            out.append(node)
            continue

        w = _bbox_width(node.get("bbox"))
        h = _bbox_height(node.get("bbox"))
        # Horizontal span cap: a "single node" wider than ~55% of the image is
        # almost always several boxes merged (real screenshots lack Graphviz pad).
        overwide = (
            image_width is not None
            and image_width > 0
            and w >= 0.55 * image_width
            and len(text.split()) >= 3
        )
        too_long = len(text) >= 48 or len(text.split()) >= 6
        # Low aspect height but many words also signals merge
        flat_bag = h > 0 and w / max(h, 1) >= 4.0 and len(text.split()) >= 4

        if overwide or too_long or flat_bag:
            parts = _split_glued_label(text)
            if len(parts) >= 2:
                node["ocr_glued_parts"] = parts
                node["text_extracted"] = parts[0]
                node["text_hygiene"] = "glued_split"
                notes.append(
                    f"{node.get('id')}: glued OCR → keep '{parts[0][:40]}' "
                    f"(+{len(parts)-1} sibling titles for VLM)"
                )
        out.append(node)
    return out, notes


def _edge_length(nodes_by_id: dict[str, dict], e: dict) -> float:
    a = nodes_by_id.get(e.get("from_id") or e.get("from"))
    b = nodes_by_id.get(e.get("to_id") or e.get("to"))
    if not a or not b:
        return 1e9
    ba, bb = a.get("bbox", [0, 0, 0, 0]), b.get("bbox", [0, 0, 0, 0])
    cax = (ba[0] + ba[2]) / 2.0
    cay = (ba[1] + ba[3]) / 2.0
    cbx = (bb[0] + bb[2]) / 2.0
    cby = (bb[1] + bb[3]) / 2.0
    return math.hypot(cax - cbx, cay - cby)


def prune_edge_budget(
    nodes: list[dict],
    edges: list[dict],
    density_lo: float = _DENSITY_LO,
    density_hi: float = _DENSITY_HI,
) -> tuple[list[dict], dict[str, Any]]:
    """
    Repair A/B connectivity without being a Prior-vs-Baseline router.

    - Too few edges (undersaturated): drop edge list → node/subgraph-only prior.
    - Too many edges (oversaturated): keep nearest-neighbor backbone (short edges).
    """
    n = len(nodes)
    e = list(edges or [])
    dens = edge_node_density(n, len(e))
    info: dict[str, Any] = {
        "n_nodes": n,
        "n_edges_raw": len(e),
        "density_raw": dens,
        "action": "keep",
    }
    if n < _MIN_NODES_FOR_EDGES:
        info["action"] = "keep_small"
        return e, info

    if dens < density_lo:
        # Under-connected scaffold is anti-informative — omit edges entirely.
        info["action"] = "drop_edges_underdense"
        info["n_edges_kept"] = 0
        return [], info

    if dens > density_hi:
        # Keep ~0.85 * N shortest edges (flowchart-ish budget).
        target = max(n - 1, int(round(0.85 * n)))
        nodes_by_id = {nd["id"]: nd for nd in nodes if "id" in nd}
        ranked = sorted(e, key=lambda ed: _edge_length(nodes_by_id, ed))
        kept = ranked[:target]
        # Dedup undirected pairs preferring shorter
        seen: set[tuple[str, str]] = set()
        final: list[dict] = []
        for ed in kept:
            a = ed.get("from_id") or ed.get("from")
            b = ed.get("to_id") or ed.get("to")
            if not a or not b or a == b:
                continue
            key = tuple(sorted((a, b)))
            if key in seen:
                continue
            seen.add(key)
            final.append(ed)
        info["action"] = "prune_edges_overdense"
        info["n_edges_kept"] = len(final)
        info["density_after"] = edge_node_density(n, len(final))
        return final, info

    info["n_edges_kept"] = len(e)
    return e, info


def detect_perception_collapse(nodes: list[dict], all_words: list[dict] | None = None) -> bool:
    """True when CV produced almost nothing usable."""
    usable = [
        n
        for n in nodes
        if (n.get("text_extracted") or "").strip() or n.get("shape") == "terminal"
    ]
    if len(usable) < _MIN_USABLE_NODES:
        return True
    if all_words is not None and len(all_words) < 2 and len(usable) < 3:
        return True
    return False


def _usable_labeled_nodes(nodes: list[dict]) -> list[dict]:
    """Nodes that look like true steps: empty-OCR ghosts are dropped for sizing."""
    return [
        n
        for n in nodes
        if (n.get("text_extracted") or "").strip()
        or n.get("shape") in ("terminal", "oval", "circle")
    ]


def soft_size_regime(n_nodes: int, k: int = _DEFAULT_SIZE_K) -> str:
    """
    Size-conditional conditioning strength (coarse; refined by quality gates).

    Uses *usable* labeled-node counts, not raw contour counts — synthetic easy
    diagrams often over-segment into >k CV boxes while GT is still small.
    """
    if n_nodes < k:
        return "light"
    return "full"


def _should_scaffold(
    n_nodes: int,
    n_subgraphs: int,
    dens_info: dict[str, Any],
    hygiene_notes: list[str],
    size_gate_k: int,
    *,
    mesh_reason: str = "",
) -> tuple[bool, str]:
    """
    Decide whether large diagrams should drop CV edges (scaffold regime).

    Targets RealWorld medium/large failures: under/over-connected priors and
    hierarchical mesh (extra edges + flattened layers). Offline features only.
    Also triggers more eagerly on medium synthetic when density is only
    *mildly* off — slightly wrong edge lists still hurt strong VLMs (~Claude mid).
    """
    dens = float(dens_info.get("density_raw") or dens_info.get("density_after") or 0.0)
    action = dens_info.get("action") or "keep"

    if action in ("drop_edges_underdense",):
        return True, "underdense_edges"
    if action in ("prune_edges_overdense",):
        # Pruned edges still poison large real diagrams; prefer labels/layers only.
        return True, "overdense_edges"
    if mesh_reason:
        return True, mesh_reason
    # Mild density off-band (even after budget) → drop edges; keep labels/layers.
    if n_nodes >= size_gate_k and (dens < _DENSITY_LO or dens > _DENSITY_HI):
        return True, "density_band"
    if (
        n_nodes >= size_gate_k
        and n_subgraphs >= _HIERARCHY_MESH_SUBGRAPHS
        and dens >= _HIERARCHY_MESH_DENSITY
    ):
        return True, "hierarchy_mesh_risk"
    # Two+ layers with any non-trivial density → multipartite mesh risk on RWH.
    if (
        n_nodes >= size_gate_k
        and n_subgraphs >= _HIERARCHY_MESH_SUBGRAPHS
        and dens >= 0.70
    ):
        return True, "hierarchy_mesh_soft"
    # Heavy glued OCR is a signal that geometry is unreliable → no edges.
    if n_nodes >= size_gate_k and len(hygiene_notes) >= 2:
        return True, "ocr_geometry_noise"
    return False, ""


def _open_vlm_policy() -> bool:
    """Exact/Ollama open VLMs: prefer short inventory + skip over full edges."""
    backend = os.environ.get("STF_VLM_BACKEND", "").lower().strip()
    if backend in {"ollama", "exact"}:
        return True
    return os.environ.get("STF_OPEN_POLICY", "").strip() in {"1", "true", "yes"}


def sanitize_prior(
    nodes: list[dict],
    edges: list[dict],
    subgraphs: list[dict] | None = None,
    *,
    image_width: float | None = None,
    all_words: list[dict] | None = None,
    size_gate_k: int = _DEFAULT_SIZE_K,
    disable_repairs: set[str] | None = None,
) -> dict[str, Any]:
    """
    Full prior repair pass. Returns a dict ready for prompt builders.

    Keys:
      nodes, edges, subgraphs, hints_extra (list[str]),
      regime ('full'|'light'|'scaffold'|'baseline'), skip_prior (bool),
      quality (diagnostics), allow_fix (bool)

    disable_repairs (leave-one-out / ablation):
      'hygiene' | 'ghost_drop' | 'edge_budget' — skip that repair step.
    """
    off = {x.strip().lower() for x in (disable_repairs or set()) if x}
    open_policy = _open_vlm_policy()
    subgraphs = list(subgraphs or [])
    if "hygiene" in off:
        nodes_h, hygiene_notes = list(nodes), []
    else:
        nodes_h, hygiene_notes = hygiene_node_labels(nodes, image_width=image_width)

    if detect_perception_collapse(nodes_h, all_words):
        return {
            "nodes": [],
            "edges": [],
            "subgraphs": [],
            "regime": "baseline",
            "skip_prior": True,
            "allow_fix": False,
            "hints_extra": ["PRIOR COLLAPSE: CV/OCR produced no usable structure — ignore pre-extracted data; read the image only."],
            "quality": {
                "hygiene_notes": hygiene_notes,
                "perception_collapse": True,
                "disable_repairs": sorted(off),
            },
        }

    # Density uses raw detection count; sizing uses labeled nodes only so
    # over-segmentation does not force "full" conditioning on easy diagrams.
    if "edge_budget" in off:
        edges_s = list(edges)
        dens_info = {
            "action": "keep_ablation_no_edge_budget",
            "density_raw": edge_node_density(len(nodes_h), len(edges_s)),
            "n_edges_kept": len(edges_s),
        }
    else:
        edges_s, dens_info = prune_edge_budget(nodes_h, edges)
    dens_raw = float(dens_info.get("density_raw") or 0.0)

    # If the edge map is soup, drop unlabeled ghost contours first (they inflate count).
    n_before = len(nodes_h)
    if (
        "ghost_drop" not in off
        and (dens_raw > _DENSITY_HI or dens_info.get("action") == "prune_edges_overdense")
    ):
        labeled = _usable_labeled_nodes(nodes_h)
        if 0 < len(labeled) < len(nodes_h):
            keep_ids = {n["id"] for n in labeled}
            nodes_h = labeled
            edges_s = [
                e
                for e in edges_s
                if (e.get("from_id") or e.get("from")) in keep_ids
                and (e.get("to_id") or e.get("to")) in keep_ids
            ]
            if "edge_budget" not in off:
                edges_s, dens_info = prune_edge_budget(nodes_h, edges_s)
            hygiene_notes = list(hygiene_notes) + [
                f"dropped {n_before - len(nodes_h)} unlabeled ghost boxes under edge soup"
            ]

    usable = _usable_labeled_nodes(nodes_h)
    n_size = len(usable) if usable else len(nodes_h)
    n = len(nodes_h)
    # Overdense edge soup usually means over-segmentation — treat as small/light
    # even if labeled-count inflated past k (main synthetic-easy / hierarchical soup).
    size_n = n_size
    dens_raw_pre = float(dens_info.get("density_raw") or 0.0)
    if dens_raw_pre > _DENSITY_HI and n_size >= size_gate_k:
        size_n = min(n_size, size_gate_k - 1)
    size_regime = soft_size_regime(size_n, k=size_gate_k)
    mesh_hit, mesh_reason = edge_mesh_risk(nodes_h, edges_s)
    scaffold, scaffold_reason = _should_scaffold(
        n_size,
        len(subgraphs),
        dens_info,
        hygiene_notes,
        size_gate_k,
        mesh_reason=mesh_reason if mesh_hit else "",
    )

    # Regime priority: light (size) > scaffold (quality) > full.
    # Light keeps a soft label inventory (edges always off). We used to wipe the
    # prior entirely when CV looked noisy; that zeroed the Gemma/open-source small
    # win and matched pure Baseline. Soft inventory still says "image is primary"
    # so strong VLMs may ignore bad labels without losing weak-model scaffolding.
    skip_prior = False
    garb_frac = garbage_label_fraction(nodes_h)
    soup_frac = short_token_soup_fraction(nodes_h)
    # Garbage OCR inventory poisons strong baselines (real fs_363: 82→0 under light).
    if garb_frac >= _GARBAGE_LABEL_FRAC or soup_frac >= 0.60:
        skip_prior = True
        scaffold = False
        scaffold_reason = (
            "ocr_short_token_soup_skip" if soup_frac >= 0.60 else "ocr_garbage_skip"
        )
        size_regime = "full"
    # Hierarchical multipartite soup: soft inventory still poisons strong VLMs
    # (case 174). Prefer image-only when overdense + ≥2 layer titles.
    elif (
        dens_raw_pre > _DENSITY_HI
        and len(subgraphs) >= _HIERARCHY_MESH_SUBGRAPHS
        and n_size >= _MIN_USABLE_NODES
    ):
        skip_prior = True
        scaffold = False
        scaffold_reason = "hierarchy_overdense_skip"
        size_regime = "full"  # unused once skip_prior
    # Light + heavy hygiene noise: prefer image-only over a soft wrong inventory.
    elif size_regime == "light" and len(hygiene_notes) >= 3:
        skip_prior = True
        scaffold = False
        scaffold_reason = "light_hygiene_skip"
        size_regime = "full"
    # Open VLMs fail more from prompt bloat / refusal than missing edges: demote
    # full→scaffold, tighten skips, and keep inventories short.
    elif open_policy and not skip_prior:
        if garb_frac >= 0.35 or soup_frac >= 0.40 or len(hygiene_notes) >= 2:
            skip_prior = True
            scaffold = False
            scaffold_reason = "open_vlm_noisy_inventory_skip"
            size_regime = "full"
        elif size_regime != "light":
            # Never send full edge lists to Exact/Ollama on RWA-scale diagrams.
            scaffold = True
            if not scaffold_reason:
                scaffold_reason = "open_vlm_demote_full"

    def _cap_inventory(ns: list[dict], limit: int = 22) -> list[dict]:
        """Keep largest boxes so inventory prompts stay short for weak VLMs."""
        if len(ns) <= limit:
            return ns

        def _area(nd: dict) -> float:
            b = nd.get("bbox") or [0, 0, 0, 0]
            try:
                return max(0.0, float(b[2]) - float(b[0])) * max(
                    0.0, float(b[3]) - float(b[1])
                )
            except Exception:
                return 0.0

        return sorted(ns, key=_area, reverse=True)[:limit]

    # Underdense CV + many "layer" titles often invents false Mermaid subgraphs on
    # flat GTs (027/478: BL perfect, Prior collapses to 5 edges inside fake layers).
    drop_false_layers = (
        not skip_prior
        and scaffold
        and scaffold_reason == "underdense_edges"
        and len(subgraphs) >= 1
    )
    if drop_false_layers:
        hygiene_notes = list(hygiene_notes) + [
            f"cleared {len(subgraphs)} CV layer titles under underdense scaffold "
            "(avoid false hierarchy on flat diagrams)"
        ]
        subgraphs = []

    if skip_prior:
        regime = "baseline"
        edges_s = []
        nodes_h = []
        subgraphs = []
        dens_info = dict(dens_info)
        dens_info["action"] = scaffold_reason or "image_only_skip"
        dens_info["n_edges_kept"] = 0
        allow_fix = False
    elif size_regime == "light":
        regime = "light"
        edges_s = []
        dens_info = dict(dens_info)
        dens_info["action"] = "light_size_drop_edges"
        dens_info["n_edges_kept"] = 0
        allow_fix = False
        nodes_h = _cap_inventory(nodes_h, 14 if open_policy else 22)
    elif scaffold:
        regime = "scaffold"
        edges_s = []
        dens_info = dict(dens_info)
        dens_info["action"] = f"scaffold_{scaffold_reason}"
        dens_info["n_edges_kept"] = 0
        # Scaffold without layer titles is label inventory only — cap so Llama etc.
        # do not choke on long lists (common medium/large synthetic failure).
        inv_cap = 16 if open_policy else (28 if not subgraphs else 40)
        if open_policy or not subgraphs:
            nodes_h = _cap_inventory(nodes_h, inv_cap)
        if open_policy:
            # Layer titles still bloat open prompts; keep at most 4.
            subgraphs = subgraphs[:4]
            allow_fix = False
        else:
            allow_fix = len(subgraphs) >= 1
    else:
        regime = "full"
        allow_fix = True
        if open_policy:
            # Safety: open path should not reach full; demote if it did.
            regime = "scaffold"
            edges_s = []
            nodes_h = _cap_inventory(nodes_h, 16)
            subgraphs = subgraphs[:4]
            dens_info = dict(dens_info)
            dens_info["action"] = "open_vlm_force_scaffold"
            dens_info["n_edges_kept"] = 0
            allow_fix = False
            scaffold_reason = scaffold_reason or "open_vlm_force_scaffold"

    hints_extra: list[str] = []
    if skip_prior:
        hints_extra.append(
            "PERCEPTION COLLAPSE / UNTRUSTWORTHY PRIOR: image-only Baseline-style decode "
            "(structure prior skipped)."
        )
    elif dens_info.get("action") == "drop_edges_underdense" or scaffold_reason == "underdense_edges":
        hints_extra.append(
            "CV edge map is UNDER-CONNECTED (sparse arrows). Do NOT invent a thin chain "
            "from the listed edges — recover connectivity primarily from the image. "
            "Node boxes/labels are still useful. Prefer a flat flowchart unless the image "
            "clearly shows named layer boxes."
        )
    elif dens_info.get("action") == "prune_edges_overdense" or scaffold_reason == "overdense_edges":
        hints_extra.append(
            "CV edge map was OVER-CONNECTED and is suppressed for decoding. "
            "Do NOT fully mesh sibling groups inside the same layer/region — "
            "connect layers sparsely as in the image."
        )
    if regime == "light":
        hints_extra.append(
            f"SIZE REGIME (soft light prior, CV n<{size_gate_k}): treat the node/OCR "
            "list as an OPTIONAL inventory of candidate labels. The image is primary "
            "for count, order, and edges. Do NOT force every listed CV node if the "
            "image has fewer boxes; do NOT invent topology from missing edges."
        )
    elif regime == "scaffold":
        if subgraphs:
            hints_extra.append(
                f"SCAFFOLD REGIME ({scaffold_reason or 'edge-untrustworthy'}): CV edges are "
                "suppressed. Use node labels + layer titles as inventory hints; recover all "
                "directed edges from the image. Keep Mermaid subgraph blocks only when "
                "named layers are clearly visible."
            )
        else:
            hints_extra.append(
                f"SCAFFOLD REGIME ({scaffold_reason or 'edge-untrustworthy'}): CV edges are "
                "suppressed and layer titles were cleared as unreliable. Use node/OCR "
                "labels as an optional inventory; recover connectivity from the image. "
                "Do NOT invent Mermaid subgraph blocks unless clearly drawn."
            )
        # GPT-class models often invent left-to-right sibling chains when edges=0.
        hints_extra.append(
            "CRITICAL: sibling items inside the same layer/list are usually UNCONNECTED. "
            "Do NOT chain them in reading order (a→b→c→d). Only emit an edge when an "
            "arrow is clearly drawn in the image. Prefer hub/spoke or inter-layer links "
            "over long in-layer sequences."
        )
    for note in hygiene_notes[:8]:
        hints_extra.append(f"OCR hygiene: {note}")

    if subgraphs and not skip_prior:
        titles = ", ".join(
            f"{sg.get('id')}='{ (sg.get('title') or '').strip() or 'untitled' }'"
            for sg in subgraphs[:12]
        )
        hints_extra.append(
            f"Detected LAYER/CONTAINER regions (emit as Mermaid subgraph blocks when visible): {titles}"
        )
        if regime == "full":
            hints_extra.append(
                "HIERARCHY FIRST: if the image has named layers/containers, emit those "
                "subgraph titles even when OCR is noisy; place member nodes inside them."
            )

    return {
        "nodes": [] if skip_prior else nodes_h,
        "edges": [] if skip_prior else edges_s,
        "subgraphs": [] if skip_prior else subgraphs,
        "regime": regime,
        "skip_prior": skip_prior,
        "allow_fix": allow_fix,
        "hints_extra": hints_extra,
        "quality": {
            "hygiene_notes": hygiene_notes,
            "density": dens_info,
            "perception_collapse": False,
            "n_subgraphs": 0 if skip_prior else len(subgraphs),
            "scaffold_reason": scaffold_reason or None,
            "allow_fix": allow_fix,
            "disable_repairs": sorted(off),
            "garbage_label_frac": round(garb_frac, 3),
            "short_token_soup_frac": round(soup_frac, 3),
            "edge_mesh_reason": mesh_reason or None,
        },
    }
