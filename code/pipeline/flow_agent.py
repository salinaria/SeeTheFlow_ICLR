"""
flowprompt_CV_v2.py — Enhanced Flowchart Understanding Pipeline
================================================================
Improvements over v1:
  1. Topology-Aware Prompt Engineering
       - Pre-computes graph topology from CV edges (in-degree, out-degree,
         source/sink candidates, spatial chain hints) and injects as structured hints
       - Includes normalized (x, y) center coordinates for every node
       - Explicitly lists "likely sequential chains" detected by spatial proximity

  2. Parallelogram Shape Bias Correction
       - Heuristic: rectangles with high aspect ratio OR adjacent to IO-like text
         patterns get promoted to parallelogram before the VLM call
       - This attacks the #1 systematic error in the diffs

  3. Neurosymbolic Validation + Targeted Fix Pass
       - After initial Mermaid generation, parses it into a networkx DiGraph
       - Runs symbolic structural checks (see MermaidValidator):
           * Missing labels on diamond branches
           * Orphaned CV nodes (detected but absent in Mermaid)
           * Isolated nodes (no edges at all)
           * Reversed sequential chains (extra reverse edges are a flowgen-hard signature)
           * Source/sink count sanity
       - If violations found, fires a second targeted VLM call with a structured
         violation report — NOT a full regeneration

  4. Edge-Focused Second-Pass Prompt
       - Fix pass prompt is built from the symbolic report: "these specific edges
         are likely missing, here is spatial evidence, fix only these"

Architecture:
  CV+OCR → shape_bias_correction → topology_hints → VLM (Pass 1)
         → parse_mermaid → symbolic_checks
         → if violations: VLM (Pass 2, targeted fix) → re-parse
         → write .mmd
"""

from __future__ import annotations
import argparse
import os
import csv
import json
import re
import base64
import time
import requests
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import sys

# Release layout: dataset/ and runs/ sit next to code/, not at the process cwd.
_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
from paths import DATASET_ROOT, OUTPUT_ROOT  # noqa: E402
from PIL import Image
import io


try:
    import networkx as nx
    HAS_NX = True
except ImportError:
    HAS_NX = False
    print("[WARN] networkx not installed — symbolic validation disabled. pip install networkx")

from agents.cv_extractor import CVExtractor
from agents.local_text_extractor import LocalTextExtractor
from agents.pairing import pair_nodes, save_debug_image
from agents.prior_quality import sanitize_prior

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Read credentials from the environment; never store API keys in source.
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
MODEL = "anthropic/claude-sonnet-4.6"
CSV_FIELDS = ["image", "language", "cv_s", "ocr_s", "pairing_s", "vlm_s", "fix_s", "total_s"]

MAX_FIX_PASSES = 1  # keep cost controlled; set to 2 for harder diagrams
CSV_PATH = Path("Experiments/flowchart_timings.csv")  # overridden per run in __main__

# Named verifier rules for leave-one-out / subset ablations.
# Local/visual-ish rules (VLMs can often "notice" these on a second look):
RULE_NAME_TO_METHOD = {
    "orphaned": "check_orphaned_cv_nodes",
    "isolated": "check_isolated_mermaid_nodes",
    "diamond": "check_diamond_branches",
    "source_sink": "check_source_sink_sanity",
    "reversed": "check_reversed_chains",
    # Global/algorithmic rules (require graph algorithms; Axis 3 novelty):
    "unreachable": "check_unreachable_from_source",
    "no_sink_path": "check_no_path_to_sink",
    "weak_components": "check_multiple_weak_components",
    "diamond_merge": "check_diamond_immediate_merge",
}
ALL_RULE_NAMES = tuple(RULE_NAME_TO_METHOD.keys())
LOCAL_RULE_NAMES = (
    "orphaned", "isolated", "diamond", "source_sink", "reversed",
)
GLOBAL_RULE_NAMES = (
    "unreachable", "no_sink_path", "weak_components", "diamond_merge",
)
# Phase-1 Agent-global confirming set (connectivity only; no local / diamond_merge).
AGENT_GLOBAL_RULE_NAMES = (
    "unreachable", "no_sink_path", "weak_components",
)


@dataclass
class AblationConfig:
    """Controls verification / fix behavior for ICLR novelty ablations.

    - enable_fix=False → Prior→VLM one-shot (Flowchart-PriorVLM)
    - always_fix=True → run fix even with zero violations (always-fix regime)
    - disabled_rules → skip named checks in leave-one-out studies
    - min_nodes_for_fix → skip fix when CV prior node count is below threshold
    """

    enable_fix: bool = True
    always_fix: bool = False
    disabled_rules: set[str] = field(default_factory=set)
    method_folder: str = "Flowchart-Agent"
    min_nodes_for_fix: int = 0

    def active_rules(self) -> list[str]:
        """Return rule names that will run under this config."""
        return [r for r in ALL_RULE_NAMES if r not in self.disabled_rules]


DEFAULT_ABLATION = AblationConfig()


# ---------------------------------------------------------------------------
# DummyMetrics (unchanged from v1)
# ---------------------------------------------------------------------------

class DummyMetrics:
    def __init__(self):
        self.ok = True
        self.issues = []
        self.warnings = []


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_PASS1 = """You are an expert Mermaid flowchart code generator.

You will receive:
1. A flowchart image — PRIMARY source of truth
2. Pre-extracted nodes/edges from OpenCV + EasyOCR (may contain errors)
3. Topology / layer hints pre-computed from the CV graph

IMPORTANT — reading the pre-extracted data:
- Shape types may be misclassified. Pay special attention to PARALLELOGRAM HINT field.
- OCR text may be garbled or glued — correct it from the image. If a node lists
  sibling titles under OCR hygiene, those are usually SEPARATE boxes in the image.
- Edges may be missing, over-dense, or deliberately suppressed (under/over budget).
  NEVER invent a thin chain or a complete multipartite mesh from a bad edge list —
  recover topology from the image when edges look wrong.
- When the prior is marked LIGHT or SCAFFOLD, the node list is an OPTIONAL inventory:
  match labels to visible boxes, drop CV phantom nodes, and never invent edges from
  an empty edge list.
- ALWAYS trust the image over extracted data when they conflict.
- If LAYER/CONTAINER regions are listed, emit them as Mermaid `subgraph` blocks
  with the given titles when the image shows titled regions that contain multiple
  nodes. Hierarchical / layer diagrams must keep those groups — do not flatten
  everything into a single free node list.
- Sibling nodes inside the same layer usually share NO edges with each other;
  connect layers sparsely (often a single inter-layer edge), not all-to-all.
- NEVER invent a reading-order chain inside a group (n1→n2→n3→…) just because
  labels are listed sequentially. List/menu/tool items are typically siblings
  with no edges between them unless arrows are drawn.

Shape rules:
  oval/start/end  → node([label])
  diamond/decision         → node{label}
  rectangle/process        → node[label]
  parallelogram/io         → node[/label/]   ← IMPORTANT: slanted sides = parallelogram
  terminals with no text   → node(())

Edge rules:
  Decision diamonds MUST have at least 2 outgoing edges, labeled when the
  image shows yes/no (or equivalent) branch text. Multi-way decisions are
  allowed when the image clearly shows more than two outgoing arrows.
  Arrows point DOWNWARD or RIGHT in standard flowcharts unless you see a back-arrow clearly
  Prefer `-->|label|` for text that sits ON an arrow; do not promote arrow labels
  into standalone nodes unless they are clearly boxed.

Node IDs: use n1, n2, n3... (do not reuse IDs from the extracted data)
Start with: flowchart TD
Use `subgraph Title ... end` for titled layers/regions visible in the image.
Output ONLY the Mermaid code, no markdown fences, no explanation."""


# Image-only / skip-prior must match the official Baseline system prompt so
# hygiene skips do not silently change decoding behavior vs Flowchart-Baseline.
SYSTEM_PROMPT_BASELINE = """You are an expert Mermaid flowchart code generator.
You will receive a flowchart image.

Your job: Look at the image carefully and generate valid Mermaid flowchart code.

Rules:
- Start with: flowchart TD
- Node shapes:
  * oval/start/end → node([label])
  * diamond/decision → node{label}
  * rectangle/process → node[label]
  * parallelogram/io → node[/label/]
  * terminals with no text → node(())
  * cylinders/databases → node[(label)]
  * subgraphs: subgraph name ... end
- Edges with labels: --> |label|
- Node IDs: use simple n1, n2, n3...
- Close every subgraph with `end`. Emit the COMPLETE diagram — never truncate.
- Sibling list/tool items usually have NO edges between them unless arrows are drawn.
- Prefer edge labels (`-->|text|`) for text on arrows; do not invent extra nodes for them.
- Generate ONLY the Mermaid code, nothing else, no markdown fences, no analysis
"""


SYSTEM_PROMPT_FIX = """You are a Mermaid flowchart code repair expert.

You will receive:
1. The flowchart image (PRIMARY truth)
2. Your previous Mermaid output
3. A structured violation report from a symbolic graph checker

Your job: fix ONLY the listed violations. Do not restructure the entire diagram.
For each violation, look at the image to confirm it, then apply the fix.

Output the complete corrected Mermaid code only. No markdown fences, no explanation."""


# ---------------------------------------------------------------------------
# Shape Bias Correction
# ---------------------------------------------------------------------------

# Keywords that strongly suggest I/O (parallelogram) nodes
IO_KEYWORDS = {
    "input", "output", "read", "write", "display", "print", "enter",
    "get", "store", "retrieve", "load", "save", "fetch", "receive",
    "send", "emit", "log", "record", "import", "export"
}

# Extra weak hints are not enough on their own; they only support a promotion
# when combined with geometry or an explicit I/O keyword.
IO_HINT_TOKENS = {
    "file", "database", "db", "api", "request", "response", "sensor",
    "user", "console", "screen", "message", "stream", "data"
}

def apply_shape_bias(nodes: list[dict]) -> list[dict]:
    """
    Heuristic corrections for the systematic parallelogram→rectangle misclassification.

    Rules (conservative, applied in order):
      1. Strong textual cues (explicit I/O prefix or first token keyword) can
         promote to parallelogram.
      2. Geometry-only promotion is disabled to avoid over-converting normal
         process boxes. High aspect ratio is only used as a supporting signal.
      3. Combined weak text + geometry can promote when confidence is high.

    This is pre-VLM correction so the model gets better hints.
    """
    corrected = []
    for n in nodes:
        node = dict(n)
        if node.get("shape") == "rectangle":
            raw_text = node.get("text_extracted", "")
            text_lower = raw_text.strip().lower()
            bbox = node.get("bbox", [0, 0, 0, 0])

            # Aspect ratio check
            w = bbox[2] - bbox[0] if len(bbox) >= 4 else 0
            h = bbox[3] - bbox[1] if len(bbox) >= 4 else 1
            aspect = w / max(h, 1)

            # Token-level checks
            words = re.findall(r"[a-z0-9]+", text_lower)
            first_word = words[0] if words else ""
            has_io_keyword = first_word in IO_KEYWORDS
            has_io_prefix = (
                text_lower.startswith("input:")
                or text_lower.startswith("output:")
                or text_lower.startswith("read:")
                or text_lower.startswith("write:")
            )
            # Weak hint: I/O-ish vocabulary somewhere in the node text
            weak_io_hint = any(tok in IO_HINT_TOKENS for tok in words)

            # Keep aspect as a support signal only; do not promote purely by width.
            very_wide = aspect >= 3.3
            moderate_wide = aspect >= 2.6
            long_text = len(words) >= 3 or len(raw_text) >= 16

            if has_io_prefix or has_io_keyword:
                node["shape"] = "parallelogram"
                node["shape_bias_reason"] = "strong_io_text"
            elif very_wide and weak_io_hint and long_text:
                node["shape"] = "parallelogram"
                node["shape_bias_reason"] = f"weak_io+very_wide({aspect:.2f})"
            elif moderate_wide and has_io_keyword and long_text:
                node["shape"] = "parallelogram"
                node["shape_bias_reason"] = f"io_keyword+wide({aspect:.2f})"

        corrected.append(node)
    return corrected


# ---------------------------------------------------------------------------
# Topology Hint Builder
# ---------------------------------------------------------------------------

def compute_topology_hints(nodes: list[dict], edges: list[dict]) -> dict:
    """
    Pre-compute graph-level topology from CV extraction to inject into the prompt.
    This helps the VLM recover edges that CV missed.

    Returns a dict with:
      - source_nodes: nodes with in-degree 0 (likely start)
      - sink_nodes: nodes with out-degree 0 (likely end)
      - sequential_chains: runs of nodes connected only linearly
      - spatial_neighbors: for each node, the 3 spatially closest others
        (strong edge candidates if not already connected)
      - high_degree_nodes: nodes with many connections (hubs)
      - isolated_nodes: nodes with no edges at all (high risk of missing edges)
    """
    node_ids = {n["id"] for n in nodes}
    valid_edges = [e for e in edges if e["from_id"] in node_ids and e["to_id"] in node_ids]

    in_deg  = {n: 0 for n in node_ids}
    out_deg = {n: 0 for n in node_ids}
    neighbors_out = {n: set() for n in node_ids}
    neighbors_in  = {n: set() for n in node_ids}

    for e in valid_edges:
        out_deg[e["from_id"]] += 1
        in_deg[e["to_id"]] += 1
        neighbors_out[e["from_id"]].add(e["to_id"])
        neighbors_in[e["to_id"]].add(e["from_id"])

    source_nodes = [n for n in node_ids if in_deg[n] == 0]
    sink_nodes   = [n for n in node_ids if out_deg[n] == 0]
    isolated     = [n for n in node_ids if in_deg[n] == 0 and out_deg[n] == 0]

    # Build centers from bboxes
    centers = {}
    for n in nodes:
        bbox = n.get("bbox", [0, 0, 0, 0])
        if len(bbox) >= 4:
            cx = (bbox[0] + bbox[2]) / 2.0
            cy = (bbox[1] + bbox[3]) / 2.0
            centers[n["id"]] = (cx, cy)

    # Spatial neighbors (top-3 closest, not already connected)
    spatial_candidates = {}
    for nid, (cx, cy) in centers.items():
        dists = []
        for oid, (ox, oy) in centers.items():
            if oid == nid:
                continue
            if oid in neighbors_out[nid] or oid in neighbors_in[nid]:
                continue  # already connected
            dist = ((cx - ox) ** 2 + (cy - oy) ** 2) ** 0.5
            dists.append((dist, oid))
        dists.sort()
        spatial_candidates[nid] = [oid for _, oid in dists[:2]]

    # Sequential chains: find linear paths (in=1, out=1) of length >= 3
    def find_chains():
        chains = []
        visited = set()
        for nid in node_ids:
            if nid in visited:
                continue
            if in_deg[nid] == 0 or (in_deg[nid] == 1 and out_deg[nid] == 1):
                # Try to walk a chain starting here
                chain = [nid]
                visited.add(nid)
                cur = nid
                while out_deg[cur] == 1:
                    nxt = next(iter(neighbors_out[cur]))
                    if nxt in visited or in_deg[nxt] != 1:
                        break
                    chain.append(nxt)
                    visited.add(nxt)
                    cur = nxt
                if len(chain) >= 3:
                    chains.append(chain)
        return chains

    chains = find_chains()

    return {
        "source_nodes":       source_nodes,
        "sink_nodes":         sink_nodes,
        "isolated_nodes":     isolated,
        "sequential_chains":  chains,
        "spatial_candidates": spatial_candidates,
        "in_degree":          in_deg,
        "out_degree":         out_deg,
    }


def format_topology_hints(nodes: list[dict], hints: dict) -> str:
    """Format topology hints as a readable section for the prompt."""
    id_to_text = {n["id"]: n.get("text_extracted", "?")[:40] for n in nodes}

    lines = ["\n=== TOPOLOGY HINTS (pre-computed from CV graph) ==="]

    if hints["source_nodes"]:
        src_list = ", ".join(
            f"{n} ('{id_to_text.get(n,'?')}')" for n in hints["source_nodes"][:5]
        )
        lines.append(f"Likely START nodes (in-degree 0): {src_list}")

    if hints["sink_nodes"]:
        snk_list = ", ".join(
            f"{n} ('{id_to_text.get(n,'?')}')" for n in hints["sink_nodes"][:5]
        )
        lines.append(f"Likely END nodes (out-degree 0): {snk_list}")

    if hints["isolated_nodes"]:
        iso_list = ", ".join(
            f"{n} ('{id_to_text.get(n,'?')}')" for n in hints["isolated_nodes"][:8]
        )
        lines.append(f"⚠ ISOLATED nodes (NO edges detected — high risk of missing connections): {iso_list}")

    if hints["sequential_chains"]:
        lines.append(f"Detected sequential chains (CV-confirmed linear flows):")
        for chain in hints["sequential_chains"][:5]:
            chain_str = " → ".join(
                f"{n}('{id_to_text.get(n,'?')}')" for n in chain
            )
            lines.append(f"  {chain_str}")

    # Spatial candidates for isolated nodes only (avoid prompt bloat)
    iso_set = set(hints["isolated_nodes"])
    cands = {k: v for k, v in hints["spatial_candidates"].items() if k in iso_set and v}
    if cands:
        lines.append("Spatial proximity candidates for isolated nodes (likely missing edges):")
        for nid, neighbors in list(cands.items())[:6]:
            nb_str = ", ".join(
                f"{nb}('{id_to_text.get(nb,'?')}')" for nb in neighbors
            )
            lines.append(f"  {nid}('{id_to_text.get(nid,'?')}') ↔ {nb_str}")

    lines.append("=== END TOPOLOGY HINTS ===\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def build_pass1_prompt(
    nodes: list[dict],
    edges: list[dict],
    language: str,
    hints: dict,
    subgraphs: list[dict] | None = None,
    extra_hints: list[str] | None = None,
    image_only: bool = False,
) -> str:
    if image_only:
        return (
            f"Language: {language}\n"
            "Generate the Mermaid flowchart code for this diagram.\n"
            "Output ONLY complete Mermaid (flowchart TD). Close every subgraph with end."
        )

    lines = [
        "=== PRE-EXTRACTED DATA (OpenCV + EasyOCR — may contain errors) ===\n",
        f"Language: {language}\n",
        f"NODES ({len(nodes)} detected):",
    ]
    for n in nodes:
        text = f'"{n["text_extracted"]}"' if n.get("text_extracted", "").strip() else "(empty)"
        bias = f" ← PARALLELOGRAM HINT" if n.get("shape_bias_reason") else ""
        lines.append(
            f"  {n['id']} | shape={n['shape']}{bias} | bbox={n['bbox']} | text={text}"
        )
        if n.get("ocr_glued_parts"):
            parts = "; ".join(f'"{p}"' for p in n["ocr_glued_parts"][:6])
            lines.append(f"      OCR hygiene siblings (likely separate boxes): {parts}")

    lines.append(f"\nEDGES ({len(edges)} detected):")
    if edges:
        for e in edges:
            lines.append(f"  {e['from_id']}  →  {e['to_id']}")
    else:
        lines.append("  (none / suppressed — recover connectivity from the image)")

    if subgraphs:
        lines.append(f"\nLAYER / CONTAINER REGIONS ({len(subgraphs)} detected — use as Mermaid subgraphs):")
        for sg in subgraphs:
            title = (sg.get("title") or "").strip() or "untitled"
            kids = ",".join(sg.get("child_ids") or [])[:80]
            lines.append(f"  {sg.get('id')} | title=\"{title}\" | children≈[{kids}] | bbox={sg.get('bbox')}")

    lines.append("\n=== END OF PRE-EXTRACTED DATA ===")
    if extra_hints:
        lines.append("\n=== PRIOR QUALITY NOTES ===")
        for h in extra_hints:
            lines.append(f"  • {h}")
        lines.append("=== END PRIOR QUALITY NOTES ===\n")
    open_backend = os.environ.get("STF_VLM_BACKEND", "").lower().strip() in {
        "ollama",
        "exact",
    }
    if open_backend:
        # Topology hint blocks often trigger refusal / analysis on open VLMs.
        lines.append(
            "Now look at the image carefully and generate COMPLETE Mermaid only "
            "(start with flowchart TD). No analysis. Close every subgraph with end."
        )
    else:
        lines.append(format_topology_hints(nodes, hints))
        lines.append(
            "Now look at the image carefully and generate the complete Mermaid flowchart code. "
            "Preserve titled layers as subgraphs. Prefer image topology over a bad edge list."
        )
    return "\n".join(lines)


def build_fix_prompt(
    original_mermaid: str,
    violations: list[str],
    nodes: list[dict],
) -> str:
    lines = [
        "=== PREVIOUS MERMAID OUTPUT ===",
        original_mermaid,
        "\n=== VIOLATION REPORT (from symbolic graph checker) ===",
    ]
    for v in violations:
        lines.append(f"  • {v}")

    lines += [
        "\n=== NODE REFERENCE (for your fixes) ===",
    ]
    for n in nodes[:30]:  # cap to avoid prompt bloat
        text = f'"{n.get("text_extracted","?")}"'
        lines.append(f"  {n['id']} | shape={n['shape']} | text={text}")

    lines += [
        "\n=== END ===",
        "\nFix only the listed violations. Look at the image to confirm each fix.",
        "Output the complete corrected Mermaid code.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# VLM call
# ---------------------------------------------------------------------------

def encode_image_base64(image_path: Path) -> tuple[str, str]:
    # Default 1600 for cheap/fast runs; set COST_MAX_DIM=4096 for paper quality.
    MAX_SIZE = int(os.environ.get("COST_MAX_DIM", "1600")) 
    
    with Image.open(image_path) as img:
        # Convert to RGB if it's RGBA to avoid transparency issues in some providers
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
            
        w, h = img.size
        if max(w, h) > MAX_SIZE:
            scale = MAX_SIZE / float(max(w, h))
            new_size = (int(w * scale), int(h * scale))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
            print(f"      ↳ [RESIZE] {image_path.name} to {new_size}")

        buffer = io.BytesIO()
        # Using JPEG for photographs/complex images saves bandwidth, 
        # but PNG is better for sharp text in flowcharts.
        img.save(buffer, format="PNG")
        img_str = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
    return img_str, "image/png"

def mermaid_looks_incomplete(text: str) -> bool:
    """Detect truncated / CoT-only / unbalanced Mermaid (common on Gemini)."""
    if not text or not str(text).strip():
        return True
    raw = str(text).strip()
    # Pure analysis / CoT with no Mermaid header.
    if not re.search(r"(?im)^(flowchart|graph)\s", raw):
        return True
    # Drop fences for balance checks.
    code = re.sub(r"```[a-zA-Z]*\s*", "", raw).strip()
    m = re.search(r"(?im)^(flowchart|graph)\s", code)
    if m and m.start() > 0:
        code = code[m.start():]
    opens = len(re.findall(r"(?im)^\s*subgraph\b", code))
    closes = len(re.findall(r"(?im)^\s*end\b", code))
    if opens > closes:
        return True
    last = code.rstrip().splitlines()[-1].strip() if code.strip() else ""
    # Cut mid-token / mid-bracket (e.g. "subgraph ecom_flow [E-Commerce").
    if last and (
        last.endswith(("[", "(", "{", '"', "'", "\\", ","))
        or (last.count("[") > last.count("]"))
        or (last.count("(") > last.count(")"))
        or (last.count("{") > last.count("}"))
        or (last.count('"') % 2 == 1)
    ):
        return True
    return False


def chain_intermediate_frac(graph) -> float:
    """Fraction of nodes that are pure 1-in/1-out chain middles (invented lists)."""
    if graph is None or len(graph.nodes()) < 8:
        return 0.0
    mid = sum(
        1
        for n in graph.nodes()
        if graph.in_degree(n) == 1 and graph.out_degree(n) == 1
    )
    return mid / float(len(graph.nodes()))


def _normalize_mermaid_text(text: str) -> str:
    """Strip fences and leading chatter; keep Mermaid body when present."""
    text = str(text or "").strip()
    if not text:
        return ""
    fence = re.search(
        r"```(?:mermaid)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE
    )
    if fence:
        text = fence.group(1).strip()
    m = re.search(r"(?im)^(flowchart|graph)\s", text)
    if m and m.start() > 0:
        text = text[m.start():].strip()
    return text


def call_ollama(
    image_path: Path,
    user_text: str,
    system_prompt: str,
    max_tokens: int = int(os.environ.get("COST_MAX_TOKENS", "4096")),
) -> str:
    """Call local Ollama (/api/chat) — Exact bridge LocalForward 11435."""
    import time

    base = os.environ.get("STF_OLLAMA_URL", "http://127.0.0.1:11435").rstrip("/")
    model = os.environ.get("STF_OLLAMA_MODEL", MODEL)
    img_b64, _ = encode_image_base64(image_path)
    if len(user_text) > 6000:
        user_text = user_text[:6000] + "\n…[prior truncated for open VLM]…"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text, "images": [img_b64]},
        ],
        "stream": False,
        "options": {
            "num_predict": max_tokens,
            "temperature": 0.1,
            "num_ctx": int(os.environ.get("STF_OLLAMA_NUM_CTX", "8192")),
        },
    }
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            response = requests.post(f"{base}/api/chat", json=payload, timeout=600)
            if response.status_code != 200:
                last_err = RuntimeError(
                    f"Ollama {response.status_code}: {response.text[:300]}"
                )
                time.sleep(2 * (attempt + 1))
                continue
            data = response.json()
            text = _normalize_mermaid_text(
                (data.get("message") or {}).get("content") or ""
            )
            if (not text or mermaid_looks_incomplete(text)) and attempt < 3:
                payload["messages"] = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": (
                            user_text
                            + "\n\nCRITICAL: Output COMPLETE Mermaid only "
                            "(start with flowchart TD). No analysis."
                        ),
                        "images": [img_b64],
                    },
                ]
                print(f"      ↳ [OLLAMA] incomplete/empty — retry {attempt + 1}")
                continue
            if not text:
                last_err = RuntimeError(f"Ollama empty: {data}")
                time.sleep(2)
                continue
            return text
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(2 * (attempt + 1))
    assert last_err is not None
    raise last_err


def call_openrouter(
    image_path: Path,
    user_text: str,
    system_prompt: str,
    max_tokens: int = int(os.environ.get("COST_MAX_TOKENS", "8192")),
) -> str:
    """Call OpenRouter VLM (or Ollama when STF_VLM_BACKEND=ollama/exact)."""
    backend = os.environ.get("STF_VLM_BACKEND", "openrouter").lower().strip()
    if backend in {"ollama", "exact"}:
        return call_ollama(image_path, user_text, system_prompt, max_tokens=max_tokens)

    import time

    if not OPENROUTER_API_KEY:
        raise RuntimeError("Set OPENROUTER_API_KEY before calling OpenRouter.")

    img_b64, media_type = encode_image_base64(image_path)
    # Prefer cheaper image tokens unless overridden (COST_DETAIL=high).
    detail = os.environ.get("COST_DETAIL", "low")
    cur_tokens = max_tokens
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{media_type};base64,{img_b64}",
                            "detail": detail,
                        },
                    },
                ],
            },
        ],
        "max_tokens": cur_tokens,
        # Keep Qwen3 / reasoning models in fast chat mode (no long CoT).
        "reasoning": {"effort": "none"},
        # Prefer vision-capable routes; ignore known text-only Venice fallbacks.
        "provider": {
            "ignore": ["Venice"],
            "allow_fallbacks": True,
        },
    }
    # Qwen-native flag (ignored by other providers).
    payload["extra_body"] = {"enable_thinking": False}
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    last_err: Exception | None = None
    incomplete_retries = 0
    for attempt in range(8):
        payload["max_tokens"] = cur_tokens
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=240,
        )
        if response.status_code == 400 and (
            "reasoning" in payload or "extra_body" in payload
        ):
            payload.pop("reasoning", None)
            payload.pop("extra_body", None)
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=240,
            )
        if response.status_code == 200:
            data = response.json()
            if "choices" not in data:
                last_err = RuntimeError(f"OpenRouter missing choices: {data}")
                time.sleep(2 * (attempt + 1))
                continue
            choice = data["choices"][0]
            msg = choice.get("message") or {}
            content = msg.get("content")
            if content is None:
                content = msg.get("reasoning") or msg.get("refusal") or ""
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            text = _normalize_mermaid_text(str(content))
            finish = str(choice.get("finish_reason") or "").lower()
            bad = (not text) or mermaid_looks_incomplete(text) or finish == "length"
            if bad and incomplete_retries < 2:
                incomplete_retries += 1
                cur_tokens = min(cur_tokens * 2, 16384)
                # Nudge: Gemini often dumps CoT or truncates mid-subgraph.
                payload["messages"] = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    user_text
                                    + "\n\nCRITICAL: Output the COMPLETE Mermaid "
                                    "flowchart only (start with flowchart TD). "
                                    "Do not analyze, do not truncate, close every "
                                    "subgraph with end."
                                ),
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{media_type};base64,{img_b64}",
                                    "detail": detail,
                                },
                            },
                        ],
                    },
                ]
                print(
                    f"      ↳ [VLM] incomplete/truncated Mermaid "
                    f"(finish={finish or 'n/a'}) — retry tokens={cur_tokens}"
                )
                time.sleep(1)
                continue
            if not text:
                last_err = RuntimeError(f"OpenRouter empty content: {data}")
                time.sleep(2 * (attempt + 1))
                continue
            return text
        print(f"Error Details (attempt {attempt + 1}): {response.text[:500]}")
        last_err = RuntimeError(
            f"{response.status_code} Client Error for OpenRouter: {response.text[:300]}"
        )
        time.sleep(min(90, 8 * (attempt + 1)))
    assert last_err is not None
    raise last_err


# ---------------------------------------------------------------------------
# Mermaid Parser + Symbolic Validator
# ---------------------------------------------------------------------------

def parse_mermaid(mermaid_code: str) -> Optional["nx.DiGraph"]:
    """
    Parse Mermaid flowchart code into a networkx DiGraph.
    Handles: node definitions, edges with/without labels.
    Returns None if networkx unavailable or parse fails badly.
    """
    if not HAS_NX:
        return None

    G = nx.DiGraph()

    # Strip fences
    code = re.sub(r"```[a-z]*\n?", "", mermaid_code).strip()
    lines = [l.strip() for l in code.splitlines() if l.strip()]

    # Node shape patterns
    node_patterns = [
        (r"^(\w+)\(\[(.+?)\]\)", "terminal"),
        (r"^(\w+)\{(.+?)\}",     "diamond"),
        (r"^(\w+)\[/(.+?)/\]",   "parallelogram"),
        (r"^(\w+)\[(.+?)\]",     "rectangle"),
        (r"^(\w+)\((.+?)\)",     "oval"),
        (r"^(\w+)\(\((.+?)\)\)", "circle"),
        (r"^(\w+)\[\\(.+?)\\\]", "parallelogram"),
    ]

    # Edge patterns
    edge_patterns = [
        r"(\w+)\s*-->\s*\|(.+?)\|\s*(\w+)",   # --> |label| target
        r"(\w+)\s*-->\s*(\w+)",                 # --> target
        r"(\w+)\s*---\s*(\w+)",                 # --- target
    ]

    for line in lines:
        if line.lower().startswith("flowchart") or line.lower().startswith("graph"):
            continue

        # Try edge patterns first (including chained a --> b --> c on one line).
        if "-->" in line or "---" in line:
            for m in re.finditer(r"(\w+)\s*-->\s*\|(.+?)\|\s*(\w+)", line):
                G.add_edge(m.group(1), m.group(3), label=m.group(2))
            # Overlapping unlabeled hops: advance only to the target id so
            # `a --> b --> c` yields both (a,b) and (b,c).
            pos = 0
            while True:
                m = re.search(r"(\w+)\s*-->\s*(\w+)", line[pos:])
                if not m:
                    break
                span = m.group(0)
                if "|" not in span:
                    G.add_edge(m.group(1), m.group(2), label="")
                pos = pos + m.start(2)
            for m in re.finditer(r"(\w+)\s*---\s*(\w+)", line):
                G.add_edge(m.group(1), m.group(2), label="")
            continue

        # Try node definitions
        for pattern, shape in node_patterns:
            m = re.match(pattern, line)
            if m:
                nid, label = m.group(1), m.group(2)
                G.add_node(nid, label=label, shape=shape)
                break

    return G


def invented_sibling_chain_lines(text: str) -> int:
    """Count Mermaid lines with 3+ unlabeled hops (invented reading-order lists)."""
    n = 0
    for line in str(text or "").splitlines():
        if "-->" not in line or "|" in line:
            continue
        hops = len(re.findall(r"-->", line))
        if hops >= 3:
            n += 1
    return n


class MermaidValidator:
    """
    Symbolic checks on a parsed Mermaid graph.
    Each check returns a list of human-readable violation strings.
    """

    def __init__(self, graph: "nx.DiGraph", cv_nodes: list[dict], cv_edges: list[dict]):
        self.G = graph
        self.cv_nodes = cv_nodes
        self.cv_edges = cv_edges
        self.cv_node_ids = {n["id"] for n in cv_nodes}

    def check_all(self, disabled_rules: Optional[set[str]] = None) -> list[str]:
        """Run structural checks, optionally skipping named rules for ablations."""
        disabled = disabled_rules or set()
        unknown = disabled - set(ALL_RULE_NAMES)
        if unknown:
            raise ValueError(f"Unknown verifier rules: {sorted(unknown)}. "
                             f"Valid: {list(ALL_RULE_NAMES)}")
        violations: list[str] = []
        for rule_name, method_name in RULE_NAME_TO_METHOD.items():
            if rule_name in disabled:
                continue
            violations += getattr(self, method_name)()
        return violations

    def check_orphaned_cv_nodes(self) -> list[str]:
        """CV detected these nodes but they appear to have no edges in Mermaid."""
        violations = []
        mermaid_nodes = set(self.G.nodes())
        id_to_text = {n["id"]: n.get("text_extracted", "?")[:40] for n in self.cv_nodes}

        # Nodes in CV that are isolated in Mermaid (no edges)
        for nid in self.cv_node_ids:
            # Look for approximate match in Mermaid (IDs may differ)
            # We just check if ANY Mermaid node has this CV node's text
            cv_text = id_to_text.get(nid, "").lower().strip()
            if not cv_text:
                continue
            found_in_mermaid = any(
                cv_text[:15] in self.G.nodes[mn].get("label", "").lower()
                for mn in mermaid_nodes
                if "label" in self.G.nodes[mn]
            )
            if not found_in_mermaid and len(mermaid_nodes) > 0:
                violations.append(
                    f"CV node '{nid}' (text: '{id_to_text[nid]}') may be missing from Mermaid — "
                    f"verify it exists and is connected"
                )
        return violations[:6]  # cap to keep fix prompt readable

    def check_isolated_mermaid_nodes(self) -> list[str]:
        """Mermaid nodes with no edges at all."""
        violations = []
        for nid in self.G.nodes():
            if self.G.in_degree(nid) == 0 and self.G.out_degree(nid) == 0:
                label = self.G.nodes[nid].get("label", "?")
                violations.append(
                    f"Node '{nid}' ('{label}') is isolated in Mermaid — "
                    f"check image for its connections"
                )
        return violations

    def check_diamond_branches(self) -> list[str]:
        """Decision diamonds should have at least two outgoing edges when visible."""
        violations = []
        for nid, data in self.G.nodes(data=True):
            if data.get("shape") == "diamond":
                out_edges = list(self.G.out_edges(nid, data=True))
                if len(out_edges) < 2:
                    violations.append(
                        f"Diamond '{nid}' ('{data.get('label','?')}') has only "
                        f"{len(out_edges)} outgoing edge(s) — should have at least 2"
                    )
                elif len(out_edges) == 2:
                    unlabeled = [e for e in out_edges if not e[2].get("label")]
                    if unlabeled:
                        violations.append(
                            f"Diamond '{nid}' has unlabeled outgoing edges — "
                            f"add yes/no labels when visible in the image"
                        )
        return violations

    def check_source_sink_sanity(self) -> list[str]:
        """Flag if there are too many sources or sinks (suggests missing edges)."""
        violations = []
        if len(self.G.nodes()) < 4:
            return violations

        sources = [n for n in self.G.nodes() if self.G.in_degree(n) == 0]
        sinks   = [n for n in self.G.nodes() if self.G.out_degree(n) == 0]

        if len(sources) > 3:
            violations.append(
                f"WARNING: {len(sources)} source nodes (in-degree 0) detected — "
                f"likely missing edges. Sources: {sources[:5]}"
            )
        if len(sinks) > 4:
            violations.append(
                f"WARNING: {len(sinks)} sink nodes (out-degree 0) detected — "
                f"likely missing edges to end node"
            )
        return violations

    def check_reversed_chains(self) -> list[str]:
        """
        Detect reverse edges that contradict likely flow direction.
        In a TD flowchart, if node A is visually above node B (lower Y center),
        an edge B→A is a back-edge (loop). Extra reverse edges (no loop semantics)
        are a strong signal of direction errors (flowgen-hard pattern).
        """
        violations = []
        # We can't access bboxes here easily, so just check for mutual edges
        for u, v in self.G.edges():
            if self.G.has_edge(v, u):
                violations.append(
                    f"Mutual edges detected between '{u}' ↔ '{v}' — "
                    f"verify arrow direction in image (one of these is likely wrong)"
                )
        return violations[:4]

    def _likely_sources(self) -> list:
        """Prefer oval/terminal sources; fall back to all in-degree-0 nodes."""
        sources = [n for n in self.G.nodes() if self.G.in_degree(n) == 0]
        if not sources:
            return []
        shaped = [
            n for n in sources
            if self.G.nodes[n].get("shape") in ("oval", "terminal", "circle")
        ]
        return shaped or sources

    def _likely_sinks(self) -> list:
        """Prefer oval/terminal sinks; fall back to all out-degree-0 nodes."""
        sinks = [n for n in self.G.nodes() if self.G.out_degree(n) == 0]
        if not sinks:
            return []
        shaped = [
            n for n in sinks
            if self.G.nodes[n].get("shape") in ("oval", "terminal", "circle")
        ]
        return shaped or sinks

    def check_unreachable_from_source(self) -> list[str]:
        """Nodes not reachable from any likely source (global reachability)."""
        if not HAS_NX or self.G.number_of_nodes() < 3:
            return []
        sources = self._likely_sources()
        if not sources:
            return []
        reachable: set = set()
        for s in sources:
            reachable |= nx.descendants(self.G, s) | {s}
        missing = [n for n in self.G.nodes() if n not in reachable]
        if not missing:
            return []
        labels = [f"{n}('{self.G.nodes[n].get('label', '?')[:24]}')" for n in missing[:6]]
        return [
            f"GLOBAL: {len(missing)} node(s) unreachable from source(s) {sources[:3]} — "
            f"e.g. {', '.join(labels)}. Add bridging edges from the main flow."
        ]

    def check_no_path_to_sink(self) -> list[str]:
        """Nodes with no directed path to any likely sink (dead ends / broken flow)."""
        if not HAS_NX or self.G.number_of_nodes() < 3:
            return []
        sinks = self._likely_sinks()
        if not sinks:
            return []
        can_reach_sink: set = set()
        for t in sinks:
            can_reach_sink |= nx.ancestors(self.G, t) | {t}
        stranded = [
            n for n in self.G.nodes()
            if n not in can_reach_sink and self.G.out_degree(n) > 0
        ]
        if not stranded:
            return []
        labels = [f"{n}('{self.G.nodes[n].get('label', '?')[:24]}')" for n in stranded[:6]]
        return [
            f"GLOBAL: {len(stranded)} node(s) cannot reach any sink {sinks[:3]} — "
            f"e.g. {', '.join(labels)}. Connect them downstream toward End."
        ]

    def check_multiple_weak_components(self) -> list[str]:
        """Flag multiple weakly connected components (excluding trivial isolates)."""
        if not HAS_NX or self.G.number_of_nodes() < 4:
            return []
        # Ignore fully isolated single nodes (covered by isolated check).
        nontrivial = [
            c for c in nx.weakly_connected_components(self.G)
            if len(c) >= 2
        ]
        if len(nontrivial) <= 1:
            return []
        sizes = sorted((len(c) for c in nontrivial), reverse=True)
        return [
            f"GLOBAL: {len(nontrivial)} weakly-connected components (sizes {sizes[:5]}) — "
            f"flowchart should usually be one connected process; add bridge edges."
        ]

    def check_diamond_immediate_merge(self) -> list[str]:
        """Yes/No branches that both go to the same next node (degenerate decision)."""
        violations = []
        for nid, data in self.G.nodes(data=True):
            if data.get("shape") != "diamond":
                continue
            outs = [v for _, v in self.G.out_edges(nid)]
            if len(outs) >= 2 and len(set(outs)) == 1:
                violations.append(
                    f"GLOBAL: Diamond '{nid}' outgoing edges collapse to one node "
                    f"'{outs[0]}' — branches should diverge; check missing alternate target."
                )
        return violations[:4]


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

def _init_csv():
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not CSV_PATH.exists():
        with open(CSV_PATH, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()


def _append_csv(row: dict):
    with open(CSV_PATH, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)


def _write_summary():
    rows = []
    with open(CSV_PATH, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = [r for r in reader if r["image"] not in ("TOTAL", "AVERAGE")]
    if not rows:
        return
    numeric = ["cv_s", "ocr_s", "pairing_s", "vlm_s", "fix_s", "total_s"]
    totals = {k: sum(float(r[k]) for r in rows if r.get(k)) for k in numeric}
    n = len(rows)
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
        w.writerow({"image": "TOTAL",   "language": "", **{k: round(totals[k], 3) for k in numeric}})
        w.writerow({"image": "AVERAGE", "language": "", **{k: round(totals[k] / n, 3) for k in numeric}})


# ---------------------------------------------------------------------------
# Main processing function
# ---------------------------------------------------------------------------

def run_flowchart(
    image_path: Path,
    output_dir: Path,
    debug_dir: Path,
    language: str,
    text_extractor,
    cv_extractor: CVExtractor,
    has_terminals: bool = True,
    has_cylinders: bool = True,
    has_subgraphs: bool = True,
    ablation: Optional[AblationConfig] = None,
) -> dict:
    """Run CV prior → VLM pass-1 → optional symbolic fix; write Mermaid + debug JSON."""
    ablation = ablation or DEFAULT_ABLATION
    output_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    out_mmd   = output_dir / f"{image_path.stem}.mmd"
    debug_img = debug_dir  / f"{image_path.stem}_cv_debug.png"
    mmd_exists = out_mmd.exists()

    timings: dict[str, float] = {}

    # ------------------------------------------------------------------
    # 1. CV extraction
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    cv_result = cv_extractor.extract(image_path, metrics=DummyMetrics())
    timings["cv_s"] = round(time.perf_counter() - t0, 3)
    if not cv_result.ok:
        return {"ok": False, "error": "CV Failed"}

    # ------------------------------------------------------------------
    # 2. OCR
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    all_words = text_extractor.extract_text_global(image_path, debug_dir, language)
    timings["ocr_s"] = round(time.perf_counter() - t0, 3)

    # ------------------------------------------------------------------
    # 3. Pairing
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    paired_nodes, valid_node_ids, derived_edges, subgraph_info = pair_nodes(
        cv_result,
        all_words,
        image_path=image_path,
        diagram_type="flowchart",
        cv_extractor=cv_extractor,
        debug_dir=debug_dir,
        language=language,
        has_terminals=has_terminals,
        has_cylinders=has_cylinders,
        has_subgraphs=has_subgraphs,
    )
    timings["pairing_s"] = round(time.perf_counter() - t0, 3)

    # Image width for glued-label horizontal span rule
    try:
        with Image.open(image_path) as _im:
            image_width = float(_im.size[0])
    except Exception:
        image_width = None

    # ------------------------------------------------------------------
    # 3a. Prior-quality repair (connectivity budget, OCR hygiene, soft size gate)
    # ------------------------------------------------------------------
    sanitize = sanitize_prior(
        [
            {k: n[k] for k in ("id", "shape", "text_extracted", "bbox", "subgraph_id") if k in n}
            for n in paired_nodes
        ],
        [
            {"from_id": e["from_id"], "to_id": e["to_id"]}
            for e in derived_edges
            if e.get("from_id") in valid_node_ids and e.get("to_id") in valid_node_ids
        ],
        subgraphs=subgraph_info,
        image_width=image_width,
        all_words=all_words,
        size_gate_k=20,
        disable_repairs={
            x.strip()
            for x in os.environ.get("STF_DISABLE_REPAIRS", "").split(",")
            if x.strip()
        },
    )
    prompt_nodes = list(sanitize["nodes"])
    prompt_edges = list(sanitize["edges"])
    subgraph_info = list(sanitize.get("subgraphs") or [])
    prior_regime = sanitize.get("regime", "full")
    skip_prior = bool(sanitize.get("skip_prior"))
    # Prior-Q: disable fix on light / collapse; optional on scaffold.
    prior_allow_fix = bool(sanitize.get("allow_fix", prior_regime == "full"))
    prior_extra_hints = list(sanitize.get("hints_extra") or [])
    valid_node_ids = {n["id"] for n in prompt_nodes}
    dens_act = (sanitize.get("quality") or {}).get("density", {}).get("action")
    print(
        f"      ↳ [PRIOR-Q] regime={prior_regime} skip={skip_prior} "
        f"allow_fix={prior_allow_fix} "
        f"nodes={len(prompt_nodes)} edges={len(prompt_edges)} "
        f"subgraphs={len(subgraph_info)} density_action={dens_act}"
    )

    # ------------------------------------------------------------------
    # 3b. Shape bias correction (pre-VLM parallelogram heuristic)
    # ------------------------------------------------------------------
    prompt_nodes = apply_shape_bias(prompt_nodes)
    n_bias = sum(1 for n in prompt_nodes if n.get("shape_bias_reason"))
    if n_bias:
        print(f"      ↳ [BIAS] Promoted {n_bias} rectangle(s) → parallelogram via heuristic")

    # ------------------------------------------------------------------
    # 3c. Topology hints (on sanitized edges)
    # ------------------------------------------------------------------
    hints = compute_topology_hints(prompt_nodes, prompt_edges)

    # ------------------------------------------------------------------
    # 4. Debug image
    # ------------------------------------------------------------------
    save_debug_image(image_path, cv_result, paired_nodes, language, debug_img, derived_edges)

    # ------------------------------------------------------------------
    # 5. Pass 1: VLM generation
    # ------------------------------------------------------------------
    timings["fix_s"] = 0.0
    t0 = time.perf_counter()
    fix_attempted = False
    fix_accepted = False
    pass1_graph_nodes = None
    pass1_graph_edges = None
    pass1_mermaid = None
    fix_log: list[str] = []
    violations: list[str] = []

    if mmd_exists:
        print(f"      ↳ [CACHED] .mmd exists — skipping VLM call")
        mermaid_code = out_mmd.read_text(encoding="utf-8")
        timings["vlm_s"] = 0.0
        pass1_mermaid = mermaid_code
        bl_mmd = (
            output_dir.parents[2]
            / "Flowchart-Baseline"
            / output_dir.parts[-2]
            / output_dir.parts[-1]
            / f"{image_path.stem}.mmd"
        )
    else:
        pass1_prompt = build_pass1_prompt(
            prompt_nodes,
            prompt_edges,
            language,
            hints,
            subgraphs=subgraph_info,
            extra_hints=prior_extra_hints,
            image_only=skip_prior,
        )
        sys_prompt = SYSTEM_PROMPT_BASELINE if skip_prior else SYSTEM_PROMPT_PASS1
        # Hygiene skips should match Baseline exactly when a Baseline .mmd exists
        # (avoids sampling drift that can erase a strong image-only decode).
        bl_mmd = (
            output_dir.parents[2]
            / "Flowchart-Baseline"
            / output_dir.parts[-2]
            / output_dir.parts[-1]
            / f"{image_path.stem}.mmd"
        )
        if skip_prior and bl_mmd.exists():
            mermaid_code = bl_mmd.read_text(encoding="utf-8")
            print(f"      ↳ [PRIOR-Q] skip_prior — reused Baseline {bl_mmd.name}")
            timings["vlm_s"] = round(time.perf_counter() - t0, 3)
            pass1_mermaid = mermaid_code
        else:
            mermaid_code = call_openrouter(image_path, pass1_prompt, sys_prompt)
            timings["vlm_s"] = round(time.perf_counter() - t0, 3)
            pass1_mermaid = mermaid_code

        # ------------------------------------------------------------------
        # 5b. If structure-conditioned decode fails to parse, retry image-only
        #     (common Prior-induced total collapse mode on hard real scans).
        # ------------------------------------------------------------------
        graph = parse_mermaid(mermaid_code)

        def _empty_hints() -> dict:
            return {
                "source_nodes": [],
                "sink_nodes": [],
                "isolated_nodes": [],
                "sequential_chains": [],
                "spatial_candidates": {},
            }

        def _image_only_retry(reason: str, *, min_edge_gain: float = 1.0) -> None:
            """Re-decode without prior when structure conditioning clearly failed.

            Accept the retry only when connectivity improves (or the original graph
            was empty). Avoids replacing a sparse-but-useful prior with a worse
            Baseline-like decode on diagrams where Prior already helps.
            """
            nonlocal mermaid_code, pass1_mermaid, graph
            print(f"      ↳ [PRIOR-Q] {reason} — retry image-only baseline decode")
            t_retry = time.perf_counter()
            retry_prompt = build_pass1_prompt(
                [], [], language, _empty_hints(),
                subgraphs=None, extra_hints=None, image_only=True,
            )
            try:
                mermaid_retry = call_openrouter(
                    image_path, retry_prompt, SYSTEM_PROMPT_BASELINE
                )
            except Exception as exc:  # noqa: BLE001
                print(f"      ↳ [PRIOR-Q] image-only retry failed: {exc}")
                mermaid_retry = None
            if mermaid_retry:
                g2 = parse_mermaid(mermaid_retry)
                if g2 is not None and len(g2.nodes()) > 0:
                    e0 = 0 if graph is None else len(graph.edges())
                    e1 = len(g2.edges())
                    n1 = max(len(g2.nodes()), 1)
                    en1 = e1 / n1
                    frac0 = chain_intermediate_frac(graph)
                    frac1 = chain_intermediate_frac(g2)
                    lines0 = invented_sibling_chain_lines(mermaid_code)
                    lines1 = invented_sibling_chain_lines(mermaid_retry)
                    chain_reason = "invented sibling" in reason
                    # Empty original → always accept. Otherwise require more edges
                    # or a plausible density band (fixes 027/478 false-hierarchy collapse).
                    # For invented-chain failures, accept a less chain-like decode even
                    # when raw edge count does not increase (GPT fs_346 mode).
                    accept = (
                        graph is None
                        or len(graph.nodes()) == 0
                        or e1 >= max(e0 * min_edge_gain, e0 + 3)
                        or (0.35 <= en1 <= 1.25 and e1 > e0)
                        or (
                            chain_reason
                            and (
                                frac1 < frac0 - 0.08
                                or lines1 < lines0
                                or (
                                    frac1 <= frac0
                                    and en1 <= 1.25
                                    and e1 >= max(3, int(0.7 * e0))
                                )
                            )
                        )
                    )
                    if accept:
                        mermaid_code = mermaid_retry
                        pass1_mermaid = mermaid_retry
                        graph = g2
                        prior_extra_hints.append(
                            f"RECOVERY: image-only decode after {reason}"
                        )
                        print(
                            f"      ↳ [PRIOR-Q] image-only recovery accepted "
                            f"({len(g2.nodes())} nodes, {e1} edges)"
                        )
                    else:
                        print(
                            f"      ↳ [PRIOR-Q] image-only retry rejected "
                            f"(edges {e0}→{e1}, E/N={en1:.2f})"
                        )
            timings["vlm_s"] = round(
                timings["vlm_s"] + (time.perf_counter() - t_retry), 3
            )

        if (graph is None or len(graph.nodes()) == 0) and not skip_prior:
            _image_only_retry("Pass-1 parse empty")
        elif graph is not None and not skip_prior and len(graph.nodes()) >= 3:
            e_n = len(graph.edges()) / max(len(graph.nodes()), 1)
            # Prior-induced mesh: VLM copied over-connected CV edges (any regime).
            if e_n > 1.6:
                _image_only_retry(f"mesh graph E/N={e_n:.2f}")
            # False-hierarchy / under-connectivity collapse (027/478): many nodes,
            # almost no edges after conditioning on a sparse CV scaffold.
            elif len(graph.nodes()) >= 8 and e_n < 0.35:
                _image_only_retry(f"sparse graph E/N={e_n:.2f}")
            # Invented sibling list-chains under scaffold/light (GPT fs_346 mode):
            # long a→b→c→d lines and/or many 1-in/1-out intermediates.
            elif prior_regime in {"scaffold", "light"} and (
                chain_intermediate_frac(graph) >= 0.35
                or invented_sibling_chain_lines(mermaid_code) >= 2
            ):
                frac = chain_intermediate_frac(graph)
                n_chain = invented_sibling_chain_lines(mermaid_code)
                _image_only_retry(
                    f"invented sibling chains frac={frac:.2f} lines={n_chain}"
                )
            elif mermaid_looks_incomplete(mermaid_code) and not skip_prior:
                _image_only_retry("incomplete Mermaid body")

        # ------------------------------------------------------------------
        # 6. Symbolic validation + Fix pass (optional for ablations)
        # ------------------------------------------------------------------
        if graph is None:
            graph = parse_mermaid(mermaid_code)

        if graph is not None and len(graph.nodes()) > 0:
            validator = MermaidValidator(graph, prompt_nodes, prompt_edges)
            violations = validator.check_all(disabled_rules=ablation.disabled_rules)
            size_ok = len(prompt_nodes) >= ablation.min_nodes_for_fix
            regime_ok = prior_allow_fix or ablation.always_fix
            should_fix = (
                ablation.enable_fix
                and size_ok
                and regime_ok
                and (bool(violations) or ablation.always_fix)
            )

            if not ablation.enable_fix:
                print(f"      ↳ [ABLATION] Fix disabled (Prior→VLM one-shot); "
                      f"{len(violations)} violation(s) logged only")
            elif not regime_ok:
                print(
                    f"      ↳ [PRIOR-Q] Skipping fix for regime={prior_regime}; "
                    f"{len(violations)} violation(s) logged only"
                )
            elif not size_ok:
                print(
                    f"      ↳ [REGIME] Skipping fix "
                    f"(cv_nodes={len(prompt_nodes)} < min_nodes_for_fix="
                    f"{ablation.min_nodes_for_fix}); "
                    f"{len(violations)} violation(s) logged only"
                )
            elif should_fix:
                fix_attempted = True
                pass1_graph_nodes = len(graph.nodes())
                pass1_graph_edges = len(graph.edges())
                report = violations if violations else [
                    "No hard violations detected — re-check the image and correct any "
                    "missing nodes, missing edges, or wrong directions."
                ]
                print(f"      ↳ [VALIDATOR] {len(violations)} violation(s) — firing fix pass"
                      f"{' (always-fix)' if ablation.always_fix and not violations else ''}")
                for v in report:
                    print(f"         • {v}")

                t_fix = time.perf_counter()
                fix_prompt = build_fix_prompt(mermaid_code, report, prompt_nodes)
                fixed_code = call_openrouter(image_path, fix_prompt, SYSTEM_PROMPT_FIX)
                timings["fix_s"] = round(time.perf_counter() - t_fix, 3)

                # Accept fix only if it parses and does not degrade the graph.
                fixed_graph = parse_mermaid(fixed_code)
                if (
                    fixed_graph is not None
                    and len(fixed_graph.nodes()) >= len(graph.nodes()) - 2
                    and len(fixed_graph.edges()) >= len(graph.edges())
                ):
                    mermaid_code = fixed_code
                    fix_log = report
                    fix_accepted = True
                    print(f"      ↳ [FIX] Accepted fixed output "
                          f"({len(graph.nodes())}→{len(fixed_graph.nodes())} nodes, "
                          f"{len(graph.edges())}→{len(fixed_graph.edges())} edges)")
                else:
                    print(f"      ↳ [FIX] Rejected (fix degraded the graph), keeping Pass 1")
            else:
                print(f"      ↳ [VALIDATOR] No violations — Pass 1 accepted")
        else:
            print(f"      ↳ [VALIDATOR] Parse failed or empty graph — skipping validation")

        # Final Baseline safety net (runs even if earlier recovery missed): when a
        # Baseline decode exists and Prior clearly inflates/deflates structure under
        # scaffold/light, keep Baseline instead of a poisoned conditioned decode.
        if not skip_prior and bl_mmd.exists():
            g_now = parse_mermaid(mermaid_code)
            g_bl = parse_mermaid(bl_mmd.read_text(encoding="utf-8"))
            if (
                g_now is not None
                and g_bl is not None
                and len(g_now.nodes()) >= 3
                and len(g_bl.nodes()) >= 3
            ):
                nb, eb = len(g_bl.nodes()), len(g_bl.edges())
                nq, eq = len(g_now.nodes()), len(g_now.edges())
                reason = None
                if nb >= 10 and (nq - nb) >= 6 and nq > nb * 1.12:
                    reason = f"node inflation vs Baseline {nb}->{nq}"
                elif eb >= 5 and eq >= max(2 * eb, eb + 10):
                    reason = f"edge inflation vs Baseline {eb}->{eq}"
                elif (
                    prior_regime in {"scaffold", "light"}
                    and eb <= 20
                    and eq >= eb + 4
                ):
                    reason = f"sparse-BL edge creep {eb}->{eq}"
                elif (
                    prior_regime in {"scaffold", "light"}
                    and nb == nq
                    and abs(eq - eb) <= 1
                    and mermaid_code.strip() != bl_mmd.read_text(encoding="utf-8").strip()
                ):
                    reason = f"scaffold label-churn vs Baseline (n={nq},e={eq})"
                elif (
                    prior_regime in {"scaffold", "light"}
                    and abs(nq - nb) <= 2
                    and eq >= eb + 3
                ):
                    reason = f"mild edge creep vs Baseline {eb}->{eq} (n {nb}->{nq})"
                elif (
                    prior_regime in {"scaffold", "light"}
                    and eb >= 20
                    and eq <= eb - 8
                ):
                    reason = f"scaffold edge collapse vs Baseline {eb}->{eq}"
                if reason:
                    mermaid_code = bl_mmd.read_text(encoding="utf-8")
                    pass1_mermaid = mermaid_code
                    prior_extra_hints.append(f"RECOVERY: {reason}")
                    print(f"      ↳ [PRIOR-Q] {reason} — reused Baseline decode")

        # Hygiene / soup skips must match Baseline exactly when BL exists
        # (fixes fs_363-class regressions when Prior ran before BL was cached).
        if skip_prior and bl_mmd.exists():
            bl_txt = bl_mmd.read_text(encoding="utf-8")
            if mermaid_code.strip() != bl_txt.strip():
                print(
                    f"      ↳ [PRIOR-Q] skip_prior enforce Baseline copy "
                    f"({bl_mmd.name})"
                )
                mermaid_code = bl_txt
                pass1_mermaid = bl_txt

        out_mmd.write_text(mermaid_code, encoding="utf-8")

    timings["total_s"] = round(sum(timings.values()), 3)

    # ------------------------------------------------------------------
    # 7. Debug JSON
    # ------------------------------------------------------------------
    debug_json = debug_dir / f"{image_path.stem}_debug.json"
    final_graph = parse_mermaid(mermaid_code)
    debug_data = {
        "image":    image_path.name,
        "language": language,
        "timings":  timings,
        "ablation": {
            "enable_fix": ablation.enable_fix,
            "always_fix": ablation.always_fix,
            "disabled_rules": sorted(ablation.disabled_rules),
            "active_rules": ablation.active_rules(),
            "method_folder": ablation.method_folder,
            "min_nodes_for_fix": ablation.min_nodes_for_fix,
            "cv_node_count": len(prompt_nodes),
        },
        "shape_bias": {
            "promoted_nodes": [
                {"id": n["id"], "reason": n.get("shape_bias_reason")}
                for n in prompt_nodes if n.get("shape_bias_reason")
            ]
        },
        "topology_hints": {
            "source_nodes":   hints["source_nodes"],
            "sink_nodes":     hints["sink_nodes"],
            "isolated_nodes": hints["isolated_nodes"],
            "chain_count":    len(hints["sequential_chains"]),
        },
        "prior_quality": sanitize.get("quality", {}),
        "prior_regime": prior_regime,
        "skip_prior": skip_prior,
        "prior_allow_fix": prior_allow_fix,
        "subgraphs": subgraph_info,
        "cv_extraction": {
            "nodes_detected": len(prompt_nodes),
            "edges_detected": len(prompt_edges),
            "nodes": prompt_nodes,
            "edges": prompt_edges,
        },
        "validation": {
            "violations_found": len(violations) if violations else len(fix_log),
            "violations": violations if violations else fix_log,
            "fix_applied": fix_accepted,
            "fix_attempted": fix_attempted,
            "fix_accepted": fix_accepted,
            "pass1_graph_nodes": pass1_graph_nodes,
            "pass1_graph_edges": pass1_graph_edges,
        },
        "mermaid_stats": {
            "node_count": len(final_graph.nodes()) if final_graph else "?",
            "edge_count": len(final_graph.edges()) if final_graph else "?",
        },
        "pass1_mermaid": pass1_mermaid,
        "mermaid_output": mermaid_code,
    }
    with open(debug_json, "w", encoding="utf-8") as f:
        json.dump(debug_data, f, indent=2, ensure_ascii=False)

    return {"ok": True, "timings": timings, "violations": len(violations or fix_log)}


# ---------------------------------------------------------------------------
# Folder runner
# ---------------------------------------------------------------------------

def process_eval_folder(
    img_dir: str,
    out_dir: str,
    diagram_type: str,
    language: str,
    has_terminals: bool = True,
    has_cylinders: bool = True,
    has_subgraphs: bool = True,
    ablation: Optional[AblationConfig] = None,
    stride: int = 4,
    stem_filter: Optional[set[str]] = None,
    force: bool = False,
):
    """Process every ``stride``-th image in a folder with optional ablation config."""
    ablation = ablation or DEFAULT_ABLATION
    img_path = Path(img_dir)
    out_path = Path(out_dir)
    if not img_path.exists():
        return

    images = sorted(list(img_path.glob("*.png")) + list(img_path.glob("*.jpg")))
    if stem_filter is not None:
        images = [im for im in images if im.stem in stem_filter]
    print(f"\n📁 Processing {len(images)} {language.upper()} {diagram_type.upper()} diagrams...")
    print(f"   Features: terminals={has_terminals}  cylinders={has_cylinders}  subgraphs={has_subgraphs}")
    print(f"   Ablation: enable_fix={ablation.enable_fix} always_fix={ablation.always_fix} "
          f"disabled={sorted(ablation.disabled_rules) or 'none'} → {ablation.method_folder}")

    _init_csv()
    text_extractor = LocalTextExtractor()
    cv_extractor   = CVExtractor()

    for i, img_file in enumerate(images):
        if stride > 1 and i % stride != 0:
            continue

        out_mmd = out_path / img_file.with_suffix(".mmd").name
        if out_mmd.exists() and not force:
            print(f"  ↳ Skipping {img_file.name} (already processed)")
            continue
        if out_mmd.exists() and force:
            out_mmd.unlink()

        debug_dir = out_path / img_file.stem
        
        try:
            result = run_flowchart(
                image_path=img_file,
                output_dir=out_path,
                debug_dir=debug_dir,
                language=language,
                text_extractor=text_extractor,
                cv_extractor=cv_extractor,
                has_terminals=has_terminals,
                has_cylinders=has_cylinders,
                has_subgraphs=has_subgraphs,
                ablation=ablation,
            )
            if result["ok"]:
                t = result["timings"]
                v = result.get("violations", 0)
                fix_tag = " [+fix]" if v > 0 else ""
                print(
                    f"  ✓ {img_file.name} | cv={t['cv_s']}s ocr={t['ocr_s']}s "
                    f"pair={t['pairing_s']}s vlm={t['vlm_s']}s "
                    f"fix={t['fix_s']}s total={t['total_s']}s{fix_tag}"
                )
                _append_csv({"image": img_file.name, "language": language, **t})
            else:
                print(f"  [FAIL] {img_file.name} | {result.get('error')}")
        except Exception as e:
            import traceback
            print(f"  [CRASH] {img_file.name} | {e}")
            traceback.print_exc()

    _write_summary()
    print(f"\n📊 Timings saved to {CSV_PATH}")


def _parse_args() -> argparse.Namespace:
    """Parse CLI flags for method folder, fix policy, and rule ablations."""
    p = argparse.ArgumentParser(
        description="SeeTheFlow agentic CV+VLM pipeline with ICLR ablation flags."
    )
    p.add_argument("--model-name", default="Claude-4.6",
                   help="Experiment folder name under Experiments/")
    p.add_argument("--model", default=None,
                   help="OpenRouter model id (defaults to module MODEL)")
    p.add_argument("--no-fix", action="store_true",
                   help="Prior→VLM one-shot: skip the verification fix pass")
    p.add_argument("--always-fix", action="store_true",
                   help="Always run a fix pass even with zero violations")
    p.add_argument(
        "--min-nodes-for-fix",
        type=int,
        default=0,
        help="Skip fix pass when CV prior has fewer than this many nodes "
             "(adaptive operating regime)",
    )
    p.add_argument(
        "--disable-rules",
        default="",
        help=f"Comma-separated rules to disable. Valid: {','.join(ALL_RULE_NAMES)}",
    )
    p.add_argument(
        "--only-rules",
        default="",
        help="Comma-separated rules to KEEP (all others disabled). "
             f"Valid: {','.join(ALL_RULE_NAMES)}. "
             "Example: unreachable,no_sink_path,weak_components → Flowchart-Agent-global",
    )
    p.add_argument(
        "--method-folder",
        default=None,
        help="Output method folder (default: Flowchart-PriorVLM if --no-fix, "
             "else Flowchart-Agent or Flowchart-Agent-no-<rule> / "
             "Flowchart-Agent-global for the connectivity trio)",
    )
    p.add_argument("--datasets", default="SeeTheFlow",
                   help="Comma-separated: SeeTheFlow,Flow2Merm,Flowgen")
    p.add_argument("--splits", default="",
                   help="Optional comma-separated split names; empty = all for dataset")
    p.add_argument("--stride", type=int, default=4,
                   help="Process every N-th image (default 4, matching paper sampling)")
    p.add_argument(
        "--stems-file",
        default="",
        help="Optional text file of stems (one per line) to restrict the set",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing .mmd outputs",
    )
    return p.parse_args()


def _build_ablation_from_args(args: argparse.Namespace) -> AblationConfig:
    """Map CLI args to AblationConfig and a default method folder name."""
    only = {r.strip() for r in (getattr(args, "only_rules", "") or "").split(",") if r.strip()}
    disabled = {r.strip() for r in args.disable_rules.split(",") if r.strip()}

    if only and disabled:
        raise SystemExit("Use either --only-rules or --disable-rules, not both.")

    if only:
        unknown = only - set(ALL_RULE_NAMES)
        if unknown:
            raise SystemExit(f"Unknown --only-rules: {sorted(unknown)}. "
                             f"Valid: {list(ALL_RULE_NAMES)}")
        disabled = set(ALL_RULE_NAMES) - only
    else:
        unknown = disabled - set(ALL_RULE_NAMES)
        if unknown:
            raise SystemExit(f"Unknown --disable-rules: {sorted(unknown)}. "
                             f"Valid: {list(ALL_RULE_NAMES)}")

    enable_fix = not args.no_fix
    active = [r for r in ALL_RULE_NAMES if r not in disabled]
    if args.method_folder:
        method = args.method_folder
    elif not enable_fix:
        method = "Flowchart-PriorVLM"
    elif set(active) == set(AGENT_GLOBAL_RULE_NAMES):
        method = "Flowchart-Agent-global"
    elif len(disabled) == 1:
        method = f"Flowchart-Agent-no-{next(iter(disabled))}"
    elif disabled:
        method = "Flowchart-Agent-no-" + "-".join(sorted(disabled))
    elif args.always_fix:
        method = "Flowchart-Agent-always-fix"
    elif args.min_nodes_for_fix > 0:
        method = f"Flowchart-Agent-min{args.min_nodes_for_fix}"
    else:
        method = "Flowchart-Agent"

    return AblationConfig(
        enable_fix=enable_fix,
        always_fix=args.always_fix and enable_fix,
        disabled_rules=disabled,
        method_folder=method,
        min_nodes_for_fix=max(0, int(args.min_nodes_for_fix)),
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = _parse_args()
    if args.model:
        MODEL = args.model
    ablation = _build_ablation_from_args(args)

    print("🚀 Starting Flowchart Processing v2 (Topology-Aware + Neurosymbolic)...")
    print(f"   Model={MODEL}  method={ablation.method_folder}")

    dataset_splits = {
        "SeeTheFlow": [
            "easy_no_sub", "easy_sub",
            "medium_no_sub", "medium_sub",
            "hard_no_sub", "hard_sub",
        ],
        "Flow2Merm": [
            "Mermaid_train", "Mermaid_train_hard",
            "Mermaid_train_random", "Mermaid_train_hard_permuted",
        ],
        "Flowgen": [
            "flowgen-easy", "flowgen-easy-random", "flowgen-easy-permuted",
            "flowgen-hard", "flowgen-hard-random", "flowgen-hard-permuted",
        ],
        # Runner for the paired-Mermaid RealWorldHard evaluation diagrams.
        "RealWorldHard": [
            "real_hard",
        ],
        "RealWorldAll": [
            "all_sizes",
        ],
        "RealWorld100": [
            "flowsight100", "largest30",
        ],
    }

    selected = [d.strip() for d in args.datasets.split(",") if d.strip()]
    split_filter = {s.strip() for s in args.splits.split(",") if s.strip()}
    stem_filter = None
    if getattr(args, "stems_file", ""):
        sp = Path(args.stems_file)
        if not sp.is_absolute():
            sp = Path(sp)
        stem_filter = {
            ln.strip()
            for ln in sp.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")
        }

    for dataset in selected:
        if dataset not in dataset_splits:
            raise SystemExit(f"Unknown dataset {dataset}. "
                             f"Valid: {list(dataset_splits)}")
        difficulties = dataset_splits[dataset]
        if split_filter:
            difficulties = [d for d in difficulties if d in split_filter]
        for lang in difficulties:
            CSV_PATH = (
                OUTPUT_ROOT
                / args.model_name
                / ablation.method_folder
                / dataset
                / lang
                / "flowchart_timings.csv"
            )
            process_eval_folder(
                img_dir=str(DATASET_ROOT / dataset / "Diagram" / lang),
                out_dir=str(
                    OUTPUT_ROOT
                    / args.model_name
                    / ablation.method_folder
                    / dataset
                    / lang
                ),
                diagram_type="flowchart",
                language=lang,
                has_terminals=(dataset != "Flow2Merm"),
                has_cylinders=(dataset != "Flow2Merm"),
                has_subgraphs=("no_sub" not in lang and dataset != "Flow2Merm"),
                ablation=ablation,
                stride=args.stride if not stem_filter else 1,
                stem_filter=stem_filter,
                force=bool(getattr(args, "force", False)),
            )