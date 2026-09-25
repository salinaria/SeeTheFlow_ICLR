"""
Mermaid diagram parser.
Parses .mmd files into nodes, edges, and subgraphs.

Node shapes are encoded in Mermaid syntax:
  id[label]       → rectangle (process)
  id(label)       → rounded rectangle (process)
  id{label}       → diamond (decision)
  id([label])     → stadium / pill
  id[(label)]     → cylinder (database)
  id((label))     → circle
  id>label]       → asymmetric
  id[[label]]     → subroutine
  id[/label/]     → parallelogram
  id[\\label\\]   → parallelogram alt
  id{{label}}     → hexagon
  id[/label\\]    → trapezoid
  id[\\label/]    → trapezoid alt
"""

import re
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class MermaidNode:
    id: str
    label: str
    shape: str = "rectangle"          # normalized shape name


@dataclass
class MermaidEdge:
    src: str
    dst: str
    label: Optional[str] = None       # None → unlabeled (connectedTo)
    arrow_type: str = "-->"           # raw arrow token


@dataclass
class MermaidSubgraph:
    id: str
    label: str
    members: list = field(default_factory=list)   # node ids inside


@dataclass
class MermaidGraph:
    nodes: dict = field(default_factory=dict)         # id → MermaidNode
    edges: list = field(default_factory=list)         # list of MermaidEdge
    subgraphs: list = field(default_factory=list)     # list of MermaidSubgraph


# ---------------------------------------------------------------------------
# Shape detection helpers
# ---------------------------------------------------------------------------

# Each tuple: (open_delim, close_delim, shape_name)
_SHAPE_PATTERNS = [
    (r'\(\[',  r'\]\)',  'stadium'),
    (r'\[\(',  r'\)\]',  'stadium'),
    (r'\[\[',  r'\]\]',  'subroutine'),
    (r'\[\(',  r'\)\]',  'stadium'),
    (r'\(\(',  r'\)\)',  'circle'),
    (r'\[\(',  r'\)\]',  'stadium'),
    (r'>\[',   r'\]',    'flag'),           # Mermaid >label] — not standard but seen
    (r'\{',    r'\}',    'diamond'),        # checked before {{ }}
    (r'\(\(',  r'\)\)',  'circle'),
    (r'\[/',   r'/\]',   'parallelogram'),
    (r'\[\\\\',r'\\\\\]','parallelogram_alt'),
    (r'\[/',   r'\\\\\]','trapezoid'),
    (r'\[\\\\',r'/\]',   'trapezoid_alt'),
    (r'\(',    r'\)',     'rounded'),
    (r'\[',    r'\]',    'rectangle'),
    (r'\{\{',  r'\}\}',  'hexagon'),
]

# Compiled list: (pattern, shape)
_NODE_SHAPES_COMPILED = []
for _open, _close, _shape in [
    (r'\[\[',          r'\]\]',          'subroutine'),
    (r'\(\[',          r'\]\)',          'stadium'),
    (r'\[/',           r'/\]',           'parallelogram'),
    (r'\[\\\\',        r'\\\\\]',        'parallelogram_alt'),
    (r'\[/',           r'\\\\\]',        'trapezoid'),
    (r'\[\\\\',        r'/\]',           'trapezoid_alt'),
    (r'\[\(',          r'\)\]',          'stadium'),
    (r'\(\(',          r'\)\)',          'circle'),
    (r'\{\{',          r'\}\}',          'hexagon'),
    (r'\{',            r'\}',            'diamond'),
    (r'\(',            r'\)',            'rounded'),
    (r'\[',            r'\]',            'rectangle'),
    (r'>',             r'\]',            'flag'),
    (r'\[\(',          r'\)\]',          'stadium'),
]:
    pat = re.compile(rf'^([A-Za-z0-9_\-]+)\s*{_open}(.*?){_close}\s*$', re.DOTALL)
    _NODE_SHAPES_COMPILED.append((pat, _shape))


def _parse_node_declaration(token: str):
    """
    Try to parse a token as a node declaration with shape.
    Returns (node_id, label, shape) or None.
    """
    token = token.strip()
    for pat, shape in _NODE_SHAPES_COMPILED:
        m = pat.match(token)
        if m:
            nid = m.group(1).strip()
            label = m.group(2).strip()
            # Clean surrounding quotes
            label = label.strip('"').strip("'")
            return nid, label, shape
    return None


# ---------------------------------------------------------------------------
# Edge arrow regex
# ---------------------------------------------------------------------------

# Matches:  A -->|label| B  or  A --> B  or  A --text--> B  etc.
_ARROW_RE = re.compile(
    r'^(.+?)'                             # src (greedy-minimal)
    r'\s*'
    r'((?:--+|==+|~~+|\.+|-\.+-?)(?:>|o|x)?(?:\|([^|]*)\|)?(?:>|o|x)?)'  # arrow body
    r'(?:\|([^|]*)\|)?'                  # optional label after arrow
    r'\s*(.+?)\s*$',                      # dst
    re.DOTALL
)

# Simpler, more robust edge line parser
_EDGE_RE = re.compile(
    r'^([A-Za-z0-9_\-"\']+(?:\[.*?\]|\(.*?\)|\{.*?\}|>.*?\])?)'  # src id (with optional shape)
    r'\s*'
    r'(--+>?|==+>?|~~+>?|\.+->?|-\.-+>?|--+o|--+x|<--+|<==+|<~~+)'  # arrow
    r'(?:\|([^|]*)\|)?'                  # optional |label|
    r'\s*'
    r'([A-Za-z0-9_\-"\']+(?:\[.*?\]|\(.*?\)|\{.*?\}|>.*?\])?)\s*$',  # dst id
    re.DOTALL
)


# ---------------------------------------------------------------------------
# Main parser
# ---------------------------------------------------------------------------

def parse_mermaid(text: str) -> MermaidGraph:
    """Parse a Mermaid flowchart string into a MermaidGraph."""
    graph = MermaidGraph()
    lines = text.splitlines()

    # Strip the graph declaration line (flowchart TD, graph LR, etc.)
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        if re.match(r'^(flowchart|graph)\s+(TD|LR|RL|BT|TB)?', stripped, re.IGNORECASE):
            continue
        cleaned_lines.append(stripped)

    # Process subgraph blocks first to get membership
    subgraph_stack: list = []       # stack of MermaidSubgraph
    current_subgraph_members_stack: list = []
    active_subgraphs: list = []

    # Two-pass: first pass collect subgraphs, second pass collect nodes/edges
    # We'll do a single pass with a stack

    i = 0
    while i < len(cleaned_lines):
        line = cleaned_lines[i]
        i += 1

        if not line or line.startswith('%%'):
            continue

        # --- subgraph start ---
        sg_match = re.match(r'^subgraph\s+(.*?)$', line, re.IGNORECASE)
        if sg_match:
            sg_spec = sg_match.group(1).strip()
            # subgraph id["label"]  or  subgraph id  or  subgraph "label"
            sg_id, sg_label = _parse_subgraph_spec(sg_spec)
            sg = MermaidSubgraph(id=sg_id, label=sg_label, members=[])
            subgraph_stack.append(sg)
            continue

        # --- subgraph end ---
        if re.match(r'^end\s*$', line, re.IGNORECASE):
            if subgraph_stack:
                finished_sg = subgraph_stack.pop()
                graph.subgraphs.append(finished_sg)
                # If nested, add this subgraph id to parent's members
                if subgraph_stack:
                    subgraph_stack[-1].members.append(finished_sg.id)
            continue

        # --- direction line inside subgraph ---
        if re.match(r'^direction\s+(TD|LR|RL|BT|TB)', line, re.IGNORECASE):
            continue

        # --- style / classDef / class / linkStyle / click lines ---
        if re.match(r'^(style|classDef|class|linkStyle|click)\s+', line, re.IGNORECASE):
            continue

        # --- Try to parse as edge line ---
        edge = _try_parse_edge(line, graph)
        if edge is not None:
            graph.edges.append(edge)
            # Register src/dst node ids if not yet known (bare id, no shape info)
            for nid in [edge.src, edge.dst]:
                if nid not in graph.nodes:
                    graph.nodes[nid] = MermaidNode(id=nid, label=nid, shape='rectangle')
            # Track subgraph membership for src/dst
            if subgraph_stack:
                for nid in [edge.src, edge.dst]:
                    if nid not in subgraph_stack[-1].members:
                        subgraph_stack[-1].members.append(nid)
            continue

        # --- Try to parse as node declaration ---
        node_info = _try_parse_node(line)
        if node_info:
            nid, label, shape = node_info
            graph.nodes[nid] = MermaidNode(id=nid, label=label, shape=shape)
            if subgraph_stack:
                if nid not in subgraph_stack[-1].members:
                    subgraph_stack[-1].members.append(nid)

    return graph


def _parse_subgraph_spec(spec: str):
    """Parse  id["label"]  or  id[label]  or just id."""
    # Try id["label"] or id[label]
    m = re.match(r'^([A-Za-z0-9_\-]+)\s*\["?([^"\]]*)"?\]$', spec)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    # Try just id
    m = re.match(r'^([A-Za-z0-9_\-]+)\s*$', spec)
    if m:
        return m.group(1).strip(), m.group(1).strip()
    # Quoted label only
    m = re.match(r'^"([^"]*)"$', spec)
    if m:
        label = m.group(1).strip()
        return label, label
    # Fallback: use entire spec as both id and label
    safe_id = re.sub(r'\W+', '_', spec)
    return safe_id, spec


def _try_parse_node(line: str):
    """Try to parse a standalone node declaration. Returns (id, label, shape) or None."""
    result = _parse_node_declaration(line)
    return result


def _try_parse_edge(line: str, graph: MermaidGraph):
    """
    Try to parse line as an edge statement.
    Returns MermaidEdge or None.
    Handles:
      A --> B
      A -->|label| B
      A -- label --> B
      A[label] --> B[label]
      A & B --> C & D
    """
    # Skip lines that are clearly not edges
    if '--' not in line and '==' not in line and '~~' not in line and '-.' not in line:
        return None

    # Normalize: remove node shape declarations to extract bare ids
    def extract_id(token: str) -> str:
        token = token.strip().strip('"').strip("'")
        # Strip shape brackets
        for pat, _ in _NODE_SHAPES_COMPILED:
            m = pat.match(token)
            if m:
                # Also register the node
                nid = m.group(1).strip()
                label = m.group(2).strip().strip('"').strip("'")
                if nid not in graph.nodes:
                    graph.nodes[nid] = MermaidNode(id=nid, label=label, shape='rectangle')
                # update shape
                graph.nodes[nid] = MermaidNode(id=nid, label=label, shape=_)
                return nid
        return token

    # Split on arrow patterns  (handle |label| either before or after arrow)
    # Pattern: src_part  ARROW  (|label|)?  dst_part
    # or:      src_part  ARROW|label|  dst_part
    
    # Robust split
    arrow_pattern = re.compile(
        r'(--+>?|==+>?|~~+>?|-\.->?|\.+->?|--+o\b|--+x\b|<--+|<==+)'
    )
    
    parts = arrow_pattern.split(line, maxsplit=1)
    if len(parts) < 3:
        return None
    
    src_part = parts[0].strip()
    arrow = parts[1].strip()
    rest = parts[2].strip()

    # Extract optional |label| from rest
    edge_label = None
    label_match = re.match(r'^\|([^|]*)\|\s*(.*)', rest)
    if label_match:
        edge_label = label_match.group(1).strip()
        dst_part = label_match.group(2).strip()
    else:
        # Label might be embedded in arrow: -- text -->
        # Actually check src_part for trailing text after --
        inline_label_match = re.match(r'^(.*?)\s*--\s*(.+?)\s*$', src_part)
        dst_part = rest

    # Also check for label in arrow like  A -- label --> B
    # src_part may contain "A -- label" and arrow is "-->"
    # Rework: split on  --...-->  pattern that includes label
    complex_match = re.match(
        r'^(.+?)\s*--\s*([^-]+?)\s*-->\s*(.+)$', line
    )
    if complex_match and edge_label is None:
        src_part = complex_match.group(1).strip()
        edge_label = complex_match.group(2).strip()
        dst_part = complex_match.group(3).strip()

    # Handle & for multi-source/dest (simplify: just take first)
    src_ids = [s.strip() for s in src_part.split('&')]
    dst_ids = [s.strip() for s in dst_part.split('&')]

    # Extract bare ids (strip shape syntax, register nodes)
    src_ids = [extract_id(s) for s in src_ids if s]
    dst_ids = [extract_id(d) for d in dst_ids if d]

    if not src_ids or not dst_ids:
        return None

    # For simplicity return first edge; caller can handle multi if needed
    # For & cases we'd ideally return multiple edges; we'll return the first
    src_id = src_ids[0]
    dst_id = dst_ids[0]

    if not src_id or not dst_id or src_id == dst_id:
        return None

    edge_label = edge_label.strip() if edge_label else None
    if edge_label == '':
        edge_label = None

    return MermaidEdge(src=src_id, dst=dst_id, label=edge_label, arrow_type=arrow)


# ---------------------------------------------------------------------------
# Triplet extraction (matches paper's evaluation format)
# ---------------------------------------------------------------------------

def extract_triplets(graph: MermaidGraph):
    """
    Extract evaluation triplets from a parsed graph:
      - (A, label, B)         for labeled edges
      - (A, connectedTo, B)   for unlabeled edges
      - (A, partOf, SG)       for subgraph membership
    Returns list of (head, relation, tail) tuples (all strings).
    """
    triplets = []

    # Edge triplets
    for edge in graph.edges:
        src_label = graph.nodes[edge.src].label if edge.src in graph.nodes else edge.src
        dst_label = graph.nodes[edge.dst].label if edge.dst in graph.nodes else edge.dst
        rel = edge.label if edge.label else 'connectedTo'
        triplets.append((src_label, rel, dst_label))

    # Subgraph partOf triplets
    for sg in graph.subgraphs:
        for member_id in sg.members:
            if member_id in graph.nodes:
                member_label = graph.nodes[member_id].label
            else:
                member_label = member_id
            triplets.append((member_label, 'partOf', sg.label))

    return triplets