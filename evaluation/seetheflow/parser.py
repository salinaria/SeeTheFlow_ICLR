"""
Mermaid diagram parser.
Extracts nodes, shapes, edges, and subgraphs from Mermaid flowchart syntax.
"""
import re
from typing import Dict, Set, Tuple
from utils import normalize_text


# ---------------------------------------------------------------------------
# Compiled regexes
# ---------------------------------------------------------------------------

# Handles multiple arrow forms AND chaining traversal:
#   n1 --> n2               plain arrow
#   n1 -- Yes --> n2        dash-label
#   n1 == Yes ==> n2        thick arrow
#   n1 -. Yes .-> n2        dotted arrow
#   n1 --> |Yes| n2         pipe-label
#
# NOTE: applied to a bracket-stripped copy of each line (see _strip_shape_brackets),
# so src/dst are always bare \w+ identifiers.
EDGE_RE = re.compile(
    r'(\w+)'                             # group 1: src node ID
    r'\s*'
    r'(?:'
    r'--\s*([^|>\-][^>]*?)\s*-->|'       # group 2: dash-label
    r'==\s*([^|>\=][^>]*?)\s*==>|'       # group 3: thick-label
    r'-\.\s*([^|>\-][^>]*?)\s*-\.->|'    # group 4: dotted-label
    r'-->|==>|-\.->|---'                 # plain arrows
    r')'
    r'\s*(?:\|([^|]*)\|)?'               # group 5: pipe-label
    r'\s*(\w+)'                          # group 6: dst node ID
)

# Match standalone node definitions. Quoted variants come BEFORE bare variants
# so that lazy quantifiers cannot swallow nested brackets inside quoted labels.
NODE_DEF_RE = re.compile(
    r'^(\w+)\s*(?:'
    r'\[\("([^"]*)"\)\]|'   # cylinder    – quoted  e.g. A[("label")]
    r'\[\(([^)]*)\)\]|'     # cylinder    – bare    e.g. A[(label)]
    r'\(\["([^"]*)"\]\)|'   # terminal    – quoted  e.g. A(["label"])
    r'\(\[([^\]]*)\]\)|'    # terminal    – bare    e.g. A([label])
    r'\[/([^/]*)/\]|'       # parallelogram         e.g. A[/label/]
    r'\["([^"]*)"\]|'       # rectangle   – quoted  e.g. A["label"]
    r'\[([^\]]*)\]|'        # rectangle   – bare    e.g. A[label]
    r'\("([^"]*)"\)|'       # oval        – quoted  e.g. A("label")
    r'\(([^)]*)\)|'         # oval        – bare    e.g. A(label)
    r'\{"([^"]*)"\}|'       # diamond     – quoted  e.g. A{"label"}
    r'\{([^}]*)\}'          # diamond     – bare    e.g. A{label}
    r')'
)

# (group index relative to groups()[1:], shape name) for NODE_DEF_RE
_NODE_DEF_SHAPES = [
    (0,  'cylinder'),     # [("…")]
    (1,  'cylinder'),     # [(…)]
    (2,  'terminal'),     # (["…"])
    (3,  'terminal'),     # ([…])
    (4,  'parallelogram'),
    (5,  'rectangle'),    # ["…"]
    (6,  'rectangle'),    # […]
    (7,  'oval'),         # ("…")
    (8,  'oval'),         # (…)
    (9,  'diamond'),      # {"…"}
    (10, 'diamond'),      # {…}
]

# Match inline node definitions embedded in edge lines (label/shape harvest only).
inline_node_re = re.compile(
    r'(\w+)(?:'
    r'\[\("([^"]*)"\)\]|'   # cylinder  – quoted
    r'\[\(([^)]*)\)\]|'     # cylinder  – bare
    r'\(\["([^"]*)"\]\)|'   # terminal  – quoted
    r'\(\[([^\]]*)\]\)|'    # terminal  – bare
    r'\[/([^/]*)/\]|'       # parallelogram
    r'\["([^"]*)"\]|'       # rectangle – quoted
    r'\[([^\]]*)\]|'        # rectangle – bare
    r'\("([^"]*)"\)|'       # oval      – quoted
    r'\(([^)]*)\)|'         # oval      – bare
    r'\{"([^"]*)"\}|'       # diamond   – quoted
    r'\{([^}]*)\}'          # diamond   – bare
    r')'
)

# Strips shape brackets from node IDs so EDGE_RE always sees bare identifiers.
_STRIP_BRACKETS_RE = re.compile(
    r'(\w+)'
    r'(?:'
    r'\[\([^\)]*\)\]|'   # [(…)]  cylinder
    r'\(\[[^\]]*\]\)|'   # ([…])  terminal
    r'\[[^\]]*\]|'       # […]    rectangle / parallelogram
    r'\([^\)]*\)|'       # (…)    oval
    r'\{[^\}]*\}'        # {…}    diamond
    r')'
)

# Mermaid directive keywords — lines starting with these are not node/edge defs.
_SKIP_KEYWORDS = frozenset({
    'subgraph', 'end', 'style', 'classDef', 'class',
    'click', 'linkStyle', 'direction', 'title',
})

# subgraph opening line:  subgraph ID  or  subgraph ID [Label]
_SUBGRAPH_START_RE = re.compile(r'^subgraph\s+(\w+)(?:\s*\[([^\]]*)\])?')

# Bare identifier (used for subgraph member extraction)
_WORD_RE = re.compile(r'\b([A-Za-z_]\w*)\b')


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _strip_shape_brackets(line: str) -> str:
    """Return *line* with 'ID[…]' / 'ID(…)' / 'ID{…}' reduced to 'ID'."""
    return _STRIP_BRACKETS_RE.sub(r'\1', line)


def _shape_from_prefix(prefix: str) -> str:
    """Infer shape name from the opening bracket sequence of a node token."""
    if prefix.startswith('[('): return 'cylinder'
    if prefix.startswith('(['): return 'terminal'
    if prefix.startswith('[/'): return 'parallelogram'
    if prefix.startswith('['):  return 'rectangle'
    if prefix.startswith('('): return 'oval'
    if prefix.startswith('{'): return 'diamond'
    return 'unknown'


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_nodes_and_edges(
    mermaid: str,
) -> Tuple[Dict[str, str], Set[Tuple[str, str, str]], Dict[str, str]]:
    """
    Parse a Mermaid diagram and extract nodes, edges, and shapes.

    Returns
    -------
    nodes  : {node_id: normalized_label}
    edges  : {(src_id, dst_id, normalized_label)}
    shapes : {node_id: shape_name}
    """
    nodes:  Dict[str, str] = {}
    edges:  Set[Tuple[str, str, str]] = set()
    shapes: Dict[str, str] = {}

    for raw_line in mermaid.splitlines():
        line = raw_line.strip()

        # Skip blank lines, comments, and diagram-level directives.
        if not line:
            continue
        first_word = line.split()[0].rstrip(':')
        if (first_word in _SKIP_KEYWORDS
                or line.startswith('%%')
                or line.startswith('flowchart')
                or line.startswith('graph')):
            continue

        # 1. Standalone node definition  e.g.  A["label"]  B{choice}  C([stadium])
        nd_match = NODE_DEF_RE.match(line)
        if nd_match:
            node_id    = nd_match.group(1)
            raw_groups = nd_match.groups()[1:]
            shape_type = 'unknown'
            label      = ''
            for idx, stype in _NODE_DEF_SHAPES:
                if idx < len(raw_groups) and raw_groups[idx] is not None:
                    shape_type, label = stype, raw_groups[idx]
                    break
            nodes[node_id]  = normalize_text(label)
            shapes[node_id] = shape_type

        # 2. Inline node definitions embedded in edge lines (label/shape harvest)
        for match in inline_node_re.finditer(line):
            node_id    = match.group(1)
            suffix     = match.group(0)[len(node_id):]
            shape_type = _shape_from_prefix(suffix)
            label      = next((g for g in match.groups()[1:] if g is not None), '')
            if node_id not in nodes or not nodes[node_id]:
                nodes[node_id]  = normalize_text(label)
                shapes[node_id] = shape_type

        # 3. Edge parsing — strip brackets first so EDGE_RE sees bare IDs
        line_for_edges = _strip_shape_brackets(line)
        line_rem       = line_for_edges

        while True:
            edge_match = EDGE_RE.search(line_rem)
            if not edge_match:
                break

            src = edge_match.group(1)
            dst = edge_match.group(6)
            raw_label  = (edge_match.group(5) or edge_match.group(2)
                          or edge_match.group(3) or edge_match.group(4) or '')
            edge_label = normalize_text(raw_label)

            edges.add((src, dst, edge_label))

            if src not in nodes:
                nodes[src]  = ''
                shapes[src] = 'unknown'
            if dst not in nodes:
                nodes[dst]  = ''
                shapes[dst] = 'unknown'

            # Advance past src to support chained arrows: A --> B --> C
            line_rem = line_rem[edge_match.start(6):]

    return nodes, edges, shapes


def parse_subgraphs(
    mermaid: str,
    known_nodes: Set[str],
) -> Dict[str, Dict]:
    """
    Parse subgraph declarations from a Mermaid diagram.

    Only node IDs present in *known_nodes* are recorded as members, which
    filters out edge-label words (Yes / No / …) that appear on the same lines.

    Returns
    -------
    {sg_id: {'label': normalized_str, 'members': set_of_node_ids}}

    Nested subgraphs: inner nodes are attributed to the *innermost* open scope.
    The outer subgraph's members set does NOT include inner-scope nodes, keeping
    membership granular and matching the visual semantics of Mermaid nesting.
    """
    subgraphs: Dict[str, Dict] = {}
    stack: list = []   # stack of currently-open subgraph IDs

    for raw_line in mermaid.splitlines():
        line = raw_line.strip()
        if not line or line.startswith('%%'):
            continue
        if line.startswith('flowchart') or line.startswith('graph'):
            continue

        m = _SUBGRAPH_START_RE.match(line)
        if m:
            sg_id    = m.group(1)
            sg_label = normalize_text(m.group(2) or sg_id)
            stack.append(sg_id)
            subgraphs[sg_id] = {'label': sg_label, 'members': set()}
            continue

        if line == 'end' or line.startswith('end '):
            if stack:
                stack.pop()
            continue

        # Harvest node IDs for the innermost open subgraph
        if stack:
            current_sg = stack[-1]
            stripped   = _strip_shape_brackets(line)
            for word in _WORD_RE.findall(stripped):
                if word in known_nodes:
                    subgraphs[current_sg]['members'].add(word)

    return subgraphs