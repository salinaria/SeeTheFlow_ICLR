# Evaluation metrics

Scores compare a predicted Mermaid graph with a ground-truth Mermaid graph. The implementation used for the paper’s primary metric is `seetheflow/` (`parser.py`, `matcher.py`, `evaluator.py`, `metrics.py`). `score.py` is the command-line entry point. `flowgen/` is the companion scorer kept for the same diagram-level fields; use `score.py` when reporting CW-F1.

No predicted graphs are shipped here. Point `--pred-dir` at Mermaid files you generate.

## Alignment

Nodes are matched before edges are scored.

1. Parse node ids, labels, shapes, and directed edges from both Mermaid strings.
2. Build a bipartite graph between ground-truth and predicted nodes. Edge weight is fuzzy label similarity.
3. Run the Hungarian algorithm. A pair is kept when similarity is at least **0.70**. The result is a one-to-one map \(M\).
4. A mapped node is a **label error** when similarity is below **0.90**, and a **shape error** when the flowchart shape differs.
5. Edges are compared after ground-truth endpoints are rewritten with \(M\).

Unmatched ground-truth nodes are missing nodes. Unmatched predicted nodes are extra nodes.

## Node coverage

\[
\mathrm{NC} = \frac{|M|}{|\mathcal{V}_{\mathrm{gt}}|}
\]

If the ground truth has no nodes, coverage is 1. Reported `node_coverage` is the mean of per-diagram NC.

## Edge F1

Structural edge F1 ignores edge labels. An edge is correct when both endpoints match under \(M\), regardless of the arrow label.

\[
\mathrm{P} = \frac{|\mathcal{E}_{\mathrm{match}}|}{|\mathcal{E}_{\mathrm{pred}}|}
\qquad
\mathrm{R} = \frac{|\mathcal{E}_{\mathrm{match}}|}{|\mathcal{E}_{\mathrm{gt}}|}
\qquad
\mathrm{Edge\text{-}F1} = \frac{2\mathrm{P}\mathrm{R}}{\mathrm{P}+\mathrm{R}}
\]

Empty predicted or ground-truth edge sets yield precision or recall 0, and F1 0 unless both are empty. `edge_f1` in `score.py` is the micro-average: matches, predictions, and ground-truth edges are summed across diagrams, then one F1 is computed. The per-diagram value is `f1_struct` in the optional CSV.

**Strict F1** (`strict_f1`) uses the same formulas but counts an edge only when the structure and the edge label both match.

## Coverage-weighted F1 (primary)

Edge precision and recall are scaled by node coverage, then combined:

\[
\mathrm{P}_{\mathrm{cw}} = \mathrm{P} \times \mathrm{NC}
\qquad
\mathrm{R}_{\mathrm{cw}} = \mathrm{R} \times \mathrm{NC}
\]

\[
\mathrm{CW\text{-}F1} = \frac{2 \cdot \mathrm{P}_{\mathrm{cw}} \cdot \mathrm{R}_{\mathrm{cw}}}{\mathrm{P}_{\mathrm{cw}} + \mathrm{R}_{\mathrm{cw}}}
\]

\(\mathrm{P}_{\mathrm{cw}} = 0\) when the prediction has no edges. This expression equals \(\mathrm{NC} \times \mathrm{Edge\text{-}F1}\) for a single diagram. The reported `cw_f1` is the **unweighted mean of per-diagram CW-F1**, not a single F1 computed from pooled counts.

CW-F1 penalizes missing nodes and wrong connections. It does not score shape accuracy or subgraph membership. Those are separate fields.

## Graph edit distance

Normalised GED is in \([0, 1]\), lower is better. After applying \(M\), it counts the symmetric difference of node ids plus the symmetric difference of directed endpoint pairs, divided by the sum of ground-truth and predicted node and edge counts. `similarity` is \(1 - \mathrm{GED}\).

## Subgraphs

Used when the ground truth contains `subgraph` blocks.

- **Subgraph precision / recall / F1** treat a subgraph as detected when its title matches a predicted subgraph at similarity at least 0.5.
- **Member F1** is the F1 of the node-id sets inside each matched subgraph pair, averaged over matched pairs.

Diagrams with no ground-truth subgraph are omitted from the subgraph averages. `score.py` prints subgraph scores only when at least one ground-truth diagram has a subgraph.

## Error counts

The optional CSV also records, per diagram:

- `missing_nodes`, `extra_nodes`, `node_label_errors`, `shape_errors`
- `missing_connections`, `extra_connections`, `edge_label_errors`

## How to run

From the repository root:

```bash
python3 evaluation/score.py \
  --gt-dir dataset/SeeTheFlow/Mermaid/hard_no_sub \
  --pred-dir /path/to/your/mermaid
```

Optional outputs, written only where you ask:

```bash
python3 evaluation/score.py \
  --gt-dir dataset/SeeTheFlow/Mermaid/hard_no_sub \
  --pred-dir /path/to/your/mermaid \
  --csv /path/to/per_diagram.csv \
  --diffs /path/to/mismatches.txt
```

Stdout fields:

| Field | Meaning |
| --- | --- |
| `diagrams` | Predictions that found a same-stem ground-truth file |
| `node_coverage` | Mean NC |
| `edge_f1` | Micro-averaged structural edge F1 |
| `cw_f1` | Mean per-diagram CW-F1 (primary) |
| `ged` | Mean normalised graph edit distance |
| `similarity` | Mean \(1 - \mathrm{GED}\) |
| `strict_f1` | Micro-averaged edge F1 with labels |
| `subgraph_f1` | Mean subgraph detection F1, if any ground truth has subgraphs |
| `subgraph_member_f1` | Mean member-set F1 for matched subgraphs |

`--fuzzy-threshold` (default `0.90`) is the label-correct cutoff. The assignment threshold stays 0.70 inside the matcher.
