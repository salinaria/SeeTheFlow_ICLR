"""
Evaluation metrics for Mermaid diagrams.
"""
from typing import Dict, List, Set, Tuple


# ---------------------------------------------------------------------------
# Standalone calculators
# ---------------------------------------------------------------------------

def calculate_ged(
    gt_edges: Set[Tuple[str, str, str]],
    pred_edges: Set[Tuple[str, str, str]],
    node_mapping: Dict[str, str] | None = None,
) -> float:
    """
    Compute a normalised Graph Edit Distance (GED) in [0, 1].

    node_mapping maps GT node IDs → PRED node IDs so that GT edges are
    expressed in the same ID space as pred_edges before comparison.

    Normalisation uses (gt_size + pred_size) rather than max(gt_size, pred_size)
    to guarantee the result stays in [0, 1] even when graphs are completely
    disjoint, avoiding the clipping artefact that previously made similarity
    collapse to 0 for bad predictions.
    """
    gt_nodes, pred_nodes = set(), set()
    for src, dst, _ in gt_edges:
        gt_nodes.add(src); gt_nodes.add(dst)
    for src, dst, _ in pred_edges:
        pred_nodes.add(src); pred_nodes.add(dst)

    if node_mapping is None:
        node_mapping = {n: n for n in gt_nodes}

    def remap(label: str) -> str:
        return node_mapping.get(label, label)

    remapped_gt_edge_keys = {(remap(src), remap(dst)) for src, dst, _ in gt_edges}
    pred_edge_keys        = {(src, dst)               for src, dst, _ in pred_edges}

    remapped_gt_nodes = {remap(n) for n in gt_nodes}
    node_ops = len(remapped_gt_nodes ^ pred_nodes)
    edge_ops = len(remapped_gt_edge_keys ^ pred_edge_keys)
    ged      = node_ops + edge_ops

    total_size = (len(remapped_gt_nodes) + len(remapped_gt_edge_keys)
                  + len(pred_nodes) + len(pred_edge_keys))
    return ged / total_size if total_size > 0 else 0.0


def calculate_precision_recall_f1(
    correct: int,
    predicted_total: int,
    ground_truth_total: int,
) -> Tuple[float, float, float]:
    precision = correct / predicted_total    if predicted_total    > 0 else 0.0
    recall    = correct / ground_truth_total if ground_truth_total > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall > 0 else 0.0)
    return precision, recall, f1


# ---------------------------------------------------------------------------
# Per-diagram metrics
# ---------------------------------------------------------------------------

class EvaluationMetrics:
    def __init__(self):
        # Node errors
        self.missing_nodes      = 0
        self.extra_nodes        = 0
        self.node_label_errors  = 0
        self.shape_errors       = 0

        # Edge errors
        self.exact_edge_matches  = 0
        self.structure_correct   = 0
        self.edge_label_errors   = 0
        self.missing_connections = 0
        self.extra_connections   = 0

        # Counts
        self.pred_edges_count  = 0
        self.gt_edges_count    = 0
        self.gt_nodes_count    = 0
        self.pred_nodes_count  = 0
        self.mapped_nodes_count = 0

        # Graph-level similarity
        self.ged        = 0.0
        self.similarity = 0.0

        # Subgraph metrics
        self.gt_subgraph_count   = 0   # number of subgraphs in GT
        self.pred_subgraph_count = 0   # number of subgraphs in pred
        self.missing_subgraphs   = 0   # GT subgraphs with no match in pred
        self.extra_subgraphs     = 0   # pred subgraphs with no match in GT
        self.subgraph_label_errors = 0 # matched but label similarity < threshold
        # Member F1 values for each matched subgraph pair (used for averaging)
        self._subgraph_member_f1s: List[float] = []

    # ------------------------------------------------------------------ #
    # Derived properties — nodes / edges                                  #
    # ------------------------------------------------------------------ #

    @property
    def total_errors(self) -> int:
        return (self.missing_nodes + self.extra_nodes + self.node_label_errors
                + self.shape_errors + self.edge_label_errors
                + self.missing_connections + self.extra_connections)

    @property
    def node_coverage(self) -> float:
        if self.gt_nodes_count == 0:
            return 1.0
        return self.mapped_nodes_count / self.gt_nodes_count

    @property
    def coverage_weighted_edge_recall(self) -> float:
        if self.gt_edges_count == 0:
            return 1.0
        return (self.structure_correct / self.gt_edges_count) * self.node_coverage

    @property
    def coverage_weighted_edge_precision(self) -> float:
        if self.pred_edges_count == 0:
            return 0.0
        return (self.structure_correct / self.pred_edges_count) * self.node_coverage

    @property
    def coverage_weighted_f1(self) -> float:
        p = self.coverage_weighted_edge_precision
        r = self.coverage_weighted_edge_recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    @property
    def f1_connections(self) -> float:
        """f1_struct × node_coverage — penalises missing nodes AND bad edges."""
        _, _, f1_struct = self.calculate_structure_metrics()
        return f1_struct * self.node_coverage

    # ------------------------------------------------------------------ #
    # Derived properties — subgraphs                                      #
    # ------------------------------------------------------------------ #

    @property
    def has_subgraphs(self) -> bool:
        """True when the GT diagram contains at least one subgraph."""
        return self.gt_subgraph_count > 0

    @property
    def subgraph_member_f1(self) -> float:
        """
        Average member-set F1 across all matched subgraph pairs.
        Returns 1.0 when there are no subgraphs in either diagram (vacuously correct).
        Returns 0.0 when GT has subgraphs but none were matched.
        """
        if not self._subgraph_member_f1s:
            return 1.0 if self.gt_subgraph_count == 0 else 0.0
        return sum(self._subgraph_member_f1s) / len(self._subgraph_member_f1s)

    @property
    def subgraph_precision(self) -> float:
        """Fraction of pred subgraphs that were matched to a GT subgraph."""
        if self.pred_subgraph_count == 0:
            return 1.0 if self.gt_subgraph_count == 0 else 0.0
        matched = self.pred_subgraph_count - self.extra_subgraphs
        return matched / self.pred_subgraph_count

    @property
    def subgraph_recall(self) -> float:
        """Fraction of GT subgraphs that were matched to a pred subgraph."""
        if self.gt_subgraph_count == 0:
            return 1.0
        matched = self.gt_subgraph_count - self.missing_subgraphs
        return matched / self.gt_subgraph_count

    @property
    def subgraph_f1(self) -> float:
        """Harmonic mean of subgraph_precision and subgraph_recall."""
        p, r = self.subgraph_precision, self.subgraph_recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    # ------------------------------------------------------------------ #
    # Metric calculators                                                   #
    # ------------------------------------------------------------------ #

    def calculate_strict_metrics(self) -> Tuple[float, float, float]:
        return calculate_precision_recall_f1(
            self.exact_edge_matches, self.pred_edges_count, self.gt_edges_count
        )

    def calculate_structure_metrics(self) -> Tuple[float, float, float]:
        return calculate_precision_recall_f1(
            self.structure_correct, self.pred_edges_count, self.gt_edges_count
        )

    # ------------------------------------------------------------------ #
    # Serialisation                                                        #
    # ------------------------------------------------------------------ #

    def to_dict(self) -> dict:
        precision, recall, f1 = self.calculate_strict_metrics()
        precision_struct, recall_struct, f1_struct = self.calculate_structure_metrics()

        return {
            # Node
            'missing_nodes':      self.missing_nodes,
            'extra_nodes':        self.extra_nodes,
            'node_label_errors':  self.node_label_errors,
            'shape_errors':       self.shape_errors,
            'node_coverage':      round(self.node_coverage, 3),
            # Edge
            'edge_label_errors':  self.edge_label_errors,
            'missing_connections': self.missing_connections,
            'extra_connections':  self.extra_connections,
            'total_errors':       self.total_errors,
            # Strict / structural metrics
            'precision':          round(precision, 4),
            'recall':             round(recall, 4),
            'f1':                 round(f1, 4),
            'precision_struct':   round(precision_struct, 4),
            'recall_struct':      round(recall_struct, 4),
            'f1_struct':          round(f1_struct, 4),
            # Coverage-weighted
            'cw_edge_precision':  round(self.coverage_weighted_edge_precision, 4),
            'cw_edge_recall':     round(self.coverage_weighted_edge_recall, 4),
            'cw_f1':              round(self.coverage_weighted_f1, 4),
            'f1_connections':     round(self.f1_connections, 4),
            # Graph similarity
            'ged':                round(self.ged, 4),
            'similarity':         round(self.similarity, 4),
            # Subgraph
            'gt_subgraph_count':      self.gt_subgraph_count,
            'pred_subgraph_count':    self.pred_subgraph_count,
            'missing_subgraphs':      self.missing_subgraphs,
            'extra_subgraphs':        self.extra_subgraphs,
            'subgraph_label_errors':  self.subgraph_label_errors,
            'subgraph_precision':     round(self.subgraph_precision, 4),
            'subgraph_recall':        round(self.subgraph_recall, 4),
            'subgraph_f1':            round(self.subgraph_f1, 4),
            'subgraph_member_f1':     round(self.subgraph_member_f1, 4),
        }

    def to_csv_row(self, diagram_name: str) -> list:
        m = self.to_dict()
        return [
            diagram_name,
            m['missing_nodes'], m['extra_nodes'], m['node_label_errors'], m['shape_errors'],
            m['node_coverage'], m['edge_label_errors'], m['missing_connections'],
            m['extra_connections'], m['total_errors'],
            m['precision'], m['recall'], m['f1'],
            m['precision_struct'], m['recall_struct'], m['f1_struct'],
            m['cw_edge_precision'], m['cw_edge_recall'], m['cw_f1'],
            m['f1_connections'], m['ged'], m['similarity'],
            m['gt_subgraph_count'], m['pred_subgraph_count'],
            m['missing_subgraphs'], m['extra_subgraphs'], m['subgraph_label_errors'],
            m['subgraph_precision'], m['subgraph_recall'], m['subgraph_f1'],
            m['subgraph_member_f1'],
        ]


# ---------------------------------------------------------------------------
# Aggregated metrics across diagrams
# ---------------------------------------------------------------------------

class AggregatedMetrics:
    def __init__(self):
        self.metrics_list:            List[EvaluationMetrics] = []
        self.total_exact_matches:     int = 0
        self.total_structure_correct: int = 0
        self.total_pred_edges:        int = 0
        self.total_gt_edges:          int = 0

    def add(self, metrics: EvaluationMetrics):
        self.metrics_list.append(metrics)
        self.total_exact_matches     += metrics.exact_edge_matches
        self.total_structure_correct += metrics.structure_correct
        self.total_pred_edges        += metrics.pred_edges_count
        self.total_gt_edges          += metrics.gt_edges_count

    def get_summary(self) -> dict:
        if not self.metrics_list:
            return {}
        n = len(self.metrics_list)
        total = EvaluationMetrics()

        for m in self.metrics_list:
            total.missing_nodes         += m.missing_nodes
            total.extra_nodes           += m.extra_nodes
            total.node_label_errors     += m.node_label_errors
            total.shape_errors          += m.shape_errors
            total.edge_label_errors     += m.edge_label_errors
            total.missing_connections   += m.missing_connections
            total.extra_connections     += m.extra_connections
            total.missing_subgraphs     += m.missing_subgraphs
            total.extra_subgraphs       += m.extra_subgraphs
            total.subgraph_label_errors += m.subgraph_label_errors
            total.gt_subgraph_count     += m.gt_subgraph_count
            total.pred_subgraph_count   += m.pred_subgraph_count

        # Averages
        avg_coverage       = sum(m.node_coverage                   for m in self.metrics_list) / n
        avg_cw_prec        = sum(m.coverage_weighted_edge_precision for m in self.metrics_list) / n
        avg_cw_recall      = sum(m.coverage_weighted_edge_recall    for m in self.metrics_list) / n
        avg_cw_f1          = sum(m.coverage_weighted_f1             for m in self.metrics_list) / n
        avg_f1_connections = sum(m.f1_connections                   for m in self.metrics_list) / n
        avg_ged            = sum(m.ged                              for m in self.metrics_list) / n
        avg_similarity     = sum(m.similarity                       for m in self.metrics_list) / n

        # Subgraph averages — only over diagrams that HAVE subgraphs in GT
        sg_diagrams = [m for m in self.metrics_list if m.has_subgraphs]
        n_sg = len(sg_diagrams)
        avg_sg_precision  = (sum(m.subgraph_precision  for m in sg_diagrams) / n_sg) if n_sg else None
        avg_sg_recall     = (sum(m.subgraph_recall     for m in sg_diagrams) / n_sg) if n_sg else None
        avg_sg_f1         = (sum(m.subgraph_f1         for m in sg_diagrams) / n_sg) if n_sg else None
        avg_sg_member_f1  = (sum(m.subgraph_member_f1  for m in sg_diagrams) / n_sg) if n_sg else None

        precision, recall, f1 = calculate_precision_recall_f1(
            self.total_exact_matches, self.total_pred_edges, self.total_gt_edges
        )
        precision_struct, recall_struct, f1_struct = calculate_precision_recall_f1(
            self.total_structure_correct, self.total_pred_edges, self.total_gt_edges
        )

        return {
            'count':               n,
            # Node
            'missing_nodes':       total.missing_nodes,
            'extra_nodes':         total.extra_nodes,
            'node_label_errors':   total.node_label_errors,
            'shape_errors':        total.shape_errors,
            'avg_node_coverage':   round(avg_coverage, 3),
            # Edge
            'edge_label_errors':   total.edge_label_errors,
            'missing_connections': total.missing_connections,
            'extra_connections':   total.extra_connections,
            'total_errors':        total.total_errors,
            # Strict / structural
            'precision':           round(precision, 4),
            'recall':              round(recall, 4),
            'f1':                  round(f1, 4),
            'precision_struct':    round(precision_struct, 4),
            'recall_struct':       round(recall_struct, 4),
            'f1_struct':           round(f1_struct, 4),
            # Coverage-weighted
            'avg_cw_edge_precision': round(avg_cw_prec, 4),
            'avg_cw_edge_recall':  round(avg_cw_recall, 4),
            'avg_cw_f1':           round(avg_cw_f1, 4),
            'avg_f1_connections':  round(avg_f1_connections, 4),
            # Similarity
            'avg_ged':             round(avg_ged, 4),
            'avg_similarity':      round(avg_similarity, 4),
            # Subgraph totals
            'total_gt_subgraphs':      total.gt_subgraph_count,
            'total_pred_subgraphs':    total.pred_subgraph_count,
            'missing_subgraphs':       total.missing_subgraphs,
            'extra_subgraphs':         total.extra_subgraphs,
            'subgraph_label_errors':   total.subgraph_label_errors,
            'diagrams_with_subgraphs': n_sg,
            # Subgraph averages (None when no GT subgraphs exist)
            'avg_subgraph_precision': round(avg_sg_precision, 4) if avg_sg_precision is not None else None,
            'avg_subgraph_recall':    round(avg_sg_recall,    4) if avg_sg_recall    is not None else None,
            'avg_subgraph_f1':        round(avg_sg_f1,        4) if avg_sg_f1        is not None else None,
            'avg_subgraph_member_f1': round(avg_sg_member_f1, 4) if avg_sg_member_f1 is not None else None,
        }

    def to_csv_row(self) -> list | None:
        s = self.get_summary()
        if not s:
            return None
        _fmt = lambda v: round(v, 4) if v is not None else 'N/A'
        return [
            'TOTAL',
            s['missing_nodes'], s['extra_nodes'], s['node_label_errors'], s['shape_errors'],
            s['avg_node_coverage'], s['edge_label_errors'], s['missing_connections'],
            s['extra_connections'], s['total_errors'],
            s['precision'], s['recall'], s['f1'],
            s['precision_struct'], s['recall_struct'], s['f1_struct'],
            s['avg_cw_edge_precision'], s['avg_cw_edge_recall'], s['avg_cw_f1'],
            s['avg_f1_connections'], s['avg_ged'], s['avg_similarity'],
            s['total_gt_subgraphs'], s['total_pred_subgraphs'],
            s['missing_subgraphs'], s['extra_subgraphs'], s['subgraph_label_errors'],
            _fmt(s['avg_subgraph_precision']), _fmt(s['avg_subgraph_recall']),
            _fmt(s['avg_subgraph_f1']), _fmt(s['avg_subgraph_member_f1']),
        ]