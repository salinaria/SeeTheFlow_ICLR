"""
Metrics data structures for Mermaid diagram evaluation.
DiagramMetrics holds per-diagram results.
AggregatedMetrics accumulates across diagrams.
"""

from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Per-diagram metrics
# ---------------------------------------------------------------------------

@dataclass
class DiagramMetrics:
    # Node metrics
    missing_nodes: int = 0
    extra_nodes: int = 0
    node_label_errors: int = 0
    shape_errors: int = 0
    node_coverage: float = 0.0        # fraction of GT nodes found

    # Edge metrics
    edge_label_errors: int = 0
    missing_connections: int = 0
    extra_connections: int = 0
    total_errors: int = 0

    # Strict F1 (edge label + structure must match)
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0

    # Structural F1 (ignore edge labels)
    precision_struct: float = 0.0
    recall_struct: float = 0.0
    f1_struct: float = 0.0

    # Coverage-weighted edge metrics
    cw_edge_precision: float = 0.0
    cw_edge_recall: float = 0.0
    cw_f1: float = 0.0

    # Connection F1 = f1_struct × node_coverage
    f1_connections: float = 0.0

    # Graph edit distance
    ged: float = 0.0
    similarity: float = 0.0

    # Subgraph metrics
    gt_subgraph_count: int = 0
    pred_subgraph_count: int = 0
    missing_subgraphs: int = 0
    extra_subgraphs: int = 0
    subgraph_label_errors: int = 0
    subgraph_precision: Optional[float] = None
    subgraph_recall: Optional[float] = None
    subgraph_f1: Optional[float] = None
    subgraph_member_f1: Optional[float] = None

    def to_csv_row(self, name: str) -> list:
        def fmt(v):
            if v is None:
                return ""
            if isinstance(v, float):
                return f"{v:.6f}"
            return str(v)

        return [
            name,
            self.missing_nodes, self.extra_nodes,
            self.node_label_errors, self.shape_errors,
            fmt(self.node_coverage),
            self.edge_label_errors, self.missing_connections,
            self.extra_connections, self.total_errors,
            fmt(self.precision), fmt(self.recall), fmt(self.f1),
            fmt(self.precision_struct), fmt(self.recall_struct), fmt(self.f1_struct),
            fmt(self.cw_edge_precision), fmt(self.cw_edge_recall), fmt(self.cw_f1),
            fmt(self.f1_connections),
            fmt(self.ged), fmt(self.similarity),
            self.gt_subgraph_count, self.pred_subgraph_count,
            self.missing_subgraphs, self.extra_subgraphs, self.subgraph_label_errors,
            fmt(self.subgraph_precision), fmt(self.subgraph_recall), fmt(self.subgraph_f1),
            fmt(self.subgraph_member_f1),
        ]


# ---------------------------------------------------------------------------
# Aggregated metrics across multiple diagrams
# ---------------------------------------------------------------------------

@dataclass
class AggregatedMetrics:
    _metrics: list = field(default_factory=list)

    def add(self, m: DiagramMetrics):
        self._metrics.append(m)

    def get_summary(self) -> Optional[dict]:
        if not self._metrics:
            return None

        n = len(self._metrics)

        def total(attr):
            return sum(getattr(m, attr) for m in self._metrics)

        def avg(attr):
            vals = [getattr(m, attr) for m in self._metrics
                    if getattr(m, attr) is not None]
            return sum(vals) / len(vals) if vals else None

        # Subgraph diagrams
        diags_with_sgs = sum(1 for m in self._metrics if m.gt_subgraph_count > 0)

        # Strict F1: macro average
        avg_p = avg('precision')
        avg_r = avg('recall')
        avg_f1 = avg('f1')

        avg_ps = avg('precision_struct')
        avg_rs = avg('recall_struct')
        avg_f1s = avg('f1_struct')

        return {
            'count': n,
            'avg_node_coverage': avg('node_coverage') or 0.0,
            # Node errors (totals)
            'missing_nodes': total('missing_nodes'),
            'extra_nodes': total('extra_nodes'),
            'node_label_errors': total('node_label_errors'),
            'shape_errors': total('shape_errors'),
            # Edge errors (totals)
            'missing_connections': total('missing_connections'),
            'extra_connections': total('extra_connections'),
            'edge_label_errors': total('edge_label_errors'),
            'total_errors': total('total_errors'),
            # Strict
            'precision': avg_p or 0.0,
            'recall': avg_r or 0.0,
            'f1': avg_f1 or 0.0,
            # Structural
            'precision_struct': avg_ps or 0.0,
            'recall_struct': avg_rs or 0.0,
            'f1_struct': avg_f1s or 0.0,
            # Coverage-weighted
            'avg_cw_edge_precision': avg('cw_edge_precision') or 0.0,
            'avg_cw_edge_recall': avg('cw_edge_recall') or 0.0,
            'avg_cw_f1': avg('cw_f1') or 0.0,
            # Connection F1
            'avg_f1_connections': avg('f1_connections') or 0.0,
            # GED
            'avg_ged': avg('ged') or 0.0,
            'avg_similarity': avg('similarity') or 0.0,
            # Subgraphs
            'diagrams_with_subgraphs': diags_with_sgs,
            'total_gt_subgraphs': total('gt_subgraph_count'),
            'total_pred_subgraphs': total('pred_subgraph_count'),
            'missing_subgraphs': total('missing_subgraphs'),
            'extra_subgraphs': total('extra_subgraphs'),
            'subgraph_label_errors': total('subgraph_label_errors'),
            'avg_subgraph_precision': avg('subgraph_precision'),
            'avg_subgraph_recall': avg('subgraph_recall'),
            'avg_subgraph_f1': avg('subgraph_f1'),
            'avg_subgraph_member_f1': avg('subgraph_member_f1'),
        }

    def to_csv_row(self) -> Optional[list]:
        s = self.get_summary()
        if not s:
            return None

        def fmt(v):
            if v is None:
                return ""
            if isinstance(v, float):
                return f"{v:.6f}"
            return str(v)

        return [
            f"SUMMARY (n={s['count']})",
            s['missing_nodes'], s['extra_nodes'],
            s['node_label_errors'], s['shape_errors'],
            fmt(s['avg_node_coverage']),
            s['edge_label_errors'], s['missing_connections'],
            s['extra_connections'], s['total_errors'],
            fmt(s['precision']), fmt(s['recall']), fmt(s['f1']),
            fmt(s['precision_struct']), fmt(s['recall_struct']), fmt(s['f1_struct']),
            fmt(s['avg_cw_edge_precision']), fmt(s['avg_cw_edge_recall']),
            fmt(s['avg_cw_f1']), fmt(s['avg_f1_connections']),
            fmt(s['avg_ged']), fmt(s['avg_similarity']),
            s['total_gt_subgraphs'], s['total_pred_subgraphs'],
            s['missing_subgraphs'], s['extra_subgraphs'], s['subgraph_label_errors'],
            fmt(s['avg_subgraph_precision']),
            fmt(s['avg_subgraph_recall']),
            fmt(s['avg_subgraph_f1']),
            fmt(s['avg_subgraph_member_f1']),
        ]