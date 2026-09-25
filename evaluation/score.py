#!/usr/bin/env python3
"""Score predicted Mermaid diagrams against a ground-truth directory.

The primary number is the mean coverage-weighted F1 (CW-F1). Definitions are
in METRICS.md. The script prints a summary on stdout. It writes a per-diagram
table only when ``--csv`` is given, and a text diff log only when ``--diffs``
is given.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

_EVAL_DIR = Path(__file__).resolve().parent / "seetheflow"
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

from evaluator import evaluate_diagram  # noqa: E402
from metrics import AggregatedMetrics  # noqa: E402
from seetheflow_eval import CSV_HEADER  # noqa: E402


def _prediction_files(pred_dir: Path) -> list[Path]:
    """Collect Mermaid predictions in one directory, keyed later by stem."""
    files = list(pred_dir.glob("*.mmd")) + list(pred_dir.glob("*.mermaid"))
    return sorted(files)


def score_directory(
    gt_dir: Path,
    pred_dir: Path,
    fuzzy_threshold: float,
    csv_path: Path | None,
    diff_path: Path | None,
) -> AggregatedMetrics:
    """Compare each prediction to the ground-truth file with the same stem."""
    aggregated = AggregatedMetrics()
    predictions = _prediction_files(pred_dir)
    if not predictions:
        raise SystemExit(f"No .mmd or .mermaid files in {pred_dir}")

    diff_handle = diff_path.open("w", encoding="utf-8") if diff_path else io.StringIO()
    csv_handle = csv_path.open("w", newline="", encoding="utf-8") if csv_path else None
    writer = csv.writer(csv_handle) if csv_handle else None
    if writer:
        writer.writerow(CSV_HEADER)

    matched = 0
    try:
        for pred_file in predictions:
            gt_path = gt_dir / f"{pred_file.stem}.mmd"
            if not gt_path.exists():
                gt_path = gt_dir / f"{pred_file.stem}.mermaid"
            if not gt_path.exists():
                print(f"skip {pred_file.name}: no ground truth with that stem")
                continue

            metrics = evaluate_diagram(
                pred_file.stem,
                gt_path.read_text(encoding="utf-8"),
                pred_file.read_text(encoding="utf-8"),
                diff_handle,
                fuzzy_threshold,
            )
            aggregated.add(metrics)
            matched += 1
            if writer:
                writer.writerow(metrics.to_csv_row(pred_file.stem))
    finally:
        if diff_path:
            diff_handle.close()
        if csv_handle:
            summary = aggregated.to_csv_row()
            if writer and summary:
                writer.writerow(summary)
            csv_handle.close()

    if matched == 0:
        raise SystemExit("No prediction matched a ground-truth file.")
    return aggregated


def print_summary(aggregated: AggregatedMetrics) -> None:
    """Print the metrics defined in METRICS.md. CW-F1 is the headline score."""
    summary = aggregated.get_summary()
    print(f"diagrams: {summary['count']}")
    print(f"node_coverage: {summary['avg_node_coverage']:.4f}")
    print(f"edge_f1: {summary['f1_struct']:.4f}")
    print(f"cw_f1: {summary['avg_cw_f1']:.4f}")
    print(f"ged: {summary['avg_ged']:.4f}")
    print(f"similarity: {summary['avg_similarity']:.4f}")
    print(f"strict_f1: {summary['f1']:.4f}")
    if summary["avg_subgraph_f1"] is not None:
        print(f"subgraph_f1: {summary['avg_subgraph_f1']:.4f}")
        print(f"subgraph_member_f1: {summary['avg_subgraph_member_f1']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-dir", type=Path, required=True, help="Directory of ground-truth .mmd files.")
    parser.add_argument("--pred-dir", type=Path, required=True, help="Directory of predicted .mmd/.mermaid files.")
    parser.add_argument(
        "--fuzzy-threshold",
        type=float,
        default=0.90,
        help="Label similarity required to count a node label as correct (default 0.90).",
    )
    parser.add_argument("--csv", type=Path, default=None, help="Optional per-diagram CSV path.")
    parser.add_argument("--diffs", type=Path, default=None, help="Optional text log of node and edge mismatches.")
    args = parser.parse_args()

    if not args.gt_dir.is_dir():
        raise SystemExit(f"Ground-truth directory not found: {args.gt_dir}")
    if not args.pred_dir.is_dir():
        raise SystemExit(f"Prediction directory not found: {args.pred_dir}")

    aggregated = score_directory(
        args.gt_dir,
        args.pred_dir,
        args.fuzzy_threshold,
        args.csv,
        args.diffs,
    )
    print_summary(aggregated)


if __name__ == "__main__":
    main()
