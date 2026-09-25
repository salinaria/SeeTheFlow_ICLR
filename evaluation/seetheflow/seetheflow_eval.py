"""
Main evaluation script for Mermaid diagram comparison.
Evaluates predicted Mermaid diagrams against ground truth across multiple languages.
"""
import csv
from pathlib import Path
from evaluator import evaluate_diagram
from metrics import AggregatedMetrics


CSV_HEADER = [
    # Identification
    "diagram",
    # Node metrics
    "missing_nodes", "extra_nodes", "node_label_errors", "shape_errors",
    "node_coverage",
    # Edge metrics
    "edge_label_errors", "missing_connections", "extra_connections",
    "total_errors",
    # Strict / structural F1
    "precision", "recall", "f1",
    "precision_struct", "recall_struct", "f1_struct",
    # Coverage-weighted
    "cw_edge_precision", "cw_edge_recall", "cw_f1",
    "f1_connections",
    # Graph similarity
    "ged", "similarity",
    # Subgraph metrics
    "gt_subgraph_count", "pred_subgraph_count",
    "missing_subgraphs", "extra_subgraphs", "subgraph_label_errors",
    "subgraph_precision", "subgraph_recall", "subgraph_f1",
    "subgraph_member_f1",
]


def evaluate_language(
    language: str,
    json_root: Path,
    gt_dir: Path,
    output_csv: Path,
    output_diff: Path,
    fuzzy_threshold: float = 0.90,
    mode: str = "auto",
):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_diff.parent.mkdir(parents=True, exist_ok=True)

    aggregated = AggregatedMetrics()

    with open(output_diff, "w", encoding="utf-8") as diff_file, \
         open(output_csv,  "w", newline="", encoding="utf-8") as csv_file:

        writer = csv.writer(csv_file)
        writer.writerow(CSV_HEADER)

        pred_files = _get_prediction_files(json_root, mode=mode)

        for pred_file in sorted(pred_files):
            name = _get_diagram_name(pred_file)

            gt_path = gt_dir / f"{name}.mmd"
            if not gt_path.exists():
                print(f"  Warning: Ground truth not found for {name}")
                continue

            try:
                pred_mermaid = pred_file.read_text(encoding="utf-8")
                gt_mermaid   = gt_path.read_text(encoding="utf-8")
            except Exception as e:
                print(f"  Error reading files for {name}: {e}")
                continue

            metrics = evaluate_diagram(
                name, gt_mermaid, pred_mermaid, diff_file, fuzzy_threshold
            )

            writer.writerow(metrics.to_csv_row(name))
            aggregated.add(metrics)

        summary_row = aggregated.to_csv_row()
        if summary_row:
            writer.writerow(summary_row)

    _print_summary(language, aggregated)


# ---------------------------------------------------------------------------
# File discovery helpers
# ---------------------------------------------------------------------------

def _get_prediction_files(json_root: Path, mode: str = "auto"):
    pred_files = []

    if mode == "direct":
        pred_files  = list(json_root.glob("*.mmd"))
        pred_files += list(json_root.glob("*.mermaid"))
    elif mode == "coder":
        logs_dir = json_root / "logs"
        if logs_dir.exists():
            for dir_path in logs_dir.iterdir():
                if dir_path.is_dir():
                    p = dir_path / "coder_output_attempt1.mermaid"
                    if p.exists():
                        pred_files.append(p)
    else:  # auto
        if list(json_root.glob("*.mermaid")):
            pred_files = list(json_root.glob("*.mermaid"))
        else:
            logs_dir = json_root / "logs"
            if logs_dir.exists():
                for dir_path in logs_dir.iterdir():
                    if dir_path.is_dir():
                        p = dir_path / "coder_output_attempt1.mermaid"
                        if p.exists():
                            pred_files.append(p)

    return pred_files


def _get_diagram_name(pred_file: Path) -> str:
    if pred_file.name == "coder_output_attempt1.mermaid":
        return pred_file.parent.name
    return pred_file.stem


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------

def _print_summary(language: str, aggregated: AggregatedMetrics):
    s = aggregated.get_summary()
    if not s:
        print(f"\n  No results for language: {language}")
        return

    _na = lambda v: f"{v:.4f}" if v is not None else "N/A"

    print(f"\n{'='*60}")
    print(f"  Language: {language}")
    print(f"  Diagrams evaluated: {s['count']}")
    print(f"  Average Node Coverage: {s['avg_node_coverage']:.1%}")
    print(f"{'='*60}")
    print(f"  Node Errors:")
    print(f"    - Missing nodes:   {s['missing_nodes']}")
    print(f"    - Extra nodes:     {s['extra_nodes']}")
    print(f"    - Label errors:    {s['node_label_errors']}")
    print(f"    - Shape errors:    {s['shape_errors']}")
    print(f"  Edge Errors:")
    print(f"    - Missing connections:  {s['missing_connections']}")
    print(f"    - Extra connections:    {s['extra_connections']}")
    print(f"    - Label errors:        {s['edge_label_errors']}")
    print(f"  Total Errors: {s['total_errors']}")
    print(f"  " + "-"*56)
    print(f"  Strict Metrics (edge label + structure must match):")
    print(f"    Precision: {s['precision']:.4f}")
    print(f"    Recall:    {s['recall']:.4f}")
    print(f"    F1:        {s['f1']:.4f}")
    print(f"  Structure Metrics (ignore edge labels):")
    print(f"    Precision: {s['precision_struct']:.4f}")
    print(f"    Recall:    {s['recall_struct']:.4f}")
    print(f"    F1:        {s['f1_struct']:.4f}")
    print(f"  Coverage-Weighted Metrics (rewards finding more nodes):")
    print(f"    Precision: {s['avg_cw_edge_precision']:.4f}")
    print(f"    Recall:    {s['avg_cw_edge_recall']:.4f}")
    print(f"    F1:        {s['avg_cw_f1']:.4f}  ← primary metric")
    print(f"  Connection F1 (f1_struct × node_coverage):")
    print(f"    F1:        {s['avg_f1_connections']:.4f}  ← penalises missing nodes AND bad edges")
    print(f"  " + "-"*56)
    print(f"  Graph Edit Distance:")
    print(f"    Average GED:        {s['avg_ged']:.4f}  (lower is better)")
    print(f"    Average Similarity: {s['avg_similarity']:.4f}  (higher is better)")
    print(f"  " + "-"*56)
    print(f"  Subgraph Metrics:")
    print(f"    Diagrams with subgraphs: {s['diagrams_with_subgraphs']} / {s['count']}")
    print(f"    Total GT subgraphs:      {s['total_gt_subgraphs']}")
    print(f"    Total pred subgraphs:    {s['total_pred_subgraphs']}")
    print(f"    Missing subgraphs:       {s['missing_subgraphs']}")
    print(f"    Extra subgraphs:         {s['extra_subgraphs']}")
    print(f"    Label errors:            {s['subgraph_label_errors']}")
    print(f"    Avg Detection P/R/F1:   "
          f"{_na(s['avg_subgraph_precision'])} / "
          f"{_na(s['avg_subgraph_recall'])} / "
          f"{_na(s['avg_subgraph_f1'])}")
    print(f"    Avg Member F1:           {_na(s['avg_subgraph_member_f1'])}"
          f"  ← are the right nodes grouped?")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# Evaluation modes
# ---------------------------------------------------------------------------

def run_evaluation_mode1(languages, model, dataset, method, fuzzy_threshold=0.90):
    print("\n" + "="*60)
    print("EVALUATION MODE 1: Direct .mermaid files")
    print("="*60)

    
    for language in languages:
        json_root = Path(f"Experiments/{model}/{method}/{dataset}/{language}/")
        gt_dir    = Path(f"Dataset/{dataset}/Mermaid/{language}")
        csv_path  = Path(f"Results/SeeTheFlow_eval/{model}/{method}/{dataset}/summary_{language}.csv")
        diff_path = Path(f"Results/SeeTheFlow_eval/{model}/{method}/{dataset}/all_diffs_{language}.txt")

        if not json_root.exists():
            print(f"\nSkipping {language}: Directory not found ({json_root})")
            continue
        if not gt_dir.exists():
            print(f"\nSkipping {language}: Ground truth not found ({gt_dir})")
            continue

        print(f"\nEvaluating language: {language}")
        evaluate_language(
            language, json_root, gt_dir, csv_path, diff_path,
            fuzzy_threshold, mode="direct",
        )
        

def main():
    """Point callers at the release scorer instead of writing result tables."""
    raise SystemExit(
        "Use evaluation/score.py to score predictions. "
        "This module keeps the metric library; it does not write result tables."
    )


def _legacy_main():
    languages1 = ["easy_no_sub", "easy_sub", "medium_no_sub", "medium_sub", "hard_no_sub", "hard_sub"]
    DATASET1 = "SeeTheFlow"

    languages2 = ["Mermaid_train", "Mermaid_train_hard", "Mermaid_train_random", "Mermaid_train_hard_permuted"]
    DATASET2 = "Flow2Merm"

    languages3 = ["flowgen-easy", "flowgen-easy-random", "flowgen-easy-permuted",
                  "flowgen-hard", "flowgen-hard-random", "flowgen-hard-permuted"]
    DATASET3 = "Flowgen"

    for i in range(1, 4):
        if i == 1:
            languages = languages1
            DATASET = DATASET1
        elif i == 2:
            languages = languages2
            DATASET = DATASET2
        elif i == 3:
            languages = languages3
            DATASET = DATASET3
        for method in ["Flowchart-CoR"]:
            for model in ['Qwen-3.5']:  # extendable to other models if needed
                run_evaluation_mode1(languages,model, DATASET, method, fuzzy_threshold=0.90)


if __name__ == "__main__":
    main()