"""
Main evaluation runner for FlowGen experiments.

This script evaluates predicted Mermaid diagrams against ground truth Mermaid
files across all supported experiment groups, similarly to seetheflow_eval.py.
"""

import csv
from pathlib import Path
from typing import Iterable, List

from evaluator import evaluate_diagram
from metrics import AggregatedMetrics


CSV_HEADER = [
    "diagram",
    "missing_nodes",
    "extra_nodes",
    "node_label_errors",
    "shape_errors",
    "node_coverage",
    "edge_label_errors",
    "missing_connections",
    "extra_connections",
    "total_errors",
    "precision",
    "recall",
    "f1",
    "precision_struct",
    "recall_struct",
    "f1_struct",
    "cw_edge_precision",
    "cw_edge_recall",
    "cw_f1",
    "f1_connections",
    "ged",
    "similarity",
    "gt_subgraph_count",
    "pred_subgraph_count",
    "missing_subgraphs",
    "extra_subgraphs",
    "subgraph_label_errors",
    "subgraph_precision",
    "subgraph_recall",
    "subgraph_f1",
    "subgraph_member_f1",
]


def get_prediction_files(experiment_root: Path, mode: str = "auto") -> List[Path]:
    """
    Discover prediction files inside an experiment folder.

    Modes:
    - direct: read .mmd and .mermaid files in experiment_root.
    - coder: read logs/*/coder_output_attempt1.mermaid.
    - auto: prefer direct files if available, otherwise fallback to coder mode.
    """
    if mode == "direct":
        return sorted(list(experiment_root.glob("*.mmd")) + list(experiment_root.glob("*.mermaid")))

    if mode == "coder":
        logs_dir = experiment_root / "logs"
        if not logs_dir.exists():
            return []
        discovered = []
        for child in logs_dir.iterdir():
            if child.is_dir():
                candidate = child / "coder_output_attempt1.mermaid"
                if candidate.exists():
                    discovered.append(candidate)
        return sorted(discovered)

    direct = sorted(list(experiment_root.glob("*.mmd")) + list(experiment_root.glob("*.mermaid")))
    if direct:
        return direct
    return get_prediction_files(experiment_root, mode="coder")


def get_diagram_name(prediction_file: Path) -> str:
    """
    Resolve the diagram id used to find the ground-truth Mermaid file.
    """
    if prediction_file.name == "coder_output_attempt1.mermaid":
        return prediction_file.parent.name
    return prediction_file.stem


def evaluate_language(
    language: str,
    experiment_root: Path,
    gt_root: Path,
    output_csv: Path,
    output_diff: Path,
    fuzzy_threshold: float = 0.90,
    mode: str = "auto",
) -> None:
    """
    Evaluate one language split and write both CSV metrics and text diffs.
    """
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_diff.parent.mkdir(parents=True, exist_ok=True)

    aggregated = AggregatedMetrics()

    with open(output_diff, "w", encoding="utf-8") as diff_file, open(
        output_csv, "w", newline="", encoding="utf-8"
    ) as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(CSV_HEADER)

        prediction_files = get_prediction_files(experiment_root, mode=mode)
        if not prediction_files:
            print(f"  Warning: no prediction files found in {experiment_root}")

        for prediction_file in prediction_files:
            diagram_name = get_diagram_name(prediction_file)
            gt_file = gt_root / f"{diagram_name}.mmd"

            if not gt_file.exists():
                print(f"  Warning: ground truth not found for '{diagram_name}'")
                continue

            try:
                pred_mermaid = prediction_file.read_text(encoding="utf-8")
                gt_mermaid = gt_file.read_text(encoding="utf-8")
            except Exception as exc:  # pragma: no cover - defensive IO guard
                print(f"  Error reading files for '{diagram_name}': {exc}")
                continue

            metrics = evaluate_diagram(
                diagram_name, gt_mermaid, pred_mermaid, diff_file, fuzzy_threshold
            )
            writer.writerow(metrics.to_csv_row(diagram_name))
            aggregated.add(metrics)

        summary_row = aggregated.to_csv_row()
        if summary_row:
            writer.writerow(summary_row)

    print_summary(language, aggregated)


def print_summary(language: str, aggregated: AggregatedMetrics) -> None:
    """
    Print a concise summary for one language split.
    """
    summary = aggregated.get_summary()
    if not summary:
        print(f"\nNo results for language: {language}")
        return

    print(f"\n{'=' * 60}")
    print(f"Language: {language}")
    print(f"Diagrams evaluated: {summary['count']}")
    print(f"Average node coverage: {summary['avg_node_coverage']:.1%}")
    print(f"Strict F1: {summary['f1']:.4f}")
    print(f"Structure F1: {summary['f1_struct']:.4f}")
    print(f"Coverage-weighted F1: {summary['avg_cw_f1']:.4f}")
    print(f"{'=' * 60}\n")


def run_evaluation_mode_direct(
    languages: Iterable[str],
    dataset: str,
    method: str,
    model: str = "Qwen-3.5",
    fuzzy_threshold: float = 0.90,
    prediction_mode: str = "auto",
) -> None:
    """
    Evaluate all language splits for one dataset in direct/coder/auto mode.
    """
    print("\n" + "=" * 60)
    print(f"EVALUATING DATASET: {dataset}")
    print(f"METHOD: {method}")
    print(f"MODEL: {model}")
    print("=" * 60)

    for language in languages:
        MODEL = model  # for file path construction; not used in evaluation logic

        experiment_root = Path(f"Experiments/{MODEL}/{method}/{dataset}/{language}")
        gt_root = Path(f"Dataset/{dataset}/Mermaid/{language}")
        output_csv = Path(f"Results/FlowGen_eval/{MODEL}/{method}/{dataset}/summary_{language}.csv")
        output_diff = Path(f"Results/FlowGen_eval/{MODEL}/{method}/{dataset}/all_diffs_{language}.txt")

        if not experiment_root.exists():
            print(f"\nSkipping {language}: experiment folder not found ({experiment_root})")
            continue
        if not gt_root.exists():
            print(f"\nSkipping {language}: ground truth folder not found ({gt_root})")
            continue

        print(f"\nEvaluating split: {language}")
        evaluate_language(
            language=language,
            experiment_root=experiment_root,
            gt_root=gt_root,
            output_csv=output_csv,
            output_diff=output_diff,
            fuzzy_threshold=fuzzy_threshold,
            mode=prediction_mode,
        )


def main() -> None:
    """Point callers at the release scorer instead of writing result tables."""
    raise SystemExit(
        "Use evaluation/score.py to score predictions. "
        "This module keeps the metric library; it does not write result tables."
    )


def _legacy_main() -> None:
    """
    Run evaluation across all configured datasets and language splits.
    """
    methods = ["Flowchart-CoR"]
    threshold = 0.90
    mode = "auto"

    see_the_flow_languages = [
        "easy_no_sub",
        "easy_sub",
        "medium_no_sub",
        "medium_sub",
        "hard_no_sub",
        "hard_sub",
    ]
    flow2merm_languages = [
        "Mermaid_train",
        "Mermaid_train_hard",
        "Mermaid_train_random",
        "Mermaid_train_hard_permuted",
    ]
    flowgen_languages = [
        "flowgen-easy",
        "flowgen-easy-random",
        "flowgen-easy-permuted",
        "flowgen-hard",
        "flowgen-hard-random",
        "flowgen-hard-permuted",
    ]

    evaluations = [
        ("SeeTheFlow", see_the_flow_languages),
        ("Flow2Merm", flow2merm_languages),
        ("Flowgen", flowgen_languages),
    ]

    for dataset, languages in evaluations:
        for method in methods:
            for model in ['Qwen-3.5']:  # extendable to other models if needed
                run_evaluation_mode_direct(
                    languages=languages,
                    dataset=dataset,
                    method=method,
                    model=model,  # for file path construction; not used in evaluation logic
                    fuzzy_threshold=threshold,
                    prediction_mode=mode,
                )


if __name__ == "__main__":
    main()