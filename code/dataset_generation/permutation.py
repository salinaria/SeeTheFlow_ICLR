#!/usr/bin/env python3
"""
Create a label-permuted copy of Mermaid flowchart datasets.

The script reads Mermaid files, permutes all node and edge labels within each
file, and writes the transformed files into:
    data/permutated/<same_relative_path_and_filename>
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Dict, List, Tuple, Union


EDGE_BAR_LABEL_PATTERN = re.compile(r'\|([^|\n]+)\|')
NODE_LABEL_PATTERNS = [
    # Mermaid shape wrappers. Order matters for avoiding overlap.
    re.compile(r'\b[\w-]+\s*\[\((?P<label>[^\n\]]*?)\)\]'),   # [(text)]
    re.compile(r'\b[\w-]+\s*\(\[(?P<label>[^\n\]]*?)\]\)'),   # ([text])
    re.compile(r'\b[\w-]+\s*\[\[(?P<label>[^\n\]]*?)\]\]'),   # [[text]]
    re.compile(r'\b[\w-]+\s*\(\((?P<label>[^\n\)]*?)\)\)'),   # ((text))
    re.compile(r'\b[\w-]+\s*\{\{(?P<label>[^\n\}]*?)\}\}'),   # {{text}}
    re.compile(r'\b[\w-]+\s*\[/(?P<label>[^\n/\]]*?)/\]'),    # [/text/]
    re.compile(r'\b[\w-]+\s*\[\\(?P<label>[^\n\\\]]*?)\\\]'), # [\text\]
    re.compile(r'\b[\w-]+\s*\[(?!\[|\(|/|\\)(?P<label>[^\n\]]*?)\]'),  # [text]
    re.compile(r'\b[\w-]+\s*\((?!\(|\[)(?P<label>[^\n\)]*?)\)'),  # (text)
    re.compile(r'\b[\w-]+\s*\{(?!\{)(?P<label>[^\n\}]*?)\}'),     # {text}
]


def deranged_permutation(items: List[str], rng: random.Random) -> List[str]:
    """
    Return a permutation where each element moves position when possible.

    For 0 or 1 unique elements, the input is returned unchanged because a full
    derangement is impossible.
    """
    if len(items) <= 1:
        return items[:]

    indices = list(range(len(items)))
    for _ in range(200):
        shuffled = indices[:]
        rng.shuffle(shuffled)
        if all(i != shuffled[i] for i in indices):
            return [items[j] for j in shuffled]
    # Fallback for pathological/random corner cases.
    return items[1:] + items[:1]


def build_label_mapping(labels: List[str], rng: random.Random) -> Dict[str, str]:
    """
    Build a deterministic per-file mapping from original labels to permuted ones.

    Duplicate labels share the same replacement to keep semantics consistent.
    """
    unique_labels = [
        label for label in dict.fromkeys(labels) if isinstance(label, str) and label.strip()
    ]
    permuted = deranged_permutation(unique_labels, rng)
    return dict(zip(unique_labels, permuted))


def _replace_group_values(
    text: str,
    pattern: re.Pattern[str],
    group_name: Union[str, int],
    mapping: Dict[str, str],
) -> str:
    """
    Replace only a capture group's value while preserving all surrounding syntax.

    This avoids corrupting Mermaid wrappers such as `(["..."])` and `[[...]]`.
    """
    chunks: List[str] = []
    cursor = 0

    for match in pattern.finditer(text):
        start, end = match.span(group_name)
        original = match.group(group_name)
        replacement = mapping.get(original, original)
        chunks.append(text[cursor:start])
        chunks.append(replacement)
        cursor = end

    chunks.append(text[cursor:])
    return "".join(chunks)


def _collect_node_label_spans(text: str) -> List[Tuple[int, int, str]]:
    """
    Collect non-overlapping spans for node labels across Mermaid shape variants.

    The returned tuples are (start_index, end_index, label_text).
    """
    candidates: List[Tuple[int, int, str]] = []
    for pattern in NODE_LABEL_PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span("label")
            label = match.group("label")
            candidates.append((start, end, label))

    candidates.sort(key=lambda item: (item[0], -(item[1] - item[0])))

    selected: List[Tuple[int, int, str]] = []
    last_end = -1
    for start, end, label in candidates:
        if start < last_end:
            continue
        selected.append((start, end, label))
        last_end = end

    return selected


def _replace_spans(text: str, spans: List[Tuple[int, int, str]], mapping: Dict[str, str]) -> str:
    """
    Replace labels using explicit character spans.

    This preserves all Mermaid syntax wrappers and only swaps label text.
    """
    if not spans:
        return text

    chunks: List[str] = []
    cursor = 0
    for start, end, label in spans:
        chunks.append(text[cursor:start])
        chunks.append(mapping.get(label, label))
        cursor = end
    chunks.append(text[cursor:])
    return "".join(chunks)


def permute_mermaid_labels(text: str, rng: random.Random) -> str:
    """Permute all Mermaid node labels and edge `|label|` texts."""
    node_spans = _collect_node_label_spans(text)
    node_labels = [label for _, _, label in node_spans]
    edge_labels = [m.group(1) for m in EDGE_BAR_LABEL_PATTERN.finditer(text)]

    node_map = build_label_mapping(node_labels, rng)
    edge_map = build_label_mapping(edge_labels, rng)

    transformed = _replace_spans(text=text, spans=node_spans, mapping=node_map)
    transformed = _replace_group_values(
        text=transformed,
        pattern=EDGE_BAR_LABEL_PATTERN,
        group_name=1,
        mapping=edge_map,
    )
    return transformed


def process_dataset(input_root: Path, output_root: Path, seed: int) -> int:
    """
    Process all Mermaid files under `input_root` and write permuted copies.

    Returns the number of processed files.
    """
    supported_extensions = {".mmd", ".mermaid", ".txt"}
    file_count = 0

    for file_path in input_root.rglob("*"):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in supported_extensions:
            continue

        content = file_path.read_text(encoding="utf-8")
        if "flowchart" not in content and "graph " not in content:
            continue

        relative_path = file_path.relative_to(input_root)
        destination = output_root / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)

        file_rng = random.Random(f"{seed}:{relative_path.as_posix()}")
        transformed = permute_mermaid_labels(content, file_rng)
        destination.write_text(transformed, encoding="utf-8")
        file_count += 1

    return file_count


def main() -> None:
    """Run dataset permutation end-to-end."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from paths import DATASET_ROOT

    input_root = DATASET_ROOT / "Flowgen" / "Mermaid" / "flowgen-hard"
    output_root = DATASET_ROOT / "Flowgen" / "Mermaid" / "flowgen-hard-permuted"
    seed = 42

    total = process_dataset(input_root, output_root, seed)
    print(
        f"Processed {total} flowchart files from '{input_root}' "
        f"into '{output_root}'."
    )


if __name__ == "__main__":
    main()