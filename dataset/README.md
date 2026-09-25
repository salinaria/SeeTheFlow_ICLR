# Datasets

This folder is the data release for SeeTheFlow. It contains flowchart images and Mermaid ground truth. It does not contain model predictions or paper tables.

Every scored diagram is a pair: an image and a Mermaid file with the same stem. Images live under `Diagram/<split>/` (or `images/<source>/` for the paired real-world corpus). Mermaid files live under `Mermaid/<split>/` (or `mmd/<source>/`).

```text
dataset/
  SeeTheFlow/          introduced synthetic benchmark
  Flowgen/             FlowGen comparison set
  Flow2Merm/           Flowchart2Mermaid comparison set
  RealWorldPaired/     FlowSight, FC-Detection, and FlowCE pairs
  RealWorld100/        100-image FlowSight subset plus 30 large diagrams
  RealWorldHard/       real diagrams with paired Mermaid (larger graphs)
```

Third-party images and Mermaid files keep the licenses of their source datasets (FlowGen, Flowchart2Mermaid, FlowSight, FC-Detection, FlowCE). SeeTheFlow diagrams are the benchmark introduced with this paper.

## SeeTheFlow

Synthetic flowcharts generated in two stages: a domain and node-label prompt, then a structure prompt with constraints on node count, connectivity, and control flow. Images are rendered from the Mermaid graphs. `List_of_200_Contexts.csv` is the domain list used by `code/dataset_generation/seetheflow.py`. `metadata/eval_snapshot_manifest.json` stores SHA-256 hashes of the frozen Mermaid files so a regenerated diagram is not silently treated as the published ground truth. `metadata/EVAL_SNAPSHOT.md` states that rule.

Six canonical splits cross difficulty with hierarchy:

| Split | Nodes and edges (minimum) | Control flow | Hierarchy | Images | Mermaid | Paired |
| --- | --- | --- | --- | --- | --- | --- |
| `easy_no_sub` | 15 | Near-linear, at most one branch | Flat | 197 | 200 | 197 |
| `easy_sub` | 15 | Near-linear, at most one branch | 3–4 subgraphs | 187 | 201 | 187 |
| `medium_no_sub` | 25 | 2–4 decision nodes | Flat | 196 | 200 | 196 |
| `medium_sub` | 25 | 2–4 decision nodes | 3–4 subgraphs | 193 | 200 | 193 |
| `hard_no_sub` | 35 | Dense connectivity, nested flow, loops | Flat | 199 | 200 | 199 |
| `hard_sub` | 35 | Dense connectivity, nested flow, loops | 3–4 subgraphs | 191 | 200 | 191 |

**1,163** images have a same-stem Mermaid file. A Mermaid file with no PNG is kept so the text snapshot stays complete; it cannot be used as an image-input example. Score only stems that exist in both folders.

Each canonical split also has a `*-topology` Mermaid folder. Those files keep the graph and replace node labels, which is the label-perturbation condition. They are not a second image set: pair them with the PNG of the same stem in the matching canonical `Diagram/` split (`easy_no_sub-topology` with `Diagram/easy_no_sub`, and likewise for the other five).

Per-split CSV files next to `Mermaid/` (`easy_no_sub.csv`, and so on) list node, edge, and subgraph counts for each Mermaid file. `stats_report.csv` is the same kind of dataset summary.

## FlowGen

`Flowgen/Diagram/` holds rendered images. `Flowgen/Mermaid/` holds ground truth.

| Split | Role |
| --- | --- |
| `flowgen-easy`, `flowgen-hard`, `medium` | Original diagrams |
| `flowgen-easy-random`, `flowgen-hard-random` | Node labels replaced with random strings |
| `flowgen-easy-permuted`, `flowgen-hard-permuted` | Node labels permuted inside each diagram |
| `flowgen-easy-topology`, `flowgen-hard-topology`, `medium-topology` | Topology-preserving label variants (Mermaid only) |

Several Mermaid folders also contain a `.txt` copy of each `.mmd` file. Evaluation should read the `.mmd` file. Image counts are 360 per rendered split listed above.

## Flowchart2Mermaid

Folder name: `Flow2Merm`.

| Split | Images | Mermaid files |
| --- | --- | --- |
| `Mermaid_train` | 362 | 1,187 |
| `Mermaid_train_hard` | 200 | 200 |
| `Mermaid_train_random` | 200 | 200 |
| `Mermaid_train_hard_permuted` | 200 | 200 |

`Mermaid_train` contains more Mermaid files than rendered images. Image experiments use the stems that have a PNG. `Mermaid_train_random` and `Mermaid_train_hard_permuted` are label-perturbation conditions of the corresponding splits.

## Real-world

### `RealWorldPaired`

Organized release of 1,182 image–Mermaid pairs.

| Source | Pairs | Mermaid status |
| --- | --- | --- |
| `FlowSight` | 1,000 | Author Mermaid. This is the set used for automatic scoring. |
| `FC-Detection` | 96 | Candidate Mermaid, not verified ground truth. |
| `FlowCE` | 86 | Candidate Mermaid, not verified ground truth. |

Layout: `images/<source>/` and `mmd/<source>/`. Provenance, hashes, and the verified-versus-candidate flag are in `metadata.json` and `manifest.csv`. Do not pool FC-Detection or FlowCE candidates into a ground-truth score.

### `RealWorld100`

| Split | Pairs | Contents |
| --- | --- | --- |
| `flowsight100` | 100 | FlowSight pairs sampled across graph size |
| `largest30` | 30 | Larger FlowSight diagrams |

Both use `Diagram/<split>/` and `Mermaid/<split>/`. `metadata/README.md` records the sampling rule for `flowsight100`.

### `RealWorldHard`

69 FlowSight diagrams that have both a PNG and a Mermaid file, laid out as `Diagram/real_hard/` and `Mermaid/real_hard/`. These are the larger real diagrams (the source inventory describes the subset as graphs with more than 20 annotated nodes).

`metadata/` holds `manifest.json` and `manifest_all.json`. Four FC-Detection images in `metadata/images_without_mermaid/` have COCO annotations and no Mermaid file, so they are not part of Mermaid scoring.

## File names

A prediction is matched to ground truth by stem. `000_Football_match.png` is scored against `000_Football_match.mmd`. Extra suffixes such as `.txt` are not ground truth.
