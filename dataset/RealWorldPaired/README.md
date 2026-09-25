# RealWorldPaired

Clean organized real-world flowchart corpus for release/review.

The data layout has two payload folders only:

- `images/<dataset>/`: diagram images
- `mmd/<dataset>/`: Mermaid files with matching stems

Metadata files at this root describe provenance, hashes, counts, and whether a Mermaid file is verified ground truth or a model-generated candidate.

## Counts

- `FC-Detection`: 96 pairs; verified GT=0; generated candidates=96; avg nodes=8.21; avg edges=7.73
- `FlowCE`: 86 pairs; verified GT=0; generated candidates=86; avg nodes=7.77; avg edges=7.33
- `FlowSight`: 1000 pairs; verified GT=1000; generated candidates=0; avg nodes=22.5; avg edges=15.67
- `Total`: 1182 pairs; verified GT=1000; generated candidates=182
- `Excluded`: 3 items; see `metadata.json`.

## Important Use Note

`FlowSight` Mermaid files are author/source Mermaid and are marked as verified ground truth. `FC-Detection` and `FlowCE` Mermaid files are local model-generated candidates and must be human-reviewed before being used as ground truth in paper evaluation tables.
