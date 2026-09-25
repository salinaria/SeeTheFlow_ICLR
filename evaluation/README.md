# Evaluation

Graph metrics for Mermaid predictions. Metric definitions, formulas, and the meaning of each printed field are in [METRICS.md](METRICS.md).

```text
evaluation/
  score.py            command-line scorer (use this)
  METRICS.md          CW-F1, edge F1, node coverage, GED, subgraphs
  seetheflow/         parser, matcher, and metric library used by score.py
  flowgen/            companion implementation of the same diagram-level scores
```

Ground truth is any `dataset/.../Mermaid/<split>/` directory (or `dataset/RealWorldPaired/mmd/FlowSight` for the verified real-world set). Predictions are a folder of `.mmd` or `.mermaid` files with the same stems.

```bash
python3 evaluation/score.py \
  --gt-dir dataset/SeeTheFlow/Mermaid/easy_no_sub \
  --pred-dir /path/to/predictions
```

The primary line is `cw_f1`. A CSV or a mismatch log is written only if you pass `--csv` or `--diffs`.

For label-perturbation scoring, pass the `*-topology`, `*-random`, or `*-permuted` Mermaid directory as `--gt-dir` and the predictions made on the corresponding images as `--pred-dir`.

`seetheflow/seetheflow_eval.py` and `flowgen/flowgen_eval.py` still contain the metric functions. Their `main` entry points do not write tables; call `score.py`.
