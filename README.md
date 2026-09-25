# SeeTheFlow

Release folder for the SeeTheFlow ICLR code and data. It has three parts:

| Path | Contents |
| --- | --- |
| [dataset/](dataset/README.md) | Flowchart images and Mermaid ground truth |
| [code/](code/README.md) | Structural-prior pipeline, baselines, and dataset builders |
| [evaluation/](evaluation/README.md) | Coverage-weighted F1 and related graph metrics |

Model predictions, plots, and paper tables are not included.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENROUTER_API_KEY="..."
```

Rendering Mermaid to images also needs the Mermaid CLI (`mmdc`) on `PATH`. OCR inside the pipeline uses the local text extractor in `code/pipeline/agents/`.

## Score a prediction folder

```bash
python3 evaluation/score.py \
  --gt-dir dataset/SeeTheFlow/Mermaid/hard_no_sub \
  --pred-dir /path/to/your/mermaid
```

`cw_f1` is the primary metric. See [evaluation/METRICS.md](evaluation/METRICS.md).

## Run the pipeline

```bash
python3 code/pipeline/flow_agent.py \
  --datasets SeeTheFlow \
  --splits hard_no_sub \
  --stride 1
```

Predictions are written under `runs/`, which is ignored by git. Dataset paths are documented in [dataset/README.md](dataset/README.md).
