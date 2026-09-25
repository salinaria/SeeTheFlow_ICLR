# Code

Inference and dataset-construction scripts. They read `dataset/` and, when they write, they write under `runs/`. `runs/` is gitignored and is not part of this release.

Paths are resolved from this folder, not from the shell’s current directory. Override them with `SEETHEFLOW_DATA` and `SEETHEFLOW_OUT` if the data live elsewhere.

Set `OPENROUTER_API_KEY` in the environment. Do not put keys in source files.

## Pipeline

`pipeline/flow_agent.py` is the SeeTheFlow agent:

1. OpenCV finds node shapes and candidate arrows (`agents/cv_extractor.py`).
2. OCR reads text inside the image (`agents/local_text_extractor.py`).
3. Text is paired to shapes (`agents/pairing.py`).
4. `agents/prior_quality.py` sanitizes that graph into a structural prior (full, scaffold, light, or image-only).
5. A vision-language model writes Mermaid conditioned on the image and the prior.
6. Symbolic checks can trigger one targeted correction call.

```bash
export OPENROUTER_API_KEY="..."
python3 code/pipeline/flow_agent.py \
  --datasets SeeTheFlow \
  --splits hard_no_sub \
  --stride 1 \
  --model-name Claude-4.6
```

Useful flags:

| Flag | Effect |
| --- | --- |
| `--no-fix` | One VLM call. Skip the correction pass. |
| `--always-fix` | Always run the correction pass. |
| `--disable-rules NAME` | Turn off one symbolic check. Names are listed in the script’s `--help`. |
| `--min-nodes-for-fix N` | Skip correction when the prior has fewer than N nodes. |
| `--stride N` | Keep every Nth image. |
| `--force` | Overwrite an existing `.mmd`. |
| `--model` | OpenRouter model id. |

`--datasets` accepts `SeeTheFlow`, `Flow2Merm`, `Flowgen`, `RealWorldHard`, and `RealWorld100`. Images are read from `dataset/<name>/Diagram/<split>/`. Predictions land in `runs/<model-name>/<method>/<dataset>/<split>/`.

`pipeline/flow_agent_open.py` is the open-weight entry point. `pipeline/local_runner.py` drives a local OpenAI-compatible server. `pipeline/flow_generator.py` and `pipeline/flowprompt_CV.py` are earlier prompt and generation helpers.

## Baselines

| Script | What it does |
| --- | --- |
| `baselines/self_refine_baseline.py` | Image-only Mermaid, then a second call that asks the model to fix the diagram with no CV prior and no symbolic violation list. |
| `baselines/flow2merm.py` | Batch image-to-Mermaid against an OpenAI-compatible host (`--host`, `--ports`) or the `hf_two_stage` backend. |
| `baselines/flow_prompt.py`, `baselines/flow_prompt_open.py` | Prompt construction for API and open models. |

```bash
python3 code/baselines/self_refine_baseline.py \
  --datasets SeeTheFlow --splits hard_no_sub --stride 1
```

## Dataset construction

These scripts created or transformed the Mermaid side of the release. Running them again calls an API or rewrites files. The frozen ground truth is the tree in `dataset/`, checked by `dataset/SeeTheFlow/metadata/eval_snapshot_manifest.json`.

| Script | Role |
| --- | --- |
| `dataset_generation/seetheflow.py` | Two-stage generation of SeeTheFlow Mermaid from `dataset/SeeTheFlow/List_of_200_Contexts.csv`. Needs `OPENROUTER_API_KEY`. |
| `dataset_generation/mermaid.py` | Renders `.mmd` files to PNG with the Mermaid CLI (`mmdc`). |
| `dataset_generation/permutation.py` | Writes a label-permuted copy of a Mermaid directory. |
| `dataset_generation/random_mermaid.py` | Replaces letters inside labels with random letters. |
| `dataset_generation/hard.py` | Copies the highest node-plus-edge diagrams from a folder into a new folder. |

`agents/shape_classifier.py` labels flowchart primitives (rectangle, decision, terminal, cylinder) for the structural prior.
