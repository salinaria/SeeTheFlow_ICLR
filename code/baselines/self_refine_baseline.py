#!/usr/bin/env python3
"""
Generic self-refine baseline for ICLR novelty isolation.

Pass 1: image-only Mermaid generation (same as Baseline).
Pass 2: free-form \"look again and fix mistakes\" with NO CV/OCR prior and
NO typed structural violation list.

Compare CW-F1: Baseline → SelfRefine → SeeTheFlow. The SelfRefine→SeeTheFlow
margin is the domain-specific novelty claim.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import os
import re
import sys
import time
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
from paths import DATASET_ROOT, OUTPUT_ROOT  # noqa: E402

import requests
from PIL import Image

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
MODEL = "anthropic/claude-sonnet-4.6"

SYSTEM_PROMPT_PASS1 = """You are an expert Mermaid flowchart code generator.
You will receive a flowchart image.

Your job: Look at the image carefully and generate valid Mermaid flowchart code.

Rules:
- Start with: flowchart TD
- Node shapes:
  * oval/start/end → node([label])
  * diamond/decision → node{label}
  * rectangle/process → node[label]
  * parallelogram/io → node[/label/]
  * terminals with no text → node(())
  * cylinders/databases → node[(label)]
  * subgraphs: subgraph name ... end
- Edges with labels: --> |label|
- Node IDs: use simple n1, n2, n3...
- Close every subgraph with `end`. Emit the COMPLETE diagram — never truncate.
- Sibling list/tool items usually have NO edges between them unless arrows are drawn.
- Generate ONLY the Mermaid code, nothing else, no markdown fences, no analysis
"""


SYSTEM_PROMPT_REFINE = """You are an expert Mermaid flowchart code generator.
You previously produced Mermaid code for a flowchart image. Look at the image
again carefully and fix any mistakes in your previous output (missing nodes,
missing edges, wrong labels, wrong directions, wrong shapes).

Do NOT use external tools. Rely only on the image and your previous code.
Output the complete corrected Mermaid code only. No markdown fences, no explanation.
Close every subgraph with end; never truncate mid-diagram.
"""


def preprocess_and_encode_image(image_path: Path, max_dim: int = 4096) -> tuple[str, str]:
    """Resize if needed and return base64 PNG payload plus media type."""
    with Image.open(image_path) as img:
        if max(img.size) > max_dim:
            scale = max_dim / max(img.size)
            new_size = (int(img.width * scale), int(img.height * scale))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8"), "image/png"


def mermaid_looks_incomplete(text: str) -> bool:
    """Detect truncated / CoT-only / unbalanced Mermaid (common on Gemini)."""
    if not text or not str(text).strip():
        return True
    raw = str(text).strip()
    if not re.search(r"(?im)^(flowchart|graph)\s", raw):
        return True
    code = re.sub(r"```[a-zA-Z]*\s*", "", raw).strip()
    m = re.search(r"(?im)^(flowchart|graph)\s", code)
    if m and m.start() > 0:
        code = code[m.start():]
    opens = len(re.findall(r"(?im)^\s*subgraph\b", code))
    closes = len(re.findall(r"(?im)^\s*end\b", code))
    if opens > closes:
        return True
    last = code.rstrip().splitlines()[-1].strip() if code.strip() else ""
    if last and (
        last.endswith(("[", "(", "{", '"', "'", "\\", ","))
        or (last.count("[") > last.count("]"))
        or (last.count("(") > last.count(")"))
        or (last.count("{") > last.count("}"))
        or (last.count('"') % 2 == 1)
    ):
        return True
    return False


def clean_mermaid(text: str | None) -> str:
    """Strip markdown fences if the model wraps the Mermaid output."""
    if text is None:
        return ""
    text = str(text).strip()
    fence = re.search(r"```(?:mermaid)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    m = re.search(r"(?im)^(flowchart|graph)\s", text)
    if m and m.start() > 0:
        text = text[m.start():].strip()
    return text


def call_openrouter(image_path: Path, user_text: str, system_prompt: str) -> str:
    """Call OpenRouter or the Exact Ollama bridge with image + text."""
    backend = os.environ.get("STF_VLM_BACKEND", "openrouter").lower().strip()
    if backend in {"ollama", "exact"}:
        sys.path.insert(0, str(_CODE_DIR / "pipeline"))
        from flow_agent import call_openrouter as call_agent_openrouter  # noqa: E402

        return call_agent_openrouter(image_path, user_text, system_prompt)

    if not OPENROUTER_API_KEY:
        raise RuntimeError("Set OPENROUTER_API_KEY before calling OpenRouter.")

    # Cap image size for cost/latency (override with COST_MAX_DIM).
    max_dim = int(os.environ.get("COST_MAX_DIM", "1600"))
    img_b64, media_type = preprocess_and_encode_image(image_path, max_dim=max_dim)
    detail = os.environ.get("COST_DETAIL", "low")
    cur_tokens = int(os.environ.get("COST_MAX_TOKENS", "8192"))
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{media_type};base64,{img_b64}",
                            "detail": detail,
                        },
                    },
                ],
            },
        ],
        "max_tokens": cur_tokens,
        "reasoning": {"effort": "none"},
        "extra_body": {"enable_thinking": False},
        # Prefer vision-capable routes; ignore known text-only Venice fallbacks.
        "provider": {
            "ignore": ["Venice"],
            "allow_fallbacks": True,
        },
    }
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    last_err: Exception | None = None
    incomplete_retries = 0
    for attempt in range(8):
        payload["max_tokens"] = cur_tokens
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=240,
        )
        if response.status_code == 400 and (
            "reasoning" in payload or "extra_body" in payload
        ):
            payload.pop("reasoning", None)
            payload.pop("extra_body", None)
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=240,
            )
        if response.status_code == 200:
            data = response.json()
            if "choices" not in data:
                last_err = RuntimeError(f"OpenRouter missing choices: {data}")
                time.sleep(2 * (attempt + 1))
                continue
            choice = data["choices"][0]
            msg = choice.get("message") or {}
            content = msg.get("content")
            if content is None:
                # Some providers put text in reasoning fields and leave content null.
                content = msg.get("reasoning") or msg.get("refusal") or ""
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            if not str(content).strip():
                last_err = RuntimeError(f"OpenRouter empty content: {data}")
                time.sleep(2 * (attempt + 1))
                continue
            text = clean_mermaid(str(content))
            finish = str(choice.get("finish_reason") or "").lower()
            if (
                (mermaid_looks_incomplete(text) or finish == "length")
                and incomplete_retries < 2
            ):
                incomplete_retries += 1
                cur_tokens = min(cur_tokens * 2, 16384)
                payload["messages"] = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    user_text
                                    + "\n\nCRITICAL: Output the COMPLETE Mermaid "
                                    "flowchart only (start with flowchart TD). "
                                    "Do not analyze, do not truncate, close every "
                                    "subgraph with end."
                                ),
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{media_type};base64,{img_b64}",
                                    "detail": detail,
                                },
                            },
                        ],
                    },
                ]
                print(
                    f"  ↳ incomplete Mermaid (finish={finish or 'n/a'}) "
                    f"— retry tokens={cur_tokens}"
                )
                time.sleep(1)
                continue
            return text
        print(f"Error Details (attempt {attempt + 1}): {response.text[:500]}")
        last_err = RuntimeError(
            f"{response.status_code} Client Error for OpenRouter: {response.text[:300]}"
        )
        # Back off on rate limits / transient provider errors.
        time.sleep(min(90, 8 * (attempt + 1)))
    assert last_err is not None
    raise last_err


def run_self_refine(image_path: Path, out_mmd: Path, debug_dir: Path) -> dict:
    """Run image-only pass-1 plus free-form refine pass; write Mermaid + debug."""
    debug_dir.mkdir(parents=True, exist_ok=True)
    out_mmd.parent.mkdir(parents=True, exist_ok=True)

    if out_mmd.exists():
        return {"ok": True, "cached": True, "timings": {}}

    t0 = time.perf_counter()
    pass1 = call_openrouter(
        image_path,
        "Generate the Mermaid flowchart code for this diagram.",
        SYSTEM_PROMPT_PASS1,
    )
    pass1_s = round(time.perf_counter() - t0, 3)

    t1 = time.perf_counter()
    refine_prompt = (
        "Here is your previous Mermaid output:\n\n"
        f"{pass1}\n\n"
        "Look at the image again and fix any mistakes. Output complete Mermaid only."
    )
    pass2 = call_openrouter(image_path, refine_prompt, SYSTEM_PROMPT_REFINE)
    refine_s = round(time.perf_counter() - t1, 3)

    out_mmd.write_text(pass2, encoding="utf-8")
    debug = {
        "image": image_path.name,
        "method": "Flowchart-SelfRefine",
        "pass1_mermaid": pass1,
        "mermaid_output": pass2,
        "timings": {"pass1_s": pass1_s, "refine_s": refine_s, "total_s": pass1_s + refine_s},
        "note": "Generic self-refine: no CV prior, no typed structural constraints.",
    }
    (debug_dir / f"{image_path.stem}_debug.json").write_text(
        __import__("json").dumps(debug, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {"ok": True, "cached": False, "timings": debug["timings"]}


def process_folder(
    img_dir: str,
    out_dir: str,
    language: str,
    stride: int = 4,
    stems: set[str] | None = None,
) -> None:
    """Process every stride-th image in a diagram folder."""
    img_path = Path(img_dir)
    out_path = Path(out_dir)
    if not img_path.exists():
        print(f"  Skipping {language}: {img_dir} not found")
        return

    images = sorted(list(img_path.glob("*.png")) + list(img_path.glob("*.jpg")))
    if stems is not None:
        images = [im for im in images if im.stem in stems]
    print(f"\n📁 SelfRefine {language.upper()} — {len(images)} images (stride={stride})")
    csv_path = out_path / "self_refine_timings.csv"
    out_path.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image", "language", "pass1_s", "refine_s", "total_s", "cached"]
        )
        if write_header:
            writer.writeheader()

        for i, img_file in enumerate(images):
            if stride > 1 and i % stride != 0:
                continue
            out_mmd = out_path / f"{img_file.stem}.mmd"
            debug_dir = out_path / img_file.stem
            try:
                result = run_self_refine(img_file, out_mmd, debug_dir)
                t = result.get("timings") or {}
                writer.writerow(
                    {
                        "image": img_file.name,
                        "language": language,
                        "pass1_s": t.get("pass1_s", ""),
                        "refine_s": t.get("refine_s", ""),
                        "total_s": t.get("total_s", ""),
                        "cached": result.get("cached", False),
                    }
                )
                tag = "cached" if result.get("cached") else f"total={t.get('total_s')}s"
                print(f"  ✓ {img_file.name} | {tag}")
            except Exception as exc:
                print(f"  [FAIL] {img_file.name} | {exc}")


def main() -> None:
    """CLI entry for the generic self-refine baseline."""
    global MODEL
    p = argparse.ArgumentParser(description="Generic self-refine baseline (no structural prior).")
    p.add_argument("--model-name", default="Claude-4.6")
    p.add_argument("--model", default=None)
    p.add_argument("--datasets", default="SeeTheFlow")
    p.add_argument("--splits", default="hard_no_sub,hard_sub")
    p.add_argument("--stride", type=int, default=4)
    p.add_argument(
        "--stems-file",
        default="",
        help="Optional text file of stems (one per line) to restrict the set",
    )
    args = p.parse_args()
    if args.model:
        MODEL = args.model

    stems: set[str] | None = None
    if args.stems_file:
        sp = Path(args.stems_file)
        if not sp.is_absolute():
            # self_refine_baseline.py lives in Codes/; parents[1] is repo root.
            candidate = Path(__file__).resolve().parents[1] / sp
            sp = candidate if candidate.exists() else Path.cwd() / sp
        stems = {
            ln.strip()
            for ln in sp.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")
        }

    dataset_splits = {
        "SeeTheFlow": [
            "easy_no_sub", "easy_sub", "medium_no_sub", "medium_sub",
            "hard_no_sub", "hard_sub",
        ],
        "Flow2Merm": [
            "Mermaid_train", "Mermaid_train_hard",
            "Mermaid_train_random", "Mermaid_train_hard_permuted",
        ],
        "Flowgen": [
            "flowgen-easy", "flowgen-easy-random", "flowgen-easy-permuted",
            "flowgen-hard", "flowgen-hard-random", "flowgen-hard-permuted",
        ],
        # Runner for the paired-Mermaid RealWorldHard evaluation diagrams.
        "RealWorldHard": [
            "real_hard",
        ],
        "RealWorldAll": [
            "all_sizes",
        ],
    }
    selected = [d.strip() for d in args.datasets.split(",") if d.strip()]
    split_filter = {s.strip() for s in args.splits.split(",") if s.strip()}

    for dataset in selected:
        difficulties = dataset_splits[dataset]
        if split_filter:
            difficulties = [d for d in difficulties if d in split_filter]
        for lang in difficulties:
            process_folder(
                img_dir=str(DATASET_ROOT / dataset / "Diagram" / lang),
                out_dir=str(
                    OUTPUT_ROOT
                    / args.model_name
                    / "Flowchart-SelfRefine"
                    / dataset
                    / lang
                ),
                language=lang,
                stride=args.stride,
                stems=stems,
            )


if __name__ == "__main__":
    main()
