"""
Run flowchart-to-Mermaid generation on selected dataset splits.

This script sends diagram images to one or more OpenAI-
compatible endpoints and writes predictions under runs/Flowchart-F2M
with 1/N sampling support.
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import time
from pathlib import Path
import sys

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
from paths import DATASET_ROOT, OUTPUT_ROOT  # noqa: E402

import requests
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

try:
    from peft import PeftModel
except ImportError:  # pragma: no cover - optional dependency at runtime
    PeftModel = None


SYSTEM_PROMPT = """You are an expert Mermaid flowchart code generator.
You will receive a flowchart image.

Your job: Look at the image carefully and generate valid Mermaid flowchart code.

Rules:
- Start with: flowchart TD
- Node shapes:
  * oval/start/end -> node([label])
  * diamond/decision -> node{label}
  * rectangle/process -> node[label]
  * parallelogram/io -> node[/label/]
  * terminals with no text -> node(())
  * cylinders/databases -> node[(label)]
  * subgraphs: subgraph name ... end
- Edges with labels: --> |label|
- Node IDs: use simple n1, n2, n3...
- Generate ONLY the Mermaid code, nothing else, no markdown fences
- Use only text visible in the image; do not invent domain templates.
- If text is unreadable, use short placeholder UNREADABLE.
"""

SEGMENTATION_PIPE = None
TEXT_PIPE = None
TEXT_TOKENIZER = None
TEXT_MODEL = None
SEGMENTATION_DEVICE = None


def encode_image(image_path: Path, max_size: int = 2048) -> str:
    """Load and resize image safely, then return base64 PNG payload."""
    with Image.open(image_path) as img:
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        width, height = img.size
        if max(width, height) > max_size:
            scale = max_size / float(max(width, height))
            resized = (int(width * scale), int(height * scale))
            img = img.resize(resized, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _init_hf_pipelines(seg_model: str) -> object:
    """Initialize and cache local Hugging Face pipelines for two-stage inference."""
    global SEGMENTATION_PIPE, SEGMENTATION_DEVICE
    if SEGMENTATION_PIPE is None:
        # Keep segmentation on CPU for stability on hosts where GPU execution has
        # been failing with CUDA launch errors for this checkpoint.
        SEGMENTATION_DEVICE = -1
        SEGMENTATION_PIPE = pipeline("image-segmentation", model=seg_model, device=SEGMENTATION_DEVICE)
    return SEGMENTATION_PIPE


def _rebuild_segmentation_cpu(seg_model: str) -> object:
    """Rebuild segmentation pipeline on CPU after GPU runtime failures."""
    global SEGMENTATION_PIPE, SEGMENTATION_DEVICE
    SEGMENTATION_DEVICE = -1
    SEGMENTATION_PIPE = pipeline("image-segmentation", model=seg_model, device=-1)
    return SEGMENTATION_PIPE


def _init_text_generation(
    text_model: str, text_base_model: str | None = "Qwen/Qwen2-7B-Instruct"
) -> tuple:
    """Load text generation model; supports LoRA adapter repos via PEFT."""
    global TEXT_PIPE, TEXT_MODEL, TEXT_TOKENIZER
    if TEXT_MODEL is not None and TEXT_TOKENIZER is not None:
        return TEXT_MODEL, TEXT_TOKENIZER
    if text_base_model:
        if PeftModel is None:
            raise RuntimeError(
                "peft is required to load adapter-style text model. Install with: pip install peft"
            )
        tokenizer = AutoTokenizer.from_pretrained(text_base_model)
        base = AutoModelForCausalLM.from_pretrained(
            text_base_model,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )
        model = PeftModel.from_pretrained(base, text_model)
        TEXT_MODEL, TEXT_TOKENIZER = model, tokenizer
        return TEXT_MODEL, TEXT_TOKENIZER
    if TEXT_PIPE is None:
        TEXT_PIPE = pipeline("text-generation", model=text_model)
    return TEXT_PIPE, None


def _summarize_segments(segmentation_output: list[dict]) -> str:
    """Create a compact textual summary from segmentation predictions."""
    label_counts: dict[str, int] = {}
    for item in segmentation_output:
        label = str(item.get("label", "unknown"))
        label_counts[label] = label_counts.get(label, 0) + 1
    if not label_counts:
        return "No objects detected."
    parts = [f"{label}: {count}" for label, count in sorted(label_counts.items())]
    return "Detected elements -> " + ", ".join(parts)


def _clean_mermaid_output(text: str) -> str:
    """Extract normalized Mermaid block from model output."""
    cleaned = text.strip().replace("```mermaid", "```")
    if "flowchart TD" not in cleaned:
        return cleaned
    start = cleaned.find("flowchart TD")
    candidate = cleaned[start:]
    if "```" in candidate:
        candidate = candidate.split("```", 1)[0]
    return candidate.strip()


def call_model(
    image_path: Path,
    host: str,
    port: str,
    model: str,
    timeout: int,
    api_key: str | None = None,
    lora_adapter: str | None = None,
    backend: str = "openai",
    seg_model: str = "MananSuri27/finetune-instance-segmentation-flowchartseg-mask2former_20epochs_a6000",
    text_model: str = "MananSuri27/Qwen2-7b-instruct-sft-flowchart",
    text_base_model: str | None = "Qwen/Qwen2-7B-Instruct",
) -> str:
    """Send one image to either OpenAI-compatible API or Ollama."""
    if backend == "hf_two_stage":
        segmentation_pipe = _init_hf_pipelines(seg_model=seg_model)
        try:
            segmentation_output = segmentation_pipe(str(image_path))
        except RuntimeError as exc:
            if "CUDA error" not in str(exc):
                raise
            # Fallback for GPU instability on some hosts.
            segmentation_pipe = _rebuild_segmentation_cpu(seg_model=seg_model)
            segmentation_output = segmentation_pipe(str(image_path))
        seg_summary = _summarize_segments(segmentation_output)
        text_prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            "The following image segmentation summary comes from a flowchart image.\n"
            f"{seg_summary}\n\n"
            "Generate the Mermaid flowchart code."
        )
        text_generator, tokenizer = _init_text_generation(
            text_model=text_model, text_base_model=text_base_model
        )
        if tokenizer is None:
            generated = text_generator(text_prompt, max_new_tokens=1024, do_sample=False)
            result = generated[0]["generated_text"]
            raw = result[len(text_prompt) :].strip() if result.startswith(text_prompt) else result.strip()
            return _clean_mermaid_output(raw)

        inputs = tokenizer(text_prompt, return_tensors="pt").to(text_generator.device)
        with torch.no_grad():
            outputs = text_generator.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=False,
                temperature=0.0,
                pad_token_id=tokenizer.eos_token_id,
            )
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Keep only the generated tail if the pipeline echoed the prompt.
        raw = result[len(text_prompt) :].strip() if result.startswith(text_prompt) else result.strip()
        return _clean_mermaid_output(raw)

    image_b64 = encode_image(image_path)
    if backend == "ollama":
        url = f"http://{host}:{port}/api/generate"
        payload = {
            "model": model,
            "prompt": SYSTEM_PROMPT + "\n\nConvert this flowchart image to Mermaid code.",
            "images": [image_b64],
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 4096, "num_ctx": 8192},
            "keep_alive": "5m",
        }
        response = requests.post(url, json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        return _clean_mermaid_output(data.get("response", ""))

    url = f"http://{host}:{port}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Read the image and output Mermaid only. "
                            "Do not invent steps not present in the image."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}", "detail": "high"}},
                ],
            },
        ],
        "temperature": 0.0,
        "max_tokens": 4096,
    }
    if lora_adapter and model != lora_adapter:
        # vLLM deployments can expose LoRA selection with different request
        # keys depending on version/config. Send both common variants.
        payload["extra_body"] = {"lora_adapter": lora_adapter}
        payload["lora_request"] = {"lora_name": lora_adapter}

    response = requests.post(url, json=payload, headers=headers, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    return _clean_mermaid_output(data["choices"][0]["message"]["content"])


def process_split(
    image_dir: Path,
    output_dir: Path,
    ports: list[str],
    model: str,
    host: str = "localhost",
    sample_stride: int = 8,
    timeout: int = 300,
    api_key: str | None = None,
    lora_adapter: str | None = None,
    backend: str = "openai",
    seg_model: str = "MananSuri27/finetune-instance-segmentation-flowchartseg-mask2former_20epochs_a6000",
    text_model: str = "MananSuri27/Qwen2-7b-instruct-sft-flowchart",
    text_base_model: str | None = "Qwen/Qwen2-7B-Instruct",
) -> None:
    """Process one split by sampling every Nth image and writing .mmd outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(list(image_dir.glob("*.png")) + list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.jpeg")))
    print(f"Processing {image_dir} -> {output_dir} ({len(images)} images, stride={sample_stride})")

    for idx, image_path in enumerate(images):
        if sample_stride > 1 and idx % sample_stride != 0:
            continue
        output_file = output_dir / f"{image_path.stem}.mmd"
        if output_file.exists():
            print(f"  [SKIP] {output_file.name} exists")
            continue

        port = ports[idx % len(ports)] if ports else "local"
        start = time.perf_counter()
        try:
            result = call_model(
                image_path=image_path,
                host=host,
                port=port,
                model=model,
                timeout=timeout,
                api_key=api_key,
                lora_adapter=lora_adapter,
                backend=backend,
                seg_model=seg_model,
                text_model=text_model,
                text_base_model=text_base_model,
            )
            output_file.write_text(result, encoding="utf-8")
            print(f"  [OK]   {image_path.name} via {host}:{port} in {time.perf_counter() - start:.1f}s")
        except Exception as exc:
            print(f"  [ERR]  {image_path.name} via {host}:{port}: {exc}")


def main() -> None:
    """Run 1/8 batch generation for SeeTheFlow and Flowgen splits."""
    parser = argparse.ArgumentParser(description="Flowchart -> Mermaid batch runner.")
    parser.add_argument("--host", default="localhost", help="Inference host serving /v1/chat/completions.")
    parser.add_argument(
        "--ports",
        nargs="+",
        default=[],
        help="One or more inference ports. Not needed for hf_two_stage backend.",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2-7B-Instruct",
        help="Model name exposed by the OpenAI-compatible endpoint.",
    )
    parser.add_argument("--stride", type=int, default=8, help="Sample every Nth image (8 means 1/8).")
    parser.add_argument("--timeout", type=int, default=300, help="HTTP timeout in seconds per image.")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("INFERENCE_API_KEY"),
        help="Optional API key; defaults to INFERENCE_API_KEY if set.",
    )
    parser.add_argument(
        "--lora-adapter",
        default="flowchart",
        help="Optional served LoRA adapter name (e.g. 'flowchart').",
    )
    parser.add_argument(
        "--backend",
        choices=["openai", "ollama", "hf_two_stage"],
        default="openai",
        help="Inference API backend type.",
    )
    parser.add_argument(
        "--seg-model",
        default="MananSuri27/finetune-instance-segmentation-flowchartseg-mask2former_20epochs_a6000",
        help="Segmentation model id for hf_two_stage backend.",
    )
    parser.add_argument(
        "--text-model",
        default="MananSuri27/Qwen2-7b-instruct-sft-flowchart",
        help="Text generation model id for hf_two_stage backend.",
    )
    parser.add_argument(
        "--text-base-model",
        default="Qwen/Qwen2-7B-Instruct",
        help="Base model id used when --text-model is an adapter-style repo.",
    )
    args = parser.parse_args()
    if args.backend in {"openai", "ollama"} and not args.ports:
        parser.error("--ports is required for openai/ollama backends.")

    datasets = {
        "SeeTheFlow": ["easy_no_sub", "easy_sub", "medium_no_sub", "medium_sub", "hard_no_sub", "hard_sub"],
        "Flowgen": [
            "flowgen-easy",
            "flowgen-easy-random",
            "flowgen-easy-permuted",
            "flowgen-hard",
            "flowgen-hard-random",
            "flowgen-hard-permuted",
        ],
    }

    for dataset, splits in datasets.items():
        for split in splits:
            process_split(
                image_dir=DATASET_ROOT / dataset / "Diagram" / split,
                output_dir=OUTPUT_ROOT / "Flowchart-F2M" / dataset / split,
                ports=args.ports,
                model=args.model,
                host=args.host,
                sample_stride=max(1, args.stride),
                timeout=args.timeout,
                api_key=args.api_key,
                lora_adapter=args.lora_adapter,
                backend=args.backend,
                seg_model=args.seg_model,
                text_model=args.text_model,
                text_base_model=args.text_base_model,
            )


if __name__ == "__main__":
    main()
