from __future__ import annotations

import os
import base64
import re
import requests
from pathlib import Path
import time
from PIL import Image
import io
import base64


# Read credentials from the environment; never store API keys in source.
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
MODEL = "anthropic/claude-sonnet-4.6"

SYSTEM_PROMPT = """You are an expert Mermaid flowchart code generator.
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
- Generate ONLY the Mermaid code, nothing else, no markdown fences

Example output:
flowchart TD
    n1([Start])
    n1 --> n2[Validate Input]
    n2 --> n3{Valid?}
    n3 --> |Yes| n4[Process Data]
    n3 --> |No| n2
    n4 --> n5([End])"""



def preprocess_and_encode_image(image_path, max_dim=8000):
    with Image.open(image_path) as img:
        # Check if resizing is needed
        if max(img.size) > max_dim:
            # Calculate the scaling factor
            scale = max_dim / max(img.size)
            new_size = (int(img.width * scale), int(img.height * scale))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
            print(f"Resized {image_path} to {new_size}")

        # Save to buffer and encode
        buffer = io.BytesIO()
        # Keep format consistent or force PNG/JPEG
        img.save(buffer, format="PNG") 
        return base64.b64encode(buffer.getvalue()).decode('utf-8'), "image/png"



def call_openrouter(image_path: Path) -> str:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("Set OPENROUTER_API_KEY before calling OpenRouter.")

    img_b64, media_type = preprocess_and_encode_image(image_path)

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Generate the Mermaid flowchart code for this diagram."},
                    {"type": "image_url", "image_url": {
                        "url": f"data:{media_type};base64,{img_b64}",
                        "detail": "high"
                    }},
                ],
            },
        ],
        "max_tokens": 2048,
    }

    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=60,
    )
    if response.status_code != 200:
        print(f"Error Details: {response.text}")
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def process_folder(img_dir: str, out_dir: str, language: str):
    img_path = Path(img_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if not img_path.exists():
        print(f"  Skipping {language}: {img_dir} not found")
        return

    images = sorted(list(img_path.glob("*.png")) + list(img_path.glob("*.jpg")))
    print(f"\n📁 {language.upper()} — {len(images)} images")

    i = -1
    for img_file in images:
        i += 1
        if i % 4 != 0:
            continue
        
        
        out_file = out_path / f"{img_file.stem}.mmd"
        if out_file.exists():
            print(f"  [SKIP] {img_file.name} already done")
            continue

        try:
            start  = time.perf_counter()
            mermaid_code = call_openrouter(img_file)
            out_file.write_text(mermaid_code, encoding="utf-8")
            print(f"  [OK]   {img_file.name}")
            end = time.perf_counter()
            # in seconds
            duration_seconds = end - start
            print(f"  [TIME] {img_path.name} — {duration_seconds:.2f}s")

            log_path = os.path.join(out_dir,f"{lang}.csv")

            if not os.path.exists(log_path):
                with open(log_path, "w") as log_f:
                    log_f.write("filename,time_s\n")

            with open(log_path, "a") as log_f:
                log_f.write(f"{img_path.name},{duration_seconds:.2f}\n")

        except Exception as e:
            print(f"  [FAIL] {img_file.name} — {e}")


if __name__ == "__main__":
    
    languages1 = ["easy_no_sub", "easy_sub",
                "medium_no_sub", "medium_sub",
                "hard_no_sub", "hard_sub"]
    DATASET1 = "SeeTheFlow"

    languages2 = ["Mermaid_train", "Mermaid_train_hard", "Mermaid_train_random", "Mermaid_train_hard_permuted"]
    DATASET2 = "Flow2Merm"

    languages3 = ["flowgen-easy", "flowgen-easy-random", "flowgen-easy-permuted",
                  "flowgen-hard", "flowgen-hard-random", "flowgen-hard-permuted"]
    DATASET3 = "Flowgen"

    for i in range(1, 4):
        if i == 1:
            DIFFICULTIES = languages1
            DATASET = DATASET1
        elif i == 2:
           DIFFICULTIES = languages2
           DATASET = DATASET2
        elif i == 3:
           DIFFICULTIES = languages3
           DATASET = DATASET3
        for lang in DIFFICULTIES:
            process_folder(
                img_dir=f"Dataset/{DATASET}/Diagram/{lang}",
                out_dir=f"Experiments/Claude-4.6/Flowchart-Baseline/{DATASET}/{lang}",
                language=lang,
            )