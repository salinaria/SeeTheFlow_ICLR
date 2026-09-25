import os
import base64
import requests
import time
import json
from pathlib import Path
from PIL import Image
import io


# --- LOCAL CONNECTION SETTINGS ---
# Defaults target a local inference service; override them through environment variables.
INFERENCE_HOST = os.environ.get("FLOW_PROMPT_HOST", "localhost")
PORT = os.environ.get("FLOW_PROMPT_PORT", "11437")
MODEL = os.environ.get("FLOW_PROMPT_MODEL", "Qwen/Qwen2-7B-Instruct")
URL = f"http://{INFERENCE_HOST}:{PORT}/v1/chat/completions"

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

def encode_image(image_path: Path) -> tuple[str, str]:
    # 4096 is safer and much faster for VLM processing than 8000
    MAX_SIZE = 2048
    
    with Image.open(image_path) as img:
        # Convert to RGB if it's RGBA to avoid transparency issues in some providers
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
            
        w, h = img.size
        if max(w, h) > MAX_SIZE:
            scale = MAX_SIZE / float(max(w, h))
            new_size = (int(w * scale), int(h * scale))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
            print(f"      ↳ [RESIZE] {image_path.name} to {new_size}")

        buffer = io.BytesIO()
        # Using JPEG for photographs/complex images saves bandwidth, 
        # but PNG is better for sharp text in flowcharts.
        img.save(buffer, format="PNG")
        img_str = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
    return img_str


def call_qwen_local(image_path: Path):
    img_base64 = encode_image(image_path)
    url = f"http://{INFERENCE_HOST}:{PORT}/api/generate"
    
    payload = {
        "model": MODEL,
        "prompt": SYSTEM_PROMPT + "\n\nConvert this flowchart image to Mermaid code.",
        "images": [img_base64],
        "stream": False, # This tells the service to return one complete response
        "options": {
            "thinking": False,    # This is the correct key to kill CoT
            "temperature": 0.2,
            "num_predict": 4096, # Give it plenty of room to finish the code
            "temperature": 0.0,   # Keep it precise
            "num_ctx": 8192       # Give it plenty of context
        },
        "keep_alive": "5m" # Keep it in VRAM for the next image in the batch
    }

    # Increase timeout to 5 minutes for heavy models
    response = requests.post(url, json=payload, timeout=300, stream=True)
    response.raise_for_status()
    
    full_response = ""
    for line in response.iter_lines():
        if line:
            chunk = json.loads(line)
            full_response += chunk.get("response", "")
            if chunk.get("done"):
                break
                
    return full_response.strip()

def process_folder(img_dir: str, out_dir: str):
    img_path = Path(img_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    images = sorted(list(img_path.glob("*.png")) + list(img_path.glob("*.jpg")))
    print(f"🚀 Connected to {INFERENCE_HOST}:{PORT}. Processing {len(images)} images...")

    for i, img_file in enumerate(images):
        if i % 4 != 0:
            continue
            
        out_file = out_path / f"{img_file.stem}.mmd"
        if out_file.exists():
            print(f"  [SKIPPED] {img_file.name} already done")
            continue

        try:
            print(f"  [RUNNING] {img_file.name}...")
            start = time.perf_counter()
            
            mermaid_code = call_qwen_local(img_file)
            
            out_file.write_text(mermaid_code, encoding="utf-8")
            print(f"  [DONE]    {time.perf_counter() - start:.2f}s")
        except Exception as e:
            print(f"  [FAILED]  {img_file.name}: {e}")

if __name__ == "__main__":
    # Point these to your local paths in Philadelphia
    languages1 = [#"easy_no_sub", "easy_sub",
                #"medium_no_sub", "medium_sub",
                "hard_no_sub", "hard_sub"]
    DATASET1 = "SeeTheFlow"

    languages2 = ["Mermaid_train", "Mermaid_train_hard", "Mermaid_train_random", "Mermaid_train_hard_permuted"]
    DATASET2 = "Flow2Merm"

    languages3 = ["flowgen-easy", "flowgen-easy-random", "flowgen-easy-permuted",
                  "flowgen-hard", "flowgen-hard-random", "flowgen-hard-permuted"]
    DATASET3 = "Flowgen"

    for i in range(1,4):
        if i == 1:
            DATASET = DATASET1
            DIFFICULTIES = languages1
        # elif i == 2:
        #     DATASET = DATASET2
        #     DIFFICULTIES = languages2
        # elif i == 3:
        #     DATASET = DATASET3
        #     DIFFICULTIES = languages3
        
        for difficulty in DIFFICULTIES:
            process_folder(
                img_dir=f"Dataset/{DATASET}/Diagram/{difficulty}", 
                out_dir=f"Experiments/Llama-4/Flowchart-Baseline/{DATASET}/{difficulty}"
            )