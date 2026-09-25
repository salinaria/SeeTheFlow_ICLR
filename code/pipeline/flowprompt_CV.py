from __future__ import annotations
import os
import csv
import json
import re
import base64
import time
import requests
from pathlib import Path

from agents.cv_extractor import CVExtractor
from agents.local_text_extractor import LocalTextExtractor
from agents.pairing import pair_nodes, save_debug_image

# Read credentials from the environment; never store API keys in source.
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
MODEL = "openai/gpt-5.2-chat"

CSV_PATH = Path("experiments/flowchart_timings.csv")
CSV_FIELDS = ["image", "language", "cv_s", "ocr_s", "pairing_s", "vlm_s", "total_s"]


class DummyMetrics:
    def __init__(self):
        self.ok = True
        self.issues = []
        self.warnings = []


SYSTEM_PROMPT = """You are an expert Mermaid flowchart code generator.

You will receive:
1. A flowchart image — this is your PRIMARY source of truth
2. Pre-extracted nodes and edges — these come from OpenCV shape detection and EasyOCR

IMPORTANT — about the pre-extracted data:
- It is NOT 100% accurate. Treat it as a rough clue, not ground truth.
- Shape types may be misclassified (e.g. a diamond detected as rectangle)
- OCR text may be incomplete, misspelled, or garbled — you MUST correct it by reading the image
- Edges may be missing or have the wrong direction
- Always trust what you see in the image over what the extracted data says
- Complete and fix any text labels that look wrong or cut off

Your job: Look at the image carefully and generate valid Mermaid flowchart code.

Rules:
- Start with: flowchart TD
- Node shapes:
  * oval/start/end → node([label])
  * diamond/decision → node{label}
  * rectangle/process → node[label]
  * parallelogram/io → node[/label/]
  * terminals with no text → node(())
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

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def encode_image_base64(image_path: Path) -> tuple[str, str]:
    media_type = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(
        image_path.suffix.lower(), "image/png"
    )
    with open(image_path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode(), media_type


def build_user_prompt(prompt_nodes: list[dict], prompt_edges: list[dict], language: str) -> str:
    lines = [
        "=== PRE-EXTRACTED DATA (OpenCV + EasyOCR — may contain errors) ===\n",
        f"Language: {language}\n",
        f"NODES ({len(prompt_nodes)} detected):",
    ]
    for n in prompt_nodes:
        text = f'"{n["text_extracted"]}"' if n["text_extracted"].strip() else "(empty)"
        lines.append(f"  {n['id']} | shape={n['shape']} | text={text}")
    lines.append(f"\nEDGES ({len(prompt_edges)} detected):")
    if prompt_edges:
        for e in prompt_edges:
            lines.append(f"  {e['from_id']}  →  {e['to_id']}")
    else:
        lines.append("  (none detected)")
    lines += ["\n=== END OF PRE-EXTRACTED DATA ===", "\nNow look at the image and generate the Mermaid flowchart code."]
    return "\n".join(lines)


def call_openrouter(image_path: Path, prompt_nodes: list[dict], prompt_edges: list[dict], language: str) -> str:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("Set OPENROUTER_API_KEY before calling OpenRouter.")

    img_b64, media_type = encode_image_base64(image_path)
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": build_user_prompt(prompt_nodes, prompt_edges, language)},
                {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{img_b64}", "detail": "high"}},
            ]},
        ],
        "max_tokens": 2048,
    }
    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}", "Content-Type": "application/json"},
        json=payload, timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


# ---------------------------------------------------------------------------
# CSV timing helpers
# ---------------------------------------------------------------------------

def _init_csv():
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not CSV_PATH.exists():
        with open(CSV_PATH, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()


def _append_csv(row: dict):
    with open(CSV_PATH, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)


def _write_summary():
    """Append a TOTAL and AVERAGE row to the CSV."""
    rows = []
    with open(CSV_PATH, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = [r for r in reader if r["image"] not in ("TOTAL", "AVERAGE")]

    if not rows:
        return

    numeric = ["cv_s", "ocr_s", "pairing_s", "vlm_s", "total_s"]
    totals = {k: sum(float(r[k]) for r in rows if r[k]) for k in numeric}
    n = len(rows)

    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
        w.writerow({"image": "TOTAL",   "language": "", **{k: round(totals[k], 3) for k in numeric}})
        w.writerow({"image": "AVERAGE", "language": "", **{k: round(totals[k] / n, 3) for k in numeric}})


# ---------------------------------------------------------------------------
# Main processing function
# ---------------------------------------------------------------------------
def build_user_prompt(prompt_nodes: list[dict], prompt_edges: list[dict], language: str) -> str:
    lines = [
        "=== PRE-EXTRACTED DATA (OpenCV + EasyOCR — may contain errors) ===\n",
        f"Language: {language}\n",
        f"NODES ({len(prompt_nodes)} detected):",
    ]
    for n in prompt_nodes:
        text = f'"{n["text_extracted"]}"' if n["text_extracted"].strip() else "(empty)"
        # Spatially grounding the model with [x1, y1, x2, y2] coordinates
        lines.append(f"  {n['id']} | shape={n['shape']} | bbox={n['bbox']} | text={text}")
    
    lines.append(f"\nEDGES ({len(prompt_edges)} detected):")
    if prompt_edges:
        for e in prompt_edges:
            lines.append(f"  {e['from_id']}  →  {e['to_id']}")
    else:
        lines.append("  (none detected)")
    lines += ["\n=== END OF PRE-EXTRACTED DATA ===", "\nNow look at the image and generate the Mermaid flowchart code."]
    return "\n".join(lines)
    

def run_flowchart(
    image_path: Path,
    output_dir: Path,
    debug_dir: Path,
    language: str,
    text_extractor,
    cv_extractor: CVExtractor,
    has_terminals: bool = True,
    has_cylinders: bool = True,
    has_subgraphs: bool = True,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    out_mmd   = output_dir / f"{image_path.stem}.mmd"
    debug_img = debug_dir  / f"{image_path.stem}_cv_debug.png"
    mmd_exists = out_mmd.exists()


    timings: dict[str, float] = {}


    # 1. CV extraction
    t0 = time.perf_counter()
    cv_result = cv_extractor.extract(image_path, metrics=DummyMetrics())
    timings["cv_s"] = round(time.perf_counter() - t0, 3)
    if not cv_result.ok:
        return {"ok": False, "error": "CV Failed"}

    # 2. OCR
    t0 = time.perf_counter()
    all_words = text_extractor.extract_text_global(image_path, debug_dir, language)
    timings["ocr_s"] = round(time.perf_counter() - t0, 3)

    # 3. Pairing
    t0 = time.perf_counter()
    paired_nodes, valid_node_ids, derived_edges, subgraph_info = pair_nodes(
        cv_result,
        all_words,
        image_path=image_path,
        diagram_type="flowchart",
        cv_extractor=cv_extractor,
        debug_dir=debug_dir,
        language=language,
        has_terminals=has_terminals,
        has_cylinders=has_cylinders,
        has_subgraphs=has_subgraphs,
    )
    timings["pairing_s"] = round(time.perf_counter() - t0, 3)

    prompt_nodes = [{k: n[k] for k in ["id", "shape", "text_extracted", "bbox"]} for n in paired_nodes]
    prompt_edges = [{"from_id": e["from_id"], "to_id": e["to_id"]} for e in derived_edges if e["from_id"] in valid_node_ids and e["to_id"] in valid_node_ids]

    #print(prompt_nodes)

    # 4. Debug image
    save_debug_image(image_path, cv_result, paired_nodes, language, debug_img, derived_edges)

    # 5. VLM call (skip if cached)
    t0 = time.perf_counter()
    if mmd_exists:
        print(f"      ↳ [CACHED] .mmd exists — skipping VLM call")
        mermaid_code = out_mmd.read_text(encoding="utf-8")
    else:
        mermaid_code = call_openrouter(image_path, prompt_nodes, prompt_edges, language)
        out_mmd.write_text(mermaid_code, encoding="utf-8")
    timings["vlm_s"] = round(time.perf_counter() - t0, 3)

    timings["total_s"] = round(sum(timings.values()), 3)

    # 6. Debug JSON
    debug_json = debug_dir / f"{image_path.stem}_debug.json"
    debug_data = {
        "image":    image_path.name,
        "language": language,
        "timings":  timings,
        "cv_extraction": {
            "nodes_detected": len(paired_nodes),
            "edges_detected": len(prompt_edges),
            "nodes": prompt_nodes,
            "edges": prompt_edges,
        },
        "mermaid_output": mermaid_code,
    }
    with open(debug_json, "w", encoding="utf-8") as f:
        json.dump(debug_data, f, indent=2, ensure_ascii=False)

    return {"ok": True, "timings": timings}


# ---------------------------------------------------------------------------
# Folder runner
# ---------------------------------------------------------------------------

def process_eval_folder(
    img_dir: str,
    out_dir: str,
    diagram_type: str,
    language: str,
    has_terminals: bool = True,
    has_cylinders: bool = True,
    has_subgraphs: bool = True,
):
    global CSV_PATH
    img_path = Path(img_dir)
    out_path = Path(out_dir)
    if not img_path.exists():
        return

    CSV_PATH = out_path / "timings.csv"
    images = sorted(list(img_path.glob("*.png")) + list(img_path.glob("*.jpg")))
    print(f"\n📁 Processing {len(images)} {language.upper()} {diagram_type.upper()} diagrams...")
    print(f"   Features: terminals={has_terminals}  cylinders={has_cylinders}  subgraphs={has_subgraphs}")

    _init_csv()
    text_extractor = LocalTextExtractor()
    cv_extractor   = CVExtractor()

    for i, img_file in enumerate(images):
        if i % 8 != 0:
            continue

        debug_dir = out_path / img_file.stem

        if debug_dir.exists():
            print(f"  ⏭️ Skipping {img_file.name} (already exists)")
            continue

        try:
            result = run_flowchart(
                image_path=img_file,
                output_dir=out_path,
                debug_dir=debug_dir,
                language=language,
                text_extractor=text_extractor,
                cv_extractor=cv_extractor,
                has_terminals=has_terminals,
                has_cylinders=has_cylinders,
                has_subgraphs=has_subgraphs,
            )
            if result["ok"]:
                t = result["timings"]
                print(f"  ✓ {img_file.name} | cv={t['cv_s']}s ocr={t['ocr_s']}s "
                      f"pair={t['pairing_s']}s vlm={t['vlm_s']}s total={t['total_s']}s")
                _append_csv({"image": img_file.name, "language": language, **t})
            else:
                print(f"  [FAIL] {img_file.name} | {result.get('error')}")
        except Exception as e:
            import traceback
            print(f"  [CRASH] {img_file.name} | {e}")
            traceback.print_exc()

    _write_summary()
    print(f"\n📊 Timings saved to {CSV_PATH}")


if __name__ == "__main__":
    print("🚀 Starting Flowchart Processing...")

    languages1 = [#"easy_no_sub", "easy_sub",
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
            process_eval_folder(
                img_dir=f"Dataset/{DATASET}/Diagram/{lang}",
                out_dir=f"Experiments/Flowchart-CV/{DATASET}/{lang}",
                diagram_type="flowchart",
                language=lang,
                has_terminals=True,
                has_cylinders=True,
                has_subgraphs=("no_sub" not in lang),
            )