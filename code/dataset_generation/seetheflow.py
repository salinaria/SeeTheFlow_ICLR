import csv
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

# Runtime configuration. Secrets must be supplied through environment variables.
# Paths resolve inside this release folder (dataset/), independent of the shell cwd.
_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
from paths import DATASET_ROOT  # noqa: E402

CONFIG = {
    "API_KEY": os.environ.get("OPENROUTER_API_KEY"),
    "INPUT_CSV": str(DATASET_ROOT / "SeeTheFlow" / "List_of_200_Contexts.csv"),
    "OUTPUT_DIR": str(DATASET_ROOT / "SeeTheFlow"),
    "MODEL": "openai/gpt-5.2-chat",
    "WORKERS": 4,
    "START_INDEX": 0,
    "END_INDEX": None,
    "RETRY_DELAY": 5,
    "MAX_RETRIES": 2
}

# ── batch specifications ───────────────────────────────────────────────────────
BATCHES = [
    {"name": "easy_no_sub",   "min_nodes": 15, "min_edges": 15, "subgraphs": False},
    {"name": "easy_sub",      "min_nodes": 15, "min_edges": 15, "subgraphs": True},
    {"name": "medium_no_sub", "min_nodes": 25, "min_edges": 25, "subgraphs": False},
    {"name": "medium_sub",    "min_nodes": 25, "min_edges": 25, "subgraphs": True},
    {"name": "hard_no_sub",   "min_nodes": 35, "min_edges": 35, "subgraphs": False},
    {"name": "hard_sub",      "min_nodes": 35, "min_edges": 35, "subgraphs": True},
]

def build_prompt(context: str, batch: dict) -> str:
    subgraph_instruction = (
        "Use Mermaid `subgraph` blocks to logically group related phases "
        "(at least 2-3 subgraphs) with clear titles. IMPORTANT: Not all nodes "
        "should be inside subgraphs; leave some nodes (like global triggers, "
        "databases, or final exits) independent and outside any blocks."
        if batch["subgraphs"]
        else "Do NOT use any `subgraph` blocks."
    )

    return f"""You are an expert process architect. Create a natural, comprehensive Mermaid flowchart for: **{context}**

### Strict Output Rules:
- **Language**: Use ONLY English. No Arabic, no non-English characters in labels or comments.
- **Format**: Return ONLY the raw Mermaid code block. No explanations.

### Structural Requirements:
- **Size**: Minimum {batch['min_nodes']} distinct nodes and {batch['min_edges']} connections.
- **Organization**: {subgraph_instruction}
- **Syntax**: Use `flowchart TD`. Define content once: `ID[Label]`, then connect: `ID1 --> ID2`.

### Visual Diversity (Mandatory Shapes):
- **Terminals**: `([Stadiums])` for Start/End. 
- **Empty Terminals**: `([ ])`.
- **Actions/Steps**: `[Rectangles]`.
- **Decisions**: `{{Diamonds}}`.
- **Data/IO**: `[/Parallelograms/]`.
- **Databases**: `[(Cylinders)]`.
- **Subroutines**: `[[Double-bordered rectangles]]`.

### Natural Labeling & 50/50 Rules:
- **Labeling**: 50% descriptive sentences, 50% short technical labels.
- **Edges**: 50% of connections must have labels (e.g., -- Yes -->, -- Success -->, -- Error -->).
- **Tone**: Professional, active English. Avoid robotic "Step 1" prefixes."""

# ── OpenRouter call ────────────────────────────────────────────────────────────
def call_openrouter(prompt: str) -> str:
    if not CONFIG["API_KEY"]:
        raise RuntimeError("Set OPENROUTER_API_KEY before calling OpenRouter.")

    headers = {
        "Authorization": f"Bearer {CONFIG['API_KEY']}",
        "Content-Type": "application/json",
        "X-Title": "Natural Mermaid Generator",
    }
    payload = {
        "model": CONFIG["MODEL"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.75,
        "max_tokens": 4096,
    }
    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=180,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]

# ── Mermaid extractor ──────────────────────────────────────────────────────────
def extract_mermaid(raw: str) -> str:
    match = re.search(r"```mermaid\s*([\s\S]*?)```", raw)
    if match:
        return match.group(1).strip()
    match = re.search(r"(flowchart\s+(?:TD|LR|TB|RL|BT)[\s\S]+)", raw)
    if match:
        return match.group(1).strip()
    return raw.strip()

# ── validator ──────────────────────────────────────────────────────────────────
def validate_mermaid(code: str, batch: dict) -> dict:
    issues = []
    
    # Count subgraphs
    n_subgraphs = len(re.findall(r"\bsubgraph\b", code, re.IGNORECASE))
    
    # 1. Find all potential IDs (words before a shape or arrow)
    pattern = r"^\s*([A-Za-z0-9_]+)(?=\s*(?:\[|\(|\{|\/|\\|-->|---|==+>|-.->))"
    found_ids = re.findall(pattern, code, re.MULTILINE)
    
    # 2. Catch IDs on the RIGHT side of arrows
    right_side_ids = re.findall(r"(?:-->|---|==+>|-.->)\s*([A-Za-z0-9_]+)", code)
    
    all_found_ids = set(found_ids) | set(right_side_ids)
    
    reserved = {
        "flowchart", "subgraph", "end", "TD", "LR", "TB", "RL", "BT", 
        "graph", "style", "classDef", "click", "direction"
    }
    final_ids = all_found_ids - reserved
    
    n_nodes = len(final_ids)
    edge_lines = re.findall(r"-->|---|\.->|==+>", code)
    n_edges = len(edge_lines)

    if n_nodes < batch["min_nodes"]:
        issues.append(f"Nodes: {n_nodes}/{batch['min_nodes']}")
    if n_edges < batch["min_edges"]:
        issues.append(f"Edges: {n_edges}/{batch['min_edges']}")
    if batch["subgraphs"] and n_subgraphs == 0:
        issues.append("No subgraphs")

    return {
        "ok": len(issues) == 0, 
        "nodes": n_nodes, 
        "edges": n_edges, 
        "subgraphs": n_subgraphs, 
        "issues": issues
    }

# ── single context processor ───────────────────────────────────────────────────
def process_context(idx: int, context: str) -> dict:
    result = {"index": idx, "context": context, "charts": {}}
    for batch in BATCHES:
        prompt = build_prompt(context, batch)
        last_error = None
        for attempt in range(1, CONFIG["MAX_RETRIES"] + 1):
            try:
                raw = call_openrouter(prompt)
                code = extract_mermaid(raw)
                validation = validate_mermaid(code, batch)
                result["charts"][batch["name"]] = {
                    "mermaid": code,
                    "validation": validation,
                    "attempt": attempt,
                }
                break
            except Exception as exc:
                last_error = str(exc)
                if attempt < CONFIG["MAX_RETRIES"]:
                    time.sleep(CONFIG["RETRY_DELAY"])
        else:
            result["charts"][batch["name"]] = {
                "mermaid": None,
                "validation": {"ok": False, "issues": [f"Error: {last_error}"]},
                "attempt": CONFIG["MAX_RETRIES"]
            }
    return result

# ── Saving Logic ───────────────────────────────────────────────────────────────
def save_result(result: dict, output_dir: Path, master_fh, csv_fh, csv_lock) -> None:
    # 1. Create a safe filename from the context
    safe_name = re.sub(r"[^\w\- ]", "", result["context"]).strip().replace(" ", "_")
    
    # 2. Iterate through each batch result
    for batch_name, chart_data in result["charts"].items():
        mermaid_code = chart_data.get("mermaid")
        
        # Only save if there is actual code to save
        if mermaid_code and mermaid_code.strip():
            # Create category folder (e.g., Dataset/SeeTheFlow/easy_sub)
            folder = output_dir / batch_name
            folder.mkdir(parents=True, exist_ok=True)
            
            # Define file path: e.g., 001_Volleyball_Tournament.mmd
            mmd_file = folder / f"{result['index']:03d}_{safe_name}.mmd"
            
            try:
                mmd_file.write_text(mermaid_code, encoding="utf-8")
                # Optional: print(f" Saved: {mmd_file.name}") # Debug line
            except Exception as e:
                print(f"Failed to write file {mmd_file}: {e}")

    # 3. Save Metadata JSON (Individual row logs)
    meta_dir = output_dir / "metadata"
    meta_dir.mkdir(exist_ok=True)
    meta_file = meta_dir / f"{result['index']:03d}.json"
    meta_file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Master JSONL (Append only)
    master_fh.write(json.dumps(result, ensure_ascii=False) + "\n")
    master_fh.flush()

    # 5. CSV Statistics Row
    rows = []
    # Map the batch names to their original config for the CSV
    batch_meta = {b["name"]: b for b in BATCHES}
    
    for b_name, chart in result["charts"].items():
        v = chart.get("validation", {})
        code = chart.get("mermaid") or ""
        
        rows.append({
            "index": result["index"], 
            "context": result["context"], 
            "batch": b_name,
            "difficulty": b_name.split("_")[0], 
            "subgraphs_required": batch_meta[b_name]["subgraphs"],
            "subgraphs_detected": v.get("subgraphs", 0),
            "nodes_detected": v.get("nodes", 0), 
            "edges_detected": v.get("edges", 0),
            "validation_ok": v.get("ok", False), 
            "issues": " | ".join(v.get("issues", [])),
            "mermaid_char_length": len(code)
        })
    
    with csv_lock:
        writer = csv.DictWriter(csv_fh, fieldnames=rows[0].keys())
        if csv_fh.tell() == 0: 
            writer.writeheader()
        writer.writerows(rows)
        csv_fh.flush()
                
# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    input_path = Path(CONFIG["INPUT_CSV"])
    if not input_path.exists():
        print(f"File not found: {input_path}")
        return

    contexts = []
    with open(input_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ctx = row.get("Context") or row.get("context") or list(row.values())[0]
            contexts.append(ctx.strip())

    limit = CONFIG["END_INDEX"] if CONFIG["END_INDEX"] is not None else len(contexts)
    indices = list(range(CONFIG["START_INDEX"], limit))

    out_dir = Path(CONFIG["OUTPUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- NEW: Load already processed indices ---
    processed_indices = set()
    master_log_path = out_dir / "master_log.jsonl"
    if master_log_path.exists():
        with open(master_log_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    processed_indices.add(data.get("index"))
                except:
                    continue

    # Filter contexts
    filtered = [(i, contexts[i]) for i in indices if i not in processed_indices]

    print(f"Skipping {len(indices) - len(filtered)} already processed rows.")
    print(f"Processing {len(filtered)} remaining rows.")

    csv_lock = threading.Lock()
    with open(master_log_path, "a", encoding="utf-8") as m_fh, \
         open(out_dir / "stats_report.csv", "a", newline="", encoding="utf-8") as c_fh:

        with ThreadPoolExecutor(max_workers=CONFIG["WORKERS"]) as pool:
            futures = {
                pool.submit(process_context, gidx, ctx): (gidx, ctx)
                for gidx, ctx in filtered
            }

            for i, future in enumerate(as_completed(futures), 1):
                gidx, ctx = futures[future]
                try:
                    res = future.result()
                    save_result(res, out_dir, m_fh, c_fh, csv_lock)
                    valid_c = sum(1 for c in res["charts"].values() if c["validation"]["ok"])
                    print(f"[{i}/{len(futures)}] Processed #{gidx}: {ctx[:20]}... ({valid_c}/6 Valid)")
                except Exception as e:
                    print(f"Critical failure on row {gidx}: {e}")

if __name__ == "__main__":
    main()