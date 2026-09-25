from __future__ import annotations
import os
import csv
import json
import re
import difflib
import time
import cv2
from pathlib import Path
import numpy as np
from PIL import Image
import arabic_reshaper
from bidi.algorithm import get_display

from agents.cv_extractor import CVExtractor
from agents.local_text_extractor import LocalTextExtractor
from agents.pairing import pair_nodes, save_debug_image
from flow_generator import generate_flowchart

Image.MAX_IMAGE_PIXELS = 130000000

CSV_FIELDS = ["image", "language", "cv_s", "ocr_s", "pairing_s", "gen_s", "total_s"]
CSV_PATH: Path = Path("Experiments/local_timings.csv")  # overridden per run


class DummyMetrics:
    def __init__(self):
        self.ok = True
        self.issues = []
        self.warnings = []


def _init_csv():
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not CSV_PATH.exists():
        with open(CSV_PATH, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()


def _append_csv(row: dict):
    with open(CSV_PATH, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)


def _write_summary():
    rows = []
    with open(CSV_PATH, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = [r for r in reader if r["image"] not in ("TOTAL", "AVERAGE")]
    if not rows:
        return
    numeric = [f for f in CSV_FIELDS if f not in ("image", "language")]
    totals = {k: sum(float(r[k]) for r in rows if r.get(k)) for k in numeric}
    n = len(rows)
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
        w.writerow({"image": "TOTAL",   "language": "", **{k: round(totals[k], 3) for k in numeric}})
        w.writerow({"image": "AVERAGE", "language": "", **{k: round(totals[k] / n, 3) for k in numeric}})


def normalize_text(text: str) -> str:
    if not text: return ""
    return re.sub(r'[^\w\s]', '', text).lower().strip().replace('\n', ' ')


def text_similarity(gt: str, ext: str) -> float:
    gt_norm = normalize_text(gt)
    ext_norm = normalize_text(ext)
    if not gt_norm or not ext_norm: return 0.0
    if gt_norm in ext_norm or ext_norm in gt_norm: return 1.0
    return difflib.SequenceMatcher(None, gt_norm, ext_norm).ratio()


def get_ground_truth_texts(gt_path: Path, diagram_type: str) -> list[str]:
    if not gt_path.exists(): return []
    texts = []
    try:
        if diagram_type == "erd" and gt_path.suffix == ".json":
            with open(gt_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for entity, edata in data.get("entities", {}).items():
                texts.append(entity)
                texts.extend(edata.get("attributes", []))
            for rel in data.get("relationships", []):
                texts.append(rel.get("name", ""))
        elif diagram_type == "flowchart" and gt_path.suffix in [".mmd", ".mermaid"]:
            with open(gt_path, "r", encoding="utf-8") as f:
                content = f.read()
            matches = re.findall(r'(?:\[|\{|\(|>)(?:"?)([^"\[\]\{\}\(\)<>]+)(?:"?)(?:\]|\}|\)|<)', content)
            texts = [m.strip() for m in matches if m.strip()]
    except Exception:
        pass
    return texts


def run_local_eval(
    image_path: Path,
    gt_path: Path,
    output_dir: Path,
    diagram_type: str,
    language: str,
    text_extractor,
    cv_extractor: CVExtractor,
    has_terminals: bool = True,
    has_cylinders: bool = True,
    has_subgraphs: bool = True,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    # 1. CV extraction
    t0 = time.perf_counter()
    cv_result = cv_extractor.extract(image_path, metrics=DummyMetrics())
    timings["cv_s"] = round(time.perf_counter() - t0, 3)
    if not cv_result.ok:
        return {"ok": False, "error": "CV Failed"}

    # 2. OCR
    t0 = time.perf_counter()
    all_words = text_extractor.extract_text_global(image_path, output_dir, language)
    timings["ocr_s"] = round(time.perf_counter() - t0, 3)

    # 3. Pairing
    t0 = time.perf_counter()
    paired_nodes, valid_node_ids, derived_edges, subgraph_info = pair_nodes(
        cv_result, all_words,
        image_path=image_path,
        diagram_type=diagram_type,
        cv_extractor=cv_extractor,
        has_terminals=has_terminals,
        has_cylinders=has_cylinders,
        has_subgraphs=has_subgraphs,
    )
    timings["pairing_s"] = round(time.perf_counter() - t0, 3)

    extracted_full_texts = [n["text_extracted"] for n in paired_nodes]

    # 4. Debug image
    save_debug_image(image_path, cv_result, paired_nodes, language,
                     output_dir / f"{image_path.stem}_eval.png", derived_edges=derived_edges)

    # 5. Generate Mermaid
    t0 = time.perf_counter()
    gen_dir = output_dir / "generated"
    (gen_dir / "raw").mkdir(parents=True, exist_ok=True)
    (gen_dir / "clean").mkdir(parents=True, exist_ok=True)
    if diagram_type == "flowchart":
        generate_flowchart(paired_nodes, derived_edges, image_path, gen_dir, subgraph_info)
    
    timings["gen_s"] = round(time.perf_counter() - t0, 3)
    timings["total_s"] = round(sum(timings.values()), 3)

    # 6. Evaluate against Ground Truth
    gt_texts = get_ground_truth_texts(gt_path, diagram_type)
    matched = 0
    matched_list = []
    for gt in gt_texts:
        match_found = False
        for ext in extracted_full_texts:
            if text_similarity(gt, ext) > 0.75:
                matched += 1
                matched_list.append({"gt": gt, "extracted": ext})
                match_found = True
                break
        if not match_found:
            matched_list.append({"gt": gt, "extracted": None})

    accuracy = (matched / len(gt_texts)) * 100 if gt_texts else 0

    # 7. Save JSON
    with open(output_dir / f"{image_path.stem}_debug.json", "w", encoding="utf-8") as f:
        json.dump({
            "image": image_path.name,
            "timings": timings,
            "evaluation": {"accuracy": round(accuracy, 2), "matched": matched, "total_gt": len(gt_texts)},
            "extracted_nodes": paired_nodes,
            "ground_truth_comparison": matched_list,
        }, f, indent=2, ensure_ascii=False)

    return {"ok": True, "timings": timings, "gt_items": len(gt_texts),
            "matched_items": matched, "accuracy": accuracy}


def process_eval_folder(
    img_dir: str,
    gt_dir: str,
    out_dir: str,
    diagram_type: str,
    language: str,
    has_terminals: bool = True,
    has_cylinders: bool = True,
    has_subgraphs: bool = True,
):
    global CSV_PATH
    img_path, gt_path, out_path = Path(img_dir), Path(gt_dir), Path(out_dir)
    if not img_path.exists():
        return

    CSV_PATH = out_path / "timings.csv"
    images = sorted(list(img_path.glob("*.png")) + list(img_path.glob("*.jpg")))
    print(f"\n📁 Processing {len(images)} {language} {diagram_type.upper()} diagrams...")
    print(f"   Features: terminals={has_terminals}  cylinders={has_cylinders}  subgraphs={has_subgraphs}")

    _init_csv()
    text_extractor = LocalTextExtractor()
    cv_extractor = CVExtractor()

    total_acc = 0
    valid_evals = 0

    for i, img_file in enumerate(images):
        if i % 2 != 0:
            continue


        gt_file = gt_path / f"{img_file.stem}.{'json' if diagram_type == 'erd' else 'mmd'}"
        img_out = out_path / img_file.stem

        if img_out.exists():
            print(f"  ⏭️ Skipping {img_file.name} (already exists)")
            continue

        try:
            result = run_local_eval(
                img_file, gt_file, img_out, diagram_type, language,
                text_extractor, cv_extractor,
                has_terminals=has_terminals,
                has_cylinders=has_cylinders,
                has_subgraphs=has_subgraphs,
            )
            if result["ok"]:
                t = result["timings"]
                print(f"  ✓ {img_file.name} | "
                      f"cv={t['cv_s']}s ocr={t['ocr_s']}s pair={t['pairing_s']}s "
                      f"gen={t['gen_s']}s total={t['total_s']}s | "
                      f"acc={result['accuracy']:.1f}% ({result['matched_items']}/{result['gt_items']})")
                _append_csv({"image": img_file.name, "language": language, **t})
                if result["gt_items"] > 0:
                    total_acc += result["accuracy"]
                    valid_evals += 1
        except Exception as e:
            import traceback
            print(f"  [CRASH] {img_file.name} | {e}")
            traceback.print_exc()

    _write_summary()
    if valid_evals > 0:
        print(f"\n📊 AVERAGE OCR ACCURACY: {total_acc / valid_evals:.2f}%")
    print(f"📊 Timings saved to {CSV_PATH}")


if __name__ == "__main__":
    print("🚀 Starting Local Evaluation...")

    languages1 = ["easy_no_sub", "easy_sub", "medium_no_sub", "medium_sub", "hard_no_sub", "hard_sub"]
    DATASET1 = "SeeTheFlow"

    languages2 = ["Mermaid_train", "Mermaid_train_hard", "Mermaid_train_hard_random", "Mermaid_train_hard_permuted"]
    DATASET2 = "Flow2Merm"

    languages3 = ["flowgen-easy", "flowgen-easy-random", "flowgen-easy-permuted",
                  "flowgen-hard", "flowgen-hard-random", "flowgen-hard-permuted"]
    DATASET3 = "Flowgen"

    DIFFICULTIES = languages3
    DATASET = DATASET3

    for lang in DIFFICULTIES:
        process_eval_folder(
            img_dir=f"Dataset/{DATASET}/Diagram/{lang}",
            gt_dir=f"Dataset/{DATASET}/Mermaid/{lang}",
            out_dir=f"Experiments/Flowchart-Local/{DATASET}/{lang}",
            diagram_type="flowchart",
            language=lang,
            has_terminals=True,
            has_cylinders=True,   # cylinders more common in complex diagrams
            has_subgraphs=("no_sub" not in lang)  # only enable subgraph handling for "sub" variants,
        )