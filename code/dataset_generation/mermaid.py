import os
import re
import subprocess
from pathlib import Path
import time

def clean_and_style_mermaid(raw_code):
    # 1. Check if this is the "Triplet" format: <A, B, C>
    if "<" in raw_code and ">" in raw_code and "," in raw_code:
        triplets = re.findall(r'<(.*?)>', raw_code)
        converted_lines = []
        for item in triplets:
            parts = [p.strip() for p in item.split(',')]
            if len(parts) == 3:
                converted_lines.append(f'{parts[0]}["{parts[0]}"] -- "{parts[1]}" --> {parts[2]}["{parts[2]}"]')
        raw_code = "flowchart TD\n" + "\n".join(converted_lines)

    # 2. Cleanup — strip internal comments
    clean_code = re.sub(r'%%[^{].*?%%', '', raw_code)
    lines = [line.strip() for line in clean_code.split('\n') if line.strip()]

    filtered_lines = []
    header_found = False

    # Regex to identify styling lines (style, linkStyle, classDef, class)
    style_pattern = re.compile(r'^(style|linkStyle)\s', re.IGNORECASE)

    for line in lines:
        # Ignore styling lines to keep the flowchart default
        if style_pattern.match(line):
            continue
        
        if re.match(r'^(graph|flowchart)\s', line, re.IGNORECASE) and not header_found:
            filtered_lines.append(line)
            header_found = True
            continue
        
        filtered_lines.append(line)

    # If no header was found, add a default one
    if not header_found:
        filtered_lines.insert(0, "flowchart TD")

    return "\n".join(filtered_lines)


def generate_diagrams_locally(root_dir, output_dir):
    base_path = Path(root_dir).resolve()
    output_base = Path(output_dir).resolve()
    output_base.mkdir(parents=True, exist_ok=True)

    config_file = "puppeteer-config.json"
    temp_mmd = base_path / "temp_diagram.mmd"

    if not base_path.exists():
        print(f"Directory not found: {base_path}")
        return

    for file_path in base_path.glob("*.mmd"):
        if file_path.name == "temp_diagram.mmd":
            continue

        output_name = output_base / f"{file_path.stem}.png"

        if output_name.exists():
            print(f"Skipping: {file_path.name} (already exists)")
            continue

        print(f"Processing: {file_path.name}...")

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                raw_content = f.read().strip()
            if not raw_content:
                continue

            final_code = clean_and_style_mermaid(raw_content)

            with open(temp_mmd, 'w', encoding='utf-8') as f:
                f.write(final_code)

            # --- KEY CHANGES HERE ---
            subprocess.run([
                'mmdc',
                '-p', config_file,
                '-i', str(temp_mmd),
                '-o', str(output_name),
                '-s', '3',          # High resolution
                '-b', 'white',      # FORCES white background (no transparency)
                '-t', 'default'     # FORCES the default mermaid theme
            ], check=True, capture_output=True)
            
            print(f"  [+] Success: {output_name.name}")
        except subprocess.CalledProcessError as e:
            print(f"  [!] CLI Error for {file_path.name}: {e.stderr.decode()}")
        except Exception as e:
            print(f"  [!] General Error: {e}")

    if temp_mmd.exists():
        temp_mmd.unlink()

if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from paths import DATASET_ROOT

    root = DATASET_ROOT / "Flow2Merm"
    langs = os.listdir(root / "Mermaid")
    print(langs)

    for i in range(100):
        print(f"--- Starting Iteration {i+1} ---")
        for lang in langs:
            if lang == "Mermaid_train":
                continue
            generate_diagrams_locally(
                str(root / "Mermaid" / lang),
                str(root / "Diagram" / lang),
            )
        print(f"Iteration {i+1} complete. Sleeping for 100 seconds...")
        time.sleep(10)