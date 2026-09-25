import os
import re
import shutil

def analyze_mermaid_complexity(file_path):
    """Calculates complexity by counting unique nodes and logic edges."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Regex for Node IDs (handles alphanumeric IDs and various shapes)
        node_pattern = r'\b([a-zA-Z0-9_]+)(?:\[|\(|\{|\>|\[\[|\(\(|\[\/|\\|{{)?'
        
        # Regex for Edges (handles -->, -.->, ==>, and labeled edges)
        edge_pattern = r'[a-zA-Z0-9_]+\s*[-.=]+(?:>|x|o|\|)?\s*(?:\|.*?\|)?\s*[a-zA-Z0-9_]+'

        # Mermaid syntax keywords to ignore
        reserved_words = {'graph', 'flowchart', 'subgraph', 'end', 'style', 'classdef', 'class', 'click', 'direction', 'linkstyle'}
        
        nodes = set(re.findall(node_pattern, content))
        nodes = {n for n in nodes if n.lower() not in reserved_words}
        
        edges = re.findall(edge_pattern, content)
        return len(nodes), len(edges)
    except Exception:
        return 0, 0

def extract_hardest_diagrams(source_dir, dest_dir, limit=100):
    # 1. Setup destination folder
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)
        print(f"Created destination folder: {dest_dir}")

    results = []

    # 2. Analyze all .mmd files in the source
    print(f"Analyzing diagrams in {source_dir}...")
    files_in_source = os.listdir(source_dir)
    
    for filename in files_in_source:
        if filename.endswith(".mmd"):
            file_path = os.path.join(source_dir, filename)
            nodes, edges = analyze_mermaid_complexity(file_path)
            
            results.append({
                'base_name': os.path.splitext(filename)[0],
                'mmd_filename': filename,
                'path': file_path,
                'complexity': nodes + edges
            })

    # 3. Sort by complexity (Nodes + Edges) descending
    top_list = sorted(results, key=lambda x: x['complexity'], reverse=True)[:limit]

    # 4. Copy both .mmd and .png files
    print(f"Copying the top {len(top_list)} files and their PNG counterparts...")
    copied_count = 0
    
    for item in top_list:
        # Copy the .mmd file
        shutil.copy2(item['path'], os.path.join(dest_dir, item['mmd_filename']))
        
        # Look for the matching .png file
        png_filename = f"{item['base_name']}.png"
        png_source_path = os.path.join(source_dir, png_filename)
        
        if os.path.exists(png_source_path):
            shutil.copy2(png_source_path, os.path.join(dest_dir, png_filename))
        
        copied_count += 1

    print(f"Success! Processed {copied_count} pairs into: {dest_dir}")

def main() -> None:
    """Copy the most complex Mermaid files, and matching PNGs, into a new folder."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from paths import DATASET_ROOT

    source_folder = str(DATASET_ROOT / "Flowgen" / "Mermaid" / "flowgen-easy")
    destination_folder = str(DATASET_ROOT / "Flowgen" / "Mermaid" / "flowgen-easy-top100")
    extract_hardest_diagrams(source_folder, destination_folder)


if __name__ == "__main__":
    main()