import re
import random
import string
import os

def randomize_text(text):
    """Replaces letters with random ones, keeping case and non-letters intact."""
    result = []
    for char in text:
        if char.isalpha():
            if char.isupper():
                result.append(random.choice(string.ascii_uppercase))
            else:
                result.append(random.choice(string.ascii_lowercase))
        else:
            result.append(char)
    return "".join(result)

def randomize_mermaid_labels(mermaid_code):
    """Finds all types of labels in Mermaid code and randomizes them."""
    
    # 1. Handle quoted text: "Label"
    def replace_quotes(match):
        return f'"{randomize_text(match.group(1))}"'
    
    # 2. Handle edge labels: |Label|
    def replace_pipes(match):
        return f'|{randomize_text(match.group(1))}|'

    # 3. Handle node shapes: N1[Label], N1(Label), N1([Label]), N1[[Label]], etc.
    # This regex looks for an ID, then opening brackets, then the content, then closing brackets.
    def replace_node_content(match):
        prefix = match.group(1) # The ID and spacing
        opening = match.group(2) # The opening brackets like ([ or [[ or [
        content = match.group(3) # The actual text
        closing = match.group(4) # The closing brackets
        return f"{prefix}{opening}{randomize_text(content)}{closing}"

    # Pass 1: Randomize content inside quotes
    code = re.sub(r'"([^"]*)"', replace_quotes, mermaid_code)
    
    # Pass 2: Randomize content inside pipes
    code = re.sub(r'\|([^|]*)\|', replace_pipes, code)
    
    # Pass 3: Randomize content inside node brackets
    # Regex breakdown:
    # (\b[a-zA-Z0-9_-]+\s*) -> Capture the Node ID
    # ([\[\(\{\>][\/\\\[\(]*) -> Capture the opening bracket(s)
    # (.*?) -> Capture the label text (non-greedy)
    # ([\/\\\]\)]*[\}\)\]]) -> Capture the closing bracket(s)
    node_shape_pattern = r'(\b[a-zA-Z0-9_-]+\s*)([\[\(\{\>][\/\\\[\(]*)(.*?)([\/\\\]\)]*[\}\)\]])'
    code = re.sub(node_shape_pattern, replace_node_content, code)
    
    return code

def process_directory(input_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for filename in os.listdir(input_dir):
        if filename.endswith(".txt") or filename.endswith(".mmd"):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)

            with open(input_path, 'r', encoding='utf-8') as file:
                mermaid_code = file.read()

            randomized_code = randomize_mermaid_labels(mermaid_code)

            with open(output_path, 'w', encoding='utf-8') as file:
                file.write(randomized_code)
            
            print(f"Processed: {filename}")

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from paths import DATASET_ROOT

    input_folder = str(DATASET_ROOT / "Flowgen" / "Mermaid" / "flowgen-easy")
    output_folder = str(DATASET_ROOT / "Flowgen" / "Mermaid" / "flowgen-easy-random")
    process_directory(input_folder, output_folder)
    print("\nAll labels (even the tricky ones) have been randomized!")