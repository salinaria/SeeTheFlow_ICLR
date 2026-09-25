"""
Utility functions for Mermaid diagram evaluation.
"""
import re
import unicodedata
from difflib import SequenceMatcher


def normalize_text(text: str) -> str:
    """
    Normalize text for comparison across all languages.
    - Removes quotes (both regular and typographic)
    - Removes brackets and special characters
    - Normalizes unicode characters
    - Removes extra whitespace
    - Converts to lowercase
    """
    if not text:
        return ""
    
    # Remove various types of quotes
    text = text.replace('"', '').replace("'", '')
    text = text.replace('"', '').replace('"', '')  # Typographic quotes
    text = text.replace('«', '').replace('»', '')  # French quotes
    text = text.replace('„', '').replace('"', '')  # German quotes
    
    # Remove brackets and special mermaid characters
    text = text.replace('[', '').replace(']', '')
    text = text.replace('(', '').replace(')', '')
    text = text.replace('{', '').replace('}', '')
    text = text.replace('ي', 'ی')
    text = text.replace('ك', 'ک')
    # Normalize unicode (handles accented characters consistently)
    text = unicodedata.normalize('NFKD', text)
    
    # Remove extra whitespace and convert to lowercase
    text = ' '.join(text.strip().lower().split())
    
    return text


def similarity_ratio(a: str, b: str) -> float:
    """
    Calculate similarity ratio between two strings using normalized text.
    Returns a value between 0.0 (completely different) and 1.0 (identical).
    """
    norm_a = normalize_text(a)
    norm_b = normalize_text(b)
    
    if not norm_a and not norm_b:
        return 1.0
    if not norm_a or not norm_b:
        return 0.0
    
    return SequenceMatcher(None, norm_a, norm_b).ratio()


def are_labels_similar(label1: str, label2: str, threshold: float = 0.90) -> bool:
    """
    Check if two labels are similar enough based on fuzzy matching.
    
    Args:
        label1: First label to compare
        label2: Second label to compare
        threshold: Minimum similarity ratio (default: 0.90 for 90% match)
    
    Returns:
        True if labels are similar enough, False otherwise
    """
    return similarity_ratio(label1, label2) >= threshold


def edge_key(edge_tuple):
    """
    Extract the connection key (src, dst) from an edge tuple.
    
    Args:
        edge_tuple: Tuple of (src, dst, label)
    
    Returns:
        Tuple of (src, dst)
    """
    return (edge_tuple[0], edge_tuple[1])