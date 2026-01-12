from typing import Any
import re
from difflib import SequenceMatcher

def exact_match_score(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(ground_truth)

def f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(ground_truth).split()
    
    if len(pred_tokens) == 0 or len(truth_tokens) == 0:
        return int(pred_tokens == truth_tokens)
    
    common = set(pred_tokens) & set(truth_tokens)
    if len(common) == 0:
        return 0.0
    
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(truth_tokens)
    
    return 2 * (precision * recall) / (precision + recall)

def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    s = s.lower()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = re.sub(r'[^\w\s]', '', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def similarity_score(prediction: str, ground_truth: str) -> float:
    return SequenceMatcher(None, prediction, ground_truth).ratio()

if __name__ == "__main__":
    pred = "The cooling system uses a 3He/4He mixture."
    truth = "The Nexus-9 requires a 3He/4He mixture for cooling."
    print(f"F1 Score: {f1_score(pred, truth):.2f}")
    print(f"Exact Match: {exact_match_score(pred, truth)}")
    print(f"Similarity: {similarity_score(pred, truth):.2f}")
