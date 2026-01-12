from typing import List, Any

# Assuming ground truth is a list of doc_ids or text snippets that ARE relevant.

def compute_recall_at_k(retrieved: List[Any], relevant: List[Any], k: int) -> float:
    """
    Computes Recall@k.
    retrieved: list of retrieved items (e.g., chunk contents or IDs)
    relevant: list of relevant items (ground truth)
    """
    if not relevant:
        return 0.0
    
    top_k = retrieved[:k]
    # Simple set intersection based on content or ID
    # Here we assume strings for simplicity if they are unique enough, or use metadata IDs if available.
    
    hits = 0
    for item in top_k:
        if item in relevant:
            hits += 1
            
    return hits / len(relevant)

def compute_mrr_at_k(retrieved: List[Any], relevant: List[Any], k: int) -> float:
    """ Computes Mean Reciprocal Rank @ k """
    if not relevant:
        return 0.0
    
    top_k = retrieved[:k]
    for i, item in enumerate(top_k):
        if item in relevant:
            return 1.0 / (i + 1)
            
    return 0.0

if __name__ == "__main__":
    # Test
    ret = ["doc1", "doc2", "doc3", "doc4"]
    rel = ["doc3", "doc5"]
    print(f"Recall@3: {compute_recall_at_k(ret, rel, 3)}")
    print(f"MRR@3: {compute_mrr_at_k(ret, rel, 3)}")
