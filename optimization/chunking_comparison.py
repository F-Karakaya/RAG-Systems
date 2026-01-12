import numpy as np
import json
import os
import matplotlib.pyplot as plt
from typing import List, Dict
from retrieval.basic_retrieval import BasicRetriever
from evaluation.retrieval_metrics import compute_recall_at_k
from embeddings.embed_documents import generate_embeddings

# Mock Ground Truth for demonstration
# In a real scenario, we'd have a labelled dataset (query -> relevant_chunk_text_substrings)
GROUND_TRUTH = {
    "What is the cooling system for Nexus-9?": ["3He/4He mixture", "dilution refrigerator"],
    "How does the Aether Protocol handle privacy?": ["homomorphic encryption", "without exposing raw training data"],
    " What is the coherence time?": ["150 microseconds"]
}

def load_chunks(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def run_comparison(strategies: List[str]):
    results = {}
    
    for strategy in strategies:
        print(f"Evaluating strategy: {strategy}")
        chunks_path = f"data/processed/chunks_{strategy}.json"
        
        # 1. We need embeddings for this specific chunk set. 
        # For efficiency in this script, we generate them on fly or save them separately.
        # We'll generate on fly to keep it simple self-contained, or load if exists.
        chunks = load_chunks(chunks_path)
        
        # Generate embeddings
        # NOTE: In production we should cache these.
        print("Generating embeddings...")
        from sentence_transformers import SentenceTransformer
        s_model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = s_model.encode([c['page_content'] for c in chunks])
        
        # 2. Retrieve
        retriever = BasicRetriever(embeddings_path="", chunks_path=chunks, embeddings=embeddings)
        
        strategy_recalls = []
        
        for query, key_phrases in GROUND_TRUTH.items():
            q_emb = s_model.encode(query)
            retrieved = retriever.retrieve(q_emb, top_k=3)
            
            # Check if ANY key phrase is in the retrieved text
            # This is a loose "Recall" definition for unlabelled data
            hits = []
            for item in retrieved:
                content = item['page_content']
                if any(phrase in content for phrase in key_phrases):
                    hits.append(item)
            
            # If we found at least one chunk containing the answer, we count it as success for "Recall@3" in this context
            # Or strictly: how many of the key phrases did we find? 
            # Let's simple binary: Found Answer?
            found = 1.0 if len(hits) > 0 else 0.0
            strategy_recalls.append(found)
            
        avg_recall = np.mean(strategy_recalls)
        results[strategy] = avg_recall
        print(f"Strategy {strategy} Avg Recall@3: {avg_recall:.2f}")

    # Plot
    plt.figure(figsize=(8, 5))
    plt.bar(results.keys(), results.values(), color=['#FF9999', '#66B2FF', '#99FF99'])
    plt.title("Retrieval Performance by Chunking Strategy (Mock Ground Truth)")
    plt.ylabel("Avg Recall@3 (Answer Found)")
    plt.ylim(0, 1.1)
    
    output_path = "outputs/plots/chunking_comparison.png"
    plt.savefig(output_path)
    print(f"Saved comparison plot to {output_path}")

if __name__ == "__main__":
    run_comparison(["fixed", "recursive", "semantic"])
