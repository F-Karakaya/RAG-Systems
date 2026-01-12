import numpy as np
import json
import matplotlib.pyplot as plt
from retrieval.basic_retrieval import BasicRetriever
from evaluation.retrieval_metrics import compute_recall_at_k
from sentence_transformers import SentenceTransformer

def analyze_topk_impact(k_values: list = [1, 3, 5, 10, 20]):
    # Setup
    chunks_path = "data/processed/chunks_recursive.json"
    s_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    with open(chunks_path, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    embeddings = s_model.encode([c['page_content'] for c in chunks])
    
    retriever = BasicRetriever("", chunks, embeddings=embeddings)
    
    # Ground Truth (Reuse from chunking comparison)
    gt_map = {
        "What is the cooling system for Nexus-9?": ["3He/4He mixture"],
        "How does the Aether Protocol handle privacy?": ["homomorphic encryption"],
        " What is the coherence time?": ["150 microseconds"]
    }
    
    results = []
    
    print(f"Analyzing Top-K impact on Recall...")
    
    for k in k_values:
        total_found = 0
        for query, phrases in gt_map.items():
            q_emb = s_model.encode(query)
            retrieved = retriever.retrieve(q_emb, top_k=k)
            
            # Check containment
            found = False
            for item in retrieved:
                if any(p in item['page_content'] for p in phrases):
                    found = True
                    break
            if found:
                total_found += 1
        
        recall = total_found / len(gt_map)
        results.append(recall)
        print(f"K={k}, Recall={recall:.2f}")
        
    # Plot
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, results, marker='o', linestyle='-', color='purple')
    plt.title("Recall vs. Top-K Evaluation")
    plt.xlabel("Top-K Retrieved Documents")
    plt.ylabel("Recall (Ground Truth Found)")
    plt.grid(True)
    plt.ylim(0, 1.1)
    
    plt.savefig("outputs/plots/topk_vs_recall.png")
    print("Saved Top-K plot.")

if __name__ == "__main__":
    analyze_topk_impact()
