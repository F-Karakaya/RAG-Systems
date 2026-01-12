import os
import json
import glob
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import List, Dict

def compute_chunk_stats(json_path: str) -> Dict:
    """Computes statistics for a given chunk JSON file."""
    if not os.path.exists(json_path):
        print(f"File not found: {json_path}")
        return {}

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    lengths = [len(chunk['page_content']) for chunk in data]
    token_counts = [len(chunk['page_content'].split()) for chunk in data] # Approximation

    stats = {
        "count": len(data),
        "mean_length": np.mean(lengths),
        "median_length": np.median(lengths),
        "std_length": np.std(lengths),
        "min_length": np.min(lengths),
        "max_length": np.max(lengths),
        "mean_tokens": np.mean(token_counts),
    }
    return stats, lengths

def plot_chunk_distributions(stats_dict: Dict[str, List[int]], output_dir: str):
    """Plots chunk length distributions for comparison."""
    plt.figure(figsize=(10, 6))
    
    for strategy_name, lengths in stats_dict.items():
        sns.kdeplot(lengths, label=f"{strategy_name} (n={len(lengths)})", fill=True, alpha=0.3)

    plt.title("Chunk Length Distribution by Strategy")
    plt.xlabel("Character Length")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    output_path = os.path.join(output_dir, "chunk_distribution_comparison.png")
    plt.savefig(output_path)
    print(f"Saved distribution plot to {output_path}")

if __name__ == "__main__":
    processed_dir = "data/processed"
    output_dir = "outputs/plots"
    os.makedirs(output_dir, exist_ok=True)

    strategies = ["chunks_fixed.json", "chunks_recursive.json", "chunks_semantic.json"]
    all_stats = {}
    all_lengths = {}

    print(f"{'Strategy':<20} | {'Count':<5} | {'Mean Len':<10} | {'Std Dev':<10}")
    print("-" * 55)

    for strategy in strategies:
        path = os.path.join(processed_dir, strategy)
        stats, lengths = compute_chunk_stats(path)
        if stats:
            name = strategy.replace("chunks_", "").replace(".json", "")
            all_stats[name] = stats
            all_lengths[name] = lengths
            print(f"{name:<20} | {stats['count']:<5} | {stats['mean_length']:<10.2f} | {stats['std_length']:<10.2f}")

    if all_lengths:
        plot_chunk_distributions(all_lengths, output_dir)
