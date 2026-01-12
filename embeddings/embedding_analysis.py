import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
# from sklearn.manifold import TSNE  # TSNE can be slow, sticking to PCA for quick demo
from sklearn.metrics.pairwise import cosine_similarity
import os

def analyze_embeddings(embedding_path: str, output_dir: str):
    if not os.path.exists(embedding_path):
        print("Embeddings not found.")
        return

    embeddings = np.load(embedding_path)
    print(f"Loaded embeddings matrix: {embeddings.shape}")

    # 1. Cosine Similarity Distribution
    # Compute pair-wise similarity for a random subset to avoid O(N^2) on large data
    subset_size = min(1000, len(embeddings))
    subset = embeddings[:subset_size]
    
    sim_matrix = cosine_similarity(subset)
    # Get upper triangle off-diagonal
    sim_values = sim_matrix[np.triu_indices(subset_size, k=1)]
    
    plt.figure(figsize=(10, 6))
    sns.histplot(sim_values, bins=50, kde=True, color='skyblue')
    plt.title("Cosine Similarity Distribution (Random Subset)")
    plt.xlabel("Cosine Similarity")
    plt.ylabel("Count")
    plt.savefig(os.path.join(output_dir, "similarity_distribution.png"))
    plt.close()

    # 2. PCA Visualization
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(embeddings)
    
    plt.figure(figsize=(10, 6))
    plt.scatter(reduced[:, 0], reduced[:, 1], alpha=0.5, s=10)
    plt.title(f"Embedding Space (PCA) - Explained Var: {np.sum(pca.explained_variance_ratio_):.2f}")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.savefig(os.path.join(output_dir, "pca_visualization.png"))
    plt.close()
    
    print("Saved embedding analysis plots.")

if __name__ == "__main__":
    analyze_embeddings(
        "embeddings/embedding_output.npy", 
        "outputs/plots"
    )
