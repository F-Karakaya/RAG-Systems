import numpy as np
from typing import List, Dict
from rank_bm25 import BM25Okapi
from .basic_retrieval import BasicRetriever
import time

class HybridRetriever(BasicRetriever):
    def __init__(self, embeddings_path: str, chunks_path: str):
        super().__init__(embeddings_path, chunks_path)
        
        # Initialize BM25
        print("Initializing BM25 index...")
        self.tokenized_corpus = [chunk['page_content'].split() for chunk in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        print("BM25 index ready.")

    def retrieve_hybrid(self, query: str, query_embedding: np.ndarray, top_k: int = 5, alpha: float = 0.5) -> List[Dict]:
        """
        Retrieves using a weighted combination of Dense and Sparse scores.
        Score = alpha * Dense + (1 - alpha) * Sparse
        """
        # 1. Dense Scores
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        from sklearn.metrics.pairwise import cosine_similarity
        dense_scores = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # 2. Sparse Scores (BM25)
        # BM25 scores are not normalized, so we need to normalize them to [0, 1] usually,
        # or at least scale them comparable to cosine similarity.
        tokenized_query = query.split()
        sparse_scores = np.array(self.bm25.get_scores(tokenized_query))
        
        # Simple Min-Max Normalization for BM25
        min_s = sparse_scores.min()
        max_s = sparse_scores.max()
        if max_s > min_s:
            sparse_scores = (sparse_scores - min_s) / (max_s - min_s)
        else:
            sparse_scores = np.zeros_like(sparse_scores)
            
        # 3. Combine
        # Dense scores are already [-1, 1], usually [0, 1] for embeddings
        hybrid_scores = (alpha * dense_scores) + ((1 - alpha) * sparse_scores)
        
        # 4. Sort and return
        top_indices = np.argsort(hybrid_scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx].copy()
            chunk['score'] = float(hybrid_scores[idx])
            chunk['dense_score'] = float(dense_scores[idx])
            chunk['sparse_score'] = float(sparse_scores[idx])
            results.append(chunk)
            
        return results

if __name__ == "__main__":
    pass
