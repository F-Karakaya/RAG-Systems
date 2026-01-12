import numpy as np
from typing import List, Dict, Tuple
from sklearn.metrics.pairwise import cosine_similarity

class BasicRetriever:
    def __init__(self, embeddings_path: str, chunks_path: str, embeddings: np.ndarray = None):
        if embeddings is not None:
            self.embeddings = embeddings
        else:
            self.embeddings = np.load(embeddings_path)
            
        import json
        if isinstance(chunks_path, str):
            with open(chunks_path, 'r', encoding='utf-8') as f:
                self.chunks = json.load(f)
        else:
            self.chunks = chunks_path # Allow passing list directly
        
        # Validate length if we have chunks
        if self.chunks:
            assert len(self.embeddings) == len(self.chunks), "Mismatch between embeddings and chunks count"

    def retrieve(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict]:
        """
        Retrieves top-k chunks based on cosine similarity.
        query_embedding: shape (D,) or (1, D)
        """
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
            
        # Compute cosine similarity
        scores = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx].copy()
            chunk['score'] = float(scores[idx])
            results.append(chunk)
            
        return results

if __name__ == "__main__":
    # Test stub
    pass
