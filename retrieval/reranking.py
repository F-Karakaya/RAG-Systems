from typing import List, Dict
from sentence_transformers import CrossEncoder

class Reranker:
    def __init__(self, model_name: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2'):
        print(f"Loading Cross-Encoder {model_name}...")
        self.model = CrossEncoder(model_name)
        print("Cross-Encoder loaded.")

    def rerank(self, query: str, chunks: List[Dict], top_k: int = 5) -> List[Dict]:
        if not chunks:
            return []
            
        # Prepare pairs [ (query, doc_text) ]
        pairs = [[query, chunk['page_content']] for chunk in chunks]
        
        # Predict scores
        scores = self.model.predict(pairs)
        
        # Assign scores and sort
        for i, chunk in enumerate(chunks):
            chunk['rerank_score'] = float(scores[i])
            
        # Sort by rerank_score descending
        sorted_chunks = sorted(chunks, key=lambda x: x['rerank_score'], reverse=True)
        
        return sorted_chunks[:top_k]

if __name__ == "__main__":
    pass
