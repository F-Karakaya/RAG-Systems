from qdrant_client import QdrantClient
from qdrant_client.http import models
from typing import List, Dict, Any
import numpy as np
import uuid

class QdrantStore:
    def __init__(self, collection_name: str = "rag_collection", location: str = ":memory:"):
        """
        Initializes Qdrant client. 
        Use location=":memory:" for in-memory, or a path for local disk persistence.
        """
        self.client = QdrantClient(location=location)
        self.collection_name = collection_name
        self.vector_size = 384 # Default for all-MiniLM-L6-v2, make configurable in real app
        
        # Check if collection exists, if not create
        collections = self.client.get_collections().collections
        exists = any(c.name == collection_name for c in collections)
        
        if not exists:
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(size=self.vector_size, distance=models.Distance.COSINE)
            )
            print(f"Created Qdrant collection '{collection_name}'")

    def add_documents(self, embeddings: np.ndarray, documents: List[str], metadatas: List[Dict[str, Any]]):
        points = []
        for i, (emb, doc, meta) in enumerate(zip(embeddings, documents, metadatas)):
            point_id = str(uuid.uuid4())
            payload = {"page_content": doc, **meta}
            points.append(models.PointStruct(id=point_id, vector=emb.tolist(), payload=payload))
            
        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        print(f"Upserted {len(points)} points to Qdrant.")

    def query(self, query_embedding: np.ndarray, top_k: int = 5):
        search_result = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding.tolist(),
            limit=top_k
        )
        return search_result

if __name__ == "__main__":
    # Test
    store = QdrantStore()
    dummy_emb = np.random.rand(1, 384).astype(np.float32)
    store.add_documents(dummy_emb, ["test"], [{"source": "dummy"}])
    res = store.query(dummy_emb[0])
    print("Qdrant Query Result:", res)
