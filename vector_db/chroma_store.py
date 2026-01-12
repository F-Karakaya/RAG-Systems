import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any
import os
import uuid

class ChromaStore:
    def __init__(self, collection_name: str = "rag_collection", persist_dir: str = "./chroma_db"):
        self.persist_dir = persist_dir
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(name=collection_name)
        print(f"Initialized ChromaDB collection '{collection_name}' at {persist_dir}")

    def add_documents(self, documents: List[str], metadatas: List[Dict[str, Any]], ids: List[str] = None):
        """Adds documents to the collection. Auto-generates IDs if not provided."""
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in documents]
        
        # ChromaDB handles tokenization/embedding internally if no embeddings provided, 
        # OR we can provide embeddings. For this repository, we often want to control the embedding model explicitly.
        # But this wrapper allows simple usage. We will let Chroma use its default (all-MiniLM-L6-v2) if we pass just documents,
        # or we can pass embeddings if we want.
        
        # For simplicity in this method, we rely on the default embedding function or the one configured in the client.
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        print(f"Added {len(documents)} documents to ChromaDB.")

    def query(self, query_text: str, top_k: int = 5):
        results = self.collection.query(
            query_texts=[query_text],
            n_results=top_k
        )
        return results

    def reset(self):
        """Deletes and recreates the collection."""
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.create_collection(self.collection.name)
        print("ChromaDB collection reset.")

if __name__ == "__main__":
    # Simple test
    store = ChromaStore(persist_dir="./vector_db/chroma_data")
    store.add_documents(
        documents=["This is a test document about RAG.", "Another document about vectors."],
        metadatas=[{"source": "test"}, {"source": "test"}]
    )
    results = store.query("RAG")
    print("Query results:", results)
