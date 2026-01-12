import os
import torch
from typing import List, Dict
from retrieval.basic_retrieval import BasicRetriever
from retrieval.reranking import Reranker
from generation.prompt_templates import RAG_PROMPT

def build_rag_manual(docs_store_path: str, embeddings_path: str):
    print("Initializing Manual RAG Pipeline...")
    # 1. Retriever
    basic_retriever = BasicRetriever(embeddings_path, docs_store_path)
    
    # 2. LLM (HuggingFace Pipeline)
    from transformers import pipeline
    device = 0 if torch.cuda.is_available() else -1
    print(f"Loading Model on device {device}...")
    generator = pipeline("text2text-generation", model="google/flan-t5-small", device=device)

    # 3. Embedding Model (for query)
    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer('all-MiniLM-L6-v2')

    def run_chain(query: str):
        print(f"Querying: {query}")
        # Retrieve
        q_emb = embedder.encode(query)
        retrieved_docs = basic_retriever.retrieve(q_emb, top_k=3)
        
        # Format Context
        context_str = "\n\n".join([d['page_content'] for d in retrieved_docs])
        
        # Prompt
        # We manually format since we aren't using LangChain chain
        prompt = f"Answer based on context:\n{context_str}\n\nQuestion: {query}\nAnswer:"
        
        # Generate
        output = generator(prompt, max_length=100)
        return output[0]['generated_text']

    return run_chain

if __name__ == "__main__":
    docs_path = "data/processed/chunks_recursive.json"
    emb_path = "embeddings/embedding_output.npy"
    
    if os.path.exists(docs_path) and os.path.exists(emb_path):
        try:
            # Try utilizing the manual chain to guarantee execution even if LangChain imports are flaky in this specific env
            chain_fn = build_rag_manual(docs_path, emb_path)
            answer = chain_fn("What is the cooling system for Nexus-9?")
            print(f"\nFinal Answer: {answer}")
        except Exception as e:
            print(f"Error running RAG: {e}")
    else:
        print("Data files missing.")
