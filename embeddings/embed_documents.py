import os
import json
import numpy as np
import time
import torch
from typing import List, Dict
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

def load_chunks(json_path: str) -> List[Dict]:
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def generate_embeddings(chunks: List[Dict], model_name: str = 'all-MiniLM-L6-v2', batch_size: int = 32):
    """Generates embeddings for a list of chunks."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Loading model {model_name} on {device}...")
    
    model = SentenceTransformer(model_name, device=device)
    
    texts = [chunk['page_content'] for chunk in chunks]
    
    print(f"Encoding {len(texts)} chunks...")
    start_time = time.time()
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)
    end_time = time.time()
    
    print(f"Encoding finished in {end_time - start_time:.2f} seconds.")
    return embeddings

def save_embeddings(embeddings: np.ndarray, output_path: str):
    np.save(output_path, embeddings)
    print(f"Saved embeddings to {output_path} with shape {embeddings.shape}")

if __name__ == "__main__":
    # Example usage on the 'recursive' chunks
    input_file = "data/processed/chunks_recursive.json"
    output_dir = "embeddings"
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "embedding_output.npy")

    if os.path.exists(input_file):
        chunks = load_chunks(input_file)
        embeddings = generate_embeddings(chunks)
        save_embeddings(embeddings, output_file)
    else:
        print(f"Input file {input_file} not found. Run data generation first.")
