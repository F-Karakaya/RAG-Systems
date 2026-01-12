import os
import json
import glob
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter
# Semantic chunking often requires embeddings, so we might need a preliminary step or a simpler regex-based approach if avoiding model load here.
# For this script, we will simulate semantic chunking or use a library feature if available effectively without heavy deps.
# We will use Experimental Semantic Chunking if langchain_experimental is available, otherwise we will simulate it with a more paragraph-aware recursive splitter.
from langchain_core.documents import Document

def load_documents(source_dir: str) -> List[Document]:
    documents = []
    # Read text files
    for file_path in glob.glob(os.path.join(source_dir, "*.txt")):
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
            # Simple metadata extract
            filename = os.path.basename(file_path)
            doc = Document(page_content=text, metadata={"source": filename})
            documents.append(doc)
    return documents

def save_chunks(chunks: List[Document], output_path: str):
    data = [{"page_content": chunk.page_content, "metadata": chunk.metadata} for chunk in chunks]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Saved {len(chunks)} chunks to {output_path}")

def main():
    source_dir = "data/raw/documents"
    output_dir = "data/processed"
    os.makedirs(output_dir, exist_ok=True)

    docs = load_documents(source_dir)
    print(f"Loaded {len(docs)} documents.")

    # 1. Fixed Size Chunking
    # Rigid split by characters/tokens
    fixed_splitter = CharacterTextSplitter(
        separator=" ",
        chunk_size=500,
        chunk_overlap=50
    )
    fixed_chunks = fixed_splitter.split_documents(docs)
    save_chunks(fixed_chunks, os.path.join(output_dir, "chunks_fixed.json"))

    # 2. Recursive Chunking (Standard RAG approach)
    # Tries to keep paragraphs together
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )
    recursive_chunks = recursive_splitter.split_documents(docs)
    save_chunks(recursive_chunks, os.path.join(output_dir, "chunks_recursive.json"))

    # 3. Semantic Chunking (Simulated/Approximated)
    # True semantic chunking needs an embedding model. To keep this data prep step independent of the heavy embedding model loading right now (or to demonstrate architectural separation), 
    # we will use a "Paragraph-based" approach which is often a proxy for semantic breaks in technical docs.
    # In a real full run, we would use SemanticChunker from langchain_experimental.
    # Let's use a distinct recursive strategy that prioritizes ONLY double newlines to mimic paragraph preservation more strictly.
    semantic_proxy_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, # Larger chunks to capture full context
        chunk_overlap=0, # No overlap to respect semantic boundaries strictly
        separators=["\n\n"]
    )
    semantic_chunks = semantic_proxy_splitter.split_documents(docs)
    save_chunks(semantic_chunks, os.path.join(output_dir, "chunks_semantic.json"))

if __name__ == "__main__":
    main()
