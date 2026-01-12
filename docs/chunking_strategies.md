# Chunking Strategies in RAG

Chunking is the process of breaking down large documents into smaller, manageable pieces to be embedded and indexed. The choice of chunking strategy significantly impacts retrieval quality.

## 1. Fixed-Size Chunking
- **Mechanism**: Splits text purely by character or token count (e.g., every 500 characters).
- **Pros**: Simple, consistent, easy to batch.
- **Cons**: Often cuts sentences in half, breaks semantic context, and leads to disjointed information.
- **Use Case**: Simple exploratory data analysis or when documents are very unstructured.

## 2. Recursive Chunking (Best Practice)
- **Mechanism**: Tries to split by largest separators first (`\n\n`), then smaller ones (`\n`, ` `), recursively, until the chunk fits the size limit.
- **Pros**: Keeps paragraphs and sentences together. Preserves local context.
- **Cons**: Slightly more computationally intensive than fixed.
- **Use Case**: General purpose technical documentation, articles, and most RAG applications.

## 3. Semantic Chunking
- **Mechanism**: Uses an embedding model to scan sentences and breaks chunks when the "topic" (embedding distance) shifts significantly between sentences.
- **Pros**: Creates highly coherent chunks where every chunk represents a single specific idea.
- **Cons**: Expensive (requires running an embedding model on the whole doc beforehand). Hard to tune the threshold.
- **Use Case**: Complex narratives or nuanced legal/medical texts where context boundaries are subtle.

## Analysis Results
In this repository's experiments (`optimization/chunking_comparison.py`), we typically see that **Recursive Chunking** offers the best balance of recall and coherency for technical manuals.
