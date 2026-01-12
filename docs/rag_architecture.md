# RAG System Architecture

This document explains the end-to-end data flow and component hierarchy of the RAG system implemented in this repository.

## 1. High-Level Overview

The system follows a standard Retrieve-Then-Generate pipeline:

1.  **Ingestion**: Raw documents are loaded and split into chunks.
2.  **Embedding**: Chunks are converted to vector embeddings using a Transformer model.
3.  **Indexing**: Embeddings and metadata are stored in a Vector Database (Chroma/Qdrant).
4.  **Retrieval**: User queries are embedded and compared against the index to find top-k relevant chunks.
5.  **Reranking** (Optional): A cross-encoder improves the order of retrieved chunks.
6.  **Generation**: The LLM receives the query + retrieved context and generates a grounded answer.

```mermaid
graph LR
    A[Documents] --> B[Chunking];
    B --> C[Embedding Model];
    C --> D[Vector DB];
    E[User Query] --> F[Query Embedding];
    F --> D;
    D --> G[Retrieved Context];
    G --> H[Reranker];
    H --> I[LLM Generation];
    I --> J[Final Answer];
```

## 2. Component Details

### Data Preprocessing
- **Source**: `data/raw/documents`
- **Splitting Strategies**:
    - **Fixed**: Hard character limit (e.g., 500 chars). simple but breaks context.
    - **Recursive**: Respects sentence/paragraph boundaries. Best general baseline.
    - **Semantic**: Uses meaning shifts to define boundaries.

### Embedding Layer
- **Model**: `all-MiniLM-L6-v2` (384d)
- **Library**: `sentence-transformers`
- **Output**: `embeddings/embedding_output.npy` (cached)

### Retrieval Layer
- **Dense**: Cosine similarity on vectors.
- **Sparse**: BM25 on token overlap.
- **Hybrid**: Weighted sum of Dense + Sparse.
- **Reranking**: `cross-encoder/ms-marco-MiniLM-L-6-v2`. Slower but higher precision.

### Generation Layer
- **Framework**: LangChain
- **Model**: `google/flan-t5-small` (Local CPU/GPU friendly) or generic HuggingFace Hub model.
- **Prompting**: Strict context adherence instructions to reduce hallucinations.

## 3. Evaluation
Metrics are computed to ensure system quality:
- **Retrieval Metrics**: Recall@k, MRR.
- **Generation Metrics**: Exact Match, F1, Faithfulness (via RAGAS concepts).
