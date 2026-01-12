# Production-Grade RAG System

**A modular, fully documented Retrieval-Augmented Generation (RAG) system built from scratch.**

This repository serves as a comprehensive reference implementation for building, analyzing, and optimizing RAG pipelines. It moves beyond simple tutorials to demonstrate engineering best practices, component modularity, and quantitative evaluation of retrieval strategies.

## 🎯 Objective

The goal of this project is to demystify complex RAG architectures by isolating and measuring each component. We compare chunking strategies, vector databases, and retrieval methods to understand their impact on downstream generation quality.

**Key Features:**
*   **Modular Architecture**: Swap vector stores (Chroma, Qdrant), embedding models, and LLMs with ease.
*   **Chunking Analysis**: Quantitative comparison of Fixed vs. Recursive vs. Semantic chunking.
*   **Advanced Retrieval**: Implementations of Hybrid Search (Sparse BM25 + Dense) and Reranking (Cross-Encoders).
*   **Evaluation Suite**: Tools to measure Recall@k, MRR, and generation faithfulness.
*   **Optimization Workflows**: Scripts to analyze latency and Top-K trade-offs.

## 🚀 Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/F-Karakaya/RAG-Systems.git
    cd RAG-Systems
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## 🛠️ Usage Pipeline

Follow these steps to run the complete end-to-end workflow:

### 1. Data Ingestion & Chunking
Process raw documents into chunked datasets with different strategies.
```bash
python data/generate_chunks.py
python data/chunk_stats.py
```
*Outputs: `data/processed/*.json`, `outputs/plots/chunk_distribution_comparison.png`*

### 2. Embedding Generation
Generate vector embeddings for the processed chunks using SentenceTransformers.
```bash
python embeddings/embed_documents.py
python embeddings/embedding_analysis.py
```
*Outputs: `embeddings/embedding_output.npy`, `outputs/plots/pca_visualization.png`*

### 3. Retrieval & Generation
Run the RAG pipeline to answer questions using the indexed data.
```bash
python generation/rag_chain_langchain.py
```

### 4. Optimization & Evaluation
Analyze the system's performance metrics.
```bash
python -m optimization.chunking_comparison
python -m optimization.topk_analysis
```
*Outputs: `outputs/plots/chunking_comparison.png`, `outputs/plots/topk_vs_recall.png`*

## 📚 Documentation

Detailed guides explaining the conceptual backbone of this repository:

*   [**System Architecture**](docs/rag_architecture.md): Data flow, component hierarchy, and tech stack details.
*   [**Chunking Strategies**](docs/chunking_strategies.md): Analysis of Fixed vs. Recursive vs. Semantic splitting.
*   [**Evaluation Metrics**](docs/evaluation_in_rag.md): Explanation of Recall@k, MRR, and RAGAS metrics.

## 📂 Repository Structure

| Directory | Description |
| :--- | :--- |
| `data/` | Raw documents and scripts for chunking and statistical analysis. |
| `embeddings/` | Scripts for generating and analyzing vector embeddings. |
| `vector_db/` | Wrappers for Vector Stores (ChromaDB, Qdrant). |
| `retrieval/` | Core retrieval logic: Dense, Hybrid (BM25), and Reranking. |
| `generation/` | LLM generation pipelines using LangChain and prompts. |
| `optimization/` | Scripts for analyzing system trade-offs (Latency, Top-K, Chunking). |
| `evaluation/` | Metrics implementation (Recall, Exact Match, RAGAS). |
| `outputs/` | Generated plots, logs, and artifacts from experiments. |
| `docs/` | Detailed architectural documentation. |

## 📊 Results & Analysis

### Chunking Strategy Comparison
Our analysis shows that **Recursive Chunking** offers the best balance for general technical documents, maintaining context better than fixed-size splitting.
![Chunking Comparison](outputs/plots/chunk_distribution_comparison.png)

### Retrieval Performance
Increasing `Top-K` improves Recall up to a point of diminishing returns. Typically, `K=5` is sufficient for high precision without overloading the LLM context window.
![Top-K Analysis](outputs/plots/topk_vs_recall.png)

### Embedding Space
PCA visualization reveals distinct clusters for different document topics (e.g., Quantum Processor vs. Crypto Protocol), confirming the semantic separation capabilities of the model.
![PCA Visualization](outputs/plots/pca_visualization.png)

## 👤 Author

Furkan Karakaya
AI & Computer Vision Engineer

📧 [se.furkankarakaya@gmail.com](mailto:se.furkankarakaya@gmail.com)

## ⭐ If this project helps your workflow or research, consider starring the repository.
