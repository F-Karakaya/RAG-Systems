# Evaluation in RAG Systems

Measuring the quality of a RAG pipeline is difficult because it consists of two distinct stages: Retrieval and Generation. We must measure both.

## 1. Retrieval Metrics (Is the context relevant?)

### Recall@K
- **Definition**: What percentage of the *ground truth* relevant documents appeared in the top `K` retrieved results?
- **Interpretation**: High recall means your search engine is finding the right info. Low recall means your embeddings or search strategy are failing.

### Mean Reciprocal Rank (MRR)
- **Definition**: The average of (1 / rank) of the first correct answer.
- **Interpretation**: Penalizes systems where the correct answer is low in the list (e.g., at position #5 vs position #1). We want the right answer at #1.

## 2. Generation Metrics (Is the answer good?)

### Exact Match / F1 Score
- **Definition**: Overlap between the generated answer tokens and a reference "gold" answer.
- **Interpretation**: Good for factoid questions. Bad for long-form explanations where the wording might vary but the meaning is correct.

### RAGAS (Faithfulness & Answer Relevance)
- **Faithfulness**: Uses an LLM to check if the claims in the answer can be inferred from the retrieved context. (Prevents Hallucination).
- **Answer Relevance**: Uses an LLM to check if the answer actually addresses the user's question.

## 3. How to Run Evaluation
This repository includes scripts to compute these metrics:
- `evaluation/retrieval_metrics.py`: Computes Recall and MRR.
- `evaluation/answer_evaluation.py`: Computes text overlap metrics.
