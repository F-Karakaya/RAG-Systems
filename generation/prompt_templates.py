from langchain_core.prompts import PromptTemplate

# Standard RAG Prompt
RAG_TEMPLATE_STR = """You are a helpful AI assistant. Use the following pieces of context to answer the user's question.
If the context doesn't contain the answer, just say that you don't know, don't try to make up an answer.

Context:
{context}

Question:
{question}

Answer:"""

RAG_PROMPT = PromptTemplate(
    template=RAG_TEMPLATE_STR, 
    input_variables=["context", "question"]
)

# Refined / Concise Prompt
CONCISE_TEMPLATE_STR = """Answer the question based only on the following context:
{context}

Question: {question}

Answer concisely:"""

CONCISE_PROMPT = PromptTemplate(
    template=CONCISE_TEMPLATE_STR,
    input_variables=["context", "question"]
)
