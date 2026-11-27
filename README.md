# Agent-Based RAG System

An agent (Claude + tool use) that decides when and how to search your documents,
can run multiple searches per question, do math, and cites its sources.

## Setup
    pip install -r requirements.txt
    export ANTHROPIC_API_KEY=your_key_here     # Windows: set ANTHROPIC_API_KEY=...
    python main.py

Put your own .txt / .md / .pdf files in `data/`.

## Structure
- rag.py    – load, chunk, TF-IDF index, search
- tools.py  – tool schemas (search_documents, list_documents, calculator)
- agent.py  – agent loop (reason → call tools → observe → answer)
- main.py   – CLI chat

## Try
- "How much leave carries over, and how many total days could I have in a year?"
- "Compare the Pro and Business plans for 5 users over 12 months."

## Upgrade ideas
Swap TF-IDF for sentence-transformers + FAISS/Chroma, add a web-search tool,
add reranking, or wrap `RAGAgent` in a FastAPI/Streamlit UI.
