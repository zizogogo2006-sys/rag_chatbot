# RAG Chatbot

Retrieval-Augmented Generation chatbot. Uses Streamlit, LangChain, and Pinecone to search internal company knowledge.

## Architecture
- Language: Python 3.11+
- Framework: Streamlit
- LLM Engine: LangChain & OpenAI
- Vector Database: Pinecone

## Setup

Run locally with Docker:
```bash
docker-compose up --build
```

Run tests:
```bash
pytest tests/
```
