# Internal Knowledge RAG Chatbot

Enterprise-grade Retrieval-Augmented Generation chatbot built with Streamlit and LangChain. Vectorizes internal company knowledge via Pinecone.

## Architecture
- **Language**: Python 3.11+
- **Framework**: Streamlit
- **LLM Engine**: LangChain & OpenAI
- **Vector Database**: Pinecone

## Infrastructure
This service is fully containerized and includes a CI/CD pipeline.

### Running Locally with Docker
```bash
docker-compose up --build
```

### Running Tests
We use Pytest for continuous integration.
```bash
pytest tests/
```
