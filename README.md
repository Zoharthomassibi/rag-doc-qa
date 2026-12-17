# RAG Document Q&A


🔗 **Live App:** https://rag-doc-qa-9sag.onrender.com/  
📘 **API Docs:** https://rag-doc-qa-9sag.onrender.com/docs  
❤️ **Health:** https://rag-doc-qa-9sag.onrender.com/health

> Free tier note: first request after inactivity may take ~50 seconds to wake.

## What it does

Upload PDF documents, ask questions in plain English, and get grounded answers with source citations. Built with FastAPI, ChromaDB, and Groq (Llama3-8b).

## Architecture

1. **Upload** → extract text via `pypdf` → chunk into ~700-char pieces
2. **Embed** → ChromaDB's built-in MiniLM-L6-v2 embeddings → persisted to disk
3. **Ask** → embed query → retrieve top-k chunks → build prompt → LLM response with citations
4. **Frontend** → single HTML page served from FastAPI

## Endpoints

| Method | Path | Description |
|---|---|---|
| POST | `/upload` | Upload and index a PDF |
| POST | `/ask` | Ask a question, return answer + sources |
| GET | `/stats` | Chunk count in vector DB |
| GET | `/health` | Health check |
| GET | `/` | Chat UI |
| GET | `/docs` | Swagger UI |

## Tech Stack

Python · FastAPI · ChromaDB · pypdf · Groq · Llama3-8b · Docker · Render

## Local development

```bash
docker-compose up --build
```

<img width="1528" height="567" alt="image" src="https://github.com/user-attachments/assets/fa94f1b6-c236-4e6d-84c1-c91726fffd80" />
