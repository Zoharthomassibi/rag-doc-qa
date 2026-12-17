import os
os.environ["CHROMA_DIR"] = "./test_chroma"

from fastapi.testclient import TestClient
from main import app
from rag import chunk_text

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200


def test_chunk_text():
    chunks = chunk_text("Hello world. " * 200, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(isinstance(c, str) for c in chunks)


def test_stats_empty():
    r = client.get("/stats")
    assert r.status_code == 200
    assert "chunks_indexed" in r.json()


def test_root_html():
    r = client.get("/")
    assert r.status_code == 200
    assert "RAG Document Q&A" in r.text


def test_ask_without_docs():
    r = client.post("/ask", json={"question": "test"})
    assert r.status_code == 200
    assert "No documents" in r.json()["answer"]
