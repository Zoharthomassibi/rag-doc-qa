import os
import io
import hashlib
from pypdf import PdfReader
import chromadb
from openai import OpenAI

CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
COLLECTION_NAME = "documents"
EMBED_DIM = 256

_client = None
_collection = None
_llm = None


def simple_embed(text):
    """Deterministic lightweight embedding - no model download, no RAM spike."""
    vec = [0.0] * EMBED_DIM
    tokens = text.lower().split()
    if not tokens:
        return vec
    for tok in tokens:
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        vec[h % EMBED_DIM] += 1.0
    norm = sum(v * v for v in vec) ** 0.5 or 1.0
    return [v / norm for v in vec]


def get_chroma():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = _client.get_or_create_collection(name=COLLECTION_NAME)
    return _collection


def get_llm():
    global _llm
    if _llm is None:
        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY not set")
        _llm = OpenAI(
            api_key=key,
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "https://rag-doc-qa.onrender.com",
                "X-OpenRouter-Title": "RAG Document Q&A",
            },
        )
    return _llm


def extract_pdf_text(path_or_bytes):
    if isinstance(path_or_bytes, bytes):
        path_or_bytes = io.BytesIO(path_or_bytes)
    reader = PdfReader(path_or_bytes)
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"
    return text


def chunk_text(text, chunk_size=700, overlap=120):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
        if end >= len(text):
            break
    return [c.strip() for c in chunks if c.strip()]


def ingest_pdf(file_bytes, filename):
    try:
        text = extract_pdf_text(file_bytes)
        chunks = chunk_text(text)
        if not chunks:
            return {"chunks": 0, "message": "No extractable text in PDF"}

        col = get_chroma()
        ids = [f"{filename}-{i}" for i in range(len(chunks))]
        metadatas = [{"source": filename, "chunk": i} for i in range(len(chunks))]
        embeddings = [simple_embed(c) for c in chunks]

        try:
            col.delete(where={"source": filename})
        except Exception:
            pass

        col.add(
            documents=chunks,
            ids=ids,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        return {"chunks": len(chunks), "source": filename}
    except Exception as e:
        return {"chunks": 0, "message": f"Upload error: {e}"}


def ask(question, top_k=4):
    try:
        col = get_chroma()
        if col.count() == 0:
            return {"answer": "No documents ingested yet. Upload a PDF first.", "sources": []}

        q_embed = simple_embed(question)
        results = col.query(query_embeddings=[q_embed], n_results=top_k)
        docs = results["documents"][0]
        metas = results["metadatas"][0]

        context = "\n\n---\n\n".join(
            f"[Source: {m['source']} chunk {m['chunk']}]\n{d}"
            for d, m in zip(docs, metas)
        )

        prompt = f"""You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't have enough information in the provided documents."
Cite sources in brackets like [Source: filename].

Context:
{context}

Question: {question}

Answer:"""

        client = get_llm()
        resp = client.chat.completions.create(
            model="meta-llama/llama-3.3-70b-instruct:free",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        answer = resp.choices[0].message.content

        sources = [
            {"source": m["source"], "chunk": m["chunk"], "preview": d[:200]}
            for d, m in zip(docs, metas)
        ]
        return {"answer": answer, "sources": sources}
    except Exception as e:
        return {"answer": f"Error: {e}", "sources": []}
