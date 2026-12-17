import os
from pypdf import PdfReader
import chromadb
from groq import Groq

CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
COLLECTION_NAME = "documents"

_client = None
_collection = None
_groq = None


def get_chroma():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = _client.get_or_create_collection(name=COLLECTION_NAME)
    return _collection


def get_groq():
    global _groq
    if _groq is None:
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY not set")
        _groq = Groq(api_key=key)
    return _groq


def extract_pdf_text(path_or_bytes, filename="doc.pdf"):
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
    text = extract_pdf_text(file_bytes)
    chunks = chunk_text(text)
    if not chunks:
        return {"chunks": 0, "message": "No extractable text"}

    col = get_chroma()
    ids = [f"{filename}-{i}" for i in range(len(chunks))]
    metadatas = [{"source": filename, "chunk": i} for i in range(len(chunks))]

    # Upsert (replace existing chunks for same filename)
    try:
        col.delete(where={"source": filename})
    except Exception:
        pass
    col.add(documents=chunks, ids=ids, metadatas=metadatas)
    return {"chunks": len(chunks), "source": filename}


def ask(question, top_k=4):
    col = get_chroma()
    if col.count() == 0:
        return {"answer": "No documents ingested yet. Upload a PDF first.", "sources": []}

    results = col.query(query_texts=[question], n_results=top_k)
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

    client = get_groq()
    resp = client.chat.completions.create(
        model="llama3-8b-8192",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    answer = resp.choices[0].message.content

    sources = [
        {"source": m["source"], "chunk": m["chunk"], "preview": d[:200]}
        for d, m in zip(docs, metas)
    ]
    return {"answer": answer, "sources": sources}
