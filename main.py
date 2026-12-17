import os
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import rag

app = FastAPI(
    title="RAG Document Q&A",
    description="Upload PDFs and ask questions. Retrieval-Augmented Generation with ChromaDB + OpenRouter LLM.",
    version="1.0.0",
)


class AskRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        data = await file.read()
        result = rag.ingest_pdf(data, file.filename)
        return {"filename": file.filename, **result}
    except Exception as e:
        return {"filename": file.filename, "chunks": 0, "message": f"Error: {e}"}


@app.post("/ask")
def ask_endpoint(req: AskRequest):
    try:
        return rag.ask(req.question)
    except Exception as e:
        return {"answer": f"Error: {e}", "sources": []}


@app.get("/stats")
def stats():
    col = rag.get_chroma()
    return {"chunks_indexed": col.count()}


@app.get("/", response_class=HTMLResponse)
def root():
    return HTML_PAGE


HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>RAG Document Q&A</title>
<meta name="viewport" content="width=device-width, initial-scale=1" />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap" rel="stylesheet">
<style>
  :root{--bg:#0B0E14;--surface:#121722;--surface-2:#182030;--border:#242C3D;--text:#E6EAF2;--muted:#8A93A6;--accent:#4C7DFF;--green:#2ECC8F;--amber:#F4B740}
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:var(--bg);color:var(--text);font-family:'Inter',system-ui,sans-serif;padding:28px;max-width:1200px;margin:0 auto}
  header{padding-bottom:18px;border-bottom:1px solid var(--border);margin-bottom:22px}
  .eyebrow{font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);font-weight:600}
  h1{font-size:1.4rem;font-weight:700;margin-top:2px}
  .grid{display:grid;grid-template-columns:1fr 1.6fr;gap:18px}
  .panel{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:18px;margin-bottom:18px}
  .panel-title{font-size:.78rem;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);font-weight:600;margin-bottom:12px}
  .drop{border:1px dashed var(--border);border-radius:10px;padding:24px;text-align:center;color:var(--muted);font-size:.82rem;cursor:pointer;transition:.15s}
  .drop:hover{border-color:var(--accent);color:var(--text)}
  .btn{background:var(--accent);color:#fff;border:none;border-radius:8px;padding:9px 16px;font-size:.82rem;font-weight:600;cursor:pointer}
  .btn:hover{filter:brightness(1.1)}
  .btn:disabled{opacity:.5;cursor:not-allowed}
  textarea{width:100%;background:var(--surface-2);border:1px solid var(--border);color:var(--text);border-radius:8px;padding:10px 12px;font-size:.85rem;font-family:'Inter',sans-serif;resize:vertical;min-height:70px}
  textarea:focus{outline:none;border-color:var(--accent)}
  .chat{display:flex;flex-direction:column;gap:12px;max-height:520px;overflow-y:auto;margin-bottom:12px}
  .msg{padding:12px 14px;border-radius:10px;font-size:.85rem;line-height:1.5}
  .msg.user{background:rgba(76,125,255,.14);border:1px solid rgba(76,125,255,.3);align-self:flex-end;max-width:80%}
  .msg.bot{background:var(--surface-2);border:1px solid var(--border);align-self:flex-start;max-width:90%}
  .sources{margin-top:8px;font-size:.72rem;color:var(--muted);font-family:'JetBrains Mono',monospace}
  .sources div{padding:4px 8px;background:var(--surface);border-radius:6px;margin-top:4px;border-left:2px solid var(--accent)}
  .stat{display:flex;justify-content:space-between;font-size:.82rem;font-family:'JetBrains Mono',monospace;padding:6px 0}
  .toast{position:fixed;bottom:24px;right:24px;background:var(--surface-2);border:1px solid var(--border);border-left:3px solid var(--green);padding:12px 16px;border-radius:10px;font-size:.82rem;opacity:0;transition:.25s;max-width:340px}
  .toast.show{opacity:1}
  .toast.err{border-left-color:#FF5C6C}
  @media(max-width:900px){.grid{grid-template-columns:1fr}}
</style>
</head>
<body>
<header>
  <div class="eyebrow">Retrieval-Augmented Generation</div>
  <h1>RAG Document Q&A</h1>
</header>

<div class="grid">
  <div>
    <div class="panel">
      <div class="panel-title">Upload PDF</div>
      <input type="file" id="file" accept=".pdf" style="display:none" onchange="handleFile()" />
      <div class="drop" onclick="document.getElementById('file').click()">
        Click to select a PDF<br><span style="font-size:.72rem">or drag &amp; drop</span>
      </div>
      <div id="upload-status" style="margin-top:10px;font-size:.78rem;color:var(--muted)"></div>
    </div>

    <div class="panel">
      <div class="panel-title">Index Stats</div>
      <div class="stat"><span>Chunks indexed</span><span id="chunk-count">—</span></div>
      <div class="stat"><span>Embedding model</span><span>MiniLM-L6-v2</span></div>
      <div class="stat"><span>LLM</span><span>Llama 3.3 70B (OpenRouter)</span></div>
    </div>
  </div>

  <div class="panel">
    <div class="panel-title">Ask a question</div>
    <div class="chat" id="chat">
      <div class="msg bot">Upload a PDF on the left, then ask me anything about it.</div>
    </div>
    <textarea id="question" placeholder="e.g. What is the main conclusion of the paper?"></textarea>
    <div style="display:flex;justify-content:flex-end;margin-top:10px">
      <button class="btn" id="ask-btn" onclick="ask()">Ask →</button>
    </div>
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
function toast(msg, err=false){
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.toggle('err', err);
  t.classList.add('show');
  setTimeout(()=>t.classList.remove('show'), 3000);
}

async function refreshStats(){
  try{
    const r = await fetch('/stats');
    const s = await r.json();
    document.getElementById('chunk-count').textContent = s.chunks_indexed;
  }catch(e){}
}

async function handleFile(){
  const file = document.getElementById('file').files[0];
  if(!file) return;
  const status = document.getElementById('upload-status');
  status.textContent = `Uploading ${file.name}…`;
  const fd = new FormData();
  fd.append('file', file);
  try{
    const r = await fetch('/upload', {method:'POST', body: fd});
    const data = await r.json();
    status.textContent = `✓ Indexed ${data.chunks} chunks from ${file.name}`;
    toast(`Indexed ${data.chunks} chunks`);
    refreshStats();
  }catch(e){
    status.textContent = 'Upload failed';
    toast('Upload failed', true);
  }
}

function addMsg(role, text, sources){
  const chat = document.getElementById('chat');
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.textContent = text;
  if(sources && sources.length){
    const src = document.createElement('div');
    src.className = 'sources';
    src.innerHTML = '<strong>Sources:</strong>' + sources.map(s =>
      `<div>[${s.source} · chunk ${s.chunk}] ${s.preview}…</div>`).join('');
    div.appendChild(src);
  }
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

async function ask(){
  const q = document.getElementById('question').value.trim();
  if(!q) return;
  const btn = document.getElementById('ask-btn');
  btn.disabled = true;
  addMsg('user', q);
  document.getElementById('question').value = '';
  const loading = document.createElement('div');
  loading.className = 'msg bot';
  loading.textContent = 'Thinking…';
  document.getElementById('chat').appendChild(loading);
  try{
    const r = await fetch('/ask', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({question: q})
    });
    const data = await r.json();
    loading.remove();
    addMsg('bot', data.answer, data.sources);
  }catch(e){
    loading.remove();
    addMsg('bot', 'Error: ' + e.message);
    toast('Ask failed', true);
  }
  btn.disabled = false;
}

// drag & drop
const drop = document.querySelector('.drop');
['dragover','dragleave','drop'].forEach(evt=>{
  drop.addEventListener(evt, e=>{
    e.preventDefault();
    if(evt==='drop'){
      const file = e.dataTransfer.files[0];
      if(file && file.name.endsWith('.pdf')){
        document.getElementById('file').files = e.dataTransfer.files;
        handleFile();
      }
    }
  });
});

refreshStats();
</script>
</body>
</html>
"""
