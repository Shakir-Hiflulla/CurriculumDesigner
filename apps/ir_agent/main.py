# apps/ir_agent/main.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict
import os, glob
import numpy as np
from sentence_transformers import SentenceTransformer

app = FastAPI(title="IR Agent (NumPy Cosine, no FAISS)", version="1.0")

# ---- Simple corpus + embedding store ----
MODEL_NAME = os.getenv("IR_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CORPUS_DIR = os.getenv("IR_CORPUS_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "data", "corpus"))

model: SentenceTransformer | None = None
docs: List[Dict] = []
embeddings: np.ndarray | None = None  # shape: (N, D), L2-normalized

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5

def _read_corpus() -> List[Dict]:
    os.makedirs(CORPUS_DIR, exist_ok=True)
    items = []
    for path in sorted(glob.glob(os.path.join(CORPUS_DIR, "*.txt"))):
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read().strip()
        except Exception:
            text = ""
        items.append({
            "path": path,
            "title": os.path.basename(path),
            "text": text
        })
    return items

def _encode_texts(texts: List[str]) -> np.ndarray:
    # normalize_embeddings=True gives L2-normalized vectors -> cosine == dot
    vecs = model.encode(texts, batch_size=32, convert_to_numpy=True, normalize_embeddings=True)
    # ensure float32 to save RAM and for fast dot-products
    if vecs.dtype != np.float32:
        vecs = vecs.astype(np.float32)
    return vecs

def build_index() -> None:
    global model, docs, embeddings
    if model is None:
        model = SentenceTransformer(MODEL_NAME)
    docs = _read_corpus()
    texts = [d["text"] if d["text"] else d["title"] for d in docs]
    if len(texts) == 0:
        embeddings = np.zeros((0, 384), dtype=np.float32)  # default dim; will be ignored
        return
    embeddings = _encode_texts(texts)
    print(f"[IR] Indexed {len(docs)} documents from {CORPUS_DIR} with dim={embeddings.shape[1]}")

def _top_k_cosine(query: str, k: int) -> List[int]:
    if embeddings is None or len(docs) == 0:
        return []
    q = _encode_texts([query])[0]  # already L2-normalized
    # cosine = dot since both q and embeddings are normalized
    scores = embeddings @ q  # shape (N,)
    k = max(1, min(k, scores.shape[0]))
    # argpartition for fast top-k
    idx = np.argpartition(-scores, kth=k-1)[:k]
    # sort those k by score desc
    idx = idx[np.argsort(-scores[idx])]
    return idx.tolist(), scores

@app.on_event("startup")
def _startup():
    build_index()

@app.get("/health")
def health():
    return {"status": "ok", "num_docs": len(docs)}

@app.post("/reindex")
def reindex():
    build_index()
    return {"status": "reindexed", "num_docs": len(docs)}

@app.post("/search")
def search(req: SearchRequest):
    if embeddings is None or len(docs) == 0:
        return {"results": []}
    idxs, scores = _top_k_cosine(req.query, req.top_k)
    results = []
    for i in idxs:
        d = docs[i]
        snippet = (d["text"][:280] + "…") if len(d["text"]) > 280 else d["text"]
        results.append({
            "title": d["title"],
            "path": d["path"],
            "score": float(scores[i]),
            "snippet": snippet
        })
    return {"results": results}
