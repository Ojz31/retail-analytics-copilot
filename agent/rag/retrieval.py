from pathlib import Path
from typing import List, Dict, Tuple
import json
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import numpy as np
import joblib

CHUNK_WINDOW = 2  
MIN_CHUNK_LEN = 30 

def read_docs(docs_dir: str) -> List[Tuple[str, str]]:
    """Return list of (filename, text)."""
    p = Path(docs_dir)
    docs = []
    for fp in sorted(p.glob("*.md")):
        text = fp.read_text(encoding="utf-8")
        docs.append((fp.name, text))
    return docs

def split_into_paragraphs(text: str) -> List[str]:
    """Split by blank line or newline and clean small lines."""
    parts = re.split(r'\n\s*\n', text)
    parts = [p.strip().replace('\n', ' ') for p in parts if len(p.strip()) > 0]
    return parts

def chunk_document(filename: str, text: str) -> List[Dict]:
    """
    Create overlapping chunks from paragraphs using sliding window.
    Each chunk gets a chunk_id like "<filename>::chunk_<n>".
    """
    paras = split_into_paragraphs(text)
    chunks = []
    n = len(paras)
    idx = 0
    while idx < n:
        window = paras[idx: idx + CHUNK_WINDOW]
        content = " ".join(window).strip()
        if len(content) >= MIN_CHUNK_LEN:
            chunk_id = f"{filename}::chunk_{idx}"
            chunks.append({
                "chunk_id": chunk_id,
                "source": filename,
                "content": content
            })
        idx += 1
    return chunks

def build_corpus(docs_dir: str) -> List[Dict]:
    """Read all markdown files and return a list of chunk dicts."""
    docs = read_docs(docs_dir)
    all_chunks = []
    for filename, text in docs:
        ch = chunk_document(filename, text)
        all_chunks.extend(ch)

    for i, c in enumerate(all_chunks):
        c["id"] = i
    return all_chunks

class RetrieverIndex:
    def __init__(self, vectorizer: TfidfVectorizer, matrix, chunks: List[Dict]):
        self.vectorizer = vectorizer
        self.matrix = matrix  
        self.chunks = chunks

def index_corpus(chunks: List[Dict]) -> RetrieverIndex:
    """Build TF-IDF vectorizer and matrix from chunks."""
    texts = [c["content"] for c in chunks]
    vectorizer = TfidfVectorizer(max_features=2000, stop_words="english")
    matrix = vectorizer.fit_transform(texts)
    return RetrieverIndex(vectorizer, matrix, chunks)

def retrieve(index: RetrieverIndex, query: str, k: int = 5) -> List[Dict]:
    """
    Return top-k matching chunks with cosine similarity scores (0..1).
    Each result contains: id, chunk_id, content, source, score.
    """
    q_vec = index.vectorizer.transform([query])
    scores = linear_kernel(q_vec, index.matrix).flatten()
    if np.all(scores == 0):
        top_idx = np.arange(min(k, len(index.chunks)))
    else:
        top_idx = np.argsort(scores)[-k:][::-1]
    results = []
    for idx in top_idx:
        c = index.chunks[int(idx)]
        results.append({
            "id": c["id"],
            "chunk_id": c["chunk_id"],
            "source": c["source"],
            "content": c["content"],
            "score": float(scores[int(idx)])
        })
    return results

def save_index(index: RetrieverIndex, path: str):
    """Save vectorizer, matrix, and chunks (joblib for vectorizer/matrix, json for chunks)."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    joblib.dump(index.vectorizer, str(p / "vectorizer.joblib"))
    joblib.dump(index.matrix, str(p / "matrix.joblib"))
    with open(p / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(index.chunks, f, ensure_ascii=False, indent=2)
def build_and_index(docs_dir: str = "docs", persist_dir: str = None) -> RetrieverIndex:
    chunks = build_corpus(docs_dir)
    idx = index_corpus(chunks)
    if persist_dir:
        save_index(idx, persist_dir)
    return idx


def load_index(path: str) -> RetrieverIndex:
    p = Path(path)
    vectorizer = joblib.load(str(p / "vectorizer.joblib"))
    matrix = joblib.load(str(p / "matrix.joblib"))
    with open(p / "chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)


