"""Retrieval over NoorMart's SOPs (knowledge/*.md) for the copilot.

Chunks = one "##" section each (with the document title), embedded with BAAI/bge-small-en-v1.5
on the CPU (one thread; ~100 chunks, a few seconds). Vectors live in Postgres as real[]
(pgvector isn't installed on this server); search loads them once and does cosine in numpy,
blended with a small keyword score so exact terms (e.g. "FEFO", "SUP-BEV") still win.

Build: python rag.py build      Search: python rag.py "what do we do when a chiller is warm"
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import re
import sys
import threading
from pathlib import Path

import numpy as np

from db import connect

ROOT = Path(__file__).resolve().parent.parent
KB = ROOT / "knowledge"
MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_model = None
_index = None
_lock = threading.Lock()


def model():
    global _model
    with _lock:
        if _model is None:
            import torch
            from sentence_transformers import SentenceTransformer
            torch.set_num_threads(1)
            _model = SentenceTransformer(MODEL, device="cpu", cache_folder=str(ROOT / "models" / "hf"))
    return _model


def chunks():
    out = []
    for f in sorted(KB.glob("*.md")):
        text = f.read_text()
        title = text.splitlines()[0].lstrip("# ").strip()
        intro, *parts = re.split(r"\n(?=## )", text)
        body = intro.split("\n", 1)[1].strip() if "\n" in intro else ""
        if body:
            out.append({"doc": f.stem, "title": title, "heading": "", "text": body})
        for p in parts:
            head, _, rest = p.partition("\n")
            out.append({"doc": f.stem, "title": title, "heading": head.lstrip("# ").strip(), "text": rest.strip()})
    return out


def build():
    cs = chunks()
    vecs = model().encode([f"{c['title']}. {c['heading']}. {c['text']}" for c in cs], normalize_embeddings=True, batch_size=16)
    with connect() as conn:
        conn.execute("""DROP TABLE IF EXISTS kb_chunks;
            CREATE TABLE kb_chunks (id serial PRIMARY KEY, doc text, title text, heading text, text text, emb real[])""")
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO kb_chunks (doc, title, heading, text, emb) VALUES (%s, %s, %s, %s, %s)",
                            [(c["doc"], c["title"], c["heading"], c["text"], v.astype(float).tolist()) for c, v in zip(cs, vecs)])
        conn.commit()
    print("chunks", len(cs))


def index():
    global _index
    if _index is None:
        with connect() as conn:
            rows = conn.execute("SELECT doc, title, heading, text, emb FROM kb_chunks ORDER BY id").fetchall()
        _index = ([{"doc": r[0], "title": r[1], "heading": r[2], "text": r[3]} for r in rows],
                  np.array([r[4] for r in rows], dtype=np.float32))
    return _index


WORD = re.compile(r"[a-z0-9\-]{3,}")
STOP = set("the and for with what when how our are you does that this from have who which into".split())


def search(q: str, k: int = 3):
    docs, M = index()
    v = model().encode([QUERY_PREFIX + q], normalize_embeddings=True)[0]
    sim = M @ v
    terms = {t for t in WORD.findall(q.lower()) if t not in STOP}
    kw = np.array([len(terms & set(WORD.findall((d["title"] + " " + d["heading"] + " " + d["text"]).lower()))) / max(1, len(terms))
                   for d in docs])
    score = sim + 0.15 * kw
    top = np.argsort(-score)[:k]
    return [{**docs[i], "score": round(float(score[i]), 3)} for i in top]


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    else:
        for r in search(" ".join(sys.argv[1:])):
            print(r["score"], r["title"], "/", r["heading"], "|", r["text"][:90].replace("\n", " "))
