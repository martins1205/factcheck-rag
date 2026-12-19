"""
Step 11: FastAPI serving.
Run:  uvicorn src.api.app:app --host 0.0.0.0 --port 8000

Env vars:
  OPENAI_API_KEY (required)
  OPENAI_MODEL   (default gpt-4o-mini)
"""

from contextlib import asynccontextmanager
from pathlib import Path
import os, sys, re, json
import numpy as np
import pandas as pd
import faiss
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from openai import OpenAI

# reuse prompts from src/verdict/prompts.py
sys.path.insert(0, str(Path(__file__).parent.parent / "verdict"))
from prompts import make_messages, parse_json, normalize

DATA_PROCESSED = Path("data/processed")
STATE: dict = {}


class ClaimRequest(BaseModel):
    claim: str
    top_k: int = 5


class EvidenceItem(BaseModel):
    rank: int
    page_title: str
    sentence_id: int
    sentence: str
    score: float


class VerdictResponse(BaseModel):
    claim: str
    verdict: str
    confidence: float
    evidence_ids: list[int]
    explanation: str
    evidence: list[EvidenceItem]


def tokenize(t): return re.findall(r"[a-z0-9]+", t.lower())


@asynccontextmanager
async def lifespan(app):
    print("[STARTUP] loading resources...")
    corpus = pd.read_parquet(DATA_PROCESSED / "evidence_corpus.parquet")
    STATE["chunk_texts"]  = corpus["chunk_text"].fillna("").tolist()
    STATE["page_titles"]  = corpus["page_title"].values
    STATE["sentence_ids"] = corpus["sentence_id"].values
    STATE["index"]        = faiss.read_index(str(DATA_PROCESSED / "faiss.index"))
    STATE["dense"]        = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    STATE["reranker"]     = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    STATE["bm25"]         = BM25Okapi([tokenize(t) for t in STATE["chunk_texts"]])
    STATE["llm"]          = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    STATE["model"]        = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    print(f"[STARTUP] ready: {len(STATE['chunk_texts'])} chunks")
    yield
    print("[SHUTDOWN]")


app = FastAPI(title="Fact-Check RAG", version="0.1.0", lifespan=lifespan)


def retrieve(claim: str, top_k: int) -> list[dict]:
    q = STATE["dense"].encode([claim], normalize_embeddings=True).astype("float32")
    _, dense_idxs = STATE["index"].search(q, 10)
    dense_list = [(int(j), r + 1) for r, j in enumerate(dense_idxs[0])]

    scores = STATE["bm25"].get_scores(tokenize(claim))
    bm25_idx = np.argsort(scores)[::-1][:10]
    bm25_list = [(int(j), r + 1) for r, j in enumerate(bm25_idx)]

    rrf = {}
    for cidx, rank in dense_list:
        rrf[cidx] = rrf.get(cidx, 0.0) + 1.0 / (60 + rank)
    for cidx, rank in bm25_list:
        rrf[cidx] = rrf.get(cidx, 0.0) + 1.0 / (60 + rank)
    fused = sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)[:20]

    pairs = [[claim, STATE["chunk_texts"][cidx]] for cidx, _ in fused]
    scores = STATE["reranker"].predict(pairs, batch_size=16)
    order = np.argsort(scores)[::-1]

    out = []
    for rank, j in enumerate(order[:top_k], start=1):
        cidx = fused[j][0]
        out.append({
            "rank": rank,
            "page_title": str(STATE["page_titles"][cidx]),
            "sentence_id": int(STATE["sentence_ids"][cidx]),
            "sentence": STATE["chunk_texts"][cidx],
            "score": float(scores[j]),
        })
    return out


@app.get("/health")
def health():
    return {"status": "ok", "corpus_size": len(STATE.get("chunk_texts", []))}


@app.post("/verify", response_model=VerdictResponse)
def verify(req: ClaimRequest):
    if not req.claim.strip():
        raise HTTPException(400, "claim is empty")
    if req.top_k < 1 or req.top_k > 10:
        raise HTTPException(400, "top_k must be 1-10")

    evidence = retrieve(req.claim, req.top_k)
    msgs = make_messages(req.claim, [e["sentence"] for e in evidence])

    try:
        r = STATE["llm"].chat.completions.create(
            model=STATE["model"], messages=msgs,
            response_format={"type": "json_object"}, temperature=0,
        )
        raw = r.choices[0].message.content
    except Exception as e:
        raise HTTPException(500, f"LLM error: {e}")

    parsed = parse_json(raw)
    if parsed is None:
        parsed = {"verdict": "NEI", "confidence": 0.0, "evidence_ids": [], "explanation": "parse_failed"}
    norm = normalize(parsed, req.top_k)

    return VerdictResponse(
        claim=req.claim, verdict=norm["verdict"], confidence=norm["confidence"],
        evidence_ids=norm["evidence_ids"], explanation=norm["explanation"],
        evidence=[EvidenceItem(**e) for e in evidence],
    )