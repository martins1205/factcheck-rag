"""
Step 7b: retrieve evidence for LIAR test claims using the same hybrid pipeline.
Run:  python src/retrieval/07b_retrieve_liar.py

Produces:
  data/processed/hybrid_results_liar.parquet  (per-claim top-10)

NOTE: LIAR has no gold evidence, so recall@k cannot be computed.
      The corpus is the FEVER-derived one (~1,284 pages) — a documented
      limitation for cross-dataset transfer (RQ2). Full-corpus retrieval is
      Phase 5 work.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
import faiss
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

DATA_PROCESSED = Path("data/processed")
CORPUS_PATH    = DATA_PROCESSED / "evidence_corpus.parquet"
LIAR_EVAL_PATH = DATA_PROCESSED / "liar_eval.parquet"
INDEX_PATH     = DATA_PROCESSED / "faiss.index"
OUT_PATH       = DATA_PROCESSED / "hybrid_results_liar.parquet"

DENSE_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K        = 60
FUSION_DEPTH = 10
TOP_N        = 10

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def tokenize(t): return re.findall(r"[a-z0-9]+", t.lower())


def main():
    corpus = pd.read_parquet(CORPUS_PATH)
    page_titles  = corpus["page_title"].values
    sentence_ids = corpus["sentence_id"].values
    chunk_texts  = corpus["chunk_text"].fillna("").tolist()
    print(f"[LOAD] corpus: {corpus.shape}")

    liar = pd.read_parquet(LIAR_EVAL_PATH).reset_index(drop=True)
    print(f"[LOAD] LIAR eval: {len(liar)} claims")

    print("[BM25] building index")
    bm25 = BM25Okapi([tokenize(t) for t in chunk_texts])

    print(f"[DENSE] device={DEVICE}")
    index = faiss.read_index(str(INDEX_PATH))
    dense_model = SentenceTransformer(DENSE_MODEL, device=DEVICE)
    queries = dense_model.encode(
        liar["claim"].tolist(), batch_size=128,
        show_progress_bar=True, convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")
    _, dense_idxs = index.search(queries, FUSION_DEPTH)

    print("[BM25] scoring queries")
    bm25_top = []
    for txt in liar["claim"]:
        scores = bm25.get_scores(tokenize(txt))
        top_idx = np.argsort(scores)[::-1][:FUSION_DEPTH]
        bm25_top.append([(int(j), r + 1) for r, j in enumerate(top_idx)])

    print("[FUSE] RRF")
    fused_per_claim = []
    for i in range(len(liar)):
        dense_list = [(int(j), r + 1) for r, j in enumerate(dense_idxs[i])]
        rrf = {}
        for cidx, rank in dense_list:
            rrf[cidx] = rrf.get(cidx, 0.0) + 1.0 / (RRF_K + rank)
        for cidx, rank in bm25_top[i]:
            rrf[cidx] = rrf.get(cidx, 0.0) + 1.0 / (RRF_K + rank)
        fused_per_claim.append(sorted(rrf.items(), key=lambda kv: kv[1], reverse=True))

    print(f"[RERANK] loading {RERANK_MODEL}")
    reranker = CrossEncoder(RERANK_MODEL, device=DEVICE)
    all_pairs, slices = [], []
    for i in range(len(liar)):
        claim_text = liar.iloc[i]["claim"]
        fused = fused_per_claim[i]
        start = len(all_pairs)
        for cidx, _ in fused:
            all_pairs.append([claim_text, chunk_texts[cidx]])
        slices.append((start, len(all_pairs), [cidx for cidx, _ in fused]))

    print(f"[RERANK] scoring {len(all_pairs)} pairs...")
    all_scores = reranker.predict(all_pairs, batch_size=64, show_progress_bar=True)

    rows = []
    for i in range(len(liar)):
        start, end, cidx_list = slices[i]
        s = all_scores[start:end]
        order = np.argsort(s)[::-1]
        cid = str(liar.iloc[i]["id"])
        for rank, j in enumerate(order[:TOP_N], start=1):
            cidx = cidx_list[j]
            rows.append({
                "claim_id": cid, "rank": rank, "chunk_idx": int(cidx),
                "score": float(s[j]), "page_title": page_titles[cidx],
                "sentence_id": int(sentence_ids[cidx]),
            })

    pd.DataFrame(rows).to_parquet(OUT_PATH, index=False)
    print(f"[SAVE] {OUT_PATH}  ({len(rows)} rows, {len(liar)} claims)")


if __name__ == "__main__":
    main()