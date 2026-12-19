"""
Step 6: hybrid (RRF) fusion + cross-encoder rerank.
Run:  python src/retrieval/06_hybrid_rerank.py

Produces:
  data/processed/retrieval_metrics.csv      (appends hybrid_rrf, hybrid_rerank)
  data/processed/hybrid_results.parquet     (per-claim top-10 reranked)
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder

DATA_PROCESSED = Path("data/processed")
CORPUS_PATH    = DATA_PROCESSED / "evidence_corpus.parquet"
EVAL_PATH      = DATA_PROCESSED / "fever_eval.parquet"
INDEX_PATH     = DATA_PROCESSED / "faiss.index"
BM25_PATH      = DATA_PROCESSED / "bm25_results.parquet"
METRICS_PATH   = DATA_PROCESSED / "retrieval_metrics.csv"
RESULTS_PATH   = DATA_PROCESSED / "hybrid_results.parquet"

DENSE_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RRF_K         = 60
FUSION_DEPTH  = 10      # from each list (BM25 saved only top-10)
RERANK_TOP_N  = 10
EVAL_K        = [1, 3, 5, 10]

import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def gold_pages(ev_json):
    if ev_json is None or (isinstance(ev_json, float) and pd.isna(ev_json)):
        return set()
    ev = json.loads(ev_json) if isinstance(ev_json, str) else ev_json
    if ev is None:
        return set()
    pages = set()
    for ev_set in ev:
        for item in ev_set:
            if item and len(item) >= 3 and item[2] is not None:
                pages.add(item[2])
    return pages


def main():
    # 1. Load corpus + eval claims
    corpus = pd.read_parquet(CORPUS_PATH)
    page_titles  = corpus["page_title"].values
    sentence_ids = corpus["sentence_id"].values
    chunk_texts  = corpus["chunk_text"].fillna("").tolist()
    print(f"[LOAD] corpus: {corpus.shape}")

    fever_eval = pd.read_parquet(EVAL_PATH)
    claims_with_ev = fever_eval[
        fever_eval["evidence_json"].apply(lambda x: len(gold_pages(x)) > 0)
    ].reset_index(drop=True)
    n = len(claims_with_ev)
    print(f"[LOAD] {n} claims with gold evidence")

    # 2. Dense retrieval (re-embed queries, top-FUSION_DEPTH)
    print(f"[DENSE] device={DEVICE}  loading index + model")
    index = faiss.read_index(str(INDEX_PATH))
    dense_model = SentenceTransformer(DENSE_MODEL, device=DEVICE)
    queries = dense_model.encode(
        claims_with_ev["claim"].tolist(),
        batch_size=128, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=True,
    ).astype("float32")
    _, dense_idxs = index.search(queries, FUSION_DEPTH)

    # 3. BM25 results
    bm25_df = pd.read_parquet(BM25_PATH)
    bm25_by_claim = {}
    for cid, g in bm25_df.groupby("claim_id"):
        g = g.sort_values("rank")
        bm25_by_claim[cid] = list(zip(g["chunk_idx"].values, g["rank"].values))
    print(f"[BM25] loaded top results for {len(bm25_by_claim)} claims")

    # 4. RRF fusion
    print(f"[FUSE] RRF k={RRF_K}, depth={FUSION_DEPTH} per retriever")
    fused_per_claim = []
    for i, row in claims_with_ev.iterrows():
        cid = str(row["id"])
        dense_list = [(int(j), r + 1) for r, j in enumerate(dense_idxs[i])]
        bm25_list  = bm25_by_claim.get(cid, [])[:FUSION_DEPTH]

        rrf = {}
        for cidx, rank in dense_list:
            rrf[cidx] = rrf.get(cidx, 0.0) + 1.0 / (RRF_K + rank)
        for cidx, rank in bm25_list:
            rrf[cidx] = rrf.get(cidx, 0.0) + 1.0 / (RRF_K + rank)

        fused = sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)
        fused_per_claim.append(fused)

    # 5. Hybrid RRF recall (pre-rerank)
    recall_rrf = {k: 0 for k in EVAL_K}
    for i, row in claims_with_ev.iterrows():
        gpages = gold_pages(row["evidence_json"])
        for k in EVAL_K:
            top_pages = [page_titles[cidx] for cidx, _ in fused_per_claim[i][:k]]
            if any(p in gpages for p in top_pages):
                recall_rrf[k] += 1

    print(f"\n[RECALL] hybrid_rrf page-level Recall@k (n={n}):")
    for k in EVAL_K:
        print(f"  Recall@{k:>2} = {recall_rrf[k] / n:.4f}")

    # 6. Cross-encoder rerank (batched)
    print(f"\n[RERANK] loading {RERANK_MODEL} on {DEVICE}")
    reranker = CrossEncoder(RERANK_MODEL, device=DEVICE)

    all_pairs = []
    slices = []
    for i, row in claims_with_ev.iterrows():
        claim_text = row["claim"]
        fused = fused_per_claim[i]
        start = len(all_pairs)
        for cidx, _ in fused:
            all_pairs.append([claim_text, chunk_texts[cidx]])
        slices.append((start, len(all_pairs), [cidx for cidx, _ in fused]))

    print(f"[RERANK] scoring {len(all_pairs)} pairs total...")
    all_scores = reranker.predict(all_pairs, batch_size=64, show_progress_bar=True)

    reranked_per_claim = []
    for start, end, cidx_list in slices:
        s = all_scores[start:end]
        order = np.argsort(s)[::-1]
        reranked = [(cidx_list[j], float(s[j])) for j in order]
        reranked_per_claim.append(reranked)

    # 7. Hybrid + rerank recall
    recall_rerank = {k: 0 for k in EVAL_K}
    for i, row in claims_with_ev.iterrows():
        gpages = gold_pages(row["evidence_json"])
        for k in EVAL_K:
            top_pages = [page_titles[cidx] for cidx, _ in reranked_per_claim[i][:k]]
            if any(p in gpages for p in top_pages):
                recall_rerank[k] += 1

    print(f"\n[RECALL] hybrid_rerank page-level Recall@k (n={n}):")
    for k in EVAL_K:
        print(f"  Recall@{k:>2} = {recall_rerank[k] / n:.4f}")

    # 8. Save per-claim top-10 (reranked) for Phase 3 verdict generation
    result_rows = []
    for i, row in claims_with_ev.iterrows():
        cid = str(row["id"])
        for rank, (cidx, score) in enumerate(reranked_per_claim[i][:RERANK_TOP_N], start=1):
            result_rows.append({
                "claim_id": cid,
                "rank": rank,
                "chunk_idx": int(cidx),
                "score": float(score),
                "page_title": page_titles[cidx],
                "sentence_id": int(sentence_ids[cidx]),
            })
    pd.DataFrame(result_rows).to_parquet(RESULTS_PATH, index=False)
    print(f"\n[SAVE] {RESULTS_PATH}  ({len(result_rows)} rows)")

    # 9. Append both rows to retrieval_metrics.csv
    new_rows = pd.DataFrame([
        {"method": "hybrid_rrf",    "n_claims": n,
         **{f"recall@{k}": recall_rrf[k] / n    for k in EVAL_K}},
        {"method": "hybrid_rerank", "n_claims": n,
         **{f"recall@{k}": recall_rerank[k] / n for k in EVAL_K}},
    ])
    if METRICS_PATH.exists():
        existing = pd.read_csv(METRICS_PATH)
        existing = existing[~existing["method"].isin(["hybrid_rrf", "hybrid_rerank"])]
        combined = pd.concat([existing, new_rows], ignore_index=True)
    else:
        combined = new_rows
    combined.to_csv(METRICS_PATH, index=False)
    print(f"[SAVE] {METRICS_PATH}")
    print("\n=== Retrieval ablation so far ===")
    print(combined.to_string(index=False))


if __name__ == "__main__":
    main()