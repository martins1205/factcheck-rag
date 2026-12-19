"""
Step 5: BM25 sparse retrieval baseline.
Run:  python src/retrieval/05_bm25_index.py

Produces:
  data/processed/retrieval_metrics.csv    (appends 'bm25' row)
  data/processed/bm25_results.parquet     (per-claim top-10 for hybrid fusion)
"""

from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

DATA_PROCESSED = Path("data/processed")
CORPUS_PATH    = DATA_PROCESSED / "evidence_corpus.parquet"
EVAL_PATH      = DATA_PROCESSED / "fever_eval.parquet"
METRICS_PATH   = DATA_PROCESSED / "retrieval_metrics.csv"
RESULTS_PATH   = DATA_PROCESSED / "bm25_results.parquet"

EVAL_K = [1, 3, 5, 10]
TOP_N_SAVE = 10       # how many per-claim results to save for fusion


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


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
    # 1. Load corpus + tokenize
    corpus = pd.read_parquet(CORPUS_PATH)
    print(f"[LOAD] corpus: {corpus.shape}")
    texts = corpus["chunk_text"].fillna("").tolist()
    tokenized = [tokenize(t) for t in texts]
    avg_len = np.mean([len(t) for t in tokenized])
    print(f"[TOKENIZE] avg {avg_len:.1f} tokens/chunk")

    # 2. Build BM25
    print("[BM25] building index...")
    bm25 = BM25Okapi(tokenized)
    print(f"[BM25] ready over {len(tokenized)} docs")

    # 3. Load eval claims with gold evidence
    fever_eval = pd.read_parquet(EVAL_PATH)
    claims_with_ev = fever_eval[
        fever_eval["evidence_json"].apply(lambda x: len(gold_pages(x)) > 0)
    ].reset_index(drop=True)
    print(f"[EVAL] {len(claims_with_ev)} claims with gold evidence")

    # 4. Retrieve + recall + collect top-10 results
    page_titles = corpus["page_title"].values
    sentence_ids = corpus["sentence_id"].values
    recall = {k: 0 for k in EVAL_K}
    result_rows = []

    print("[RETRIEVE] scoring queries...")
    for i, row in claims_with_ev.iterrows():
        q_tokens = tokenize(row["claim"])
        scores = bm25.get_scores(q_tokens)
        top_idx = np.argsort(scores)[::-1][:TOP_N_SAVE]

        retrieved_pages = [page_titles[j] for j in top_idx]
        gpages = gold_pages(row["evidence_json"])

        for k in EVAL_K:
            if any(p in gpages for p in retrieved_pages[:k]):
                recall[k] += 1

        # store top-N for hybrid step
        for rank, j in enumerate(top_idx, start=1):
            result_rows.append({
                "claim_id": str(row["id"]),
                "rank": rank,
                "chunk_idx": int(j),
                "score": float(scores[j]),
                "page_title": page_titles[j],
                "sentence_id": int(sentence_ids[j]),
            })

        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(claims_with_ev)}...")

    n = len(claims_with_ev)
    print(f"\n[RECALL] BM25 page-level Recall@k (n={n}):")
    for k in EVAL_K:
        print(f"  Recall@{k:>2} = {recall[k] / n:.4f}")

    # 5. Save per-claim results
    pd.DataFrame(result_rows).to_parquet(RESULTS_PATH, index=False)
    print(f"\n[SAVE] {RESULTS_PATH}  ({len(result_rows)} rows)")

    # 6. Append BM25 row to retrieval_metrics.csv
    new_row = pd.DataFrame([{
        "method": "bm25",
        "n_claims": n,
        **{f"recall@{k}": recall[k] / n for k in EVAL_K},
    }])
    if METRICS_PATH.exists():
        existing = pd.read_csv(METRICS_PATH)
        existing = existing[existing["method"] != "bm25"]   # idempotent rerun
        combined = pd.concat([existing, new_row], ignore_index=True)
    else:
        combined = new_row
    combined.to_csv(METRICS_PATH, index=False)
    print(f"[SAVE] {METRICS_PATH}")
    print(combined.to_string(index=False))


if __name__ == "__main__":
    main()