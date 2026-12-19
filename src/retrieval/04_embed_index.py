"""
Step 4: embed the evidence corpus and build a FAISS index.
Run:  python src/retrieval/04_embed_index.py

Produces:
  data/processed/faiss.index               (IndexFlatIP, normalised)
  data/processed/embeddings.npy            (float32, N x dim)
  data/processed/evidence_corpus.parquet   (already exists — read as metadata)
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

DATA_PROCESSED = Path("data/processed")
CORPUS_PATH    = DATA_PROCESSED / "evidence_corpus.parquet"
INDEX_PATH     = DATA_PROCESSED / "faiss.index"
EMB_PATH       = DATA_PROCESSED / "embeddings.npy"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 128
EVAL_K     = [1, 3, 5, 10]

# ---------------------------------------------------------------------------
# 1. Load corpus
# ---------------------------------------------------------------------------
corpus = pd.read_parquet(CORPUS_PATH)
print(f"[LOAD] corpus: {corpus.shape}, columns={list(corpus.columns)}")
texts = corpus["chunk_text"].fillna("").tolist()
print(f"[LOAD] {len(texts)} chunks to embed")

# ---------------------------------------------------------------------------
# 2. Embed
# ---------------------------------------------------------------------------
print(f"[EMBED] model = {MODEL_NAME}")
model = SentenceTransformer(MODEL_NAME)

emb = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True,      # -> cosine via inner product
).astype("float32")

print(f"[EMBED] embeddings shape: {emb.shape}, dtype: {emb.dtype}")
np.save(EMB_PATH, emb)

# ---------------------------------------------------------------------------
# 3. Build FAISS index
# ---------------------------------------------------------------------------
dim = emb.shape[1]
index = faiss.IndexFlatIP(dim)      # inner product = cosine (since normalised)
index.add(emb)
faiss.write_index(index, str(INDEX_PATH))
print(f"[INDEX] IndexFlatIP dim={dim}, ntotal={index.ntotal}")
print(f"[INDEX] saved {INDEX_PATH}")

# ---------------------------------------------------------------------------
# 4. Sanity retrieval on 10 eval claims with gold evidence
# ---------------------------------------------------------------------------
fever_eval = pd.read_parquet(DATA_PROCESSED / "fever_eval.parquet")
eval_with_ev = fever_eval[fever_eval["evidence_json"].notna()].reset_index(drop=True)

print(f"\n[SANITY] {len(eval_with_ev)} eval claims have gold evidence")

def gold_pages(ev_json):
    """Return set of page titles in the gold evidence."""
    if ev_json is None or (isinstance(ev_json, float) and pd.isna(ev_json)):
        return set()
    ev = json.loads(ev_json) if isinstance(ev_json, str) else ev_json
    pages = set()
    for ev_set in ev:
        for item in ev_set:
            if item and len(item) >= 3 and item[2] is not None:
                pages.add(item[2])
    return pages

# pick 10 claims with at least one gold page
sample = eval_with_ev[eval_with_ev["evidence_json"].apply(
    lambda x: len(gold_pages(x)) > 0
)].head(10)

for i, row in sample.iterrows():
    q = model.encode([row["claim"]], normalize_embeddings=True).astype("float32")
    scores, idxs = index.search(q, 5)
    top_pages = [corpus.iloc[j]["page_title"] for j in idxs[0]]
    gpages = gold_pages(row["evidence_json"])
    hits = sum(1 for p in top_pages if p in gpages)
    print(f"\n--- Claim {row['id']}  ({row['veracity']}) ---")
    print(f"  claim: {row['claim'][:120]}")
    print(f"  gold pages: {sorted(gpages)[:3]}")
    print(f"  top-5 pages: {top_pages}")
    print(f"  hits in top-5: {hits}")

# ---------------------------------------------------------------------------
# 5. Page-level Recall@k across all eval claims with evidence
# ---------------------------------------------------------------------------
print(f"\n[RECALL] computing page-level Recall@k over {len(eval_with_ev)} claims")

claims_with_ev = eval_with_ev[
    eval_with_ev["evidence_json"].apply(lambda x: len(gold_pages(x)) > 0)
].reset_index(drop=True)

queries = model.encode(
    claims_with_ev["claim"].tolist(),
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True,
).astype("float32")

# search once at max k
scores, idxs = index.search(queries, max(EVAL_K))

recall = {k: 0 for k in EVAL_K}
for i, row in claims_with_ev.iterrows():
    gpages = gold_pages(row["evidence_json"])
    retrieved_pages = [corpus.iloc[j]["page_title"] for j in idxs[i]]
    for k in EVAL_K:
        if any(p in gpages for p in retrieved_pages[:k]):
            recall[k] += 1

n = len(claims_with_ev)
print(f"[RECALL] page-level Recall@k (n={n}):")
for k in EVAL_K:
    print(f"  Recall@{k:>2} = {recall[k] / n:.4f}")

# Save recall for the ablation table
pd.DataFrame([{
    "method": "dense_minilm",
    "n_claims": n,
    **{f"recall@{k}": recall[k] / n for k in EVAL_K},
}]).to_csv(DATA_PROCESSED / "retrieval_metrics.csv", index=False)
print(f"\n✅ saved {DATA_PROCESSED / 'retrieval_metrics.csv'}")