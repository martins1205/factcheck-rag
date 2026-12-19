"""
Step 3: baseline classifier on the frozen eval claims.
Run:  python src/eval/03_baseline.py

Produces:
  data/processed/baseline_predictions.parquet   (for the ablation table)
  data/processed/baseline_metrics.csv           (macro F1 / acc per run)
"""

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, accuracy_score, classification_report

DATA_PROCESSED = Path("data/processed")
EVAL_SEED = 42

fever_train = pd.read_parquet(DATA_PROCESSED / "fever_train.parquet")
fever_eval  = pd.read_parquet(DATA_PROCESSED / "fever_eval.parquet")
liar_train  = pd.read_parquet(DATA_PROCESSED / "liar_train.parquet")
liar_eval   = pd.read_parquet(DATA_PROCESSED / "liar_eval.parquet")

# ---------------------------------------------------------------------------
# Helper: train + evaluate TF-IDF LR
# ---------------------------------------------------------------------------
def train_tfidf(train_df: pd.DataFrame, eval_df: pd.DataFrame, run_name: str):
    X_train, y_train = train_df["claim"], train_df["veracity"]
    X_eval,  y_eval  = eval_df["claim"],  eval_df["veracity"]

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=50_000,
                        sublinear_tf=True, min_df=2),
        LogisticRegression(max_iter=2000, class_weight="balanced",
                           solver="lbfgs"),
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_eval)
    proba  = model.predict_proba(X_eval)

    macro_f1 = f1_score(y_eval, y_pred, average="macro")
    acc      = accuracy_score(y_eval, y_pred)

    print(f"\n=== {run_name} ===")
    print(f"  train={len(train_df)}  eval={len(eval_df)}")
    print(f"  macro F1 = {macro_f1:.4f}   acc = {acc:.4f}")
    print(classification_report(y_eval, y_pred, digits=3, zero_division=0))

    return {
        "run": run_name,
        "dataset": eval_df["dataset"].iloc[0],
        "n_train": len(train_df),
        "n_eval": len(eval_df),
        "macro_f1": macro_f1,
        "accuracy": acc,
        "y_true": y_eval.values,
        "y_pred": y_pred,
        "proba": proba,
        "id": eval_df["id"].values,
    }


# ---------------------------------------------------------------------------
# Run 1: FEVER -> FEVER  (in-domain)
# Run 2: LIAR  -> LIAR   (in-domain)
# Run 3: FEVER -> LIAR   (cross-domain transfer)
# ---------------------------------------------------------------------------
results = [
    train_tfidf(fever_train, fever_eval, "tfidf_fever2fever"),
    train_tfidf(liar_train,  liar_eval,  "tfidf_liar2liar"),
    train_tfidf(fever_train, liar_eval,  "tfidf_fever2liar"),
]

# ---------------------------------------------------------------------------
# Save predictions (per-row) — long format so the ablation table can read it
# ---------------------------------------------------------------------------
pred_rows = []
for r in results:
    for cid, yt, yp in zip(r["id"], r["y_true"], r["y_pred"]):
        pred_rows.append({
            "run": r["run"],
            "dataset": r["dataset"],
            "claim_id": str(cid),
            "y_true": yt,
            "y_pred": yp,
            "model": "tfidf_lr",
        })
pd.DataFrame(pred_rows).to_parquet(DATA_PROCESSED / "baseline_predictions.parquet")

# ---------------------------------------------------------------------------
# Save metrics (one row per run) — becomes the "no retrieval" ablation row
# ---------------------------------------------------------------------------
metrics = pd.DataFrame([{
    "run": r["run"],
    "dataset": r["dataset"],
    "n_train": r["n_train"],
    "n_eval": r["n_eval"],
    "macro_f1": r["macro_f1"],
    "accuracy": r["accuracy"],
    "method": "tfidf_lr_no_retrieval",
} for r in results])
metrics.to_csv(DATA_PROCESSED / "baseline_metrics.csv", index=False)

print("\n=== Summary ===")
print(metrics.to_string(index=False))
print("\n✅ saved:")
print(f"  {DATA_PROCESSED / 'baseline_predictions.parquet'}")
print(f"  {DATA_PROCESSED / 'baseline_metrics.csv'}")