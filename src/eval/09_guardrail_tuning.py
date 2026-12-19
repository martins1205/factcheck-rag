"""
Step 9: offline guardrail tuning on verdicts_fever.parquet.
Run:  python src/eval/09_guardrail_tuning.py

Requires: verdicts_fever.parquet from step 8 run with GUARDRAIL_PCTL=0.
Produces:
  data/processed/guardrail_tuning.csv
  data/processed/verdicts_fever_tuned.parquet
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score

DATA_PROCESSED = Path("data/processed")
VERDICTS_PATH  = DATA_PROCESSED / "verdicts_fever.parquet"
TUNED_PATH     = DATA_PROCESSED / "verdicts_fever_tuned.parquet"
TUNING_CSV     = DATA_PROCESSED / "guardrail_tuning.csv"

LABELS = ["SUPPORTED", "REFUTED", "NEI"]


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    nei_true = (y_true == "NEI"); non_nei_true = ~nei_true
    return {
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0), 4),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "nei_recall": round(((nei_true) & (y_pred == "NEI")).sum() / max(nei_true.sum(), 1), 4),
        "false_abstain_rate": round(((non_nei_true) & (y_pred == "NEI")).sum() / max(non_nei_true.sum(), 1), 4),
        "abstain_rate": round((y_pred == "NEI").mean(), 4),
    }


def main():
    df = pd.read_parquet(VERDICTS_PATH)
    print(f"[LOAD] {len(df)} claims")
    if len(df) < 500:
        print(f"[WARN] only {len(df)} claims — numbers will be noisy; run SAMPLE=0 for real tuning")
    df["ev_list"] = df["evidence_ids"].apply(
        lambda x: json.loads(x) if isinstance(x, str) else (x or [])
    )

    y_true = df["y_true"].values
    llm    = df["llm_verdict"].values
    scores = df["top1_rerank_score"].values
    conf   = df["confidence"].values

    p5  = float(np.quantile(scores, 0.05))
    p10 = float(np.quantile(scores, 0.10))
    p25 = float(np.quantile(scores, 0.25))
    print(f"[THRESH] p5={p5:.3f}  p10={p10:.3f}  p25={p25:.3f}")

    def apply(fn):
        return np.array([fn(r.llm_verdict, r.top1_rerank_score, r.confidence, r.ev_list)
                         for r in df.itertuples(index=False)])

    policies = {
        "no_guardrail": llm.copy(),
        "A_p25_score": apply(lambda v, s, c, ev: "NEI" if (s < p25 and v != "NEI") else v),
        "B_p5_score":  apply(lambda v, s, c, ev: "NEI" if (s < p5  and v != "NEI") else v),
        "C_score_and_conf": apply(lambda v, s, c, ev: "NEI" if (s < p10 and c < 0.6 and v != "NEI") else v),
        "D_citation_rank": apply(lambda v, s, c, ev: "NEI" if (v != "NEI" and (not ev or all(e > 3 for e in ev))) else v),
        "E_combined_C_D": apply(lambda v, s, c, ev: "NEI" if (v != "NEI" and (
            (s < p10 and c < 0.6) or (not ev or all(e > 3 for e in ev))
        )) else v),
        "F_conf_only": apply(lambda v, s, c, ev: "NEI" if (c < 0.5 and v != "NEI") else v),
        "G_strict_BD": apply(lambda v, s, c, ev: "NEI" if (v != "NEI" and (s < p5) and (
            not ev or all(e > 3 for e in ev)
        )) else v),
    }

    rows = []
    for name, final in policies.items():
        m = metrics(y_true, final); m["policy"] = name
        rows.append(m)
    results = pd.DataFrame(rows)[
        ["policy", "macro_f1", "accuracy", "nei_recall", "false_abstain_rate", "abstain_rate"]
    ].sort_values("macro_f1", ascending=False)

    print("\n=== Guardrail policies (sorted by macro F1) ===")
    print(results.to_string(index=False))
    results.to_csv(TUNING_CSV, index=False)
    print(f"\n[SAVE] {TUNING_CSV}")

    best = results.iloc[0]["policy"]
    print(f"\n[BEST] {best}  (macro F1 = {results.iloc[0]['macro_f1']})")
    df["final_verdict"] = policies[best]
    df["guardrail_policy"] = best
    df.drop(columns=["ev_list"]).to_parquet(TUNED_PATH, index=False)
    print(f"[SAVE] {TUNED_PATH}")


if __name__ == "__main__":
    main()