"""
Step 10: LLM verdicts on LIAR test claims.
Run:  python src/verdict/10_liar_verdicts.py

Env vars:
  BACKEND=openai|local  (default openai)
  SAMPLE=N              (default 0 = all)
  OPENAI_API_KEY, OPENAI_MODEL
  LOCAL_MODEL           (default Qwen/Qwen2.5-3B-Instruct)

Produces:
  data/processed/verdicts_liar.parquet
  data/processed/verdict_metrics_liar.csv
"""

import os, sys, json, time
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score, classification_report

sys.path.insert(0, str(Path(__file__).parent))
from prompts import make_messages, parse_json, normalize, VALID_VERDICTS

DATA_PROCESSED = Path("data/processed")
LIAR_EVAL_PATH = DATA_PROCESSED / "liar_eval.parquet"
LIAR_HYBRID    = DATA_PROCESSED / "hybrid_results_liar.parquet"
CORPUS_PATH    = DATA_PROCESSED / "evidence_corpus.parquet"
OUT_PATH       = DATA_PROCESSED / "verdicts_liar.parquet"
METRICS_PATH   = DATA_PROCESSED / "verdict_metrics_liar.csv"

BACKEND = os.environ.get("BACKEND", "openai").lower()
SAMPLE  = int(os.environ.get("SAMPLE", "0"))
TOP_K   = 5
LABELS  = ["SUPPORTED", "REFUTED", "NEI"]


class OpenAIBackend:
    def __init__(self):
        from openai import OpenAI
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY required")
        self.client = OpenAI(api_key=key)
        self.model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    def call(self, messages):
        r = self.client.chat.completions.create(
            model=self.model, messages=messages,
            response_format={"type": "json_object"}, temperature=0,
        )
        return r.choices[0].message.content


class LocalBackend:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        name = os.environ.get("LOCAL_MODEL", "Qwen/Qwen2.5-3B-Instruct")
        print(f"[LLM] loading {name} (4-bit)")
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, device_map="auto")
        self.model.eval()

    def call(self, messages):
        import torch
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=200, do_sample=False)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    print(f"[CONFIG] BACKEND={BACKEND} SAMPLE={SAMPLE}")
    eval_df = pd.read_parquet(LIAR_EVAL_PATH)
    hybrid  = pd.read_parquet(LIAR_HYBRID)
    corpus  = pd.read_parquet(CORPUS_PATH)
    print(f"[LOAD] LIAR eval={len(eval_df)}  hybrid_rows={len(hybrid)}")

    retrieval = {}
    for cid, g in hybrid.groupby("claim_id"):
        g = g.sort_values("rank").head(TOP_K)
        retrieval[str(cid)] = [
            {"rank": int(r["rank"]),
             "chunk_text": corpus.iloc[int(r["chunk_idx"])]["chunk_text"],
             "page_title": r["page_title"],
             "score": float(r["score"])}
            for _, r in g.iterrows()
        ]

    if SAMPLE > 0:
        eval_df = eval_df.sample(SAMPLE, random_state=42).reset_index(drop=True)
        print(f"[SAMPLE] {len(eval_df)}")

    todo = eval_df[eval_df["id"].astype(str).isin(retrieval.keys())].reset_index(drop=True)
    print(f"[TODO] {len(todo)} claims")

    backend = OpenAIBackend() if BACKEND == "openai" else LocalBackend()
    results = []
    t0 = time.time()
    for i, row in tqdm(todo.iterrows(), total=len(todo), desc="liar-verdicts"):
        cid = str(row["id"])
        chunks = retrieval[cid]
        msgs = make_messages(row["claim"], [c["chunk_text"] for c in chunks])
        raw = backend.call(msgs)
        parsed = parse_json(raw)
        if parsed is None:
            msgs.append({"role": "assistant", "content": raw})
            msgs.append({"role": "user", "content": "Your response was not valid JSON. Output ONLY the JSON object."})
            parsed = parse_json(backend.call(msgs))
        if parsed is None:
            parsed = {"verdict": "NEI", "confidence": 0.0, "evidence_ids": [], "explanation": "parse_failed"}
        norm = normalize(parsed, TOP_K)
        results.append({
            "claim_id": cid, "claim": row["claim"],
            "y_true": row["veracity"], "label_orig": row["label"],
            "llm_verdict": norm["verdict"], "confidence": norm["confidence"],
            "evidence_ids": json.dumps(norm["evidence_ids"]),
            "explanation": norm["explanation"],
            "top1_rerank_score": float(chunks[0]["score"]) if chunks else -999.0,
        })
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(todo)}  ({(time.time()-t0)/60:.1f} min)")

    df = pd.DataFrame(results)
    df.to_parquet(OUT_PATH, index=False)
    print(f"\n[SAVE] {OUT_PATH}  ({len(df)} rows)")

    f1  = f1_score(df["y_true"], df["llm_verdict"], average="macro", labels=LABELS, zero_division=0)
    acc = accuracy_score(df["y_true"], df["llm_verdict"])
    print(f"\n=== LIAR verdict F1 ===")
    print(f"  macro F1 = {f1:.4f}   acc = {acc:.4f}")
    print(classification_report(df["y_true"], df["llm_verdict"], labels=LABELS, digits=3, zero_division=0))

    pd.DataFrame([{"method": "llm_rag_liar", "macro_f1": f1, "accuracy": acc, "n": len(df)}]).to_csv(
        METRICS_PATH, index=False
    )
    print(f"[SAVE] {METRICS_PATH}")


if __name__ == "__main__":
    main()