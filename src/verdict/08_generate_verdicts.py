"""
Step 8: LLM verdict generation with structured JSON + abstention guardrail.
Run:  python src/verdict/08_generate_verdicts.py

Env vars:
  BACKEND=openai | local   (default: openai)
  SAMPLE=N                 (default 0 = all 3000 claims)
  GUARDRAIL_PCTL=25        (force NEI if top-1 rerank score below this percentile)
  OPENAI_API_KEY           (required for BACKEND=openai)
  OPENAI_MODEL             (default: gpt-4o-mini)
  LOCAL_MODEL              (default: Qwen/Qwen2.5-3B-Instruct)
"""

import os, json, re, time
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score, classification_report

DATA_PROCESSED = Path("data/processed")
EVAL_PATH      = DATA_PROCESSED / "fever_eval.parquet"
HYBRID_PATH    = DATA_PROCESSED / "hybrid_results.parquet"
CORPUS_PATH    = DATA_PROCESSED / "evidence_corpus.parquet"
VERDICTS_PATH  = DATA_PROCESSED / "verdicts_fever.parquet"
METRICS_PATH   = DATA_PROCESSED / "verdict_metrics.csv"

BACKEND        = os.environ.get("BACKEND", "openai").lower()
SAMPLE         = int(os.environ.get("SAMPLE", "0"))
GUARDRAIL_PCTL = float(os.environ.get("GUARDRAIL_PCTL", "25"))
TOP_K          = 5

VALID_VERDICTS = {"SUPPORTED", "REFUTED", "NEI"}

SYSTEM_PROMPT = """You are a careful fact-checking assistant. Given a CLAIM and numbered EVIDENCE passages, decide whether the claim is SUPPORTED, REFUTED, or NEI (Not Enough Info), using ONLY the passages.

Rules:
1. SUPPORTED: the evidence directly supports the claim.
2. REFUTED: the evidence directly contradicts the claim.
3. NEI: the evidence does not clearly support or refute the claim.
4. Cite passage numbers (1-5) in evidence_ids that justify your verdict. For NEI, cite the passages you considered (may be empty).
5. Be skeptical when evidence is weak, ambiguous, or absent — choose NEI.
6. Do NOT use outside knowledge. Reason only over the given passages.
7. Return ONLY valid JSON. No markdown, no extra text.

Output schema:
{"verdict": "SUPPORTED" | "REFUTED" | "NEI", "confidence": 0.0-1.0, "evidence_ids": [int, ...], "explanation": "one or two sentences"}"""

FEW_SHOT = [
    {"claim": "The Eiffel Tower is located in Paris.",
     "passages": ["The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France.",
                  "Paris is the capital and largest city of France.",
                  "The Louvre is the world's largest art museum and a historic monument in Paris.",
                  "Gustave Eiffel's company designed and built the tower.",
                  "The tower is 330 metres tall."],
     "expected": '{"verdict": "SUPPORTED", "confidence": 0.95, "evidence_ids": [1], "explanation": "Passage 1 states the Eiffel Tower is in Paris, France."}'},
    {"claim": "The Eiffel Tower is located in London.",
     "passages": ["The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France.",
                  "London is the capital and largest city of England and the United Kingdom.",
                  "The Louvre is the world's largest art museum and a historic monument in Paris.",
                  "Gustave Eiffel's company designed and built the tower.",
                  "The tower is 330 metres tall."],
     "expected": '{"verdict": "REFUTED", "confidence": 0.95, "evidence_ids": [1], "explanation": "Passage 1 places the tower in Paris, contradicting the claim that it is in London."}'},
    {"claim": "The Eiffel Tower is the tallest structure in Europe.",
     "passages": ["The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France.",
                  "The tower is 330 metres tall.",
                  "It was named after the engineer Gustave Eiffel.",
                  "The tower is the most-visited paid monument in the world.",
                  "The tower has three levels for visitors."],
     "expected": '{"verdict": "NEI", "confidence": 0.4, "evidence_ids": [2], "explanation": "Passage 2 gives the height but does not compare to other European structures."}'},
]


def build_messages(claim, passages):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in FEW_SHOT:
        p_txt = "\n".join(f"[{i+1}] {p}" for i, p in enumerate(ex["passages"]))
        msgs.append({"role": "user", "content": f"CLAIM:\n{ex['claim']}\n\nEVIDENCE:\n{p_txt}\n\nOutput JSON only."})
        msgs.append({"role": "assistant", "content": ex["expected"]})
    p_txt = "\n".join(f"[{i+1}] {p}" for i, p in enumerate(passages))
    msgs.append({"role": "user", "content": f"CLAIM:\n{claim}\n\nEVIDENCE:\n{p_txt}\n\nOutput JSON only."})
    return msgs


def parse_json_response(text):
    if text is None:
        return None
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```\s*$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


def normalize(parsed):
    v = str(parsed.get("verdict", "")).upper().strip()
    v = v.replace("NOT ENOUGH INFO", "NEI").replace("NOT_ENOUGH_INFO", "NEI").replace("NOT ENOUGH INFORMATION", "NEI")
    if v not in VALID_VERDICTS:
        v = "NEI"
    c = parsed.get("confidence", 0.5)
    try:
        c = float(c)
    except (TypeError, ValueError):
        c = 0.5
    c = max(0.0, min(1.0, c))
    ev = parsed.get("evidence_ids", [])
    if not isinstance(ev, list):
        ev = []
    clean_ev = []
    for x in ev:
        try:
            n = int(x)
            if 1 <= n <= TOP_K:
                clean_ev.append(n)
        except (TypeError, ValueError):
            pass
    return {"verdict": v, "confidence": c,
            "evidence_ids": clean_ev,
            "explanation": str(parsed.get("explanation", ""))[:500]}


class OpenAIBackend:
    def __init__(self):
        from openai import OpenAI
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY env var required for BACKEND=openai")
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
        try:
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
            self.tokenizer = AutoTokenizer.from_pretrained(name)
            self.model = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, device_map="auto", use_kernels=False)
        except ImportError:
            raise RuntimeError("bitsandbytes required: pip install bitsandbytes accelerate")
        self.model.eval()

    def call(self, messages):
        import torch
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=200, do_sample=False)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def make_backend():
    if BACKEND == "openai":
        return OpenAIBackend()
    if BACKEND == "local":
        return LocalBackend()
    raise ValueError(f"Unknown BACKEND={BACKEND}")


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
    print(f"[CONFIG] BACKEND={BACKEND} SAMPLE={SAMPLE} GUARDRAIL_PCTL={GUARDRAIL_PCTL}")

    fever_eval = pd.read_parquet(EVAL_PATH)
    hybrid     = pd.read_parquet(HYBRID_PATH)
    corpus     = pd.read_parquet(CORPUS_PATH)
    print(f"[LOAD] eval={len(fever_eval)}  hybrid_rows={len(hybrid)}")

    # Build retrieval dict {claim_id: [chunk dicts top-5]}
    retrieval = {}
    for cid, g in hybrid.groupby("claim_id"):
        g = g.sort_values("rank").head(TOP_K)
        chunks = []
        for _, r in g.iterrows():
            chunks.append({
                "rank": int(r["rank"]),
                "chunk_text": corpus.iloc[int(r["chunk_idx"])]["chunk_text"],
                "page_title": r["page_title"],
                "score": float(r["score"]),
            })
        retrieval[str(cid)] = chunks

    if SAMPLE > 0:
        fever_eval = fever_eval.sample(SAMPLE, random_state=42).reset_index(drop=True)
        print(f"[SAMPLE] {len(fever_eval)} claims")

    todo = fever_eval[fever_eval["id"].astype(str).isin(retrieval.keys())].reset_index(drop=True)
    print(f"[TODO] {len(todo)} claims  (missing retrieval: {len(fever_eval) - len(todo)})")

    backend = make_backend()
    threshold = float(hybrid[hybrid["rank"] == 1]["score"].quantile(GUARDRAIL_PCTL / 100.0))
    print(f"[GUARDRAIL] threshold={threshold:.4f} (p{int(GUARDRAIL_PCTL)} of top-1 scores)")

    results = []
    t0 = time.time()
    for i, row in tqdm(todo.iterrows(), total=len(todo), desc="verdicts"):
        cid = str(row["id"])
        chunks = retrieval[cid]
        passages = [c["chunk_text"] for c in chunks]
        top1 = chunks[0]["score"] if chunks else -999.0

        msgs = build_messages(row["claim"], passages)
        raw = backend.call(msgs)
        parsed = parse_json_response(raw)
        if parsed is None:
            msgs.append({"role": "assistant", "content": raw})
            msgs.append({"role": "user", "content": "Your response was not valid JSON. Output ONLY the JSON object."})
            parsed = parse_json_response(backend.call(msgs))
        if parsed is None:
            parsed = {"verdict": "NEI", "confidence": 0.0, "evidence_ids": [], "explanation": "parse_failed"}

        norm = normalize(parsed)
        forced_abstain = (top1 < threshold) and (norm["verdict"] != "NEI")
        final_verdict = "NEI" if forced_abstain else norm["verdict"]

        results.append({
            "claim_id": cid, "claim": row["claim"], "y_true": row["veracity"],
            "llm_verdict": norm["verdict"], "final_verdict": final_verdict,
            "confidence": norm["confidence"],
            "evidence_ids": json.dumps(norm["evidence_ids"]),
            "explanation": norm["explanation"],
            "top1_rerank_score": top1, "forced_abstain": forced_abstain,
        })
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(todo)}  ({(time.time()-t0)/60:.1f} min)")

    df = pd.DataFrame(results)
    df.to_parquet(VERDICTS_PATH, index=False)
    print(f"\n[SAVE] {VERDICTS_PATH}  ({len(df)} rows)")

    LABELS = ["SUPPORTED", "REFUTED", "NEI"]

    print("\n=== LLM only (no guardrail) ===")
    f1_llm = f1_score(df["y_true"], df["llm_verdict"], average="macro", labels=LABELS, zero_division=0)
    acc_llm = accuracy_score(df["y_true"], df["llm_verdict"])
    print(f"  macro F1 = {f1_llm:.4f}   acc = {acc_llm:.4f}")
    print(classification_report(df["y_true"], df["llm_verdict"], labels=LABELS, digits=3, zero_division=0))

    print("=== LLM + guardrail ===")
    f1_final = f1_score(df["y_true"], df["final_verdict"], average="macro", labels=LABELS, zero_division=0)
    acc_final = accuracy_score(df["y_true"], df["final_verdict"])
    print(f"  macro F1 = {f1_final:.4f}   acc = {acc_final:.4f}")
    print(classification_report(df["y_true"], df["final_verdict"], labels=LABELS, digits=3, zero_division=0))

    # Citation faithfulness — only for claims with gold evidence (SUPPORTED/REFUTED)
    print("=== Citation faithfulness (SUPPORTED/REFUTED claims) ===")
    claim_to_ev = dict(zip(fever_eval["id"].astype(str), fever_eval["evidence_json"]))
    f_rows = []
    for _, r in df.iterrows():
        if r["y_true"] == "NEI":
            continue
        gpages = gold_pages(claim_to_ev.get(r["claim_id"]))
        if not gpages:
            continue
        ev_ids = json.loads(r["evidence_ids"])
        chunks = retrieval.get(r["claim_id"], [])
        cited = [chunks[eid-1]["page_title"] for eid in ev_ids if 1 <= eid <= len(chunks)]
        prec = sum(1 for p in cited if p in gpages) / len(cited) if cited else 0.0
        rec  = sum(1 for g in gpages if g in cited) / len(gpages) if gpages else 0.0
        f_rows.append({"precision": prec, "recall": rec, "n_cited": len(cited)})
    if f_rows:
        fdf = pd.DataFrame(f_rows)
        print(f"  n = {len(fdf)}")
        print(f"  citation precision (mean): {fdf['precision'].mean():.4f}")
        print(f"  citation recall (mean):    {fdf['recall'].mean():.4f}")
        print(f"  mean cited chunks/claim:   {fdf['n_cited'].mean():.2f}")

    # Abstention
    print("=== Abstention ===")
    nei_total     = int((df["y_true"] == "NEI").sum())
    nei_abstained = int(((df["y_true"] == "NEI") & (df["final_verdict"] == "NEI")).sum())
    non_nei       = df[df["y_true"] != "NEI"]
    false_abstain = int((non_nei["final_verdict"] == "NEI").sum())
    print(f"  NEI claims: {nei_total}  abstained: {nei_abstained}/{nei_total} = {nei_abstained/max(nei_total,1):.4f}")
    print(f"  non-NEI claims: {len(non_nei)}  false abstain: {false_abstain}/{len(non_nei)} = {false_abstain/max(len(non_nei),1):.4f}")

    metrics = pd.DataFrame([
        {"method": "llm_no_guardrail",   "macro_f1": f1_llm,   "accuracy": acc_llm,   "n": len(df)},
        {"method": "llm_with_guardrail", "macro_f1": f1_final, "accuracy": acc_final, "n": len(df)},
    ])
    metrics.to_csv(METRICS_PATH, index=False)
    print(f"\n[SAVE] {METRICS_PATH}")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()