import pandas as pd, json

df = pd.read_parquet("data/processed/verdicts_fever.parquet")
h  = pd.read_parquet("data/processed/hybrid_results.parquet")
e  = pd.read_parquet("data/processed/fever_eval.parquet")
ev_map = dict(zip(e["id"].astype(str), e["evidence_json"]))

def gold_pages(ev_json):
    if not ev_json or (isinstance(ev_json, float) and pd.isna(ev_json)):
        return set()
    ev = json.loads(ev_json) if isinstance(ev_json, str) else ev_json
    if not ev:
        return set()
    return {it[2] for s in ev for it in s if it and len(it) >= 3 and it[2]}

for _, r in df.iterrows():
    cid = str(r["claim_id"])
    ev_ids = json.loads(r["evidence_ids"])
    cited = []
    for eid in ev_ids:
        row = h[(h["claim_id"] == cid) & (h["rank"] == eid)]
        if not row.empty:
            cited.append(row.iloc[0]["page_title"])
    top5 = h[h["claim_id"] == cid].sort_values("rank").head(5)
    print(f"\n=== claim {cid} ===")
    print(f"  y_true={r['y_true']}  llm={r['llm_verdict']}  final={r['final_verdict']}")
    print(f"  explanation: {r['explanation']}")
    print(f"  ev_ids={ev_ids}  cited_pages={cited}")
    print(f"  gold_pages={sorted(gold_pages(ev_map.get(cid)))}")
    print(f"  top-5 pages by rank:")
    for _, t in top5.iterrows():
        mark = "  ← CITED" if int(t["rank"]) in ev_ids else ""
        print(f"    rank {int(t['rank'])}: {t['page_title']}  (score {t['score']:.3f}){mark}")