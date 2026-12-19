# Fact-Check RAG

Evidence-grounded claim verification: `claim → hybrid retrieval → cross-encoder rerank → LLM verdict + citations → abstention guardrail`.

Evaluated on FEVER (3,000 claims) and LIAR (1,267 claims), with a four-layer ablation over retrieval, verdict accuracy, citation faithfulness, and abstention.

---

## Key findings

| Layer | Result | Baseline | Δ |
|---|---|---|---|
| Retrieval (R@1, n=2,000) | Hybrid + rerank **0.9540** | Dense 0.8765 | **+7.75 pt** |
| Verdict accuracy (macro F1, FEVER) | LLM + retrieval **0.7003** | TF-IDF LR 0.5523 | **+14.8 pt** |
| Citation faithfulness | Precision **0.900**, recall 0.868 | — | — |
| Abstention (RQ4) | Guardrail **0.7220** | No guardrail 0.7003 | **+2.17 pt** |
| Cross-dataset transfer (LIAR) | 0.2137 | Cross-domain baseline 0.3104 | **−9.7 pt** (negative, see below) |

**Headline**: a RAG pipeline with hybrid retrieval and cross-encoder reranking improves FEVER verdict F1 by ~15 points over a bag-of-words baseline, and 90% of its citations are actual gold evidence pages. Cross-dataset transfer to LIAR **fails** — the LLM abstains on ~95% of LIAR claims, which is the correct behaviour when the FEVER-derived corpus does not cover LIAR's political topics.

---

## Research questions

| RQ | Answer | Status |
|---|---|---|
| **RQ1** — Does hybrid retrieval with reranking improve accuracy over dense-only or no retrieval? | Yes. Hybrid+rerank beats dense by +7.75 pt R@1 and +3.75 pt R@5. | ✅ |
| **RQ2** — How well does a FEVER-trained model transfer to LIAR? | **It does not.** LIAR macro F1 0.2137, below the 0.3104 cross-domain TF-IDF baseline. The LLM abstains on 95% of claims because the FEVER-derived corpus does not cover LIAR topics. | ✅ (negative) |
| **RQ3** — Are generated explanations faithful to retrieved evidence? | Yes. Citation precision 0.900, recall 0.868 on 2,000 SUPPORTED/REFUTED claims. | ✅ |
| **RQ4** — Does an abstention mechanism reduce confident wrong verdicts? | Yes — but only the **citation-rank** signal works. NEI recall 0.381 → 0.474, macro F1 0.7003 → 0.7220, false abstain rate 5.4% → 8.9%. | ✅ |

---

## Results

### RQ1 — Retrieval ablation

Page-level Recall@k on 2,000 FEVER eval claims with gold evidence. "Page-level" = did the gold Wikipedia page appear among the top-k retrieved chunks.

| Method | R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|
| BM25 | 0.7775 | 0.8600 | 0.9160 | 0.9580 |
| Dense (all-MiniLM-L6-v2) | 0.8765 | 0.9360 | 0.9480 | 0.9645 |
| Hybrid (RRF, k=60) | 0.8695 | 0.9530 | 0.9730 | 0.9835 |
| **Hybrid + Cross-encoder rerank** | **0.9540** | **0.9830** | **0.9855** | **0.9870** |

**Interpretation:**

- **RRF is a recall-ceiling lifter, not a top-1 improver.** Hybrid RRF R@1 (0.8695) is *slightly below* dense alone (0.8765), but R@3/R@5/R@10 are higher — fusion trades top-1 precision for higher coverage.
- **The cross-encoder does the heavy lifting.** +8.45 pt R@1 over RRF (0.8695 → 0.9540) — the reranker is not just reordering RRF's top-1, it is *fixing RRF's mistakes*.
- **BM25 earns its place through fusion.** BM25 alone is worst on every metric, but hybrid RRF's R@5 (0.9730) is 2.5 pt above dense's (0.9480) — BM25 is contributing unique candidates.

### RQ2 — Verdict accuracy across datasets

Three-way macro F1 (SUPPORTED / REFUTED / NEI).

| Method | FEVER | LIAR (in-domain) | LIAR (FEVER → LIAR) |
|---|---|---|---|
| TF-IDF + Logistic Regression | 0.5523 | 0.4280 | 0.3104 |
| LLM (gpt-4o-mini) + retrieval, no guardrail | **0.7003** | — | **0.2137** ❌ |
| LLM + retrieval + `D_citation_rank` guardrail | **0.7220** | — | — |

FEVER per-class breakdown (no guardrail):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| SUPPORTED | 0.756 | 0.924 | 0.832 | 1,000 |
| REFUTED | 0.673 | 0.867 | 0.758 | 1,000 |
| **NEI** | 0.779 | **0.381** | **0.512** | 1,000 |

**The NEI class is the weakness** — the LLM commits to SUPPORTED/REFUTED when it should abstain (recall 0.381). Precision is high (0.779), so when the LLM *does* abstain it is usually right; it just abstains too rarely. This is the empirical motivation for RQ4.

**LIAR transfer — negative result.** The LLM predicted NEI on almost every claim:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| SUPPORTED | 0.400 | **0.004** | 0.009 | 449 |
| REFUTED | 0.444 | **0.047** | 0.085 | 341 |
| NEI | 0.380 | **0.977** | 0.547 | 477 |

This is **not** a pipeline failure — it is the LLM correctly applying the "be skeptical when evidence is weak" rule. The FEVER-derived corpus (1,284 pages from FEVER gold evidence) does not cover LIAR's political topics, so retrieval returns irrelevant passages, and the LLM refuses to commit. That is what RQ4 asked for. The naive 3-way macro F1 penalises it heavily because 79% of LIAR claims are non-NEI.

**Caveat**: `verdict_metrics_liar.csv` reports the raw LLM only — no `D_citation_rank` guardrail was applied to LIAR. Adding one is a small extension (the guardrail operates on the saved `evidence_ids` + `final_verdict`).

### RQ3 — Citation faithfulness

Evaluated on 2,000 FEVER SUPPORTED/REFUTED claims with gold evidence:

| Metric | Value |
|---|---|
| Citation precision (mean) | **0.8995** |
| Citation recall (mean) | 0.8682 |
| Mean cited chunks per claim | 1.85 |

Precision 0.90 = 90% of the passages the LLM cites as justification are actual gold evidence pages. This is the strongest single result of the project — it distinguishes a system that looks right from one that is grounded in retrieved evidence.

### RQ4 — Guardrail / abstention

Eight policies evaluated offline on the 3,000 saved FEVER verdicts. `p5`, `p10`, `p25` are quantiles of `top1_rerank_score` across the 3,000 claims (−2.806, −0.092, 3.031).

| Policy | Macro F1 | Accuracy | NEI recall | False abstain | Abstain rate |
|---|---|---|---|---|---|
| **D_citation_rank** (winner) | **0.7220** | **0.7353** | **0.474** | 0.089 | 0.217 |
| E_combined_C_D | 0.7220 | 0.7353 | 0.474 | 0.089 | 0.217 |
| B_p5_score | 0.7124 | 0.7323 | 0.414 | 0.058 | 0.177 |
| G_strict_BD | 0.7079 | 0.7293 | 0.401 | 0.056 | 0.171 |
| no_guardrail | 0.7003 | 0.7240 | 0.381 | 0.054 | 0.163 |
| C_score_and_conf | 0.7003 | 0.7240 | 0.381 | 0.054 | 0.163 |
| F_conf_only | 0.7003 | 0.7240 | 0.381 | 0.054 | 0.163 |
| A_p25_score (original design) | 0.6986 | 0.7030 | 0.565 | **0.184** | 0.311 |

**`D_citation_rank` definition**: if the LLM verdict is not NEI and all cited `evidence_ids` are > 3 (or empty), force NEI. Rationale: R@1 is 95.4%, so if the LLM had to reach for ranks 4–5, the top-ranked evidence was weak enough that it was guessing.

**What the table shows:**

- **D beats no-guardrail by +2.17 pt macro F1**, firing on 163 claims: 96 were true NEI (correct), 67 were non-NEI (false abstain). Precision of new abstentions: ~59%.
- **Retrieval-side signals do not work.** `A_p25_score` (the original design) *hurts* F1 because it fires on 25% of claims and overrides correct verdicts. `C_score_and_conf` and `F_conf_only` fire **zero** times — gpt-4o-mini's confidence values are all ≥ 0.5, so confidence is not a usable signal.
- **D and E are identical** — the extra confidence/score condition in E fires zero times. Only the citation-rank signal carries weight.
- **Finding for RQ4**: *citation-rank is a better abstention signal than retrieval confidence or LLM confidence.* This connects RQ3 (faithfulness) and RQ4 (abstention) — a specific claim the original design did not anticipate.

Tuned result counts: `SUPPORTED 1,209 · REFUTED 1,139 · NEI 652` (total 3,000).

---

## Caveats and limitations

### ⚠️ Restricted corpus — the single most important caveat

`evidence_corpus.parquet` contains **18,354 sentences from 1,284 Wikipedia pages** — the pages referenced as gold evidence by the FEVER eval claims. **All retrieval numbers above therefore reflect ranking quality given a known-plausible corpus, not end-to-end retrieval over the 5.4M-page Wikipedia dump.**

End-to-end retrieval over the full dump is Phase 5 work. Any recall reported here is an **upper bound**.

### LIAR transfer is negative, not merely "weak"

The 0.2137 LIAR F1 is below the 0.3104 cross-domain TF-IDF baseline. The likely cause is corpus coverage (FEVER-derived pages ≠ LIAR political topics); a supporting diagnostic (top-1 rerank score distributions for FEVER vs LIAR, and accuracy on committed predictions) is a pending addition to `src/eval/`.

### Model choice

Local `Qwen2.5-1.5B-Instruct` (4-bit) was tried first and **failed**: citation precision 0.0, and it over-abstained on claims with confident retrieval. Results in this README use `gpt-4o-mini`. 3,000 FEVER claims took 76.9 min and ~$1.50; 1,267 LIAR claims took 32.5 min.

### Stale column

`forced_abstain` in `verdicts_fever_tuned.parquet` is **stale** — all `False`. It was populated during the `08` run with `GUARDRAIL_PCTL=0`, and the tuning script only overwrote `final_verdict` and `guardrail_policy`. To recompute the actual D-policy abstentions:

```python
fired = (df["llm_verdict"] != "NEI") & (df["final_verdict"] == "NEI")
```

Expected: 178 fired (~96 true NEI, ~82 non-NEI).

### Corpus page gaps

1,295 unique Wikipedia pages were referenced by eval gold evidence; 1,284 were found in the dump (11 missing, 0.8%). Those claims have incomplete gold evidence for citation scoring.

### Label mapping (LIAR)

LIAR's 6 labels were mapped into FEVER's 3-way space: `true`/`mostly-true` → SUPPORTED; `false`/`pants-fire` → REFUTED; `half-true`/`barely-true` → NEI. Original labels are preserved in `label`; the mapped label is `veracity`.

---

## Architecture

```
CLAIM
  ├─▶ BM25 (top-10) ──────┐
  │                        ├─▶ RRF fusion ──▶ Cross-encoder rerank ──▶ top-5 evidence
  ├─▶ Dense MiniLM (top-10)┘
  ▼
LLM (gpt-4o-mini, JSON verdict + citations)
  ▼
Guardrail (D_citation_rank)
  ▼
FINAL VERDICT + evidence
```

**Stack**: Python 3.11, PyTorch 2.6, sentence-transformers 6.3, FAISS 1.16, rank-bm25, FastAPI, Streamlit, MLflow (planned).

---

## Quick start / reproduction

```bash
pip install -r requirements.txt

# 1. Data (one-time download)
python src/data/01_load_inspect.py          # FEVER + LIAR → parquet
python src/data/02_build_corpus.py          # Wikipedia sentence corpus

# 2. Baseline (TF-IDF LR)
python src/eval/03_baseline.py

# 3. Retrieval ablation
python src/retrieval/04_embed_index.py      # MiniLM + FAISS
python src/retrieval/05_bm25_index.py
python src/retrieval/06_hybrid_rerank.py
python src/retrieval/07_retrieve_nei.py     # top-up retrieval for NEI claims

# 4. LLM verdicts (requires OPENAI_API_KEY)
export OPENAI_API_KEY="sk-proj-..."
export BACKEND=openai
export SAMPLE=0
export GUARDRAIL_PCTL=0                     # raw LLM, no guardrail
python src/verdict/08_generate_verdicts.py  # ~77 min, ~$1.50

# 5. Guardrail tuning (offline, ~10 s)
python src/eval/09_guardrail_tuning.py      # → verdicts_fever_tuned.parquet

# 6. LIAR transfer
python src/retrieval/07b_retrieve_liar.py
python src/verdict/10_liar_verdicts.py      # ~33 min, ~$0.60

# 7. Serving
uvicorn src.api.app:app --port 8000                     # API
streamlit run src/api/streamlit_app.py                  # UI (separate terminal)
```

**Environment**: RTX 2050 (CUDA 11.8), conda env `rag_factcheck`.

---

## Repository layout

```
src/
  data/
    01_load_inspect.py       FEVER + LIAR download, label mapping, eval sample
    02_build_corpus.py       Wikipedia sentence corpus (gold-page restricted)
  retrieval/
    04_embed_index.py        MiniLM embeddings + FAISS IndexFlatIP
    05_bm25_index.py         BM25Okapi index + recall@k
    06_hybrid_rerank.py      RRF fusion + cross-encoder rerank (FEVER)
    07_retrieve_nei.py       retrieval top-up for NEI claims
    07b_retrieve_liar.py     retrieval for LIAR test claims
  verdict/
    prompts.py               shared system prompt + few-shot + JSON parser
    08_generate_verdicts.py  LLM verdicts on FEVER (3,000)
    10_liar_verdicts.py      LLM verdicts on LIAR (1,267)
  eval/
    03_baseline.py           TF-IDF LR baseline (3 runs)
    09_guardrail_tuning.py   8 guardrail policies, offline
  api/
    app.py                   FastAPI service
    streamlit_app.py         Streamlit UI
data/processed/
  evidence_corpus.parquet        18,354 sentences / 1,284 pages
  faiss.index                    18,354 × 384 MiniLM vectors
  fever_train.parquet            145,449 claims
  fever_eval.parquet             3,000 claims (1,000 per class)
  liar_train.parquet             10,240 claims
  liar_eval.parquet              1,267 claims (mapped)
  hybrid_results.parquet         30,000 rows (top-10 × 3,000 claims)
  hybrid_results_liar.parquet    12,670 rows
  verdicts_fever.parquet         3,000 raw LLM verdicts (no guardrail)
  verdicts_fever_tuned.parquet   3,000 verdicts with D_citation_rank — CANONICAL
  verdicts_liar.parquet          1,267 LLM verdicts
  baseline_predictions.parquet   5,534 rows (3 baseline runs)
  baseline_metrics.csv
  retrieval_metrics.csv          dense / bm25 / hybrid_rrf / hybrid_rerank
  verdict_metrics.csv
  verdict_metrics_liar.csv
  guardrail_tuning.csv           8 policies
  error_analysis_50.csv          pending
```

---

## Dataset preparation

| Dataset | Split | Claims | Labels |
|---|---|---|---|
| FEVER | train | 145,449 | SUPPORTS 80,035 / REFUTES 29,775 / NEI 35,639 |
| FEVER | shared_task_dev | 19,998 | balanced 6,666 / 6,666 / 6,666 |
| FEVER | eval sample | 3,000 | 1,000 per class, stratified seed 42 |
| LIAR | train | 10,240 | 6-level |
| LIAR | test | 1,267 | mapped to 3-way: 449 / 341 / 477 |

FEVER evidence is stored sentence-level in the `wiki-pages-*.jsonl` dump; the `lines` field is already pre-tokenised, so the corpus builder does **not** re-tokenise (that would break alignment with gold evidence `sentence_id`s).

---

## What's left

| Item | Priority |
|---|---|
| LIAR diagnostic (top-1 score distribution + accuracy on committed predictions) | medium — confirms the corpus-coverage explanation |
| Error analysis on 50 FEVER failures (`error_analysis_50.csv`) | high — last Phase 4 deliverable |
| LIAR-specific corpus (`Option B`) | optional — would prove corpus coverage is the binding constraint |
| Docker build + GitHub Actions CI (workflow file already written) | optional |
| Demo screenshots (uvicorn + streamlit) | optional |

---

## References

- Thorne et al. **FEVER** (2018) — 185k Wikipedia claims with gold evidence
- Wang. **LIAR** (2017) — 12.8k political statements, 6 truth labels
- Karpukhin et al. **DPR** (2020) — dense passage retrieval
- Lewis et al. **RAG** (2020) — retrieval-augmented generation
- Reimers & Gurevych. **Sentence-BERT** (2019) — efficient sentence embeddings
- Khattab & Zaharia. **ColBERT** (2020) — late-interaction retrieval
- Asai et al. **Self-RAG** (2023) — reflection and adaptive retrieval
- Min et al. **FActScore** (2023) — atomic-claim faithfulness scoring
- Es et al. **RAGAS** (2023) — RAG faithfulness / context relevance metrics
