# Fact-Check RAG
### Evidence-Grounded Fake News Detection Using Hybrid Retrieval, Reranking and Large Language Models

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-orange.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B.svg)](https://streamlit.io/)

## 1. Project Overview

Fact-Check RAG is an evidence-grounded claim verification research prototype that combines information retrieval, neural reranking and large language models (LLMs) to assess the veracity of factual claims.

The system retrieves relevant evidence from a Wikipedia-derived corpus, ranks the retrieved passages, and uses an LLM to generate a structured verdict supported by citations. An abstention mechanism is also incorporated to reduce unsupported predictions when the available evidence is insufficient.

The research evaluates the system using two benchmark datasets: **FEVER** and **LIAR**.

The central research question is whether combining hybrid retrieval, cross-encoder reranking and evidence-based reasoning can improve claim verification while maintaining citation faithfulness and appropriate uncertainty handling.

### Research pipeline

```text
          INPUT CLAIM
               |
               v
      HYBRID INFORMATION RETRIEVAL
         /             \
       BM25        Dense MiniLM
         \             /
          RRF FUSION
               |
               v
       CROSS-ENCODER RERANKING
               |
               v
        TOP-5 EVIDENCE PASSAGES
               |
               v
       LLM VERDICT GENERATION
        (gpt-4o-mini)
               |
               v
       CITATION-RANK GUARDRAIL
               |
               v
       FINAL VERDICT + EVIDENCE
```

The system produces one of three verdicts:

- **SUPPORTED:** The retrieved evidence supports the claim.
- **REFUTED:** The retrieved evidence contradicts the claim.
- **NOT ENOUGH INFORMATION (NEI):** The available evidence is insufficient to make a reliable decision.

---

## 2. Key Research Findings

The experiments demonstrate improvements in retrieval performance, FEVER verdict classification and citation faithfulness. However, cross-dataset transfer to LIAR remains a significant limitation.

| Research component | Main result | Comparison |
|---|---:|---:|
| Retrieval Recall@1 | **95.40%** | Dense retrieval: 87.65% |
| FEVER macro F1 | **70.03%** | TF-IDF baseline: 55.23% |
| Citation precision | **89.95%** | 2,000 evaluated claims |
| Citation recall | **86.82%** | 2,000 evaluated claims |
| Guardrail macro F1 | **72.20%** | No guardrail: 70.03% |
| LIAR transfer macro F1 | **21.37%** | Cross-domain TF-IDF: 31.04% |

### Main conclusions

1. Hybrid retrieval combined with cross-encoder reranking achieves a Recall@1 of 95.40% on the restricted FEVER evidence corpus.
2. LLM-based verification improves FEVER macro F1 by approximately 14.8 percentage points over the TF-IDF baseline.
3. Citation precision reaches approximately 90%, indicating strong alignment between generated citations and gold evidence pages.
4. A citation-rank-based abstention mechanism improves FEVER macro F1 from 70.03% to 72.20%.
5. Transfer to LIAR performs poorly, highlighting the importance of evidence-corpus coverage and cross-domain generalisation.

**Important qualification:** The retrieval results are based on a restricted evidence corpus containing pages associated with FEVER gold evidence. They should not be interpreted as full-Wikipedia retrieval performance.

---

## 3. Research Questions and Contributions

The research is organised around four questions.

| Research question | Investigation | Main finding |
|---|---|---|
| RQ1 | Does hybrid retrieval with reranking improve evidence retrieval? | Yes. Hybrid reranking achieves 95.40% Recall@1. |
| RQ2 | How well does the system transfer from FEVER to LIAR? | Poor transfer: macro F1 falls to 0.2137. |
| RQ3 | Are generated explanations supported by retrieved evidence? | Citation precision of 0.8995 and recall of 0.8682. |
| RQ4 | Can an abstention mechanism reduce unsupported verdicts? | Citation-rank guardrail improves macro F1 to 0.7220. |

### Main research contributions

- A hybrid retrieval architecture combining BM25 and dense semantic search.
- Cross-encoder reranking to improve evidence relevance.
- Quantitative evaluation of citation precision and recall.
- An offline comparison of eight abstention policies.
- An investigation of cross-dataset generalisation using FEVER and LIAR.
- An empirical finding that citation rank is more useful than the tested confidence signals for abstention.

---

## 4. Experimental Results

### 4.1 RQ1 — Retrieval Performance

The retrieval experiment compares four approaches using 2,000 FEVER evaluation claims with gold evidence.

Recall@k measures whether the gold Wikipedia evidence page appears within the top-k retrieved passages.

| Retrieval method | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.7775 | 0.8600 | 0.9160 | 0.9580 |
| Dense MiniLM | 0.8765 | 0.9360 | 0.9480 | 0.9645 |
| Hybrid RRF | 0.8695 | 0.9530 | 0.9730 | 0.9835 |
| **Hybrid + Cross-encoder** | **0.9540** | **0.9830** | **0.9855** | **0.9870** |

**Interpretation**

Hybrid retrieval does not improve every ranking position by itself. Its R@1 is slightly lower than dense retrieval, but it improves coverage at R@3, R@5 and R@10.

The cross-encoder produces the strongest improvement. It raises R@1 from 0.8695 to 0.9540, an improvement of 8.45 percentage points over hybrid RRF.

This suggests that BM25 contributes additional candidate passages that dense retrieval may not identify, while cross-encoder reranking improves the final ordering of the evidence.

### 4.2 RQ2 — Verdict Accuracy and Cross-Dataset Generalisation

The classification task uses three verdict categories: SUPPORTED, REFUTED and NEI.

#### Overall macro F1

| Model | FEVER | LIAR in-domain | LIAR cross-domain |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.5523 | 0.4280 | 0.3104 |
| LLM + retrieval | 0.7003 | — | 0.2137 |
| LLM + retrieval + guardrail | 0.7220 | — | — |

The LLM-based system improves FEVER macro F1 by 14.80 percentage points over the TF-IDF baseline.

However, its cross-domain performance on LIAR is substantially weaker. The score of 0.2137 is below the cross-domain TF-IDF baseline of 0.3104.

#### FEVER per-class performance

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| SUPPORTED | 0.756 | 0.924 | 0.832 | 1,000 |
| REFUTED | 0.673 | 0.867 | 0.758 | 1,000 |
| NEI | 0.779 | 0.381 | 0.512 | 1,000 |

The main weakness is the NEI category. Its recall of 0.381 indicates that the model frequently produces a definitive verdict when the evidence is insufficient.

This finding provides the motivation for the abstention experiments in RQ4.

#### LIAR cross-domain performance

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| SUPPORTED | 0.400 | 0.004 | 0.009 | 449 |
| REFUTED | 0.444 | 0.047 | 0.085 | 341 |
| NEI | 0.380 | 0.977 | 0.547 | 477 |

The model predicts NEI for almost all LIAR claims.

A plausible explanation is the restricted FEVER-derived evidence corpus. Its Wikipedia pages do not adequately cover the political topics represented in LIAR. Consequently, the system frequently lacks relevant evidence and tends to abstain.

This is an important negative result. Although conservative abstention can prevent unsupported verdicts, excessive abstention also reduces classification performance. The findings demonstrate that evidence coverage is essential for reliable cross-domain claim verification.

**Limitation:** The LIAR results report the raw LLM predictions without applying the D_citation_rank guardrail.

### 4.3 RQ3 — Citation Faithfulness

Citation faithfulness was evaluated on 2,000 FEVER SUPPORTED and REFUTED claims with gold evidence.

| Metric | Result |
|---|---:|
| Mean citation precision | **0.8995** |
| Mean citation recall | **0.8682** |
| Mean cited passages per claim | 1.85 |

Citation precision measures the proportion of cited passages that correspond to gold evidence pages.

Citation recall measures the proportion of available gold evidence pages captured by the system's citations.

The precision result indicates that approximately 90% of the cited passages match gold evidence pages. This provides evidence that the generated explanations are grounded in relevant retrieved material.

However, citation matching does not establish that every generated statement is logically entailed by its cited passage. Further entailment-based evaluation would strengthen this assessment.

### 4.4 RQ4 — Abstention and Guardrail Evaluation

Eight abstention policies were evaluated offline using the 3,000 saved FEVER verdicts.

The selected policy, D_citation_rank, examines the rank of the evidence passages cited by the LLM.

**Policy definition**

If the predicted verdict is not NEI and all cited evidence IDs are ranked below the top three positions (rank greater than 3), or no evidence IDs are provided, the system changes the verdict to NEI.

The rationale is that weakly ranked or missing evidence may indicate that the model is making a decision without sufficiently strong supporting material.

#### Guardrail comparison

| Policy | Macro F1 | Accuracy | NEI recall | False abstain | Abstain rate |
|---|---:|---:|---:|---:|---:|
| **D_citation_rank** | **0.7220** | **0.7353** | 0.474 | 0.089 | 0.217 |
| E_combined_C_D | 0.7220 | 0.7353 | 0.474 | 0.089 | 0.217 |
| B_p5_score | 0.7124 | 0.7323 | 0.414 | 0.058 | 0.177 |
| G_strict_BD | 0.7079 | 0.7293 | 0.401 | 0.056 | 0.171 |
| No guardrail | 0.7003 | 0.7240 | 0.381 | 0.054 | 0.163 |
| C_score_and_conf | 0.7003 | 0.7240 | 0.381 | 0.054 | 0.163 |
| F_conf_only | 0.7003 | 0.7240 | 0.381 | 0.054 | 0.163 |
| A_p25_score | 0.6986 | 0.7030 | 0.565 | 0.184 | 0.311 |

The D_citation_rank policy improves macro F1 from 0.7003 to 0.7220, an increase of 2.17 percentage points.

It also improves NEI recall from 0.381 to 0.474.

The experiments suggest that citation rank is more useful than the tested retrieval-score and LLM-confidence signals for this abstention task.

The confidence-only policies did not change the results, indicating that the confidence values produced by the model were not sufficiently discriminative in this experiment.

An important observation is that D_citation_rank and E_combined_C_D produce identical results. The additional conditions in E did not provide measurable improvements.

**Research implication:** Citation rank connects evidence retrieval quality with uncertainty handling. This provides an empirical basis for using evidence quality as an abstention signal rather than relying exclusively on model-generated confidence.

---

## 5. Dataset and Experimental Setup

Two public benchmark datasets were used.

| Dataset | Split | Claims | Label configuration |
|---|---|---:|---|
| FEVER | Train | 145,449 | Three classes |
| FEVER | Shared-task development | 19,998 | Balanced classes |
| FEVER | Evaluation sample | 3,000 | 1,000 per class |
| LIAR | Train | 10,240 | Six original labels |
| LIAR | Test | 1,267 | Mapped to three classes |

### LIAR label mapping

The original six LIAR labels were mapped into the three-class FEVER classification space:

| Original LIAR labels | Mapped label |
|---|---|
| true, mostly-true | SUPPORTED |
| false, pants-fire | REFUTED |
| half-true, barely-true | NEI |

The original LIAR labels are preserved in the `label` column, while the mapped classification is stored in `veracity`.

### Evidence corpus

The evidence corpus contains:

- 18,354 sentences.
- 1,284 Wikipedia pages.
- 1,295 unique pages referenced by evaluation gold evidence.
- 11 pages missing from the available Wikipedia dump.

The corpus builder uses the pre-tokenised `lines` field in the FEVER Wikipedia dump to preserve alignment with gold evidence sentence IDs.

---

## 6. Methodology and Technical Architecture

### Retrieval

The retrieval layer combines two complementary approaches:

- **BM25:** Lexical retrieval based on term matching.
- **Dense retrieval:** Semantic retrieval using all-MiniLM-L6-v2 embeddings.

The candidate rankings are combined through Reciprocal Rank Fusion (RRF), using k = 60.

### Reranking

A cross-encoder reranks the fused candidates according to their relevance to the input claim.

The top five evidence passages are passed to the verdict-generation stage.

### Verdict generation

The LLM, gpt-4o-mini, receives the claim and retrieved evidence and generates a structured JSON response containing:

- Predicted verdict.
- Supporting evidence identifiers.
- Explanation.
- Confidence information.

### Abstention

The D_citation_rank policy evaluates whether the evidence cited by the LLM appears sufficiently high in the reranked results.

Where the citation-rank condition is not satisfied, the system abstains by returning NEI.

---

## 7. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.11 |
| Deep learning | PyTorch 2.6 |
| Dense embeddings | Sentence Transformers |
| Vector search | FAISS |
| Lexical retrieval | BM25 |
| Ranking fusion | Reciprocal Rank Fusion |
| Reranking | Cross-encoder |
| Verdict generation | OpenAI gpt-4o-mini |
| Backend API | FastAPI |
| User interface | Streamlit |
| Data processing | Pandas, NumPy |
| Experiment environment | Conda |
| Version control | Git and GitHub |
| Experiment tracking | MLflow (planned) |

---

## 8. Installation and Reproduction

### Requirements

- Python 3.11.
- Conda or another Python environment manager.
- An NVIDIA GPU is recommended for faster local embedding and reranking.
- An OpenAI API key for LLM verdict generation.

### 1. Clone the repository

```bash
git clone https://github.com/martins1205/factcheck-rag.git
cd factcheck-rag
```

### 2. Create the environment

```bash
conda create -n rag_factcheck python=3.11 -y
conda activate rag_factcheck
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare datasets

```bash
python src/data/01_load_inspect.py
python src/data/02_build_corpus.py
```

### 5. Run the baseline

```bash
python src/eval/03_baseline.py
```

### 6. Run retrieval experiments

```bash
python src/retrieval/04_embed_index.py
python src/retrieval/05_bm25_index.py
python src/retrieval/06_hybrid_rerank.py
python src/retrieval/07_retrieve_nei.py
```

### 7. Generate FEVER verdicts

Set your API key securely as an environment variable.

PowerShell:

```powershell
$env:OPENAI_API_KEY = "YOUR_API_KEY"
$env:BACKEND = "openai"
$env:SAMPLE = "0"
$env:GUARDRAIL_PCTL = "0"

python src/verdict/08_generate_verdicts.py
```

This stage takes approximately 77 minutes and cost approximately $1.50 in the reported experiment. Actual costs may vary.

### 8. Evaluate the abstention policies

```bash
python src/eval/09_guardrail_tuning.py
```

This produces the tuned FEVER verdict results.

### 9. Run LIAR transfer experiments

```bash
python src/retrieval/07b_retrieve_liar.py
python src/verdict/10_liar_verdicts.py
```

### 10. Start the application

Open two terminals.

Terminal 1 — FastAPI:

```bash
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Terminal 2 — Streamlit:

```bash
streamlit run src/api/streamlit_app.py
```

The application interface should be available at:

```text
http://localhost:8501
```

FastAPI documentation:

```text
http://127.0.0.1:8000/docs
```

### Reproducibility note

The large datasets, Parquet files, FAISS indexes and embedding files are excluded from GitHub because of their size.

The committed metrics CSV files provide the reported experimental results without requiring the full pipeline to be executed.

The reported retrieval results are based on the restricted FEVER-derived evidence corpus, not a full Wikipedia index.

---

## 9. Repository Structure

```text
factcheck-rag/
│
├── .github/
│   └── workflows/
│       └── ci.yaml
│
├── src/
│   ├── data/
│   │   ├── 01_load_inspect.py
│   │   └── 02_build_corpus.py
│   │
│   ├── retrieval/
│   │   ├── 04_embed_index.py
│   │   ├── 05_bm25_index.py
│   │   ├── 06_hybrid_rerank.py
│   │   ├── 07_retrieve_nei.py
│   │   └── 07b_retrieve_liar.py
│   │
│   ├── verdict/
│   │   ├── prompts.py
│   │   ├── 08_generate_verdicts.py
│   │   └── 10_liar_verdicts.py
│   │
│   ├── eval/
│   │   ├── 03_baseline.py
│   │   └── 09_guardrail_tuning.py
│   │
│   └── api/
│       ├── app.py
│       └── streamlit_app.py
│
├── data/
│   └── processed/
│       ├── baseline_metrics.csv
│       ├── retrieval_metrics.csv
│       ├── verdict_metrics.csv
│       ├── verdict_metrics_liar.csv
│       └── guardrail_tuning.csv
│
├── requirements.txt
├── Dockerfile.dockerfile
├── .gitignore
└── README.md
```

---

## 10. Limitations and Critical Discussion

### 10.1 Restricted evidence corpus

The most important limitation is the restricted evidence corpus.

The current corpus contains 18,354 sentences from 1,284 Wikipedia pages associated with FEVER evaluation gold evidence.

Therefore, the retrieval results measure ranking performance within a known-plausible evidence collection. They do not represent end-to-end retrieval across the full 5.4-million-page Wikipedia dump.

The reported recall values should consequently be treated as upper-bound estimates for this experimental setting.

### 10.2 Cross-dataset generalisation

The system performs poorly when transferred from FEVER to LIAR.

The likely explanation is a mismatch between the FEVER-derived evidence corpus and the political topics in LIAR.

However, this explanation requires further diagnostic experiments, including retrieval-score distributions and accuracy on claims where the model produces a definitive verdict.

### 10.3 Model dependence

The final reported experiments use gpt-4o-mini.

A local Qwen2.5-1.5B-Instruct model was also investigated using 4-bit quantisation but did not produce acceptable citation precision or abstention behaviour.

The reported LLM results therefore depend on an external model and its associated API costs.

### 10.4 Citation faithfulness

Matching citations against gold evidence pages is useful, but it does not fully establish semantic entailment.

Future evaluation should investigate whether the cited passage directly supports the specific statements made in each generated explanation.

### 10.5 Guardrail limitations

The D_citation_rank policy improves the overall FEVER macro F1, but it also increases false abstentions.

The results should therefore not be interpreted as proof that the policy is universally reliable. Its performance requires further testing on different datasets and evidence distributions.

### 10.6 Data consistency

The `forced_abstain` field in the saved `verdicts_fever_tuned.parquet` file is stale because it was populated during the original generation run with guardrail settings disabled.

The actual abstention events should be reconstructed from the verdict columns:

```python
fired = (
    (df["llm_verdict"] != "NEI") &
    (df["final_verdict"] == "NEI")
)
```

The reconstructed abstention count should be checked against the evaluation outputs before publishing a final dataset.

---

## 11. Future Work

| Priority | Research extension | Purpose |
|---|---|---|
| High | Error analysis of 50 FEVER failures | Understand remaining classification errors |
| Medium | LIAR retrieval diagnostics | Test the corpus-coverage explanation |
| Medium | Full Wikipedia evidence indexing | Evaluate end-to-end retrieval |
| Optional | LIAR-specific evidence corpus | Investigate cross-domain improvements |
| Optional | Docker deployment | Improve portability |
| Optional | MLflow experiment tracking | Improve experiment management |
| Optional | Public demonstration interface | Make the prototype accessible |

The next research stage should prioritise full-corpus retrieval and cross-domain evidence coverage. These extensions would help establish whether the observed performance improvements generalise beyond the restricted FEVER evaluation setting.

---

## 12. References

- Thorne, J. et al. (2018) 'FEVER: a large-scale dataset for fact extraction and verification'. *Proceedings of NAACL-HLT*.
- Wang, W.Y. (2017) 'Liar, liar pants on fire: A new benchmark dataset for fake news detection'. *Proceedings of ACL*.
- Karpukhin, V. et al. (2020) 'Dense passage retrieval for open-domain question answering'. *Proceedings of EMNLP*.
- Lewis, P. et al. (2020) 'Retrieval-augmented generation for knowledge-intensive NLP tasks'. *Advances in Neural Information Processing Systems*.
- Reimers, N. and Gurevych, I. (2019) 'Sentence-BERT: Sentence embeddings using Siamese BERT-networks'. *Proceedings of EMNLP-IJCNLP*.
- Khattab, O. and Zaharia, M. (2020) 'ColBERT: Efficient and effective passage search via contextualized late interaction over BERT'. *Proceedings of SIGIR*.
- Asai, A. et al. (2023) 'Self-RAG: Learning to retrieve, generate, and critique through self-reflection'. *arXiv preprint*.
- Min, S. et al. (2023) 'FActScore: Fine-grained atomic evaluation of factual precision in long form text generation'. *Proceedings of EMNLP*.
- Es, S. et al. (2023) 'RAGAS: Automated evaluation of retrieval augmented generation'. *arXiv preprint*.

---

## 13. Project Status

**Research prototype — experimental evaluation completed, further validation and deployment planned.**

This project investigates how evidence retrieval, reranking, citation evaluation and abstention can contribute to more reliable automated claim verification.

The findings demonstrate both the potential and limitations of retrieval-augmented language models, particularly when evidence coverage changes across datasets.
