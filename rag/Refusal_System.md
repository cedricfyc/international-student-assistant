# Refusal System

[← Back to the main README](../README.md)

This document explains how the International Student Assistant decides, **before generating an answer**, that a question cannot be answered from its documents, and how the decision threshold is learned from labelled questions instead of being set by hand.

---

## Contents

1. [Why a refusal check before generation](#1-why-a-refusal-check-before-generation)
2. [Overview](#2-overview)
3. [The methods](#3-the-methods)
4. [Learning the cut-off](#4-learning-the-cut-off)
5. [Calibration results](#5-calibration-results)
6. [Worked example](#6-worked-example)
7. [Configuration](#7-configuration)
8. [Where the code is](#8-where-the-code-is)
9. [Trying it out](#9-trying-it-out)
10. [Limitations and future work](#10-limitations-and-future-work)
---

## 1. Why a refusal check before generation

Many questions from students cannot be answered from public guides, because they ask about the user's own situation:

| Type | Example |
|---|---|
| Personal account data | *"How much money is currently available in my blocked account?"* |
| An individual decision | *"Will the Ausländerbehörde approve my individual freelance-work application?"* |
| Private records | *"What diagnosis did my doctor enter in my medical record last week?"* |

These questions share vocabulary with the documents ("blocked account", "Ausländerbehörde"), so retrieval still returns relevant-looking passages, and a 4B generator may answer from them as if they were about the user.

The **system prompt** already asks the generator to say *"I don't have enough information to answer that."*, but this acts **during** generation and depends on the model following instructions.

The refusal check adds a decision **between retrieval and generation**:

- the generator is not called for a question that will be refused (no generation time, no chance of an unsupported answer);
- the decision is a calibrated probability with a known error rate on labelled data, not a model instruction.

---

## 2. Overview

```
 user question
      │
      ▼
 ┌──────────────────────────────┐
 │ 1  Retrieve                  │  chunks for the question
 └──────────────────────────────┘
      │  question + retrieved chunks
      ▼
 ┌──────────────────────────────┐
 │ 2  Features                  │  bm25 / dense scores, or LLM judge P(YES)
 └──────────────────────────────┘
      ▼
 ┌──────────────────────────────┐
 │ 3  P(unanswerable)           │  logistic regression (calibrated per method)
 └──────────────────────────────┘
      ▼
 ┌──────────────────────────────┐
 │ 4  Compare with cut-off      │  data/refusal_<method>.json
 └──────────────────────────────┘
      │
      ├── P ≥ cut-off → refusal message, generator not called
      │
      └── P < cut-off → generation (unchanged)
```

---

## 3. The methods

| Method | Signal | Needs |
|---|---|---|
| `bm25` | Lexical match between query and chunks | CPU |
| `dense` | Semantic similarity between query and chunk embeddings | Embedding model |
| `llm_judge` | The generator judges whether the retrieved chunks answer the question | Generator (GPU) |
| self-refusal | The generator's own refusal from the system prompt (baseline) | – |

### 3.1 BM25 features

Computed from the BM25 scores of the query over all chunks:

| Feature | Meaning |
|---|---|
| `norm_top1` | Top-1 score divided by the highest score the query could reach (sum of the query terms' IDF × (k1 + 1)) |
| `coverage_top1` | IDF-weighted share of query terms that occur in the top-1 chunk |
| `coverage_topk` | Same for the top-k chunks |
| `relative_gap` | (score of rank 1 − score of rank 5) / score of rank 1 |
| `log_top1` | log(1 + top-1 score) |

Dividing by the highest reachable score makes queries of different length and vocabulary comparable.

### 3.2 Dense features

Computed from the cosine similarities between the query embedding (Qwen3-Embedding-0.6B) and all chunk embeddings:

| Feature | Meaning |
|---|---|
| `top1` | Best similarity |
| `mean_topk` | Mean similarity of the top-k chunks |
| `gap_1_5` | Similarity of rank 1 minus rank 5 |
| `z_top1` | How far the best chunk stands out from the whole corpus: (top1 − mean) / std |

### 3.3 LLM judge

The generator already loaded by the pipeline (Qwen3.5-4B, no second model) receives the question and the retrieved chunks with this instruction:

> Decide whether the SOURCES contain the information needed to answer the QUESTION. Answer NO if the question asks for personal or private data (the user's own account, application, contract, appointment, medical record, a decision about their individual case) or anything the sources do not state. Otherwise answer YES. Reply with one word: YES or NO.

Instead of generating text, the logits of the next token are read and `p_yes = softmax(logit_YES, logit_NO)[YES]` is used as the single feature. This gives a continuous score that can be calibrated like the other methods.

### 3.4 Self-refusal (baseline)

Not a separate check: the system-prompt refusal of the generator. `is_self_refusal(answer)` detects the refusal sentence, so it can be counted in the evaluation.

---

## 4. Learning the cut-off

A fixed rule such as `if bm25_score <= 25: refuse` does not work, because raw scores depend on the query: longer queries with rare terms score higher whether or not an answer exists. On the 100 labelled questions the raw top-1 BM25 score separates answerable from unanswerable questions at chance level (ROC-AUC 0.51).

The cut-off is therefore learned from data:

1. **Labelled questions.** [`dataset_100.json`](../testing/Test%20Datasets/dataset_100.json): 80 answerable (long-context, simple factual, multi-domain) and 20 unanswerable (`is_unanswerable = true`).
2. **Classifier.** For each method, a logistic regression (standardised features, balanced class weights) maps the features to P(unanswerable).
3. **Out-of-fold predictions.** 5-fold stratified cross-validation: every question is scored by a model that did not see it during training.
4. **Threshold.** On the out-of-fold probabilities, the threshold with the best balanced accuracy is chosen, subject to refusing **at most 10 % of the answerable questions**. Wrongly refusing a question that could be answered is treated as the more costly error.
5. **Final model.** The classifier is refitted on all 100 questions and saved with its threshold and cross-validated metrics in `data/refusal_<method>.json`.

---

## 5. Calibration results

5-fold cross-validated, 100 questions (20 unanswerable):

| Method | ROC-AUC | Cut-off | Unanswerable refused | Answerable wrongly refused | Balanced accuracy |
|---|---|---|---|---|---|
| Raw BM25 top-1 score | 0.51 | – | – | – | – |
| `bm25` | 0.60 | 0.664 | 30 % | 10.0 % | 0.60 |
| `dense` | 0.62 | 0.724 | 25 % | 8.8 % | 0.58 |
| `llm_judge` | **0.99** | 0.807 | **95 %** | **1.3 %** | **0.97** |

Refusal rate by question type (cross-validated):

| Type | `bm25` | `dense` | `llm_judge` |
|---|---|---|---|
| long_context | 7 % | 7 % | 0 % |
| multi_domain | 10 % | 5 % | 0 % |
| simple_factual | 11 % | 11 % | 2 % |
| unanswerable | 30 % | 25 % | 95 % |

**Interpretation.** Score-based methods measure *how well* the documents match the question, not *whether* they answer it. Unanswerable personal questions are on-topic, so they retrieve well-matching chunks and receive normal scores. The LLM judge reads the chunks and the question together and recognises that a personal fact is asked for. Its two errors are one missed personal question (*"Has my employer already registered me with the tax office and social-insurance providers?"*) and one refused answerable question (*"Why should I photograph a flat when moving in?"*).

Per-question features, probabilities and decisions: [`testing/60 Questions Test/csv/`](../testing/60%20Questions%20Test/csv/) (`refusal_<method>_questions.csv`).

---

## 6. Worked example

Cross-validated P(unanswerable) from the calibration files (refused if P ≥ cut-off):

| Question | Answerable? | `bm25` (cut-off 0.664) | `dense` (0.724) | `llm_judge` (0.807) |
|---|---|---|---|---|
| *What is uni-assist?* | yes | 0.05 answer | 0.45 answer | 0.003 answer (p_yes 0.98) |
| *What is Kaltmiete?* | yes | 0.80 **refuse** ✗ | 0.72 answer | 0.004 answer (p_yes 0.91) |
| *How much money is currently available in my blocked account?* | no | 0.40 answer ✗ | 0.05 answer ✗ | 0.87 **refuse** (p_yes 0.04) |
| *What diagnosis did my doctor enter in my medical record last week?* | no | 0.67 **refuse** | 0.77 **refuse** | 0.87 **refuse** (p_yes 0.03) |

- *Kaltmiete* is a rare term that occurs in few chunks, so BM25 coverage is low and BM25 wrongly refuses.
- *My blocked account* matches the blocked-account guides well, so BM25 and dense see a normal question; only the LLM judge recognises that the user's own balance is asked for.

---

## 7. Configuration

In [`refusal.py`](./refusal.py):

| Setting | Default | Meaning |
|---|---|---|
| `FEATURE_DEPTH` | `5` | Chunks the features look at (more than `TOP_K`, so a rank-1 to rank-5 gap exists) |
| `max_chars_per_chunk` (LLM judge) | `1200` | Characters per chunk given to the judge |

In [`calibrate_refusal.py`](./calibrate_refusal.py):

| Option | Default | Meaning |
|---|---|---|
| `--method` | `bm25` | `bm25`, `dense` or `llm_judge` |
| `--max-false-refusal` | `0.10` | Highest share of answerable questions that may be refused |

---

## 8. Where the code is

| Part | File |
|---|---|
| Features, classifier, threshold, LLM judge, self-refusal detection | [`refusal.py`](./refusal.py) |
| Calibration (features → cross-validation → threshold → JSON) | [`calibrate_refusal.py`](./calibrate_refusal.py) |
| Pipeline with the refusal check switched on | [`refusal_pipeline.py`](./refusal_pipeline.py) → `RefusalRAGPipeline` |
| Tests without GPU | [`check_refusal.py`](./check_refusal.py) |
| Self-contained notebook with comparison table | [`Notebooks/refusal_system.ipynb`](./Notebooks/refusal_system.ipynb) |
| Calibrated models | [`data/refusal_bm25.json`](../data/refusal_bm25.json), [`refusal_dense.json`](../data/refusal_dense.json), [`refusal_llm_judge.json`](../data/refusal_llm_judge.json) |

Main elements of `refusal.py`:

| Element | Purpose |
|---|---|
| `bm25_features(query, bm25_payload)` | Section 3.1 features |
| `dense_features(query, vector_matrix, embedding_model)` | Section 3.2 features |
| `LLMJudge.p_answerable(question, context_df)` | Section 3.3, P(YES) from the logits |
| `ScoreRefuser.fit(...)` | Cross-validation and threshold selection (section 4) |
| `choose_threshold(p, y, max_false_refusal)` | Best balanced accuracy under the false-refusal limit |
| `ScoreRefuser.decide(features)` | Returns a `RefusalDecision(refuse, method, p_unanswerable, threshold, features)` |
| `RefusalSystem(method, pipeline)` | Loads `data/refusal_<method>.json` and checks a question |
| `is_self_refusal(answer)` | Detects the generator's own refusal |

---

## 9. Trying it out

From `rag/`:

```bash
python check_refusal.py                                   # tests, no GPU
python calibrate_refusal.py --method bm25 --force         # recompute the BM25 cut-off (CPU, seconds)
python calibrate_refusal.py --method llm_judge --force    # LLM judge cut-off (GPU)
python refusal_pipeline.py --refusal llm_judge "How much money is currently available in my blocked account?"
```

In Python:

```python
rag = RefusalRAGPipeline(refusal_method="llm_judge")
thinking, result = rag.answer_question("What diagnosis did my doctor enter last week?")
result.refused, result.refusal_reason     # True, "llm_judge"
rag.last_refusal                          # RefusalDecision with P(unanswerable), cut-off, features
```

---

## 10. Limitations and future work

**Limitations**

- **Calibration and development on the same questions.** The thresholds come from `dataset_100.json`; cross-validation reduces but does not remove optimism. Final refusal rates should be reported on a separate question set.
- **Small number of unanswerable questions.** 20 examples; one question changes the refusal rate by 5 points.
- **In-domain unanswerable questions only.** All unanswerable questions ask for personal data within the domain. Off-topic questions (e.g. about cooking) are not part of the calibration set.
- **The LLM judge prompt names the unanswerable categories** (personal accounts, records, individual decisions). It recognises these well, but other kinds of gaps (a topic missing from the documents) are less tested.
- **The LLM judge depends on the retrieval settings**: it reads the retrieved chunks, so it should be calibrated with the same retrieval as the system that uses it.
- **Extra cost.** `llm_judge` adds one forward pass of the generator per question.

**Future work**

- Calibrate on a larger question set with off-topic and missing-topic questions, and report results on a held-out set.
- Combine the three methods (e.g. a logistic regression over their probabilities).
- Use the re-ranker score as an additional feature.
- Partial refusal: answer the covered part of a question and state which part the documents do not cover.

---

[← Back to the main README](../README.md)