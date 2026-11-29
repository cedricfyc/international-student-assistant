# SPLADE, Re-ranking, API and UI

```
question ─► BM25 + dense + SPLADE (20 each) ─► RRF ─► re-ranker keeps top k (3–5) ─► Qwen3.5-4B answer [n]
                                         POST /ask ◄──► chat UI
```

**RRF** = Reciprocal Rank Fusion · **BM25** = Best Matching 25 (keyword search) · **k** = passages per answer

---

## 1 · SPLADE (Sparse Lexical and Expansion)

> **naver/splade-v3**: a BERT-based model (Naver) that turns a text into **weighted words**,
> including related words that are not in the text (*Kaution* → *deposit*).

### Weights

| | |
|---|---|
| **Rule** | the more relevant a word is to the chunk's content, the higher its weight there |
| **Question** | weighted the same way |
| **General words** | get lower weights |

### Score

$$\text{score} = \sum_{\text{shared words}} \text{question weight} \times \text{chunk weight}$$

More shared relevant words, weighted high on both sides, give a higher score.

### Example: the word *"German"*

| Chunk | Weight of *"German"* |
|---|---|
| about German language requirements (the topic) | **high** |
| *"at a German university, the deposit is…"* (incidental) | **low** |

Most guides mention Germany, so *"German"* alone does not decide the score; the question's topic words
(*deposit*, *visa*) do.

### In the project

| | |
|---|---|
| **Index** | 3,719 chunks encoded once → `data/splade_index.npz` |
| **Search** | each question encoded and scored against the index |
| **Switch** | `--splade` · gated: accept the licence once on Hugging Face |

---

## 2 · Re-ranking

> **Qwen3-Reranker-0.6B**: reads question and passage **together** and scores
> P("yes, it answers the question").

### Score: yes or no, as a probability

The model is asked whether the passage helps answer the question ("yes" or "no"). It does not pick one;
its leaning between the two words becomes a probability:

$$\text{score} = P(\text{yes}) = \frac{e^{\,\text{yes}}}{e^{\,\text{yes}} + e^{\,\text{no}}}$$

| Passage | Score |
|---|---|
| clearly answers the question | close to **1** (e.g. 0.97) |
| partly related | in between (e.g. 0.45) |
| unrelated | close to **0** (e.g. 0.02) |

### In the project

| Step | |
|---|---|
| **1** | BM25, dense and SPLADE each return **20** candidates |
| **2** | **RRF** (Reciprocal Rank Fusion) merges them into one ranking: each chunk gets 1 / (60 + rank) per list, summed; chunks ranked well in several lists come first |
| **3** | the best **20** are re-ranked |
| **4** | the top **k** (3, 4 or 5; default 3) go to the answer |

**Switch**: `--reranker`

---

## 3 · API and UI

> **`POST /ask`** `{"question": "...", "top_k": 3}` → answer with `[n]` citations, sources,
> refusal decision, passages used with scores. `GET /` serves the chat page.

| Chat UI | |
|---|---|
| **Answer** | clickable `[n]` citations and sources |
| **Refusal** | orange card *"Not covered by the guides"* |
| **Sources per answer** | 3 / 4 / 5 switch |
| **History** | sidebar of the session's questions, *New chat* |
| **Layout** | navy design, fixed question box |
