# International Student Assistant

The project undertaken under the topic of RAG with citations is a student assistant bot specialising in matters relevant to international students in Germany. It achieved a success rate of 88 % on a test sample of 100 questions of different domains.

## Project Description

The idea behind this student assistant bot arose due to the difficulties in keeping up to date with the hellscape of German bureacracy. It is not a certified legal advisor, just an assistant providing with facts backed by citations. It aims to refuse user queries that it cannot answer based on its sources.

The following features can be found within the project:
- Embedded documents (by Qwen/Qwen3-Embedding-0.6B) from several reliable sources (e.g. the Federal Ministry of Justice, Make It in Germany, the Federal Foreign Office, etc.) into [SQL database](./data/student_assistant_rag_0_6B.db)
- Retrieval of relevant chunks based on user query based on one or a combination:
    - BM25
    - Dense search
    - SPLADE
- Generation of text by a system-prompted model (Qwen/Qwen3.5-4B)
- Hard-refusal system of increasing complexity:
    - System prompt of the assistant itself
    - BM25 scoring
    - Dense search scoring
    - Prompted LLM judge
- Hard-coded citation system based on the fetched context
- Test on 100 different questions of relevant domains (e.g. starting studies in Germany, rent and moving in/out) and nature (e.g. long context, simple factual, non-answerable, etc.)

---


## Project Gallery

The images below illustrates the RAG system's output on a common question by international students in Germany. 

![](./images/rag_output_with_citations1.png)
![](./images/rag_output_with_citations2.png)

The generative model may refuse irrelevant questions through a combination of:
- System prompt
- BM25 score
- Dense score

![](./images/query_refusal_example.png)

The chat history with the RAG system is stored during runtime within the Flask UI.

![](./images/chat_history_bar.png)


---


## Hard Citations
 
Every factual statement in an answer has to point to a source that was actually retrieved. The citations are not just requested in the prompt: they are **checked and enforced by code** after generation, so a claim cannot reach the user without a valid source behind it.
 
---

### Why "hard"?
 
Asking a model to cite in the prompt alone gives *soft* citations: the output is trusted as it is. A small model like Qwen3.5-4B regularly breaks such instructions:
 
| Typical failure | Example |
|---|---|
| A claim with no citation | *"Tenants can always object."* |
| A citation to a source that was never retrieved | *"... in writing [7]."* when only 6 sources exist |
| Inconsistent citation formats | `[CONTEXT 2]`, `(Source 2)`, `[2, 3]`, `[2-3]` |
 
Hard citations therefore separate the two roles: **the model is responsible for citing, the code decides whether the citations count.**
 

---


### How It Works
 
1. **Number the sources**: the retrieved and re-ranked chunks (top 6) are given to the model as `[1] Source: <document> (p. x)` with their section and text. Each number is tied to the chunk's row in the database, so a citation always leads to a real document, page and URL that the model could not have invented.
2. **Generate with citation rules**: the system prompt requires every factual sentence to end with its source number, e.g. *"... in writing [2]."*, to cite only numbers that exist, and to leave out what it cannot cite.
3. **Check the answer**: citation formats are unified to `[n]`, numbers that do not belong to a retrieved chunk are removed, and every factual sentence without a citation is detected. Headings, very short fragments and statements about missing information (*"the sources do not mention X"*) need no citation, so partial answers still work.
4. **Retry once**: if the check fails, the model gets a correction message naming the invalid numbers and the uncited sentences, and rewrites its answer, which is then checked again.
5. **Enforce**: claims that are still uncited are removed; if nothing validly cited is left, the answer becomes *"I don't have enough information to answer that."*
6. **Renumber and attach**: the cited sources are renumbered `[1]..[m]` in order of use and returned with the answer, each with document, section, pages, URL and a short excerpt. In the chat UI every `[n]` links to its source.

---

### Hard Citation Example
 
| | |
|---|---|
| **Model's first answer** | *Eigenbedarf requires a legitimate interest [CONTEXT 2]. Tenants can always object. Notice must be written [7].* |
| **Check** | `[CONTEXT 2]` → `[2]`; `[7]` does not exist; *"Tenants can always object."* has no citation → **retry** |
| **Rewrite** | The model fixes the notice citation to `[4]` but keeps the uncited claim |
| **Enforce + Reranking** | The uncited claim is removed; sources 2 and 4 become `[1]` and `[2]` |
| **Shown to the user** | *Eigenbedarf requires a legitimate interest [1]. Notice must be written [2].* + list of the two sources |
 
➡️ **Full explanation** (every step in detail, claim rules, output format, worked example, configuration, code locations and limitations): [Hard_Citations.md](./rag/Hard_Citations.md)
 
---

## Refusal System

Before an answer is generated, the assistant decides whether the retrieved documents can answer the question at all. If not, it returns *"I don't have enough information to answer that."* and the generator is not called. The check sits **between retrieval and generation**, so an unsupported answer is never produced in the first place.

---

### Why not a fixed threshold?

Many unanswerable questions ask about the user's own situation, but use the same words as the documents:

| Unanswerable question | Problem |
|---|---|
| *"How much money is currently available in my blocked account?"* | The guides explain blocked accounts, not this user's balance |
| *"What diagnosis did my doctor enter in my medical record last week?"* | Private record, but retrieval still finds health-insurance passages |

A rule like `if bm25_score <= 25: refuse` fails for two reasons:

- **Raw scores depend on the question, not on the answer.** Long questions with many rare words score high whether or not an answer exists; short questions score low even when the answer is in the documents.
- **Unanswerable questions are on-topic.** *"My blocked account"* matches the blocked-account guides well, so it receives a normal score.

On the 100 labelled questions, the raw top-1 BM25 score separates answerable from unanswerable questions **at chance level (ROC-AUC 0.51)**. The decision therefore has to be learned from labelled questions, using signals that are comparable across questions.

---

### The Three Methods

Each method looks at the question and the retrieved chunks in a different way:

| Method | How it works | Signals used |
|---|---|---|
| `bm25`: **word match** | Scores each chunk by the query words it contains, weighting rare words (high IDF, e.g. *Sperrkonto*) more than common ones (*what*, *my*) | Best score **divided by the highest score this question could reach** (makes short and long questions comparable), share of the question's rare words found in the top chunks, drop from rank 1 to rank 5 |
| `dense`: **meaning match** | Qwen3-Embedding-0.6B turns question and chunks into vectors; cosine similarity measures how close their meanings are, even without shared words | Best and mean similarity of the top chunks, drop from rank 1 to rank 5, how far the best chunk **stands out from the whole corpus** (z-score) |
| `llm_judge`: **reading** | Qwen3.5-4B reads the question and the chunks and is asked whether the sources contain the answer (YES / NO). Instead of generating text, the probabilities of "YES" and "NO" are read from the **logits** of the next token | `p_yes`: a continuous probability that can be calibrated like the other signals; one forward pass, no sampling |


---

### Learning the Decision

1. **Combine the signals into P(unanswerable)** with a logistic regression per method. With only 100 labelled questions, a simple model avoids overfitting, outputs a probability and shows how much each signal matters.
2. **Evaluate honestly** with 5-fold cross-validation on [dataset_100.json](./testing/Test%20Datasets/dataset_100.json) (80 answerable, 20 unanswerable): every question is scored by a model that never saw it.
3. **Choose the cut-off** that refuses as many unanswerable questions as possible while refusing **at most 10 % of the answerable ones**. A wrong refusal hides information that exists, so it is treated as the more costly error.
4. **Refuse or answer**: at run time, if P(unanswerable) ≥ cut-off the assistant refuses before generation; otherwise the answer is generated with hard citations as usual.

---

### Refusal Results

| Method | ROC-AUC | Unanswerable refused | Answerable wrongly refused |
|---|---|---|---|
| Raw BM25 score (fixed threshold) | 0.51 | – | – |
| `bm25` | 0.60 | 30 % | 10.0 % |
| `dense` | 0.62 | 25 % | 8.8 % |
| `llm_judge` | **0.99** | **95 %** | **1.3 %** |


*ROC-AUC: how well a method ranks unanswerable above answerable questions (0.5 = chance, 1.0 = perfect). Cross-validated on 100 questions.*


**Key finding: similarity is not answerability.** BM25 and dense measure how well the documents *match* a question. A personal question matches well: for BM25 the word *"my"*, which makes the question personal, weighs less than the topic words *"blocked account"*. The LLM judge *reads* question and passages together and recognises that a personal fact is asked for.

| Question | `bm25` | `dense` | `llm_judge` |
|---|---|---|---|
| *What is uni-assist?* (answerable) | answer | answer | answer |
| *How much money is in my blocked account?* (unanswerable) | answer ✗ | answer ✗ | **refuse** |
| *What diagnosis did my doctor enter last week?* (unanswerable) | **refuse** | **refuse** | **refuse** |


**Full explanation** (all features, calibration procedure, results per question type, worked example, code locations and limitations): [Refusal_System.md](./rag/Refusal_System.md)



---

### Retrieval, SPLADE, Re-ranking and API

Retrieval combines BM25, dense search and SPLADE (learned weighted words with expansion), 20 candidates each.
Reciprocal Rank Fusion (RRF) merges the three rankings; Qwen3-Reranker-0.6B re-scores the best 20 and keeps the top k (3–5).
The answer is served through `POST /ask` (question + `top_k`) and a chat UI with clickable citations, refusals and history.
Details: [SPLADE, Re-ranking, API and UI](./rag/SPLADE_RERANKER_API.md)

---

## RAG Evaluation


---


### Question Dataset


---


### Evaluation Metrics



---

## Resources Used

The concepts and model stack used for the project are:
- **Embedding Model**: Qwen/Qwen3-Embedding-0.6B
- **Re-ranking Model**: Qwen/Qwen3-Reranker-0.6B
- **Generation Model**: Qwen/Qwen3.5-4B
- **LLM as Judge**: Qwen/Qwen3.5-4B
- **BM25 Library**: rank-bm25
- **Dense Vector Search**
- **SPLADE**: [naver/splade-v3](https://huggingface.co/naver/splade-v3)


---


##  Further Improvements

- Enhanced scraping strategy for more documents (web-scraping was avoided due to the grey area)
- Try larger embedding/reranker models:
    - Qwen/Qwen3-Embedding-4B
    - Qwen/Qwen3-Embedding-8B
    - Qwen/Qwen3-Reranker-4B
    - Qwen/Qwen3-Reranker-8B
- Try interesting/stronger generation models:
    - unsloth/Qwen3.5-4B-GGUF
    - unsloth/Ministral-3-8B-Reasoning-2512-bnb-4bit
    - unsloth/Ministral-3-8B-Instruct-2512-GGUF
    - unsloth/Qwen3.5-9B-GGUF
    - google/gemma-4-E4B
- User query enhancement: Re-write the user query in different forms and/or add more information to the user query from base LLM knowledge
- Compare cross-entropy re-ranking and LLM-reranking
- Experiment with a lightweight architecture for an assistant that runs on most PCs
- Feedback collector that stores user inputs and responses that were not answered properly by the RAG system for further development


---
---
---


## Team Composition

The team consists of the following members:
- [Cedric Fong Yee Chun](https://github.com/cedricfyc)
- [Hadera Teame Hailu](https://github.com/hadera6)
- [Kevin Thomas](https://github.com/Kevin-1001)
- [Lorena Rama](https://github.com/lorena1616)
