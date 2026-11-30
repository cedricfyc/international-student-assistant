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


## Data Collection

The 76 PDF files were collected from a variety of sources, which can be found in the database of the repository at [the raw documentation section](./data/raw%20documentation/). The scanning of the native PDFs and the page printed to PDF from the internet was performed using the Python library [Docling](https://docling.ai/).

The concerned areas are:
- Starting studies
- General (i.e. study guides, Deutsches Studentenwerk articles, etc.)
- Rent and moving
- Healthcare
- Working

---


## Hard Citations
 
Every factual statement in an answer has to point to a source that was actually retrieved. The citations are not just requested in the prompt: they are **checked and enforced by code** after generation, so a claim cannot reach the user without a valid source behind it.
 
---

### Why "hard"?
 
Asking a model to cite in the prompt alone gives *soft* citations: the output is trusted as it is. A small model like Qwen3.5-4B regularly breaks such instructions:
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
 
➡️ **Full explanation** (every step in detail, claim rules, output format, worked example, configuration, code locations and limitations): [Hard_Citations.md](./Hard_Citations.md)

---

## Refusal System

Before an answer is generated, the assistant decides whether the retrieved documents can answer the question at all. If not, it returns *"I don't have enough information to answer that."* and the generator is not called. The check sits **between retrieval and generation**, so an unsupported answer is never produced.

---

### Why not a fixed threshold?

Many unanswerable questions ask about the user's own situation, but use the same words as the documents:

| Unanswerable question | Problem |
|---|---|
| *"How much money is currently available in my blocked account?"* | The guides explain blocked accounts, not this user's balance |
| *"What diagnosis did my doctor enter in my medical record last week?"* | Private record, but retrieval still finds health-insurance passages |

A rule like `if bm25_score <= 25: refuse` fails: raw scores depend on the question (long questions with rare words score high whether or not an answer exists), and personal questions match the documents well. On the 100 labelled questions, the raw BM25 score separates answerable from unanswerable questions **at chance level (ROC-AUC 0.51)**. The decision therefore has to be **learned from labelled questions**.

---

### The Three Methods

| Method | How it works | Signals used |
|---|---|---|
| `bm25`: **word match** | Scores chunks by the query words they contain, rare words weighted more | Best score **relative to the highest score the question could reach**, share of the question's rare words found |
| `dense`: **meaning match** | Qwen3-Embedding-0.6B compares the meaning of question and chunks (cosine similarity) | Best and mean similarity, how far the best chunk **stands out from the corpus** |
| `llm_judge`: **reading** | Qwen3.5-4B reads question + chunks and is asked whether they contain the answer (YES / NO) | `p_yes`, read from the model's **logits** instead of generated text |

---

### Learning the Decision

1. **Combine the signals into P(unanswerable)** with a logistic regression per method (simple, so it does not overfit 100 questions).
2. **Evaluate honestly** with 5-fold cross-validation on [dataset_100.json](./testing/Test%20Datasets/dataset_100.json) (80 answerable, 20 unanswerable): every question is scored by a model that never saw it.
3. **Choose the cut-off** that refuses the most unanswerable questions while refusing **at most 10 % of the answerable ones**, since a wrong refusal hides information that exists.
4. **Refuse or answer**: if P(unanswerable) ≥ cut-off, refuse before generation; otherwise answer with hard citations as usual.

---

### Refusal Results

| Method | ROC-AUC | Unanswerable refused | Answerable wrongly refused |
|---|---|---|---|
| Raw BM25 score (fixed threshold) | 0.51 | – | – |
| `bm25` | 0.60 | 30 % | 10.0 % |
| `dense` | 0.62 | 25 % | 8.8 % |
| `llm_judge` | **0.99** | **95 %** | **1.3 %** |

*ROC-AUC: 0.5 = chance, 1.0 = perfect separation. Cross-validated on 100 questions.*

**Key finding: similarity is not answerability.** BM25 and dense measure how well the documents *match* a question, and personal questions match well. The LLM judge *reads* question and passages together and recognises that a personal fact is asked for.

| Question | `bm25` | `dense` | `llm_judge` |
|---|---|---|---|
| *What is uni-assist?* (answerable) | answer | answer | answer |
| *How much money is in my blocked account?* (unanswerable) | answer ✗ | answer ✗ | **refuse** |

**Full explanation** (all features, calibration procedure, results per question type, worked example, code locations and limitations): [Refusal_System.md](./rag/Refusal_System.md)

---
 
## Retrieval, Re-ranking, API and UI

- **Retrieval:** three searches each return 20 candidate passages:
  - **BM25:** matches exact keywords
  - **Dense:** matches meaning through embeddings, even with different words
  - **[SPLADE](https://huggingface.co/naver/splade-v3):** gives weighted keywords and adds related words (*Kaution* → *deposit*)

  RRF (Reciprocal Rank Fusion) merges the three lists, so passages ranked well in several searches come first.
- **Re-ranking:** Qwen3-Reranker-0.6B reads the question together with each of the best 20 passages and scores how likely it answers the question (0–1). Only the top k (3, 4 or 5) go to the answer model.
- **API:** a Flask server. `POST /ask` takes the question and `top_k` and returns the answer, its citations, the retrieved sources and the refusal decision as JSON.
- **UI:** a chat page in the browser. It shows answers with clickable citations, refusals for out-of-scope questions, a history of past chats, and a switch for 3, 4 or 5 sources.

Details: [SPLADE, Re-ranking, API and UI](./rag/SPLADE_RERANKER_API.md)


---

## RAG Evaluation

The 100-question evaluation demonstrates that the hybrid retrieval (BM25 + dense search + Reciprocal Rank Fusion (RRF)) outperforms BM25-only retrieval across answer quality and overall success rate. Hybrid retrieval increases the success rate from **79% to 88% (+9 percentage points)** and improves the mean evaluation score from **3.94 to 4.20 (+0.26)**. Improvements occur across all five response metrics, with correctness increasing by 0.31, consistency by 0.35, and relevance by 0.27. This suggests that combining lexical and semantic retrieval helps retrieve more relevant context, improving factual accuracy and response quality. The main trade-off is inference time: hybrid retrieval takes longer across every question category, with long-context questions increasing from 26.0 to 33.1 seconds and simple factual questions from 16.4 to 22.3 seconds.

The judge LLM was set to a low temperature (0.1) and allowed to provide a verdict according to the metrics of correctness, coverage, consistency, groundedness and relevance of the response, given the question and fetched context. More information can be found in the [main evaluation](./testing/evaluation.md) and [judge script](./testing/Test%20Notebooks/llm_judge_for_rag_evaluation.ipynb).

| **Evaluation Metric** | **BM25 Only** | **BM25 + Dense + RRF** | **Difference** |
|---|---:|---:|---:|
| Long-context inference time | 26.0 s | 33.1 s | +7.1 s |
| Simple factual inference time | 16.4 s | 22.3 s | +5.9 s |
| Multi-domain inference time | 14.8 s | 21.3 s | +6.5 s |
| Unanswerable inference time | 8.5 s | 12.5 s | +4.0 s |
| Mean correctness | 3.73 | 4.04 | +0.31 |
| Mean coverage | 3.51 | 3.77 | +0.26 |
| Mean consistency | 4.05 | 4.40 | +0.35 |
| Mean groundedness | 4.24 | 4.38 | +0.14 |
| Mean relevance | 4.15 | 4.42 | +0.27 |
| **Mean evaluation score** | **3.94** | **4.20** | **+0.26** |
| Refusal rate | 90% | 85% | -5% |
| **Overall success rate** | **79%** | **88%** | **+9 pp** |

**Note**: Refusal in this evaluation does not reflect the true hard-coded refusal system implemented later in the project. For this 100 questions evaluation, the refusal to answer unanswerable questions or questions with low citation backing is solely dependent on the system prompt. More information can be found at [60 questions results](./testing/60%20Questions%20Test/) and the [main evaluation](./testing/evaluation.md). 

**Major findings:**
- Hybrid retrieval improves answer generation compared to solely lexical search.
- With a system prompt, a refusal rate on 20 unanswerable questions could reach 85%.
- The main limiting factors are:
    - Knowledge base
    - Generative model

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
