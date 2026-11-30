# Directory Structure
- **automated_rag_on_test_data.ipynb**: 100 questions dataset parsed to RAG system and stored in sqlite database
- **llm_judge_for_rag_evaluation.ipynb**: LLM judge with prompt engineering to score the 100 questions fed into the RAG system
- **eval_judge_merger_script.ipynb**: Merger script to join evaluation sqlite and judge verdict sqlite DBs
- **rag_evaluation.db**: sqlite database to store responses to 100 questions with metadata
- **judge_evaluation.db**: sqlite database to store LLM judge's response to the 100 responses, given ground truth, fetched context and metadata
- **merged_evaluation.db**: merged database of evaluation and judge metrics
- **rag_evaluation_bm25_only.db**: same as previous but for only BM25
- **judge_evaluation_bm25_only.db**: same as previous but for only BM25
- **merged_evaluation_bm25_only.db**: same as previous but for only BM25
