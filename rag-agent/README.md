# Agentic RAG with a built-in evaluation harness (100% free stack)

Document Q&A agent that decides when to search, rewrites weak queries, cites `[file, p.page]`,
and abstains when the documents don't contain the answer. Includes an evaluation harness
(hit@k, correctness, faithfulness, abstention accuracy, latency) to compare chunking, hybrid
search, reranking, and agent vs. fixed-workflow baseline.

**Stack:** Python · ChromaDB · sentence-transformers (bge-small) · rank_bm25 · cross-encoder reranker · Ollama (local LLM) or any free OpenAI-compatible API · Streamlit

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Local LLM (free, offline): install Ollama from ollama.com, then
ollama pull qwen2.5:7b          # 16 GB RAM.  For 8 GB: ollama pull llama3.2:3b
export OLLAMA_MODEL=llama3.2:3b # only if you pulled the small one
```
Prefer a free API tier (Groq, Gemini, OpenRouter...)? Check the provider's current docs, then:
```bash
export LLM_BACKEND=api API_BASE_URL=<openai-compatible base url> API_KEY=<key> API_MODEL=<model>
```

## Run
```bash
# 1. Put your own PDFs/.txt/.md in data/ (a tiny sample is included so everything runs out of the box)
python ingest.py --reset
# 2. Chat UI
streamlit run app.py
# 3. Evaluate
python eval.py --retrieval-only --tag vector            # fast, no LLM
python eval.py --mode baseline --tag baseline           # fixed retrieve-then-answer
python eval.py --mode agent --tag agent                 # agent loop
./run_experiments.sh                                    # chunk-size + hybrid + rerank sweep
```
Results accumulate in `eval/results.md`; per-question outputs go to `eval/runs/`.

## Make it yours (this is what gets you hired)
1. Replace `data/` with one real domain (course notes, a company's public docs, research papers).
2. Replace `eval/questions.csv` with **50+ questions** you write yourself: `question, expected_answer, source_file, source_page, answerable`. Include ~10 `answerable=no` questions to test abstention. For `.txt/.md` files the page is always 1.
3. Run the experiments one change at a time and keep the table in `eval/results.md`.
4. Hand-check ~20 LLM-judge verdicts and report the agreement (small local judges are noisy).
5. Fill in the results below.

## Results (fill in from eval/results.md)
| Setup | hit@5 | correct | faithful | abstain acc |
|---|---|---|---|---|
| chunk 800, vector, baseline | | | | |
| + hybrid | | | | |
| + rerank | | | | |
| agent | | | | |

## Architecture
```
question -> [Agent loop: LLM -> search_docs tool -> Retriever(vector | +BM25 RRF | +rerank) -> ChromaDB] -> cited answer / abstain
                 ^ max 3 searches, then forced final answer
```

## Guardrails
Search budget (max 3), forced final answer, system prompt treats document text as data (prompt-injection
resistance), abstention instruction, and citations shown with the retrieved passages in the UI.

## Deploy
Hugging Face Spaces' free CPU tier can't run a 7B model. Deploy with `LLM_BACKEND=api` using a free tier key
(store it as a Space secret), and record a short demo of the fully-local Ollama version for the README.

## Resume bullet template
*Built an agentic RAG system over N pages of [domain] (Python, ChromaDB, bge embeddings, Ollama); wrote a
M-question evaluation set and improved answer correctness from X% to Y% via chunking, hybrid search and
reranking experiments; added abstention (Z% on unanswerable questions); deployed on [platform].*
