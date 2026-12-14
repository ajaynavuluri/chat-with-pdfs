# Chat with your PDFs (RAG)

Ask questions about one or more PDFs and get answers with **page-level citations**.
Built from scratch (no LangChain) so every step of the pipeline is visible and testable.
The default offline mode is free and returns relevant excerpts rather than generated summaries.

## How it works
```
PDF -> pages -> overlapping chunks (with source + page)
    -> local hashed vectors + BM25 index (offline mode)
Question -> optional follow-up rewrite and multi-query expansion
         -> hybrid search (vector + BM25) fused with Reciprocal Rank Fusion
    -> cited excerpts (offline) or an LLM answer from retrieved context
```

## Features
- Multiple PDFs; disk persistence is opt-in (`PERSIST_INDEX=true`)
- Hybrid retrieval: dense vectors + BM25 keywords merged with RRF
- Multi-query retrieval and chat-history-aware follow-up rewriting
- Page citations and expandable source snippets in the UI
- Free offline extractive mode; no API key or hosted model required
- Optional local Ollama or OpenAI-compatible provider
- Offline unit tests (fake LLM), retrieval evaluation script, Docker, GitHub Actions CI

## Run it
```bash
python -m venv venv
venv\Scripts\activate          # Windows   |   source venv/bin/activate  (Mac/Linux)
pip install -r requirements.txt
streamlit run app.py
```

By default, the app uses free offline mode. For local Ollama instead, install
and start Ollama, download the models, then set `LLM_PROVIDER=ollama` in `.env`:
```bash
ollama pull llama3.1
ollama pull nomic-embed-text
```

The Ollama URL and model names can also be set in `.env`. OpenAI is optional
and may incur usage charges.

## Deploy publicly

Deploy this project from GitHub using [Streamlit Community Cloud](https://share.streamlit.io/);
it is free and the entry point is `app.py`. The app uses free offline mode by
default, so no API key or Secrets configuration is needed. It returns matching
PDF excerpts with citations instead of AI-generated summaries.

The local Ollama endpoint (`localhost:11434`) cannot be reached by a hosted app.
Uploaded PDFs are session-only by default; do not enable shared-disk persistence
for a public app.
To use another provider, configure it under the app's **Settings > Secrets**.
For example, OpenAI uses:

```toml
OPENAI_API_KEY = "your-api-key"
CHAT_MODEL = "gpt-4o-mini"
EMBED_MODEL = "text-embedding-3-small"
```

This optional provider may incur charges. Never commit API keys, `.env`, or
your indexed PDF data.

## Test
```bash
pytest -q
```

## Evaluate retrieval on your own PDFs
1. Index your PDFs in the app.
2. Write 15-20 questions in `eval/questions.json` (question, source file, page of the answer).
3. `python -m eval.evaluate --k 4` and compare with `--no-multi-query`.

Add your real numbers here, e.g. "Hit rate@4: __ with multi-query vs __ without".

## Docker
```bash
docker build -t chat-pdfs .
docker run -p 8501:8501 --env-file .env chat-pdfs
```

## Project layout
```
app.py              Streamlit UI
rag/ingest.py       PDF loading + chunking with page metadata
rag/store.py        Hybrid store (vectors + BM25 + RRF), save/load
rag/llm.py          OpenAI-compatible chat + embeddings client
rag/pipeline.py     Orchestration: rewrite -> expand -> retrieve -> answer
eval/evaluate.py    Hit-rate@k and MRR
tests/              pytest suite using a fake LLM
```
