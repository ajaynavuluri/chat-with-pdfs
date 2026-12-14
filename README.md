# Chat with your PDFs (RAG)

Ask questions about one or more PDFs and get answers with **page-level citations**.
Built from scratch (no LangChain) so every step of the pipeline is visible and testable.

## How it works
```
PDF -> pages -> overlapping chunks (with source + page)
    -> embeddings + BM25 index
Question -> rewrite follow-ups using chat history
         -> multi-query expansion (3 alternative phrasings)
         -> hybrid search (vector + BM25) fused with Reciprocal Rank Fusion
         -> LLM answers ONLY from retrieved context, citing [file p.N]
```

## Features
- Multiple PDFs, persistent index on disk (`data/index`)
- Hybrid retrieval: dense vectors + BM25 keywords merged with RRF
- Multi-query retrieval and chat-history-aware follow-up rewriting
- Page citations and expandable source snippets in the UI
- Works with OpenAI **or free local models via Ollama** (just change `.env`)
- Offline unit tests (fake LLM), retrieval evaluation script, Docker, GitHub Actions CI

## Run it
```bash
python -m venv venv
venv\Scripts\activate          # Windows   |   source venv/bin/activate  (Mac/Linux)
pip install -r requirements.txt
streamlit run app.py
```

By default, the app uses Ollama at `http://localhost:11434/v1` with `llama3.1`
for chat and `nomic-embed-text` for embeddings. Install and start Ollama, then
download the models before indexing PDFs:
```bash
ollama pull llama3.1
ollama pull nomic-embed-text
```

To use OpenAI instead, create `.env` from `.env.example` and set your API key.
You can override the Ollama URL or model names there as well.

## Deploy publicly

Push this project to a GitHub repository, then create an app from that repository
in [Streamlit Community Cloud](https://share.streamlit.io/). Set the entry point
to `app.py` and add your provider settings under the app's **Settings > Secrets**.
For OpenAI, for example:

```toml
OPENAI_API_KEY = "your-api-key"
CHAT_MODEL = "gpt-4o-mini"
EMBED_MODEL = "text-embedding-3-small"
```

The local Ollama default (`localhost:11434`) is only reachable from your own
computer; a hosted app needs a cloud-accessible OpenAI-compatible provider.
Never commit API keys, `.env`, or your indexed PDF data.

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
