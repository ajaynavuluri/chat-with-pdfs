"""The RAG pipeline: ingest -> (rewrite follow-up) -> multi-query -> hybrid retrieve -> answer."""
import re
from dataclasses import dataclass, field

from .ingest import Chunk, chunk_pages, load_pdf
from .store import HybridStore

ANSWER_PROMPT = (
    "You answer questions using ONLY the context provided. "
    "Cite every claim with its source tag, for example [report.pdf p.3]. "
    "If the answer is not in the context, say you could not find it in the documents. "
    "Never invent facts."
)


@dataclass
class Answer:
    text: str
    sources: list[dict] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)


class RAGPipeline:
    def __init__(self, llm, store: HybridStore | None = None, chunk_size=800, overlap=150):
        self.llm = llm
        self.store = store or HybridStore()
        self.chunk_size = chunk_size
        self.overlap = overlap

    # ---------- indexing ----------
    def ingest_pdf(self, file, name: str) -> int:
        """Index one PDF. Returns the number of chunks added."""
        chunks = chunk_pages(load_pdf(file), name, self.chunk_size, self.overlap)
        if chunks:
            self.store.add(chunks, self.llm.embed([c.text for c in chunks]))
        return len(chunks)

    # ---------- query side ----------
    def standalone_question(self, question: str, history: list[dict] | None) -> str:
        """Turn a follow-up like 'what about its cost?' into a self-contained question."""
        if not history:
            return question
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
        prompt = (
            "Rewrite the last user question so it makes sense on its own, using the chat history. "
            "Return only the rewritten question.\n\n"
            f"History:\n{transcript}\n\nLast question: {question}"
        )
        rewritten = self.llm.chat([{"role": "user", "content": prompt}]).strip()
        return rewritten or question

    def expand_queries(self, question: str, n: int = 3) -> list[str]:
        """Multi-query retrieval: ask the LLM for alternative phrasings."""
        prompt = (
            f"Write {n} different search queries that could find the answer to the question below. "
            "One per line, no numbering.\n\nQuestion: " + question
        )
        try:
            raw = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.3)
        except Exception:
            return [question]
        variants = [re.sub(r"^[\s\-\d.)*]+", "", line).strip() for line in raw.splitlines()]
        queries = [question]
        for v in variants:
            if v and v.lower() not in {q.lower() for q in queries}:
                queries.append(v)
        return queries[: n + 1]

    def retrieve(self, question: str, top_k: int = 4, multi_query: bool = True) -> list[Chunk]:
        if not self.store.chunks:
            return []
        queries = self.expand_queries(question) if multi_query else [question]
        return self.store.hybrid_search(queries, self.llm.embed(queries), top_k)

    def ask(self, question: str, history: list[dict] | None = None, top_k: int = 4,
            multi_query: bool = True) -> Answer:
        if not self.store.chunks:
            return Answer("Please upload and index at least one PDF first.")
        standalone = self.standalone_question(question, history)
        queries = self.expand_queries(standalone) if multi_query else [standalone]
        chunks = self.store.hybrid_search(queries, self.llm.embed(queries), top_k)
        context = "\n\n".join(f"[{c.source} p.{c.page}]\n{c.text}" for c in chunks)
        text = self.llm.chat([
            {"role": "system", "content": ANSWER_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {standalone}"},
        ])
        sources = [{"source": c.source, "page": c.page, "snippet": c.text[:300]} for c in chunks]
        return Answer(text, sources, queries)
