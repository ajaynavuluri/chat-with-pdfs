"""One thin client for chat + embeddings. Works with OpenAI, Ollama and any
OpenAI-compatible server by changing OPENAI_BASE_URL in .env."""
import os
import re
import zlib

from openai import OpenAI

from .store import tokenize


class LLMClient:
    def __init__(self, api_key=None, base_url=None, chat_model=None, embed_model=None):
        api_key = api_key or os.getenv("OPENAI_API_KEY", "ollama")
        base_url = base_url or os.getenv("OPENAI_BASE_URL")
        ollama = api_key == "ollama"
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url or ("http://localhost:11434/v1" if ollama else None),
        )
        self.chat_model = chat_model or os.getenv(
            "CHAT_MODEL", "llama3.1" if ollama else "gpt-4o-mini"
        )
        self.embed_model = embed_model or os.getenv(
            "EMBED_MODEL", "nomic-embed-text" if ollama else "text-embedding-3-small"
        )

    def embed(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        vectors = []
        for i in range(0, len(texts), batch_size):
            response = self.client.embeddings.create(model=self.embed_model, input=texts[i:i + batch_size])
            vectors.extend(item.embedding for item in response.data)
        return vectors

    def chat(self, messages: list[dict], temperature: float = 0.0) -> str:
        response = self.client.chat.completions.create(
            model=self.chat_model, messages=messages, temperature=temperature
        )
        return response.choices[0].message.content or ""


class OfflineLLMClient:
    """Free lexical retrieval with cited excerpts and no external API calls."""

    def embed(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * 256
            for word in tokenize(text):
                vector[zlib.crc32(word.encode("utf-8")) % len(vector)] += 1.0
            vectors.append(vector)
        return vectors

    def chat(self, messages: list[dict], temperature: float = 0.0) -> str:
        prompt = messages[-1]["content"]
        if "different search queries" in prompt:
            return ""
        if "Rewrite the last user question" in prompt:
            return prompt.rsplit("Last question:", 1)[-1].strip()
        if "Context:\n" not in prompt or "\n\nQuestion:" not in prompt:
            return ""

        context, question = prompt.split("\n\nQuestion:", 1)
        context = context.split("Context:\n", 1)[1]
        question_terms = set(tokenize(question))
        headers = list(re.finditer(r"(?m)^\[(.+?) p\.(\d+)\]$", context))
        passages = []
        for index, header in enumerate(headers):
            end = headers[index + 1].start() if index + 1 < len(headers) else len(context)
            citation = header.group(0)
            text = context[header.end():end].strip()
            score = len(question_terms.intersection(tokenize(text)))
            passages.append((score, citation, text))

        if not passages:
            return "I couldn't find a matching passage in the indexed PDFs."

        ranked = sorted(passages, key=lambda passage: passage[0], reverse=True)
        selected = [passage for passage in ranked if passage[0]][:2] or ranked[:2]
        excerpts = "\n\n".join(f"{citation}\n{text}" for _, citation, text in selected)
        return "Relevant passages from your PDFs:\n\n" + excerpts
