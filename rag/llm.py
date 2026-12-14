"""One thin client for chat + embeddings. Works with OpenAI, Ollama and any
OpenAI-compatible server by changing OPENAI_BASE_URL in .env."""
import os

from openai import OpenAI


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
