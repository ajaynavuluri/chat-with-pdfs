from rag.llm import LLMClient


def test_ollama_defaults_use_local_endpoint_and_models(monkeypatch):
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "CHAT_MODEL", "EMBED_MODEL"):
        monkeypatch.delenv(name, raising=False)

    client_options = {}
    monkeypatch.setattr("rag.llm.OpenAI", lambda **kwargs: client_options.update(kwargs))

    client = LLMClient()

    assert client_options["api_key"] == "ollama"
    assert client_options["base_url"] == "http://localhost:11434/v1"
    assert client.chat_model == "llama3.1"
    assert client.embed_model == "nomic-embed-text"
