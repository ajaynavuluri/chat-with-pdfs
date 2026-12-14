import zlib

import numpy as np
import pytest

from rag.store import tokenize


class FakeLLM:
    """Deterministic stand-in for the real API so tests run offline and free."""

    def __init__(self):
        self.calls = []

    def embed(self, texts, dim=256):
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in tokenize(text):
                out[i, zlib.crc32(word.encode()) % dim] += 1
        return out.tolist()

    def chat(self, messages, temperature=0.0):
        self.calls.append(messages)
        prompt = messages[-1]["content"]
        if "different search queries" in prompt:
            return "1. how do plants make food\n2) photosynthesis process\n- energy from sunlight"
        if "Rewrite the last user question" in prompt:
            return "How much does the Mars rover cost?"
        return "The rover cost 2.5 billion dollars [space.pdf p.1]."


@pytest.fixture
def llm():
    return FakeLLM()
