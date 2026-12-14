from rag.ingest import Chunk
from rag.llm import OfflineLLMClient
from rag.pipeline import RAGPipeline
from rag.store import HybridStore, rrf


def build(llm):
    chunks = [
        Chunk("a", "Photosynthesis lets plants turn sunlight into food energy.", "bio.pdf", 1),
        Chunk("b", "The Mars rover mission cost 2.5 billion dollars in total.", "space.pdf", 1),
        Chunk("c", "Python is a programming language used for backend development.", "code.pdf", 4),
    ]
    store = HybridStore()
    store.add(chunks, llm.embed([c.text for c in chunks]))
    return RAGPipeline(llm, store)


def test_rrf_prefers_items_ranked_high_in_both_lists():
    assert rrf([[1, 2, 3], [3, 1, 2]])[0] == 1


def test_hybrid_search_finds_relevant_chunk(llm):
    pipe = build(llm)
    results = pipe.retrieve("How much did the Mars rover cost?", top_k=1, multi_query=False)
    assert results[0].source == "space.pdf"


def test_multi_query_parses_and_cleans_variants(llm):
    queries = build(llm).expand_queries("How does photosynthesis work?")
    assert queries[0] == "How does photosynthesis work?"
    assert "photosynthesis process" in queries
    assert all(not q[0].isdigit() and q[0] not in "-)" for q in queries)


def test_ask_returns_answer_with_sources(llm):
    answer = build(llm).ask("How much did the Mars rover cost?", multi_query=False, top_k=2)
    assert "space.pdf" in answer.text
    assert answer.sources and answer.sources[0]["page"] >= 1


def test_follow_up_is_rewritten_using_history(llm):
    history = [{"role": "user", "content": "Tell me about the Mars rover"},
               {"role": "assistant", "content": "It is a robotic explorer."}]
    pipe = build(llm)
    assert "Mars rover" in pipe.standalone_question("What about its cost?", history)


def test_empty_store_asks_for_upload(llm):
    assert "upload" in RAGPipeline(llm).ask("anything").text.lower()


def test_offline_mode_returns_retrieved_excerpt_with_citation():
    pipe = build(OfflineLLMClient())
    answer = pipe.ask("How much did the Mars rover cost?", multi_query=False, top_k=2)

    assert "2.5 billion dollars" in answer.text
    assert "[space.pdf p.1]" in answer.text


def test_index_survives_save_and_load(llm, tmp_path):
    pipe = build(llm)
    pipe.store.save(str(tmp_path))
    loaded = HybridStore.load(str(tmp_path))
    assert len(loaded.chunks) == 3
    assert loaded.hybrid_search(["Python backend"], llm.embed(["Python backend"]), 1)[0].source == "code.pdf"
