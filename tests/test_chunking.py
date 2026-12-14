import pytest

from rag.ingest import chunk_pages, split_text


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = split_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 5
    assert all(len(c) <= 200 for c in chunks)
    # overlap: the end of a chunk reappears at the start of the next one
    assert chunks[0].split()[-1] in chunks[1]


def test_short_text_is_single_chunk():
    assert split_text("hello world", 200, 40) == ["hello world"]


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=100, overlap=80)


def test_chunks_keep_page_metadata():
    chunks = chunk_pages([(1, "alpha " * 100), (2, "beta " * 100)], "doc.pdf", 200, 40)
    assert {c.page for c in chunks} == {1, 2}
    assert all(c.source == "doc.pdf" for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)
