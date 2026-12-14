"""Measure retrieval quality on your own question set.

1. Index your PDFs in the app (creates data/index).
2. Put 15-20 questions in eval/questions.json with the source file and page where the answer is.
3. Run:  python -m eval.evaluate --k 4            (add --no-multi-query to compare)
"""
import argparse
import json

from dotenv import load_dotenv

from rag.llm import LLMClient
from rag.pipeline import RAGPipeline
from rag.store import HybridStore


def evaluate(pipeline: RAGPipeline, questions: list[dict], k: int, multi_query: bool) -> dict:
    hits, reciprocal_ranks = 0, 0.0
    for item in questions:
        results = pipeline.retrieve(item["question"], top_k=k, multi_query=multi_query)
        rank = next((i for i, c in enumerate(results, 1)
                     if c.source == item["source"] and c.page == item["page"]), None)
        if rank:
            hits += 1
            reciprocal_ranks += 1 / rank
    n = len(questions)
    return {"questions": n, f"hit_rate@{k}": round(hits / n, 3), "mrr": round(reciprocal_ranks / n, 3)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--no-multi-query", action="store_true")
    parser.add_argument("--questions", default="eval/questions.json")
    args = parser.parse_args()
    load_dotenv()
    pipe = RAGPipeline(LLMClient(), HybridStore.load("data/index"))
    with open(args.questions, encoding="utf-8") as f:
        print(evaluate(pipe, json.load(f), args.k, not args.no_multi_query))
