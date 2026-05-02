"""Test all three RAG pipelines on a single query.

Usage: PYTHONIOENCODING=utf-8 python tools/test_pipelines.py
"""

import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


QUERY = (
    "Составь смету на монтаж вентиляции в офисе 150 кв.м: "
    "воздуховоды, клапаны, вентиляторы"
)

RESULTS_FILE = _ROOT / "experiments" / "results" / "pipeline_test.json"


def main() -> None:
    print("Loading components...")
    from app.generation.llm_client import LLMClient
    from app.pipelines.crag import CRAGPipeline
    from app.pipelines.hyde_rag import HyDERAGPipeline
    from app.pipelines.naive_rag import NaiveRAGPipeline
    from app.processing.document_loader import load_corpus
    from app.retrieval.bm25_retriever import BM25Retriever
    from app.retrieval.embedder import Embedder
    from app.retrieval.reranker import Reranker
    from app.retrieval.vector_store import VectorStore

    embedder = Embedder()
    store = VectorStore(collection_name="documents")
    llm = LLMClient()
    print(f"ChromaDB: {store.count} documents")

    # BM25 for HyDE and CRAG
    docs = load_corpus()
    bm25 = BM25Retriever()
    bm25.index(docs)
    reranker = Reranker(llm_client=llm)

    print(f"\nQuery: {QUERY}\n")

    all_results = {}

    # ========== 1. NAIVE RAG ==========
    print("=" * 60)
    print("  1. NAIVE RAG")
    print("=" * 60)
    pipeline = NaiveRAGPipeline(
        embedder=embedder, vector_store=store, llm_client=llm,
    )
    try:
        t0 = time.time()
        result = pipeline.process(QUERY)
        elapsed = time.time() - t0
        _print_result("Naive RAG", result, elapsed)
        all_results["naive_rag"] = _to_dict(result, elapsed)
    except Exception as e:
        print(f"  ERROR: {e}")
        all_results["naive_rag"] = {"error": str(e)}

    # Wait between pipelines to avoid rate limit
    print("\n  Waiting 30s before next pipeline...\n")
    time.sleep(30)

    # ========== 2. HyDE Advanced RAG ==========
    print("=" * 60)
    print("  2. HyDE Advanced RAG")
    print("=" * 60)
    pipeline = HyDERAGPipeline(
        embedder=embedder, vector_store=store,
        bm25_retriever=bm25, reranker=reranker, llm_client=llm,
    )
    try:
        t0 = time.time()
        result = pipeline.process(QUERY)
        elapsed = time.time() - t0
        _print_result("HyDE RAG", result, elapsed)
        all_results["hyde_rag"] = _to_dict(result, elapsed)
    except Exception as e:
        print(f"  ERROR: {e}")
        all_results["hyde_rag"] = {"error": str(e)}

    # Wait between pipelines
    print("\n  Waiting 30s before next pipeline...\n")
    time.sleep(30)

    # ========== 3. CRAG ==========
    print("=" * 60)
    print("  3. CRAG (Corrective RAG)")
    print("=" * 60)
    pipeline = CRAGPipeline(
        embedder=embedder, vector_store=store,
        bm25_retriever=bm25, reranker=reranker, llm_client=llm,
    )
    try:
        t0 = time.time()
        result = pipeline.process(QUERY)
        elapsed = time.time() - t0
        _print_result("CRAG", result, elapsed)
        all_results["crag"] = _to_dict(result, elapsed)
    except Exception as e:
        print(f"  ERROR: {e}")
        all_results["crag"] = {"error": str(e)}

    # Save results
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(
            {"query": QUERY, "results": all_results},
            f, ensure_ascii=False, indent=2,
        )
    print(f"\nResults saved to {RESULTS_FILE}")


def _print_result(name: str, result, elapsed: float) -> None:
    m = result.metadata
    print(f"  Pipeline:    {name}")
    print(f"  Time:        {elapsed:.1f}s")
    print(f"  API calls:   {m.get('api_calls', 0)}")
    print(f"  Prompt tok:  {m.get('prompt_tokens', 0):,}")
    print(f"  Total tok:   {m.get('total_tokens', 0):,}")
    print(f"  Sources:     {len(result.sources)}")
    print()
    print("  ANSWER:")
    for line in result.answer[:2000].split("\n"):
        print(f"    {line}")
    if len(result.answer) > 2000:
        print("    ...(truncated)")
    print()
    print("  TOP SOURCES:")
    for i, s in enumerate(result.sources[:3], 1):
        print(f"    {i}. {s['doc_id']} (score={s['score']:.4f})")


def _to_dict(result, elapsed: float) -> dict:
    return {
        "answer": result.answer,
        "sources": result.sources,
        "metadata": result.metadata,
        "elapsed": round(elapsed, 2),
    }


if __name__ == "__main__":
    main()
