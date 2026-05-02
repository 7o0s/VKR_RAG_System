"""Full indexing pipeline: corpus -> preprocess -> embed -> ChromaDB + BM25.

Usage:
    python app/processing/index_documents.py [--clear] [--batch-size 128]

Options:
    --clear         Clear existing collection before indexing.
    --batch-size N  Batch size for embedding + ChromaDB upsert (default 128).
"""

import argparse
import sys
import time
from pathlib import Path

# Project root on sys.path so `app.*` imports work
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.core.config import CHROMA_PERSIST_DIR, CORPUS_DIR
from app.core.logger import logger
from app.processing.document_loader import load_corpus
from app.processing.preprocessor import preprocess_documents
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.embedder import Embedder
from app.retrieval.vector_store import VectorStore

COLLECTION_NAME = "documents"


def _dir_size_mb(path: str) -> float:
    """Calculate total size of a directory in MB."""
    total = 0
    p = Path(path)
    if p.exists():
        for f in p.rglob("*"):
            if f.is_file():
                total += f.stat().st_size
    return total / (1024 * 1024)


def index_chromadb(
    docs: list,
    embedder: Embedder,
    store: VectorStore,
    batch_size: int = 128,
) -> float:
    """Embed documents and store in ChromaDB. Returns elapsed seconds."""
    total = len(docs)
    print(f"\n[ChromaDB] Indexing {total} documents (batch_size={batch_size})...")

    t0 = time.time()
    for i in range(0, total, batch_size):
        batch = docs[i : i + batch_size]
        texts = [d.text for d in batch]
        ids = [d.id for d in batch]
        metas = [d.metadata for d in batch]

        vectors = embedder.encode_documents(texts)
        store.add(
            ids=ids,
            documents=texts,
            embeddings=vectors.tolist(),
            metadatas=metas,
        )

        done = min(i + batch_size, total)
        pct = done / total * 100
        elapsed = time.time() - t0
        rate = done / elapsed if elapsed > 0 else 0
        eta = (total - done) / rate if rate > 0 else 0
        print(
            f"  [{done}/{total}] {pct:.1f}%  "
            f"elapsed={elapsed:.1f}s  rate={rate:.0f} docs/s  ETA={eta:.0f}s",
            end="\r",
        )

    elapsed = time.time() - t0
    print(f"\n[ChromaDB] Done: {store.count} documents indexed in {elapsed:.1f}s")
    return elapsed


def index_bm25(docs: list) -> tuple[BM25Retriever, float]:
    """Build BM25 index. Returns (retriever, elapsed_seconds)."""
    print(f"\n[BM25] Building index for {len(docs)} documents...")
    t0 = time.time()
    bm25 = BM25Retriever()
    bm25.index(docs)
    elapsed = time.time() - t0
    print(f"[BM25] Done: index built in {elapsed:.1f}s")
    return bm25, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Index corpus into ChromaDB + BM25")
    parser.add_argument(
        "--clear", action="store_true",
        help="Clear existing ChromaDB collection before indexing",
    )
    parser.add_argument(
        "--batch-size", type=int, default=128,
        help="Batch size for embedding (default: 128)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  Document Indexing Pipeline")
    print("=" * 60)

    # 1. Load corpus
    corpus_path = CORPUS_DIR / "corpus.json"
    print(f"\n[1/4] Loading corpus from {corpus_path}...")
    t_start = time.time()

    docs = load_corpus(corpus_path)
    print(f"  Loaded {len(docs)} documents")

    # 2. Preprocess
    print(f"\n[2/4] Preprocessing documents...")
    docs = preprocess_documents(docs)
    print(f"  Preprocessing complete")

    # 3. ChromaDB indexing
    print(f"\n[3/4] Embedding + ChromaDB indexing...")
    embedder = Embedder()
    store = VectorStore(collection_name=COLLECTION_NAME)

    if args.clear and store.count > 0:
        print(f"  Clearing existing collection ({store.count} documents)...")
        store.clear()
        print(f"  Collection cleared")

    if store.count > 0:
        print(f"  WARNING: Collection already has {store.count} documents.")
        print(f"  Use --clear to reindex from scratch.")
        print(f"  Skipping ChromaDB indexing.")
        chroma_time = 0.0
    else:
        chroma_time = index_chromadb(docs, embedder, store, args.batch_size)

    # 4. BM25 index (in-memory, just verification)
    print(f"\n[4/4] Building BM25 index...")
    bm25, bm25_time = index_bm25(docs)

    # Quick verification: run a test search
    test_query = "трубы стальные диаметр 50 мм"
    bm25_results = bm25.search(test_query, top_k=3)
    print(f"  BM25 test search '{test_query}': {len(bm25_results)} results")
    if bm25_results:
        print(f"    Top result: {bm25_results[0].doc_id} (score={bm25_results[0].score:.4f})")

    # Statistics
    total_time = time.time() - t_start
    db_size = _dir_size_mb(CHROMA_PERSIST_DIR)

    print("\n" + "=" * 60)
    print("  Indexing Summary")
    print("=" * 60)
    print(f"  Corpus:           {corpus_path}")
    print(f"  Documents:        {len(docs):,}")
    print(f"  Collection:       {COLLECTION_NAME}")
    print(f"  ChromaDB docs:    {store.count:,}")
    print(f"  ChromaDB time:    {chroma_time:.1f}s")
    print(f"  BM25 build time:  {bm25_time:.1f}s")
    print(f"  Total time:       {total_time:.1f}s")
    print(f"  DB size on disk:  {db_size:.1f} MB")
    print(f"  DB path:          {CHROMA_PERSIST_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
