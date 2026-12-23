from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


DEFAULT_DATASET = Path(__file__).parent / "evaluation" / "synthetic_benchmark.json"
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
CHUNK_SIZE = 1_000
CHUNK_OVERLAP = 200
K_VALUES = (1, 3, 5)


def _validate_dataset(dataset: dict) -> tuple[list[Document], list[dict]]:
    corpus = dataset.get("corpus")
    queries = dataset.get("queries")
    if not isinstance(corpus, list) or not corpus:
        raise ValueError("Dataset must contain a non-empty corpus.")
    if not isinstance(queries, list) or not queries:
        raise ValueError("Dataset must contain a non-empty query list.")

    identifiers = set()
    documents = []
    for item in corpus:
        identifier = item.get("id")
        text = item.get("text")
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise ValueError("Corpus IDs must be non-empty and unique.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Corpus item {identifier!r} has no text.")
        identifiers.add(identifier)
        documents.append(
            Document(page_content=text, metadata={"benchmark_id": identifier})
        )

    for item in queries:
        query = item.get("query")
        relevant_ids = item.get("relevant_ids")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Each benchmark query must contain query text.")
        if not isinstance(relevant_ids, list) or not relevant_ids:
            raise ValueError(f"Query {query!r} must have relevant IDs.")
        if not set(relevant_ids).issubset(identifiers):
            raise ValueError(f"Query {query!r} references an unknown corpus ID.")

    return documents, queries


def score_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> dict[str, float]:
    if k < 1:
        raise ValueError("k must be at least 1.")
    if not relevant_ids:
        raise ValueError("Each query must have at least one relevant ID.")

    retrieved = retrieved_ids[:k]
    relevant_ranks = [
        rank for rank, identifier in enumerate(retrieved, start=1)
        if identifier in relevant_ids
    ]
    hits = len(relevant_ranks)
    ideal_hits = min(k, len(relevant_ids))
    dcg = sum(1 / math.log2(rank + 1) for rank in relevant_ranks)
    ideal_dcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))

    return {
        "precision": hits / k,
        "recall": hits / len(relevant_ids),
        "mrr": 1 / relevant_ranks[0] if relevant_ranks else 0.0,
        "ndcg": dcg / ideal_dcg if ideal_dcg else 0.0,
        "hit_rate": float(hits > 0),
    }


def evaluate(dataset: dict, embeddings, k_values=K_VALUES) -> dict:
    documents, queries = _validate_dataset(dataset)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    max_k = min(max(k_values), len(chunks))

    metric_names = ("precision", "recall", "mrr", "ndcg", "hit_rate")
    totals = {
        k: {name: 0.0 for name in metric_names}
        for k in k_values
        if k <= max_k
    }
    for item in queries:
        retrieved = vectorstore.similarity_search(item["query"], k=max_k)
        retrieved_ids = [document.metadata["benchmark_id"] for document in retrieved]
        relevant_ids = set(item["relevant_ids"])
        for k, metrics in totals.items():
            scores = score_at_k(retrieved_ids, relevant_ids, k)
            for metric, score in scores.items():
                metrics[metric] += score

    query_count = len(queries)
    return {
        "dataset": dataset.get("name", "unnamed"),
        "corpus_documents": len(documents),
        "queries": query_count,
        "results": {
            k: {metric: value / query_count for metric, value in scores.items()}
            for k, scores in totals.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate FAISS/BGE retrieval on a labeled, offline benchmark."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to a JSON dataset containing corpus documents and labeled queries.",
    )
    args = parser.parse_args()

    with args.dataset.open("r", encoding="utf-8") as dataset_file:
        dataset = json.load(dataset_file)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu", "local_files_only": True},
        encode_kwargs={"normalize_embeddings": True},
    )
    results = evaluate(dataset, embeddings)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
