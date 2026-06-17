"""
search.py — query a Chroma collection using Qwen3-VL-Embedding-8B.

Usage:
    python search.py --query "person riding a bicycle" --collection my_video
    python search.py --query "explosion" --collection my_video --top-k 10
    python search.py --query "crowd cheering" --collection my_video --json
"""

from __future__ import annotations
import argparse
import json

import chromadb
from model import embed_text


def search(
    query: str,
    collection_name: str,
    top_k: int = 10,
    chroma_path: str = "./../chroma_db",
) -> list[dict]:
    client = chromadb.PersistentClient(path=chroma_path)
    collection = client.get_collection(name=collection_name)

    query_vec = embed_text(query).tolist()

    results = collection.query(
        query_embeddings=[query_vec],
        n_results=min(top_k, collection.count()),
        include=["metadatas", "distances"],
    )

    hits = []
    for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
        hits.append({
            "timestamp_hms": meta["timestamp_hms"],
            "timestamp_sec": meta["timestamp_sec"],
            "video_path": meta["video_path"],
            "score": round(1 - dist, 4),
        })

    return sorted(hits, key=lambda x: x["score"], reverse=True)


def print_results(query: str, hits: list[dict]) -> None:
    print(f'\nResults for: "{query}"\n{"─" * 60}')
    for i, h in enumerate(hits, 1):
        print(f"  {i}. [{h['timestamp_hms']}]  score={h['score']:.4f}\n"
              f"     {h['video_path']}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chroma-path", default="./chroma_db")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    hits = search(
        query=args.query,
        collection_name=args.collection,
        top_k=args.top_k,
        chroma_path=args.chroma_path,
    )

    if args.json:
        print(json.dumps(hits, indent=2))
    else:
        print_results(args.query, hits)