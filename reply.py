"""
repl.py — interactive search shell for a video collection.

Usage:
    python repl.py --collection my_video

Commands inside the shell:
    <any text>          search with that query
    :top <n>            change number of results (default 5)
    :collection <name>  switch to a different collection
    :list               list all available collections
    :quit / :q          exit
"""

from __future__ import annotations
import argparse

import chromadb

from model import get_embedder  # warm up on start
from search import search, print_results


def list_collections(chroma_path: str) -> None:
    client = chromadb.PersistentClient(path=chroma_path)
    cols = client.list_collections()
    if not cols:
        print("  (no collections found)")
    for c in cols:
        print(f"  • {c.name}  ({c.count()} frames)")


def run_repl(
    collection_name: str,
    top_k: int = 5,
    chroma_path: str = "./../chroma_db",
) -> None:
    print("Loading model …")
    get_embedder()  # warm up so first query is fast
    print(f'Ready. Collection: "{collection_name}". Type :help for commands.\n')

    current_collection = collection_name
    current_top_k = top_k

    while True:
        try:
            raw = input("search> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not raw:
            continue

        if raw in (":quit", ":q", ":exit"):
            print("Bye!")
            break

        if raw == ":help":
            print(
                "  <query>               semantic search\n"
                "  :top <n>              set number of results\n"
                "  :collection <name>    switch collection\n"
                "  :list                 list all collections\n"
                "  :quit / :q            exit\n"
            )
            continue

        if raw == ":list":
            list_collections(chroma_path)
            continue

        if raw.startswith(":top "):
            try:
                current_top_k = int(raw.split()[1])
                print(f"  top_k set to {current_top_k}")
            except (IndexError, ValueError):
                print("  Usage: :top <number>")
            continue

        if raw.startswith(":collection "):
            current_collection = raw.split(" ", 1)[1].strip()
            print(f'  Switched to collection "{current_collection}"')
            continue

        if raw.startswith(":"):
            print(f"  Unknown command: {raw}")
            continue

        try:
            hits = search(
                query=raw,
                collection_name=current_collection,
                top_k=current_top_k,
                chroma_path=chroma_path,
            )
            print_results(raw, hits)
        except Exception as e:
            print(f"  Error: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive video search shell.")
    parser.add_argument("--collection", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chroma-path", default="./chroma_db")
    args = parser.parse_args()

    run_repl(
        collection_name=args.collection,
        top_k=args.top_k,
        chroma_path=args.chroma_path,
    )