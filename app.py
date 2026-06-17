"""
app.py — backend for the semantic video search UI.

Wraps search() from search.py (Qwen3-VL-Embedding-8B + Chroma) and exposes:

    GET /                              -> the UI (static/index.html)
    GET /api/collections               -> list available Chroma collections
    GET /api/search?q=&collection=&top_k=
                                        -> run a search, return hits
    GET /api/video?path=<video_path>   -> stream a video file for playback

Usage:
    python app.py --chroma-path ./chroma_db --video-dir ./videos

Place this file next to search.py and model.py (same modules repl.py
imports), or adjust the imports below.
"""

from __future__ import annotations

import argparse
import os

import chromadb
from flask import Flask, jsonify, request, send_file

from model import get_embedder  # warm up on start, same as repl.py
from search import search


app = Flask(__name__, static_folder="static", static_url_path="")

# Overwritten by CLI args in __main__
CHROMA_PATH = "./../chroma_db"
VIDEO_DIR = "./media"


def resolve_video_path(path: str) -> str | None:
    """
    search() returns metadata["video_path"] exactly as it was stored at
    index time — which could be an absolute path, a path relative to
    wherever the indexing script ran, or just a filename. Try a few
    reasonable interpretations and serve whichever one exists.
    """
    candidates = [
        path,
        os.path.join(VIDEO_DIR, path),
        os.path.join(VIDEO_DIR, os.path.basename(path)),
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return os.path.abspath(c)
    return None


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/collections")
def api_collections():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    cols = [{"name": c.name, "count": c.count()} for c in client.list_collections()]
    return jsonify(cols)


@app.get("/api/search")
def api_search():
    query = request.args.get("q", "").strip()
    collection = request.args.get("collection", "").strip()
    top_k = int(request.args.get("top_k", 10))

    print(f"top_k={top_k}")

    if not query:
        return jsonify({"error": "missing query"}), 400
    if not collection:
        return jsonify({"error": "missing collection"}), 400

    try:
        hits = search(
            query=query,
            collection_name=collection,
            top_k=top_k,
            chroma_path=CHROMA_PATH,
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    results = [
        {
            "id": f"{h['video_path']}::{h['timestamp_sec']}",
            "video_path": h["video_path"],
            "timestamp": float(h["timestamp_sec"]),
            "timestamp_hms": h["timestamp_hms"],
            "score": h["score"],
        }
        for h in hits
    ]

    return jsonify({"query": query, "results": results})


@app.get("/api/video")
def api_video():
    path = request.args.get("path", "")
    resolved = resolve_video_path(path)
    if not resolved:
        return jsonify({"error": f"video not found: {path}"}), 404
    # conditional=True (Flask's default) enables HTTP range requests,
    # which the browser needs to seek/scrub within the video.
    return send_file(resolved, conditional=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Semantic video search UI server.")
    parser.add_argument("--chroma-path", default="./chroma_db")
    parser.add_argument("--video-dir", default="./videos")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    CHROMA_PATH = args.chroma_path
    VIDEO_DIR = args.video_dir

    print("Loading model …")
    get_embedder()
    print(f"Serving UI at http://127.0.0.1:{args.port}")
    app.run(port=args.port, debug=True)
