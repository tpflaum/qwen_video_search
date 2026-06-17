"""
model.py — Qwen3-VL-Embedding-8B loader for video semantic search.
"""

from __future__ import annotations
import numpy as np
from PIL import Image

from src.models.qwen3_vl_embedding import Qwen3VLEmbedder

EMBED_MODEL = "Qwen/Qwen3-VL-Embedding-8B"
QUERY_INSTRUCTION = "Retrieve video frames relevant to the user's query."

_embedder: Qwen3VLEmbedder | None = None


def get_embedder() -> Qwen3VLEmbedder:
    global _embedder
    if _embedder is None:
        print(f"Loading {EMBED_MODEL} …")
        _embedder = Qwen3VLEmbedder(model_name_or_path=EMBED_MODEL)
        print("Embedding model ready.")
    return _embedder


def _to_numpy(t) -> np.ndarray:
    if hasattr(t, "cpu"):
        return t.cpu().float().numpy()
    return np.array(t, dtype=np.float32)


def embed_frame(frame: Image.Image) -> np.ndarray:
    result = get_embedder().process([{"image": frame}])
    return _to_numpy(result[0])


def embed_text(query: str) -> np.ndarray:
    result = get_embedder().process([{
        "text": query,
        "instruction": QUERY_INSTRUCTION,
    }])
    return _to_numpy(result[0])