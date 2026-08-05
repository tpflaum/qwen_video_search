"""
model.py — NVIDIA Llama-Nemotron-Embed-VL-1B-v2 loader for video semantic search.

Model: nvidia/llama-nemotron-embed-vl-1b-v2
  - 1.7B parameters (1B LM + 400M vision encoder)
  - 2048-dimensional embeddings
  - Fits easily on a 12 GB GPU (RTX 4070)

Exposes get_embedder() and _to_numpy() to keep the same interface
as the previous Qwen3-VL-Embedding model.py.

Requirements:
    pip install "transformers>=4.56.0"
"""

from __future__ import annotations
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

MODEL_ID = "nvidia/llama-nemotron-embed-vl-1b-v2"

_embedder = None


class _NemotronEmbedder:
    """
    Thin wrapper around LlamaNemotronVLModel that exposes a process() method
    matching the Qwen3VLEmbedder interface used by index_video.py and search.py.

    process() accepts a list of dicts with 'image' or 'text' keys and returns
    a list of embedding tensors, one per input.
    """

    def __init__(self, model):
        self.model = model

    def process(self, inputs: list[dict]) -> list[torch.Tensor]:
        """
        inputs: [{"image": PIL.Image}, ...] or [{"text": str, "instruction": str}, ...]
        returns: list of 1D float tensors, one per input
        """
        images = []
        texts  = []

        for item in inputs:
            if "image" in item:
                images.append(item["image"])
            elif "text" in item:
                texts.append(item["text"])

        with torch.inference_mode():
            if images:
                vecs = self.model.encode_documents(images=images)
            else:
                vecs = self.model.encode_queries(texts)

        # Return as a list of tensors (one per input)
        if isinstance(vecs, torch.Tensor):
            return [vecs[i] for i in range(vecs.shape[0])]
        return list(vecs)


def get_embedder() -> _NemotronEmbedder:
    global _embedder
    if _embedder is None:
        print(f"Loading {MODEL_ID} …")
        model = AutoModel.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
        ).eval()
        model.processor.p_max_length  = 2048
        model.processor.max_input_tiles = 6
        model.processor.use_thumbnail  = True
        _embedder = _NemotronEmbedder(model)
        print("Model ready.")
    return _embedder


def _to_numpy(t) -> np.ndarray:
    if hasattr(t, "cpu"):
        return t.cpu().float().numpy()
    return np.array(t, dtype=np.float32)


def embed_frame(frame: Image.Image) -> np.ndarray:
    result = get_embedder().process([{"image": frame}])
    return _to_numpy(result[0])


def embed_text(query: str) -> np.ndarray:
    result = get_embedder().process([{"text": query}])
    return _to_numpy(result[0])