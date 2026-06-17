# Semantic Video Search — Qwen3-VL-Embedding + Chroma

Two-stage retrieval pipeline: ANN search with **Qwen3-VL-Embedding-8B**,
then re-ranking with **Qwen3-VL-Reranker-8B**.

---

## Setup

### 1. Clone the official Qwen3-VL-Embedding repo

```bash
git clone https://github.com/QwenLM/Qwen3-VL-Embedding.git
```

### 2. Install dependencies

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install transformers>=4.52.0 accelerate chromadb opencv-python scenedetect pillow tqdm
pip install flash-attn  # optional but speeds up inference
```

### 3. Set PYTHONPATH so model.py can import from the repo

```bash
export PYTHONPATH=/path/to/Qwen3-VL-Embedding:$PYTHONPATH
```

---

## Quickstart

### Index a video

```bash
# 1 frame/sec (default)
python index_video.py --video lecture.mp4

# Scene-change detection (smarter, fewer vectors)
python index_video.py --video movie.mp4 --scene-detect --collection movie_scenes
```

### Search

```bash
# With reranking (default — higher quality)
python search.py --query "person writing on a whiteboard" --collection lecture

# Raw ANN only (faster)
python search.py --query "person writing on a whiteboard" --collection lecture --no-rerank

# More candidates for reranker to refine
python search.py --query "crowd cheering" --collection lecture --rerank-candidates 30 --top-k 5
```

### Interactive REPL

```bash
python repl.py --collection lecture
```

---

## File layout

```
video_search/
├── model.py           Qwen3VLEmbedder + Qwen3VLReranker wrappers
├── index_video.py     Frame extraction + Chroma ingestion
├── search.py          Two-stage retrieve + rerank CLI
├── repl.py            Interactive search shell
├── requirements.txt
└── chroma_db/         Persistent Chroma store (auto-created)
```

---

## How it works

### Why no captions?
Qwen3-VL-Embedding-8B is a dedicated multimodal retrieval model — it embeds
images and text into the same semantic space natively. No caption step needed;
the model handles vision directly.

### Two-stage pipeline
1. **ANN recall** — embed the query, find top-N frames by cosine similarity in Chroma (fast).
2. **Rerank** — reload those N frames from disk, score each (query, frame) pair with
   Qwen3-VL-Reranker-8B, return top-K by rerank score (precise).

Default: recall 20 candidates, rerank, return top 5.

### VRAM budget (12 GB GPU)
The 8B embedding model needs ~16 GB — too large to run both models simultaneously.
Two options:
- **Use the 2B models** (`Qwen3-VL-Embedding-2B` / `Qwen3-VL-Reranker-2B`) — ~4 GB each,
  easily fit together.
- **Run sequentially** — load embedder for indexing, unload, load reranker for search.
  `model.py` does this automatically since `get_embedder()` and `get_reranker()` are
  called independently.
