"""
index_video.py — extract frames and index them into Chroma using
Qwen3-VL-Embedding-8B for frame embeddings.

No captions needed — the embedding model handles vision directly.

Usage:
    python index_video.py --video my_video.mp4
    python index_video.py --video lecture.mp4 --fps 0.5 --collection lecture_v2
    python index_video.py --video movie.mp4 --scene-detect
"""

from __future__ import annotations
import argparse
import uuid
from pathlib import Path

import cv2
from PIL import Image
from tqdm import tqdm

import chromadb
from model import embed_frame


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------

def extract_frames_uniform(video_path: str, fps: float = 1.0) -> list[tuple[float, Image.Image]]:
    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    interval = max(1, int(video_fps / fps))
    frames, idx = [], 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % interval == 0:
            ts = idx / video_fps
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append((ts, img))
        idx += 1
    cap.release()
    return frames


def extract_frames_scene(video_path: str, threshold: float = 27.0) -> list[tuple[float, Image.Image]]:
    try:
        from scenedetect import detect, ContentDetector
    except ImportError:
        print("scenedetect not installed — falling back to 1 fps uniform sampling.")
        return extract_frames_uniform(video_path, fps=1.0)

    scene_list = detect(video_path, ContentDetector(threshold=threshold))
    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    for scene in scene_list:
        mid = (scene[0].get_frames() + scene[1].get_frames()) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ret, frame = cap.read()
        if ret:
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append((mid / video_fps, img))
    cap.release()
    return frames


# ---------------------------------------------------------------------------
# Chroma helpers
# ---------------------------------------------------------------------------

def get_or_create_collection(name: str, chroma_path: str) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=chroma_path)
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def _sec_to_hms(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# Main indexing loop
# ---------------------------------------------------------------------------

def index_video(
    video_path: str,
    collection_name: str,
    fps: float = 1.0,
    use_scene_detect: bool = False,
    chroma_path: str = "./../chroma_db",
    batch_size: int = 8,
) -> None:
    video_path = str(Path(video_path).resolve())
    print(f"Extracting frames from: {video_path}")

    frames = (
        extract_frames_scene(video_path)
        if use_scene_detect
        else extract_frames_uniform(video_path, fps=fps)
    )
    print(f"Extracted {len(frames)} frames. Embedding …")

    collection = get_or_create_collection(collection_name, chroma_path)
    ids, embeddings, metadatas, documents = [], [], [], []

    for ts, img in tqdm(frames, desc="Embedding"):
        vec = embed_frame(img)
        ids.append(str(uuid.uuid4()))
        embeddings.append(vec.tolist())
        documents.append("")   # no caption; frame speaks for itself
        metadatas.append({
            "video_path": video_path,
            "timestamp_sec": round(ts, 3),
            "timestamp_hms": _sec_to_hms(ts),
        })

        if len(ids) >= batch_size:
            collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
            ids, embeddings, metadatas, documents = [], [], [], []

    if ids:
        collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)

    print(f"\nDone — {collection.count()} frames in collection '{collection_name}'.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index a video into Chroma with Qwen3-VL-Embedding.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--scene-detect", action="store_true")
    parser.add_argument("--chroma-path", default="./chroma_db")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    index_video(
        video_path=args.video,
        collection_name=args.collection or Path(args.video).stem,
        fps=args.fps,
        use_scene_detect=args.scene_detect,
        chroma_path=args.chroma_path,
        batch_size=args.batch_size,
    )
