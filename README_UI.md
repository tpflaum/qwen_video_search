# Frame Finder — semantic video search UI

A Flask + vanilla JS prototype wired up to your `search.py` (Qwen3-VL-Embedding-8B
+ Chroma). It gives you:

- A search box + results list (timecode, source clip, score)
- A video player that jumps to the matching timestamp when you click a result
- A custom timeline below the player showing every search hit as a marker
  (taller = higher score), a live playhead, and click-to-scrub

## Files

```
video_search_ui/
├── app.py              # Flask backend — calls search() from search.py
└── static/
    ├── index.html
    ├── style.css
    └── app.js
```

## Setup

1. Copy `app.py` and the `static/` folder into your project, alongside your
   existing `search.py`, `model.py`, and `repl.py`.
2. Install Flask:
   ```
   pip install flask
   ```
3. Run it:
   ```
   python app.py --chroma-path ./chroma_db --video-dir ./videos --port 5000
   ```
   This calls `get_embedder()` on startup, exactly like `repl.py`, so the
   first request is fast.
4. Open `http://127.0.0.1:5000`. Pick a collection, type a query, hit Search.

## How it's wired up

`/api/search` calls your `search()` directly:

```python
search(query=query, collection_name=collection, top_k=top_k, chroma_path=CHROMA_PATH)
```

and passes each hit through to the frontend basically unchanged:

| Hit field       | Source                          | Used for                        |
|------------------|----------------------------------|----------------------------------|
| `timestamp_sec`  | `meta["timestamp_sec"]`          | seeking the `<video>` element    |
| `timestamp_hms`  | `meta["timestamp_hms"]`          | display in results + timeline    |
| `video_path`     | `meta["video_path"]`             | which clip to load                |
| `score`          | `round(1 - dist, 4)`             | results list, marker height       |

No field-name guessing needed — this matches `search.py` exactly.

## Video serving — `/api/video?path=...`

`video_path` is stored exactly as your indexer wrote it, which might be an
absolute path, a path relative to wherever indexing ran, or just a filename.
`resolve_video_path()` in `app.py` tries, in order:

1. `video_path` as-is (works if it's an absolute path that still exists)
2. `--video-dir / video_path` (works if `video_path` is relative)
3. `--video-dir / basename(video_path)` (works if `video_path` is some other
   machine's absolute path, but the file itself lives in `--video-dir`)

If none of those resolve, you'll get a 404 with the attempted path in the
response — useful for figuring out which case you're in.

This route uses `send_file(..., conditional=True)`, which enables HTTP range
requests — required for the browser to seek/scrub within the video.

**Note:** this serves whatever file `video_path` resolves to, with no access
restrictions — fine for local prototyping, but don't expose this server
publicly as-is.

## Seek accuracy

Browsers seek `<video>` to the nearest keyframe, not the exact frame. If
matches land a second or two off from where you expect, re-encode your
source videos with more frequent keyframes:

```
ffmpeg -i input.mp4 -g 15 -keyint_min 15 output.mp4
```

## Notes on the timeline

- Markers are shown only for results whose `video_path` matches the
  currently loaded video. Clicking a result for a different clip swaps the
  player's source and reloads the markers for that clip.
- Marker height scales with `score` (0–1, higher = better match per
  `1 - distance`), clamped to `[0, 1]`.
- Clicking anywhere on the timeline track scrubs to that point, independent
  of the markers.
