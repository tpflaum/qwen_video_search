// Frame Finder — frontend logic
//
// Talks to the Flask backend in app.py:
//   GET /api/collections
//   GET /api/search?q=&collection=&top_k=
//   GET /api/video?path=<video_path>
//
// Each search result looks like:
//   {
//     id: "videos/clip_001.mp4::83.4",
//     video_path: "videos/clip_001.mp4",
//     timestamp: 83.4,          // seconds, used for seeking
//     timestamp_hms: "00:01:23", // for display
//     score: 0.812,             // higher = better match (1 - distance)
//   }

const els = {
  form: document.getElementById("search-form"),
  query: document.getElementById("query"),
  collection: document.getElementById("collection"),
  topk: document.getElementById("topk"),
  resultsList: document.getElementById("results-list"),
  resultsCount: document.getElementById("results-count"),
  video: document.getElementById("video"),
  videoPlaceholder: document.getElementById("video-placeholder"),
  nowPlaying: document.getElementById("now-playing"),
  timeline: document.getElementById("timeline"),
  timelineMarkers: document.getElementById("timeline-markers"),
  playhead: document.getElementById("playhead"),
  timeCurrent: document.getElementById("time-current"),
  timeDuration: document.getElementById("time-duration"),
};

let currentResults = [];
let currentVideo = null; // video_path currently loaded into <video>
let activeResultId = null;

// -------------------------------------------------------------------------
// Helpers
// -------------------------------------------------------------------------

function formatTime(seconds) {
  if (!isFinite(seconds) || seconds < 0) seconds = 0;
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function basename(path) {
  return path.split(/[\\/]/).pop();
}

function shortScore(score) {
  if (score === null || score === undefined) return "";
  return Number(score).toFixed(3);
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

// -------------------------------------------------------------------------
// Collections
// -------------------------------------------------------------------------

async function loadCollections() {
  try {
    const res = await fetch("/api/collections");
    const cols = await res.json();
    els.collection.innerHTML = "";
    if (!cols.length) {
      const opt = document.createElement("option");
      opt.textContent = "(no collections found)";
      opt.disabled = true;
      els.collection.appendChild(opt);
      return;
    }
    for (const c of cols) {
      const opt = document.createElement("option");
      opt.value = c.name;
      opt.textContent = `${c.name} (${c.count})`;
      els.collection.appendChild(opt);
    }
  } catch (err) {
    console.error("Failed to load collections", err);
  }
}

// -------------------------------------------------------------------------
// Search
// -------------------------------------------------------------------------

els.form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = els.query.value.trim();
  const collection = els.collection.value;
  const topK = els.topk.value;
  if (!query || !collection) return;

  els.resultsList.innerHTML = `<div class="empty-state"><p>Searching…</p></div>`;

  try {
    const params = new URLSearchParams({ q: query, collection, top_k: topK });
    const res = await fetch(`/api/search?${params}`);
    const data = await res.json();

    if (data.error) {
      els.resultsList.innerHTML = `<div class="empty-state"><p>Error: ${escapeHtml(data.error)}</p></div>`;
      els.resultsCount.textContent = "";
      return;
    }

    currentResults = data.results || [];
    renderResults();
  } catch (err) {
    els.resultsList.innerHTML = `<div class="empty-state"><p>Request failed: ${escapeHtml(String(err))}</p></div>`;
  }
});

// -------------------------------------------------------------------------
// Results list
// -------------------------------------------------------------------------

function renderResults() {
  els.resultsCount.textContent = currentResults.length
    ? `${currentResults.length} match${currentResults.length === 1 ? "" : "es"}`
    : "0 matches";

  if (!currentResults.length) {
    els.resultsList.innerHTML = `<div class="empty-state"><p>No matches found.</p></div>`;
    return;
  }

  els.resultsList.innerHTML = "";
  for (const hit of currentResults) {
    const card = document.createElement("div");
    card.className = "result-card";
    card.dataset.id = hit.id;
    if (hit.id === activeResultId) card.classList.add("active");

    card.innerHTML = `
      <div class="result-time">${escapeHtml(hit.timestamp_hms)}</div>
      <div class="result-body">
        <div class="result-text">${escapeHtml(basename(hit.video_path))}</div>
        <div class="result-meta">
          <span class="result-score">score ${shortScore(hit.score)}</span>
        </div>
      </div>
    `;

    card.addEventListener("click", () => jumpToHit(hit));
    els.resultsList.appendChild(card);
  }
}

// -------------------------------------------------------------------------
// Video loading + jump-to-timestamp
// -------------------------------------------------------------------------

function jumpToHit(hit) {
  activeResultId = hit.id;
  markActiveResult();

  const seekAndPlay = () => {
    els.video.currentTime = hit.timestamp;
    els.video.pause();
    updateNowPlaying(hit);
    renderTimelineMarkers();
  };

  if (currentVideo === hit.video_path) {
    // Same source already loaded — just seek.
    if (els.video.readyState >= 1) {
      seekAndPlay();
    } else {
      els.video.addEventListener("loadedmetadata", seekAndPlay, { once: true });
    }
    return;
  }

  // Different source — load it, then seek once metadata is ready.
  currentVideo = hit.video_path;
  els.video.src = `/api/video?path=${encodeURIComponent(hit.video_path)}`;
  els.video.classList.remove("hidden");
  els.videoPlaceholder.classList.add("hidden");
  els.video.addEventListener("loadedmetadata", seekAndPlay, { once: true });
  els.video.load();
}

function markActiveResult() {
  for (const card of els.resultsList.querySelectorAll(".result-card")) {
    card.classList.toggle("active", card.dataset.id === activeResultId);
  }
}

function updateNowPlaying(hit) {
  els.nowPlaying.innerHTML = `
    <span class="np-label">Now playing</span>
    ${escapeHtml(basename(hit.video_path))} — ${escapeHtml(hit.timestamp_hms)}
    <span class="result-score">score ${shortScore(hit.score)}</span>
  `;
}

// -------------------------------------------------------------------------
// Timeline: markers for the current video's results + playhead/scrubbing
// -------------------------------------------------------------------------

function renderTimelineMarkers() {
  els.timelineMarkers.innerHTML = "";
  const duration = els.video.duration;
  if (!isFinite(duration) || duration <= 0) return;

  // Only show markers for results that point at the video currently loaded.
  const relevant = currentResults.filter((h) => h.video_path === currentVideo);

  for (const hit of relevant) {
    const pct = Math.min(100, Math.max(0, (hit.timestamp / duration) * 100));
    const score = Math.max(0, Math.min(1, hit.score ?? 0));

    const marker = document.createElement("div");
    marker.className = "timeline-marker";
    if (hit.id === activeResultId) marker.classList.add("active");
    marker.style.left = `${pct}%`;
    marker.style.height = `${20 + score * 28}px`;
    marker.title = `${hit.timestamp_hms} — score ${shortScore(hit.score)}`;
    marker.addEventListener("click", (e) => {
      e.stopPropagation();
      jumpToHit(hit);
    });
    els.timelineMarkers.appendChild(marker);
  }
}

function updatePlayhead() {
  const duration = els.video.duration;
  if (!isFinite(duration) || duration <= 0) {
    els.playhead.style.left = "0%";
    return;
  }
  const pct = (els.video.currentTime / duration) * 100;
  els.playhead.style.left = `${pct}%`;
  els.timeCurrent.textContent = formatTime(els.video.currentTime);
  els.timeDuration.textContent = formatTime(duration);
}

els.video.addEventListener("timeupdate", updatePlayhead);
els.video.addEventListener("loadedmetadata", () => {
  updatePlayhead();
  renderTimelineMarkers();
});

// Click/scrub anywhere on the timeline to seek.
els.timeline.addEventListener("click", (e) => {
  const duration = els.video.duration;
  if (!isFinite(duration) || duration <= 0) return;
  const rect = els.timeline.getBoundingClientRect();
  const pct = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
  els.video.currentTime = pct * duration;
});

// -------------------------------------------------------------------------
// Init
// -------------------------------------------------------------------------

loadCollections();
