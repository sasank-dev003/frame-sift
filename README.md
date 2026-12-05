# FrameSift

**Local-first, GPU-accelerated semantic photo search & intelligent burst culler.**

After an event, travel shoot, or outdoor session, photographers return with hundreds or thousands of files named `IMG_4821.JPG`. FrameSift solves the two biggest post-shoot bottlenecks:

1. **Manual burst culling** — clicking through 5–10 nearly identical frames to find the single sharpest shot.
2. **Zero semantic searchability** — local file explorers filter only by filename or date, not by visual content, lighting, or composition.

FrameSift combines neural semantic retrieval (OpenCLIP) with fast, deterministic OpenCV computer vision, running entirely on your local machine with a 6GB VRAM budget. Original photos are never modified or deleted — culling is a state transition stored in SQLite.

---

## Table of Contents

- [Features](#features)
- [System Architecture](#system-architecture)
- [Repository Structure](#repository-structure)
- [Algorithms](#algorithms)
  - [Deterministic Quality Scoring](#deterministic-quality-scoring)
  - [Burst & Near-Duplicate Clustering](#burst--near-duplicate-clustering)
  - [Multimodal Semantic Indexing & Retrieval](#multimodal-semantic-indexing--retrieval)
- [Data Models & Database Schema](#data-models--database-schema)
- [REST API](#rest-api)
- [Evaluation Suite](#evaluation-suite)
- [Quickstart](#quickstart)
  - [Backend](#backend)
  - [Frontend](#frontend)
- [Configuration](#configuration)
- [Safety & Guardrails](#safety--guardrails)
- [Roadmap](#roadmap)
- [License](#license)

---

## Features

| Module | Capability | Implementation |
| :--- | :--- | :--- |
| **Semantic Search** | Natural-language text-to-image search (e.g. *"golden hour sunset silhouette, sharp focus"*) and visual "find similar" reverse-image search | OpenCLIP (`ViT-B-32` or `ViT-L-14`) L2-normalized embeddings + cosine similarity |
| **Deterministic Quality Scorer** | Quantifies sharpness, motion blur, overexposure, and underexposure | OpenCV Laplacian variance, Tenengrad gradient energy, luminance clipping ratios |
| **Burst & Duplicate Culler** | Groups rapid-fire shots and crowns the cleanest frame as "Best Pick" | Hybrid EXIF timestamp windowing + visual embedding similarity graph (Union-Find) |
| **EXIF & Metadata Filtering** | Filter searches by focal length, aperture, ISO, camera body, date, or sharpness | Pillow / exifread extraction indexed in SQLite |
| **Non-Destructive Workflow** | Mark frames as `keep`, `reject`, or `unreviewed`; export keepers or quarantine rejects | SQLite state store + safe file copy/move exporter |
| **Interactive Gallery UI** | Search bar, quality badges, burst strip view, and side-by-side 100% crop comparison | FastAPI REST backend + React/TypeScript frontend |
| **Evaluation Suite** | Automated benchmarks for retrieval accuracy, blur detection, burst clustering purity, and GPU throughput | `Recall@K`, `MRR`, precision/recall, Adjusted Rand Index |

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    Local Photo Folder (JPG / PNG / RAW)                     │
└──────────────────────────────┬──────────────────────────────────────────────┘
                               │ Incremental SHA-256 Scan
                               ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         INDEXING PIPELINE (Python)                          │
│  ┌──────────────────┐   ┌───────────────────────┐   ┌──────────────────┐   │
│  │ EXIF & Thumbnail │   │   CV Quality Analyzer │   │   OpenCLIP Encoder   │   │
│  │   (Pillow/WebP)  │   │   (OpenCV Sharpness   │   │  (PyTorch CUDA     │   │
│  │                  │   │    & Exposure Metrics)│   │   FP16 / CPU fb)     │   │
│  └────────┬─────────┘   └───────────┬───────────┘   └─────────┬────────┘   │
└───────────┼─────────────────────────┼─────────────────────────┼────────────┘
            │                         │                         │
            ▼                         ▼                         ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  SQLite Metadata & Cull State      │   Vector Store (embeddings.npy)        │
│  (photos, bursts, decisions)       │   (L2-normalized, cosine search)       │
└─────────────────────────────────────────────────────────────────────────────┘
                                         │
                                         ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      FastAPI Backend + Pydantic v2                          │
│              (/index, /search, /bursts, /cull, /export, /health)            │
└─────────────────────────────────────────────────────────────────────────────┘
                                         │
                                         ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                   React + TypeScript Gallery UI                             │
│      (Semantic Search, Quality Filter, Burst Stack, Side-by-Side Loupe)     │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Repository Structure

```
frame-sift/
├── backend/                 # FastAPI application
│   ├── __init__.py
│   ├── api.py               # FastAPI routes & static thumbnail serving
│   ├── schemas.py           # Pydantic v2 request/response & domain models
│   ├── db.py                # SQLite schema, migrations, thread-safe queries
│   ├── indexer.py           # Folder scanner, SHA-256 diffing, batch pipeline
│   ├── embedder.py          # OpenCLIP wrapper (CUDA FP16 + CPU fallback)
│   ├── quality.py           # OpenCV sharpness, exposure, contrast scorer
│   ├── burst.py             # EXIF + visual similarity Union-Find clustering
│   └── retriever.py         # Hybrid vector + SQL metadata search engine
├── frontend/                # Vite + React + TypeScript gallery & burst viewer
│   ├── index.html
│   ├── package.json
│   ├── tsconfig.json
│   ├── vite.config.ts
│   ├── src/
│   │   ├── main.tsx
│   │   ├── index.css
│   │   ├── App.tsx
│   │   ├── api/client.ts    # Typed API client
│   │   └── components/
│   │       ├── SearchBar.tsx
│   │       ├── PhotoGrid.tsx
│   │       ├── BurstCompareModal.tsx
│   │       └── QualityBadge.tsx
├── evals/                   # Automated evaluation harness
│   ├── eval_retrieval.py    # Recall@K, MRR, latency benchmarks
│   ├── eval_quality.py      # Blur/exposure stress test (Precision/Recall)
│   └── eval_bursts.py       # Clustering purity, ARI, best-pick agreement
├── scripts/
│   └── index_folder.py      # CLI runner for indexing & terminal search demos
├── data/                    # Ignored in Git (SQLite DB, .npy index, thumbnails/)
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Algorithms

### Deterministic Quality Scoring (`backend/quality.py`)

To avoid scaling distortions across different camera resolutions, each image is resized to a fixed working width (1024px on the long edge) and converted to grayscale before computing quality signals:

1. **Focus Sharpness (Laplacian Variance):** Measures high-frequency edge energy. Blurry or out-of-focus photos have low variance.
   - Full-frame Laplacian variance plus a tiled top-2 average so shallow-depth-of-field portraits with creamy bokeh aren't penalized as "blurry".
2. **Exposure Clipping Penalty:** Uses the 8-bit grayscale luminance histogram to compute shadow and highlight clipping ratios.
3. **Dynamic Contrast (RMS Contrast):** Standard deviation of normalized pixel intensities, scaled to detect flat/washed-out hazy frames.
4. **Composite Quality Score:**
   $$Q(I) = 100 \cdot \left(0.60\,\tilde{S} + 0.25\,(1 - P_{\text{clip}}) + 0.15\,\tilde{C}_{\text{rms}}\right)$$
   where $\tilde{S}$ is a soft-saturation transform of Laplacian variance so extreme noise doesn't dominate.

**Auto-flag thresholds:**
- `is_blurry` if Laplacian variance < 60.0
- `is_overexposed` if highlight clip ratio > 0.15
- `is_underexposed` if shadow clip ratio > 0.25

### Burst & Near-Duplicate Clustering (`backend/burst.py`)

Relying only on timestamps misses visually identical retakes taken 30 seconds apart, while relying only on embeddings can merge different photos of the same landmark taken days apart. FrameSift combines both signals:

1. Sort all indexed photos chronologically by EXIF `DateTimeOriginal` (falling back to file modified time).
2. Compare each photo against a sliding window of the next 20 photos.
3. Draw an undirected edge between photos $(i, j)$ if **either**:
   - **Tight Burst Rule:** $|\Delta t_{ij}| \le 5\text{ s}$ **and** $\cos(\mathbf{v}_i, \mathbf{v}_j) \ge 0.85$
   - **Near-Duplicate Rule:** $\cos(\mathbf{v}_i, \mathbf{v}_j) \ge 0.93$ (regardless of timestamp)
4. Extract connected components via **Disjoint-Set Union (Union-Find)**. Any component with size ≥ 2 forms a `BurstCluster`.
5. Inside each cluster, sort frames descending by composite quality score $Q(I)$ and tag the top frame as `is_burst_best = True`.

### Multimodal Semantic Indexing & Retrieval (`backend/embedder.py`, `backend/retriever.py`)

- **Model Selection:** `open_clip` with `ViT-B-32` (`laion2b_s34b_b79k`) for fast ingestion (~40–80 images/sec on an RTX-class 6GB GPU in `float16`), with an optional config flag for `ViT-L-14`.
- **Memory-Safe Batching:** Fixed batches (`batch_size=32`), `torch.inference_mode()`, `torch.autocast("cuda", dtype=torch.float16)`. Explicit `torch.cuda.empty_cache()` only on OOM retry with halved batch size.
- **Hybrid Search Scoring:**
  1. Apply SQLite metadata filters first (e.g., `exclude_blurry=True`, `only_burst_best=True`, `min_quality=50`, `cull_status != 'reject'`).
  2. Compute exact cosine similarity via vectorized matrix multiplication over surviving candidates.
  3. Apply a minimum similarity floor (0.18 for OpenCLIP ViT-B-32) so unrelated queries return an honest empty state.
  4. Optional **Quality-Aware Re-Ranking:**
     $$\text{Score}_i = (1 - \alpha)\,\text{sim}(\mathbf{q}, \mathbf{v}_i) + \alpha\,\frac{Q(I_i)}{100}, \quad \alpha \in [0, 0.25]$$

---

## Data Models & Database Schema

### SQLite Schema (`backend/db.py`)

```sql
CREATE TABLE IF NOT EXISTS photos (
    id TEXT PRIMARY KEY,
    file_path TEXT UNIQUE NOT NULL,
    file_name TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    embedding_idx INTEGER NOT NULL,
    taken_at TEXT,
    camera_model TEXT,
    focal_length_mm REAL,
    aperture_f REAL,
    iso INTEGER,
    shutter_speed TEXT,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    laplacian_var REAL NOT NULL,
    sharpness_norm REAL NOT NULL,
    shadow_clip_ratio REAL NOT NULL,
    highlight_clip_ratio REAL NOT NULL,
    rms_contrast REAL NOT NULL,
    composite_score REAL NOT NULL,
    is_blurry INTEGER NOT NULL,
    is_overexposed INTEGER NOT NULL,
    is_underexposed INTEGER NOT NULL,
    burst_id TEXT,
    is_burst_best INTEGER DEFAULT 0,
    cull_status TEXT DEFAULT 'unreviewed',
    indexed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_photos_burst ON photos(burst_id);
CREATE INDEX IF NOT EXISTS idx_photos_cull ON photos(cull_status);
CREATE INDEX IF NOT EXISTS idx_photos_quality ON photos(composite_score DESC);
CREATE INDEX IF NOT EXISTS idx_photos_sha256 ON photos(sha256);
```

Embeddings are persisted alongside the database as `data/embeddings.npy`, aligned with insertion order so `embedding_idx` maps rows to vector rows.

### Pydantic v2 Models (`backend/schemas.py`)

Key models: `PhotoRecord`, `QualityMetrics`, `ExifMetadata`, `SearchRequest`, `SearchHit`, `CullUpdate`, `BurstCluster`. All fields are validated with constraints (e.g., `composite_score` between 0–100, `top_k` between 1–200, `quality_boost` between 0–0.35).

---

## REST API

Base URL: `http://localhost:8000`

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | GPU/CPU device info, loaded CLIP model, total indexed photo count |
| `POST` | `/index` | Incremental folder indexing (`{"folder_path": "..."}`); skips unchanged SHA-256 files |
| `POST` | `/search` | Semantic text search with metadata, quality, and burst filters |
| `GET` | `/search/similar/{photo_id}` | Visual reverse-image search using the stored embedding |
| `GET` | `/bursts` | Lists all detected burst clusters with member photos and auto-selected best pick |
| `PATCH` | `/photos/{photo_id}/cull` | Updates `cull_status` (`keep`, `reject`, `unreviewed`) in SQLite |
| `POST` | `/bursts/auto-cull` | One-click: marks `is_burst_best` frames as `keep`, non-best duplicates as `reject` |
| `POST` | `/export` | Safely copies `keep` files into a destination directory |
| `GET` | `/thumbnails/{photo_id}` | Serves cached 512px WebP thumbnails |
| `GET` | `/photos/{photo_id}/full` | Streams original full-res file for 100% zoom inspection |

### Example: Semantic Search

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "golden hour sunset silhouette, sharp focus", "top_k": 24, "exclude_blurry": true}'
```

### Example: Update Cull Status

```bash
curl -X PATCH http://localhost:8000/photos/<photo_id>/cull \
  -H "Content-Type: application/json" \
  -d '{"cull_status": "keep"}'
```

---

## Evaluation Suite

Located in `evals/`. Separates FrameSift from a basic weekend script and gives hard metrics for the README.

### `evals/eval_retrieval.py` — Semantic Retrieval
Curates a local benchmark of 100–200 diverse photos and 20 natural-language test queries, plus 5 negative/absent queries.
- `Recall@5` & `Recall@10`
- Mean Reciprocal Rank (`MRR`)
- False-Positive Rate on absent queries (verifying the similarity threshold abstains cleanly)
- Mean Query Latency (target: `< 25 ms` on GPU, `< 60 ms` on CPU)

### `evals/eval_quality.py` — Deterministic Quality & Blur Stress Test
Takes verified sharp, well-exposed photos and programmatically synthesizes degraded variants (Gaussian blur, motion blur, exposure shifts).
- Blur Detection Precision / Recall / F1
- Ranking Accuracy: % of pairs where $Q(\text{original}) > Q(\text{degraded})$ (target: `> 95%`)
- Bokeh Safety Test: verifies shallow-DoF portraits are not misclassified as blurry (tiled vs. full-frame Laplacian ablation)

### `evals/eval_bursts.py` — Burst Clustering Evaluation
Labels 10 real multi-shot burst sequences mixed with unrelated singletons.
- Cluster Purity, Adjusted Rand Index (`ARI`), Top-1 Best-Pick Agreement vs. manual human selection

### System Throughput Benchmark
Logs indexing speed (`images/sec`), peak GPU VRAM (`torch.cuda.max_memory_allocated()`), and thumbnail cache disk footprint on 500 photos.

---

## Quickstart

### Backend

```powershell
# 1. Create project and virtual environment
mkdir frame-sift
cd frame-sift
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install PyTorch with CUDA support (adjust cu124 if needed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3. Install core ML, CV, and API dependencies
pip install -r requirements.txt

# 4. Copy environment template
copy .env.example .env

# 5. Index a folder of photos
python scripts/index_folder.py --folder "C:\Path\To\TestPhotos"

# 6. Start the API server
uvicorn backend.api:app --reload
```

### Frontend

```powershell
cd frontend
npm install
npm run dev
# Open http://localhost:5173
```

The frontend proxies `/api` to `http://localhost:8000` during development.

### Terminal Search Demo

After indexing, you can run queries directly from Python:

```python
from backend.db import Database
from backend.embedder import Embedder
from backend.retriever import Retriever

db = Database("data/framesift.db")
embedder = Embedder()
retriever = Retriever(db, embedder)

# Rebuild embedding matrix from persisted .npy
import numpy as np
matrix = np.load("data/embeddings.npy")
photos = db.get_all_photos()
id_to_idx = {p.id: i for i, p in enumerate(photos)}

from backend.schemas import SearchRequest
hits = retriever.search(
    SearchRequest(query="golden hour sunset silhouette", top_k=10, exclude_blurry=True),
    matrix, id_to_idx
)
for h in hits:
    print(f"{h.photo.file_name} — sim={h.similarity:.2f} — {h.match_explanation}")
```

---

## Configuration

Copy `.env.example` to `.env` and adjust as needed:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `FRAMESIFT_DB_PATH` | `data/framesift.db` | SQLite database path |
| `FRAMESIFT_THUMBNAIL_DIR` | `data/thumbnails` | Thumbnail cache directory |
| `FRAMESIFT_EMBEDDINGS_PATH` | `data/embeddings.npy` | Embedding matrix persistence path |
| `FRAMESIFT_CLIP_MODEL` | `ViT-B-32` | OpenCLIP vision model architecture |
| `FRAMESIFT_CLIP_PRETRAINED` | `laion2b_s34b_b79k` | OpenCLIP pretrained weights |
| `FRAMESIFT_DEVICE` | `cuda` | `cuda` or `cpu` |
| `FRAMESIFT_BATCH_SIZE` | `32` | Images per encoding batch |
| `API_HOST` | `0.0.0.0` | FastAPI bind host |
| `API_PORT` | `8000` | FastAPI bind port |

---

## Safety & Guardrails

- **Corrupt or unsupported files:** Wrapped in defensive `try/except`; skipped files are logged without aborting a 1,000+ photo indexing job.
- **EXIF orientation rotation:** `ImageOps.exif_transpose()` is always called before thumbnail generation and embedding computation so vertical phone/camera photos aren't indexed sideways.
- **Missing EXIF timestamps:** Many WhatsApp/exported images strip EXIF data. Falls back gracefully to visual-only near-duplicate clustering when `DateTimeOriginal` is `None`.
- **HEIC / RAW (stretch goal):** Support `.heic` via `pillow-heif` and camera RAW (`.NEF`, `.ARW`, `.CR3`) via `rawpy` (embedded JPEG previews for 10x faster indexing).
- **Zero destructive file ops:** `os.remove()` is never called on user photos. Culling only updates SQLite rows. Export copies keepers; rejects can be moved to a reversible `_framesift_quarantine/` subfolder.
- **Hardware-aware:** Designed for consumer GPUs with 6GB VRAM using FP16 inference and chunked batching. Falls back to CPU automatically if CUDA is unavailable.

---

## Roadmap

- **Phase 1 — Core CV & Indexing Engine:** Quality scorer, OpenCLIP embedder, SQLite schema, SHA-256 incremental indexer, WebP thumbnail cache.
- **Phase 2 — Burst Culling & Hybrid Search:** Union-Find clustering, auto best-pick, hybrid vector + SQL retrieval, quality-aware re-ranking, CLI indexer.
- **Phase 3 — FastAPI Backend & Evaluation Suite:** All REST endpoints, Pydantic v2 validation, CORS for local Vite dev, full eval harness with real benchmarks.
- **Phase 4 — React + TypeScript Gallery UI:** Search bar, quality badges, burst strips, side-by-side loupe with synchronized zoom, keyboard shortcuts (`K` = Keep, `X` = Reject, `←/→` = Navigate), one-click Export Keepers.

---

## License

MIT License. See `LICENSE` for details.

---

## Built With

- [OpenCLIP](https://github.com/mlfoundations/open_clip) — vision-language embeddings
- [PyTorch](https://pytorch.org/) — GPU inference with FP16
- [OpenCV](https://opencv.org/) — deterministic CV quality metrics
- [FastAPI](https://fastapi.tiangolo.com/) — REST backend
- [Pydantic v2](https://docs.pydantic.dev/) — data validation
- [SQLite](https://www.sqlite.org/) — local metadata & cull state store
- [React](https://react.dev/) + [TypeScript](https://www.typescriptlang.org/) — gallery frontend
- [Vite](https://vitejs.dev/) — frontend build tooling
- [lucide-react](https://lucide.dev/) — icons
