import os
import shutil
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .db import Database
from .embedder import Embedder
from .indexer import Indexer
from .retriever import Retriever
from .burst import cluster_bursts
from .schemas import (
    SearchRequest, SearchHit, CullUpdate, BurstCluster,
)

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(APP_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "framesift.db")
THUMBNAIL_DIR = os.path.join(DATA_DIR, "thumbnails")
EMBEDDINGS_PATH = os.path.join(DATA_DIR, "embeddings.npy")


class IndexRequest(BaseModel):
    folder_path: str


app = FastAPI(title="FrameSift", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state (initialized on startup)
db: Optional[Database] = None
embedder: Optional[Embedder] = None
indexer: Optional[Indexer] = None
retriever: Optional[Retriever] = None
embedding_matrix = None
id_to_idx = {}


def _ensure_state():
    global db, embedder, indexer, retriever
    if db is None:
        db = Database(DB_PATH)
    if embedder is None:
        embedder = Embedder()
    if indexer is None:
        indexer = Indexer(db, embedder, THUMBNAIL_DIR)
    if retriever is None:
        retriever = Retriever(db, embedder)


def _rebuild_embedding_matrix():
    global embedding_matrix, id_to_idx
    _ensure_state()
    photos = db.get_all_photos()
    if not photos:
        embedding_matrix = np.zeros((0, embedder.embed_dim), dtype=np.float32)
        id_to_idx = {}
        return
    dim = embedder.embed_dim
    if os.path.exists(EMBEDDINGS_PATH):
        matrix = np.load(EMBEDDINGS_PATH).astype(np.float32)
    else:
        matrix = np.zeros((len(photos), dim), dtype=np.float32)
    # Handle row-count mismatch gracefully
    if matrix.shape[0] != len(photos):
        matrix = np.zeros((len(photos), dim), dtype=np.float32)
    id_map = {}
    for i, p in enumerate(photos):
        id_map[p.id] = i
    embedding_matrix = matrix
    id_to_idx = id_map


@app.on_event("startup")
def _startup():
    _ensure_state()
    _rebuild_embedding_matrix()


@app.get("/health")
def health():
    _ensure_state()
    import torch
    return {
        "device": embedder.device,
        "model": f"{embedder.model_name}/{embedder.pretrained}",
        "indexed_photos": db.count(),
        "cuda_available": torch.cuda.is_available(),
    }


@app.post("/index")
def index_folder(req: IndexRequest = Body(...)):
    _ensure_state()
    if not os.path.isdir(req.folder_path):
        raise HTTPException(status_code=400, detail="Folder path does not exist")
    result = indexer.index_folder(req.folder_path)
    _rebuild_embedding_matrix()
    return result


@app.post("/search")
def search(req: SearchRequest):
    _ensure_state()
    hits = retriever.search(req, embedding_matrix, id_to_idx)
    return {"hits": hits, "count": len(hits)}


@app.get("/search/similar/{photo_id}")
def similar(photo_id: str, top_k: int = 24):
    _ensure_state()
    hits = retriever.similar(photo_id, top_k=top_k, embedding_matrix=embedding_matrix, id_to_idx=id_to_idx)
    return {"hits": hits, "count": len(hits)}


@app.get("/bursts")
def bursts():
    _ensure_state()
    clusters = cluster_bursts(db, embedding_matrix, id_to_idx)
    results = []
    for burst_id, member_ids, best_pick_id in clusters:
        members = [db.get_photo(pid) for pid in member_ids if db.get_photo(pid)]
        results.append(BurstCluster(
            burst_id=burst_id,
            member_ids=member_ids,
            best_pick_id=best_pick_id,
            member_count=len(member_ids),
        ))
    return {"bursts": results, "count": len(results)}


@app.patch("/photos/{photo_id}/cull")
def cull_photo(photo_id: str, update: CullUpdate):
    _ensure_state()
    photo = db.get_photo(photo_id)
    if photo is None:
        raise HTTPException(status_code=404, detail="Photo not found")
    ok = db.update_cull_status(photo_id, update.cull_status)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to update cull status")
    return {"id": photo_id, "cull_status": update.cull_status}


@app.post("/bursts/auto-cull")
def auto_cull():
    _ensure_state()
    clusters = cluster_bursts(db, embedding_matrix, id_to_idx)
    kept = 0
    rejected = 0
    for burst_id, member_ids, best_pick_id in clusters:
        for pid in member_ids:
            status = "keep" if pid == best_pick_id else "reject"
            db.update_cull_status(pid, status)
            if status == "keep":
                kept += 1
            else:
                rejected += 1
    return {"kept": kept, "rejected": rejected, "bursts": len(clusters)}


@app.post("/export")
def export_keepers(dest: str = Body(..., embed=True)):
    _ensure_state()
    if not os.path.isdir(dest):
        os.makedirs(dest, exist_ok=True)
    keepers = [p for p in db.get_all_photos() if p.cull_status == "keep"]
    copied = 0
    for p in keepers:
        src = p.file_path
        if not os.path.exists(src):
            continue
        dst = os.path.join(dest, os.path.basename(src))
        # Avoid overwriting
        base, ext = os.path.splitext(dst)
        i = 1
        while os.path.exists(dst):
            dst = f"{base}_{i}{ext}"
            i += 1
        shutil.copy2(src, dst)
        copied += 1
    return {"exported": copied, "destination": dest}


@app.get("/thumbnails/{photo_id}")
def thumbnail(photo_id: str):
    _ensure_state()
    photo = db.get_photo(photo_id)
    if photo is None:
        raise HTTPException(status_code=404, detail="Photo not found")
    thumb_path = os.path.join(THUMBNAIL_DIR, f"{photo.id}.webp")
    if not os.path.exists(thumb_path):
        # Generate on the fly
        from .indexer import generate_thumbnail
        generate_thumbnail(photo.file_path, thumb_path)
    return FileResponse(thumb_path, media_type="image/webp")


@app.get("/photos/{photo_id}/full")
def full_image(photo_id: str):
    _ensure_state()
    photo = db.get_photo(photo_id)
    if photo is None:
        raise HTTPException(status_code=404, detail="Photo not found")
    if not os.path.exists(photo.file_path):
        raise HTTPException(status_code=404, detail="Original file not found")
    return FileResponse(photo.file_path)
