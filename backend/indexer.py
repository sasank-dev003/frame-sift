import hashlib
import os
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from .db import Database
from .embedder import Embedder
from .quality import score_image
from .schemas import QualityMetrics, ExifMetadata


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_exif(image_path: str) -> ExifMetadata:
    try:
        img = Image.open(image_path)
        img = ImageOps.exif_transpose(img)
        exif = img.getexif()
        width, height = img.size

        taken_at = None
        if 36867 in exif:  # DateTimeOriginal
            from datetime import datetime
            try:
                taken_at = datetime.strptime(exif[36867], "%Y:%m:%d %H:%M:%S")
            except ValueError:
                taken_at = None

        camera_model = exif.get(272)  # Model
        focal_length = exif.get(37386)  # FocalLength (may be IFD pointer)
        # Simplified: store basic exif fields available directly
        return ExifMetadata(
            taken_at=taken_at,
            camera_model=str(camera_model) if camera_model else None,
            focal_length_mm=None,
            aperture_f=None,
            iso=None,
            shutter_speed=None,
            width=width,
            height=height,
        )
    except Exception:
        return ExifMetadata(taken_at=None, camera_model=None, width=0, height=0)


def generate_thumbnail(image_path: str, out_path: str, size: int = 512) -> None:
    img = Image.open(image_path)
    img = ImageOps.exif_transpose(img)
    img.thumbnail((size, size), Image.LANCZOS)
    img = img.convert("RGB")
    os.makedirs(os.path.dirname(out_path), exist_ok=True) if os.path.dirname(out_path) else None
    img.save(out_path, "WEBP", quality=80)


def scan_folder(folder_path: str) -> List[str]:
    files = []
    for root, _, filenames in os.walk(folder_path):
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext in SUPPORTED_EXTENSIONS:
                files.append(os.path.join(root, fn))
    return sorted(files)


class Indexer:
    def __init__(self, db: Database, embedder: Embedder, thumbnail_dir: str):
        self.db = db
        self.embedder = embedder
        self.thumbnail_dir = thumbnail_dir

    def index_folder(self, folder_path: str) -> dict:
        files = scan_folder(folder_path)
        new_paths = []
        skipped = 0

        for path in files:
            try:
                sha = sha256_file(path)
            except OSError:
                skipped += 1
                continue

            existing = self.db.photo_exists(sha)
            if existing:
                skipped += 1
                continue
            new_paths.append((path, sha))

        # Compute quality + exif + thumbnails for new files
        records = []
        for path, sha in new_paths:
            try:
                quality = score_image(path)
                exif = extract_exif(path)
                thumb_name = f"{sha}.webp"
                thumb_path = os.path.join(self.thumbnail_dir, thumb_name)
                generate_thumbnail(path, thumb_path)
                records.append((path, sha, quality, exif, thumb_path))
            except Exception:
                skipped += 1
                continue

        # Encode embeddings in batches
        image_paths = [r[0] for r in records]
        embeddings = self.embedder.encode_images(image_paths) if image_paths else np.zeros((0, self.embedder.embed_dim), dtype=np.float32)

        # Persist embeddings aligned with DB insertion order, next to the DB file
        data_dir = os.path.dirname(os.path.abspath(self.db.db_path))
        emb_path = os.path.join(data_dir, "embeddings.npy")
        if os.path.exists(emb_path):
            existing = np.load(emb_path).astype(np.float32)
            if embeddings.shape[0] > 0:
                if existing.shape[1] != embeddings.shape[1]:
                    existing = np.zeros((0, embeddings.shape[1]), dtype=np.float32)
                all_emb = np.vstack([existing, embeddings])
            else:
                all_emb = existing
        else:
            all_emb = embeddings
        os.makedirs(data_dir, exist_ok=True)
        np.save(emb_path, all_emb)

        # Insert into DB
        existing_count = self.db.count()
        for idx, (path, sha, quality, exif, thumb_path) in enumerate(records):
            photo_id = sha
            emb_idx = existing_count + idx
            try:
                emb = embeddings[idx] if idx < embeddings.shape[0] else np.zeros(self.embedder.embed_dim, dtype=np.float32)
            except IndexError:
                emb = np.zeros(self.embedder.embed_dim, dtype=np.float32)

            self.db.insert_photo(
                photo_id=photo_id,
                file_path=path,
                file_name=os.path.basename(path),
                sha256=sha,
                embedding_idx=emb_idx,
                quality=quality,
                exif=exif,
                is_blurry=quality.is_blurry,
                is_overexposed=quality.is_overexposed,
                is_underexposed=quality.is_underexposed,
            )

        return {
            "total_found": len(files),
            "new_indexed": len(records),
            "skipped_unchanged": skipped,
            "embedding_dim": self.embedder.embed_dim,
        }
