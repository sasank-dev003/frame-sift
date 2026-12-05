import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .schemas import PhotoRecord, QualityMetrics, ExifMetadata


DB_SCHEMA = """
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
"""

INSERT_PHOTO_SQL = """
INSERT OR REPLACE INTO photos (
    id, file_path, file_name, sha256, embedding_idx,
    taken_at, camera_model, focal_length_mm, aperture_f, iso, shutter_speed,
    width, height,
    laplacian_var, sharpness_norm, shadow_clip_ratio, highlight_clip_ratio, rms_contrast,
    composite_score, is_blurry, is_overexposed, is_underexposed,
    burst_id, is_burst_best, cull_status, indexed_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

SELECT_PHOTO_BY_ID = "SELECT * FROM photos WHERE id = ?"
SELECT_PHOTO_BY_PATH = "SELECT * FROM photos WHERE file_path = ?"
SELECT_ALL_PHOTOS = "SELECT * FROM photos ORDER BY embedding_idx"
SELECT_PHOTOS_WITH_FILTERS = """
SELECT * FROM photos
WHERE (:min_quality IS NULL OR composite_score >= :min_quality)
  AND (:exclude_blurry = 0 OR is_blurry = 0)
  AND (:only_burst_best = 0 OR is_burst_best = 1)
  AND (:cull_filter IS NULL OR cull_status = :cull_filter)
ORDER BY composite_score DESC
"""
UPDATE_CULL_STATUS = "UPDATE photos SET cull_status = ? WHERE id = ?"
UPDATE_BURST_ASSIGNMENT = "UPDATE photos SET burst_id = ?, is_burst_best = ? WHERE id = ?"
SELECT_BURST_MEMBERS = "SELECT * FROM photos WHERE burst_id = ? ORDER BY composite_score DESC"
SELECT_ALL_BURST_IDS = "SELECT DISTINCT burst_id FROM photos WHERE burst_id IS NOT NULL"
COUNT_PHOTOS = "SELECT COUNT(*) FROM photos"


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return dict(row)


def _to_photo_record(row: Dict[str, Any]) -> PhotoRecord:
    taken_at = None
    if row.get("taken_at"):
        try:
            taken_at = datetime.fromisoformat(row["taken_at"])
        except ValueError:
            taken_at = None

    quality = QualityMetrics(
        laplacian_var=float(row["laplacian_var"]),
        sharpness_norm=float(row["sharpness_norm"]),
        shadow_clip_ratio=float(row["shadow_clip_ratio"]),
        highlight_clip_ratio=float(row["highlight_clip_ratio"]),
        rms_contrast=float(row["rms_contrast"]),
        composite_score=float(row["composite_score"]),
        is_blurry=bool(row["is_blurry"]),
        is_overexposed=bool(row["is_overexposed"]),
        is_underexposed=bool(row["is_underexposed"]),
    )

    exif = ExifMetadata(
        taken_at=taken_at,
        camera_model=row.get("camera_model"),
        focal_length_mm=row.get("focal_length_mm"),
        aperture_f=row.get("aperture_f"),
        iso=row.get("iso"),
        shutter_speed=row.get("shutter_speed"),
        width=int(row["width"]),
        height=int(row["height"]),
    )

    return PhotoRecord(
        id=row["id"],
        file_path=row["file_path"],
        file_name=row["file_name"],
        sha256=row["sha256"],
        thumbnail_url=f"/thumbnails/{row['id']}",
        cull_status=row["cull_status"],
        burst_id=row.get("burst_id"),
        is_burst_best=bool(row["is_burst_best"]),
        quality=quality,
        exif=exif,
    )


class Database:
    """Thread-safe SQLite wrapper for FrameSift photo metadata and cull state."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True) if os.path.dirname(db_path) else None
        self._local = threading.local()
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            self._local.conn = conn
        return conn

    def _init_db(self) -> None:
        conn = self._get_conn()
        conn.executescript(DB_SCHEMA)
        conn.commit()

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def photo_exists(self, sha256: str) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        cur = conn.execute("SELECT * FROM photos WHERE sha256 = ?", (sha256,))
        row = cur.fetchone()
        return _row_to_dict(row) if row else None

    def photo_by_path(self, file_path: str) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        cur = conn.execute("SELECT * FROM photos WHERE file_path = ?", (file_path,))
        row = cur.fetchone()
        return _row_to_dict(row) if row else None

    def insert_photo(
        self,
        photo_id: str,
        file_path: str,
        file_name: str,
        sha256: str,
        embedding_idx: int,
        quality: QualityMetrics,
        exif: ExifMetadata,
        is_blurry: bool,
        is_overexposed: bool,
        is_underexposed: bool,
    ) -> None:
        conn = self._get_conn()
        conn.execute(
            INSERT_PHOTO_SQL,
            (
                photo_id,
                file_path,
                file_name,
                sha256,
                embedding_idx,
                exif.taken_at.isoformat() if exif.taken_at else None,
                exif.camera_model,
                exif.focal_length_mm,
                exif.aperture_f,
                exif.iso,
                exif.shutter_speed,
                exif.width,
                exif.height,
                quality.laplacian_var,
                quality.sharpness_norm,
                quality.shadow_clip_ratio,
                quality.highlight_clip_ratio,
                quality.rms_contrast,
                quality.composite_score,
                int(is_blurry),
                int(is_overexposed),
                int(is_underexposed),
                None,
                0,
                "unreviewed",
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()

    def get_photo(self, photo_id: str) -> Optional[PhotoRecord]:
        conn = self._get_conn()
        cur = conn.execute(SELECT_PHOTO_BY_ID, (photo_id,))
        row = cur.fetchone()
        return _to_photo_record(dict(row)) if row else None

    def get_all_photos(self) -> List[PhotoRecord]:
        conn = self._get_conn()
        cur = conn.execute(SELECT_ALL_PHOTOS)
        return [_to_photo_record(dict(r)) for r in cur.fetchall()]

    def search_photos(
        self,
        min_quality: Optional[float] = None,
        exclude_blurry: bool = False,
        only_burst_best: bool = False,
        cull_filter: Optional[str] = None,
    ) -> List[PhotoRecord]:
        conn = self._get_conn()
        cur = conn.execute(
            SELECT_PHOTOS_WITH_FILTERS,
            {
                "min_quality": min_quality,
                "exclude_blurry": int(exclude_blurry),
                "only_burst_best": int(only_burst_best),
                "cull_filter": cull_filter,
            },
        )
        return [_to_photo_record(dict(r)) for r in cur.fetchall()]

    def update_cull_status(self, photo_id: str, cull_status: str) -> bool:
        conn = self._get_conn()
        cur = conn.execute(UPDATE_CULL_STATUS, (cull_status, photo_id))
        conn.commit()
        return cur.rowcount > 0

    def assign_burst(self, photo_id: str, burst_id: str, is_best: bool) -> None:
        conn = self._get_conn()
        conn.execute(UPDATE_BURST_ASSIGNMENT, (burst_id, int(is_best), photo_id))
        conn.commit()

    def get_burst_members(self, burst_id: str) -> List[PhotoRecord]:
        conn = self._get_conn()
        cur = conn.execute(SELECT_BURST_MEMBERS, (burst_id,))
        return [_to_photo_record(dict(r)) for r in cur.fetchall()]

    def get_all_burst_ids(self) -> List[str]:
        conn = self._get_conn()
        cur = conn.execute(SELECT_ALL_BURST_IDS)
        return [r[0] for r in cur.fetchall()]

    def count(self) -> int:
        conn = self._get_conn()
        cur = conn.execute(COUNT_PHOTOS)
        return cur.fetchone()[0]
