from datetime import datetime
from typing import Literal, Optional
from pydantic import BaseModel, Field


class QualityMetrics(BaseModel):
    laplacian_var: float
    sharpness_norm: float = Field(ge=0.0, le=1.0)
    shadow_clip_ratio: float = Field(ge=0.0, le=1.0)
    highlight_clip_ratio: float = Field(ge=0.0, le=1.0)
    rms_contrast: float = Field(ge=0.0, le=1.0)
    composite_score: float = Field(ge=0.0, le=100.0)
    is_blurry: bool
    is_overexposed: bool
    is_underexposed: bool


class ExifMetadata(BaseModel):
    taken_at: Optional[datetime] = None
    camera_model: Optional[str] = None
    focal_length_mm: Optional[float] = None
    aperture_f: Optional[float] = None
    iso: Optional[int] = None
    shutter_speed: Optional[str] = None
    width: int
    height: int


class PhotoRecord(BaseModel):
    id: str
    file_path: str
    file_name: str
    sha256: str
    thumbnail_url: str
    cull_status: Literal["unreviewed", "keep", "reject"] = "unreviewed"
    burst_id: Optional[str] = None
    is_burst_best: bool = False
    quality: QualityMetrics
    exif: ExifMetadata


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    top_k: int = Field(default=24, ge=1, le=200)
    min_quality: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    exclude_blurry: bool = False
    only_burst_best: bool = False
    cull_filter: Optional[Literal["unreviewed", "keep", "reject"]] = None
    quality_boost: float = Field(default=0.1, ge=0.0, le=0.35)


class SearchHit(BaseModel):
    photo: PhotoRecord
    similarity: float
    final_score: float
    match_explanation: str


class CullUpdate(BaseModel):
    cull_status: Literal["keep", "reject", "unreviewed"]


class BurstCluster(BaseModel):
    burst_id: str
    member_ids: list[str]
    best_pick_id: Optional[str] = None
    member_count: int
