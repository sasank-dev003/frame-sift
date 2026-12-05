const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000"

export interface PhotoRecord {
  id: string
  file_path: string
  file_name: string
  sha256: string
  thumbnail_url: string
  cull_status: "unreviewed" | "keep" | "reject"
  burst_id: string | null
  is_burst_best: boolean
  quality: {
    laplacian_var: number
    sharpness_norm: number
    shadow_clip_ratio: number
    highlight_clip_ratio: number
    rms_contrast: number
    composite_score: number
    is_blurry: boolean
    is_overexposed: boolean
    is_underexposed: boolean
  }
  exif: {
    taken_at: string | null
    camera_model: string | null
    focal_length_mm: number | null
    aperture_f: number | null
    iso: number | null
    shutter_speed: string | null
    width: number
    height: number
  }
}

export interface SearchHit {
  photo: PhotoRecord
  similarity: number
  final_score: number
  match_explanation: string
}

export interface BurstCluster {
  burst_id: string
  member_ids: string[]
  best_pick_id: string | null
  member_count: number
}

async function json<T>(input: RequestInfo | URL, init?: RequestInit): Promise<T> {
  const res = await fetch(input, init)
  if (!res.ok) {
    const text = await res.text().catch(() => "")
    throw new Error(text || `Request failed: ${res.status}`)
  }
  return res.json()
}

export async function health() {
  return json<{ device: string; model: string; indexed_photos: number; cuda_available: boolean }>(
    `${API_BASE}/health`,
  )
}

export async function indexFolder(folderPath: string) {
  return json<{ total_found: number; new_indexed: number; skipped_unchanged: number; embedding_dim: number }>(
    `${API_BASE}/index`,
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ folder_path: folderPath }) },
  )
}

export async function searchPhotos(body: {
  query: string
  top_k?: number
  min_quality?: number
  exclude_blurry?: boolean
  only_burst_best?: boolean
  cull_filter?: "unreviewed" | "keep" | "reject" | null
  quality_boost?: number
}) {
  return json<{ hits: SearchHit[]; count: number }>(
    `${API_BASE}/search`,
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) },
  )
}

export async function similarPhotos(photoId: string, topK = 24) {
  return json<{ hits: SearchHit[]; count: number }>(
    `${API_BASE}/search/similar/${encodeURIComponent(photoId)}?top_k=${topK}`,
  )
}

export async function listBursts() {
  return json<{ bursts: BurstCluster[]; count: number }>(`${API_BASE}/bursts`)
}

export async function updateCull(photoId: string, status: "keep" | "reject" | "unreviewed") {
  return json<{ id: string; cull_status: string }>(
    `${API_BASE}/photos/${encodeURIComponent(photoId)}/cull`,
    { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ cull_status: status }) },
  )
}

export async function autoCull() {
  return json<{ kept: number; rejected: number; bursts: number }>(
    `${API_BASE}/bursts/auto-cull`,
    { method: "POST" },
  )
}

export async function exportKeepers(dest: string) {
  return json<{ exported: number; destination: string }>(
    `${API_BASE}/export`,
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ dest }) },
  )
}

export function thumbnailUrl(photoId: string) {
  return `${API_BASE}/thumbnails/${photoId}`
}

export function fullImageUrl(photoId: string) {
  return `${API_BASE}/photos/${encodeURIComponent(photoId)}/full`
}
