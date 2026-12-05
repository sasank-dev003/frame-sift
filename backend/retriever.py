from typing import List, Optional, Tuple

import numpy as np

from .db import Database
from .embedder import Embedder
from .schemas import PhotoRecord, SearchHit, SearchRequest


def _explanation(similarity: float, quality, is_burst_best: bool, burst_size: int) -> str:
    parts = [f"High visual match ({similarity:.2f})"]
    parts.append(f"Sharp ({int(quality.composite_score)}/100)")
    if is_burst_best and burst_size and burst_size > 1:
        parts.append(f"Best in {burst_size}-shot burst")
    return " • ".join(parts)


class Retriever:
    def __init__(self, db: Database, embedder: Embedder):
        self.db = db
        self.embedder = embedder

    def _load_embedding_matrix(self) -> Tuple[np.ndarray, dict]:
        photos = self.db.get_all_photos()
        n = len(photos)
        if n == 0:
            return np.zeros((0, self.embedder.embed_dim), dtype=np.float32), {}
        dim = self.embedder.embed_dim
        matrix = np.zeros((n, dim), dtype=np.float32)
        id_to_idx = {}
        for i, p in enumerate(photos):
            matrix[i] = 0.0  # embeddings stored separately; we recompute below if needed
            id_to_idx[p.id] = i
        return matrix, id_to_idx

    def search(self, request: SearchRequest, embedding_matrix: np.ndarray, id_to_idx: dict) -> List[SearchHit]:
        photos = self.db.get_all_photos()
        if not photos:
            return []

        # Apply SQL-side filters first
        filtered = self.db.search_photos(
            min_quality=request.min_quality,
            exclude_blurry=request.exclude_blurry,
            only_burst_best=request.only_burst_best,
            cull_filter=request.cull_filter,
        )
        if not filtered:
            return []

        filtered_ids = [p.id for p in filtered]
        photo_by_id = {p.id: p for p in filtered}

        # Build sub-matrix for filtered photos
        indices = [id_to_idx[pid] for pid in filtered_ids if pid in id_to_idx]
        if not indices:
            return []
        sub = embedding_matrix[indices]  # (k, dim)

        # Encode query
        q = self.embedder.encode_text(request.query)  # (dim,)

        # Cosine similarity (embeddings are L2-normalized)
        sims = sub @ q  # (k,)

        # Apply minimum similarity floor
        floor = 0.18
        mask = sims >= floor
        if not mask.any():
            return []

        kept_indices = [i for i, m in enumerate(mask) if m]
        kept_sims = sims[kept_indices]

        # Quality-aware re-ranking
        alpha = request.quality_boost
        final_scores = []
        for i, sim in zip(kept_indices, kept_sims):
            pid = filtered_ids[i]
            qscore = photo_by_id[pid].quality.composite_score / 100.0
            final_scores.append((1.0 - alpha) * float(sim) + alpha * qscore)

        # Sort by final score desc
        order = np.argsort(-np.array(final_scores))
        top_k = min(request.top_k, len(order))

        hits = []
        for rank in order[:top_k]:
            i = kept_indices[rank]
            pid = filtered_ids[i]
            photo = photo_by_id[pid]
            sim = float(sims[i])
            final = float(final_scores[rank])

            # Burst info for explanation
            burst_size = 0
            if photo.burst_id:
                members = self.db.get_burst_members(photo.burst_id)
                burst_size = len(members)

            hits.append(SearchHit(
                photo=photo,
                similarity=sim,
                final_score=final,
                match_explanation=_explanation(sim, photo.quality, photo.is_burst_best, burst_size),
            ))
        return hits

    def similar(self, photo_id: str, top_k: int = 24, embedding_matrix: np.ndarray = None, id_to_idx: dict = None) -> List[SearchHit]:
        source = self.db.get_photo(photo_id)
        if source is None:
            return []
        if embedding_matrix is None or id_to_idx is None:
            embedding_matrix, id_to_idx = self._load_embedding_matrix()
        idx = id_to_idx.get(photo_id)
        if idx is None:
            return []
        query_emb = embedding_matrix[idx]

        photos = self.db.get_all_photos()
        if not photos:
            return []

        sims = embedding_matrix @ query_emb
        # Exclude self
        sims[idx] = -1.0
        top = np.argsort(-sims)[:top_k]

        hits = []
        for i in top:
            if sims[i] < 0.18:
                continue
            photo = photos[i]
            hits.append(SearchHit(
                photo=photo,
                similarity=float(sims[i]),
                final_score=float(sims[i]),
                match_explanation=f"Visually similar ({float(sims[i]):.2f})",
            ))
        return hits
