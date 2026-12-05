import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .db import Database


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def cluster_bursts(
    db: Database,
    embedding_matrix: np.ndarray,
    id_to_idx: Dict[str, int],
    time_window_sec: float = 5.0,
    sliding_window: int = 20,
    tight_cosine: float = 0.85,
    near_dup_cosine: float = 0.93,
) -> List[Tuple[str, List[str], Optional[str]]]:
    """Cluster photos into bursts using EXIF time + visual similarity.

    Returns list of (burst_id, member_ids, best_pick_id).
    """
    photos = db.get_all_photos()
    n = len(photos)
    if n < 2:
        return []

    # Sort chronologically by taken_at (fallback to file_name for stable ordering)
    indexed = []
    for p in photos:
        t = p.exif.taken_at.timestamp() if p.exif.taken_at else 0.0
        indexed.append((t, p.id))
    indexed.sort(key=lambda x: x[0])

    uf = UnionFind(n)
    # Build position map: photo_id -> position in sorted order
    pos_of = {pid: i for i, (_, pid) in enumerate(indexed)}

    # Compare each photo against next W photos
    for i in range(n):
        t_i, pid_i = indexed[i]
        emb_i = embedding_matrix[id_to_idx[pid_i]]
        for j in range(i + 1, min(i + 1 + sliding_window, n)):
            t_j, pid_j = indexed[j]
            emb_j = embedding_matrix[id_to_idx[pid_j]]
            sim = _cosine_sim(emb_i, emb_j)
            dt = abs(t_j - t_i)
            if (dt <= time_window_sec and sim >= tight_cosine) or sim >= near_dup_cosine:
                uf.union(i, j)

    # Extract components
    components: Dict[int, List[int]] = {}
    for i in range(n):
        root = uf.find(i)
        components.setdefault(root, []).append(i)

    results = []
    for root, members in components.items():
        if len(members) < 2:
            continue
        member_ids = [indexed[i][1] for i in members]
        # Best pick = highest composite score
        best_id = max(member_ids, key=lambda pid: db.get_photo(pid).quality.composite_score)
        burst_id = f"burst_{root}_{len(member_ids)}"
        results.append((burst_id, member_ids, best_id))

    return results
