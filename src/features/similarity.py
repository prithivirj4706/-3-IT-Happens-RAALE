"""
The similarity / recommendation engine — docs/02-trd.md §4.3. A sparse
TF-IDF matrix over the training split plus a cosine NearestNeighbors index,
not a dense N×N matrix (the reference repository's approach, rejected in
docs/00-end-to-end-workflow.md Decision D-4 for size reasons).
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


@dataclass
class Neighbour:
    row_id: str
    title: str
    similarity: float
    label: int
    genre: str = ""
    language: str = ""


class SimilarityIndex:
    """Built on the TRAIN split only. See docs/02-trd.md §4.4 for why."""

    def __init__(self, matrix: sparse.csr_matrix, row_ids: list[str], titles: list[str],
                 labels: np.ndarray, genres: list[str], languages: list[str]):
        self.matrix = normalize(matrix, norm="l2")
        self.row_ids = row_ids
        self.titles = titles
        self.labels = labels
        self.genres = genres
        self.languages = languages
        n_neighbors = min(50, self.matrix.shape[0]) or 1
        self.nn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine", algorithm="brute")
        if self.matrix.shape[0] > 0:
            self.nn.fit(self.matrix)

    def query(self, vector: sparse.csr_matrix, k: int, exclude_row_id: str | None = None) -> list[Neighbour]:
        if self.matrix.shape[0] == 0:
            return []
        vector = normalize(vector, norm="l2")
        n = min(k + (1 if exclude_row_id else 0), self.matrix.shape[0])
        distances, indices = self.nn.kneighbors(vector, n_neighbors=n)
        out = []
        for dist, idx in zip(distances[0], indices[0]):
            rid = self.row_ids[idx]
            if exclude_row_id is not None and rid == exclude_row_id:
                continue
            out.append(Neighbour(
                row_id=rid,
                title=self.titles[idx],
                similarity=float(1.0 - dist),
                label=int(self.labels[idx]),
                genre=self.genres[idx],
                language=self.languages[idx],
            ))
            if len(out) >= k:
                break
        return out

    def __len__(self) -> int:
        return self.matrix.shape[0]
