"""Train-only real-glyph library used by the quality-focused inference path.

The LSTM remains the source of style conditioning and the fallback for characters
not present in the library.  The library is exported from the UJI *training*
split only; validation and test writers never contribute glyphs or style vectors.
It is a compact NumPy artifact, so serving still needs no PyTorch or dataset.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "model"
LIBRARY_STEM = "glyph_library"


class GlyphLibrary:
    """Variable-length stroke glyphs stored in a compressed NumPy archive.

    Point and stroke offsets make the artifact compact without pickle/object
    arrays.  ``glyph(i)`` returns copies, so calibration cannot mutate the library.
    """

    def __init__(self, directory: str | Path = MODEL_DIR):
        directory = Path(directory)
        self.metadata = json.loads((directory / f"{LIBRARY_STEM}.json").read_text(encoding="utf8"))
        with np.load(directory / f"{LIBRARY_STEM}.npz") as f:
            self.points = f["points"].astype(np.float32)
            self.glyph_point_offsets = f["glyph_point_offsets"].astype(np.int64)
            self.stroke_point_offsets = f["stroke_point_offsets"].astype(np.int64)
            self.glyph_stroke_offsets = f["glyph_stroke_offsets"].astype(np.int64)
            self.entry_char = f["entry_char"].astype(np.int64)
            self.entry_writer = f["entry_writer"].astype(np.int64)
            self.entry_rep = f["entry_rep"].astype(np.int64)
            self.quality = f["quality"].astype(np.float32)
            self.style_vectors = f["style_vectors"].astype(np.float32)
        self.characters = list(self.metadata["characters"])
        self.writers = list(self.metadata["writers"])
        self.char_index = {c: i for i, c in enumerate(self.characters)}
        self.writer_index = {w: i for i, w in enumerate(self.writers)}
        self._by_char = {
            c: np.flatnonzero(self.entry_char == i).tolist() for c, i in self.char_index.items()
        }
        if self.metadata.get("format") != "uji-train-glyph-library-v1":
            raise ValueError("unsupported glyph library format")
        if self.metadata.get("split") != "train":
            raise ValueError("glyph library must contain training-split data only")
        n = len(self.entry_char)
        if not (len(self.quality) == len(self.entry_writer) == len(self.entry_rep) == n):
            raise ValueError("inconsistent glyph library arrays")
        if len(self.glyph_point_offsets) != n + 1 or len(self.glyph_stroke_offsets) != n + 1:
            raise ValueError("inconsistent glyph offsets")

    @property
    def glyph_count(self) -> int:
        return len(self.entry_char)

    def candidates(self, char: str) -> list[int]:
        return self._by_char.get(char, [])

    def glyph(self, index: int) -> list[np.ndarray]:
        s0, s1 = self.glyph_stroke_offsets[index : index + 2]
        starts = self.stroke_point_offsets[s0:s1]
        ends = self.stroke_point_offsets[s0 + 1 : s1 + 1]
        return [self.points[a:b].copy() for a, b in zip(starts, ends) if b > a]

    def writer_style(self, writer: int) -> np.ndarray:
        return self.style_vectors[writer]


@lru_cache(maxsize=1)
def load_library(directory: str | Path = MODEL_DIR) -> GlyphLibrary | None:
    directory = Path(directory)
    if not (directory / f"{LIBRARY_STEM}.npz").exists() or not (directory / f"{LIBRARY_STEM}.json").exists():
        return None
    return GlyphLibrary(directory)


class HybridSelector:
    """Select readable real glyphs while retaining the requested writer style.

    Each candidate is scored by its writer-style distance and the requested
    character's precomputed quality log-probability.  ``candidates`` controls
    how many of the best-scoring real glyphs may be sampled (at most four), which
    provides variation without replacing quality with random copying.
    """

    def __init__(self, library: GlyphLibrary, quality_weight: float = 0.5, style_weight: float = 1.0):
        self.library = library
        self.quality_weight = float(quality_weight)
        self.style_weight = float(style_weight)

    def select(self, chars, style, seed: int = 0, candidates: int = 1) -> list[list[np.ndarray] | None]:
        chars = list(chars)
        if not chars:
            return []
        style = np.asarray(style, dtype=np.float32)
        if style.shape != (self.library.style_vectors.shape[1],) or not np.isfinite(style).all():
            raise ValueError("style vector does not match the glyph library")
        distances = np.linalg.norm(self.library.style_vectors - style[None, :], axis=1)
        rng = np.random.default_rng(int(seed))
        out: list[list[np.ndarray] | None] = [None] * len(chars)
        for i, char in enumerate(chars):
            indices = self.library.candidates(char)
            if not indices:
                continue
            idx = np.asarray(indices, dtype=np.int64)
            # Lower is better: quality is a log-probability (normally negative).
            score = self.style_weight * distances[self.library.entry_writer[idx]]
            score = score + self.quality_weight * (-self.library.quality[idx])
            order = idx[np.argsort(score, kind="stable")]
            width = min(max(1, int(candidates)), 4, len(order))
            # A deterministic RNG stream varies repeated letters while keeping
            # the best candidates in play.
            pick = int(rng.integers(width)) if width > 1 else 0
            out[i] = self.library.glyph(int(order[pick]))
        return out


__all__ = ["GlyphLibrary", "HybridSelector", "load_library", "LIBRARY_STEM"]
