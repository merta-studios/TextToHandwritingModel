"""Export a compact, training-split-only real glyph library for hybrid inference.

No validation or test glyph is read into the library.  Style vectors are computed
from each training writer's own reference glyphs, and quality scores are computed
offline so the serving process remains NumPy-only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fontgen.hybrid import LIBRARY_STEM
from fontgen.infer import MODEL_DIR, load_model
from fontgen.rerank import load_reranker
from fontgen.strokes import CHARSET
from training.data import load


def _reference_samples(samples, writer: str):
    """Return same-writer references, preferring session 1 and a-j characters."""
    wanted = list("abcdefghij")
    by_char = {}
    for s in samples:
        if s.writer == writer and s.char in wanted and (s.char not in by_char or s.rep == 1):
            by_char[s.char] = s
    chars = [c for c in wanted if c in by_char]
    return [by_char[c].strokes for c in chars], chars


def _quality_scores(entries, char_cnn=None):
    """Return one requested-character log-probability per library entry."""
    quality = np.zeros(len(entries), dtype=np.float32)
    reranker = load_reranker()
    cnn = None
    if char_cnn:
        import torch
        from training import classifiers as C

        state = torch.load(char_cnn, map_location="cpu")
        cnn = C.ConvNet(len(C.ALNUM))
        cnn.load_state_dict(state.get("state", state))
        cnn.eval()
    for char in CHARSET:
        indices = [i for i, e in enumerate(entries) if e["char"] == char]
        if not indices:
            continue
        glyphs = [entries[i]["strokes"] for i in indices]
        if cnn is not None and char in C.ALNUM_INDEX:
            scores = C.predict_logp(cnn, glyphs)[:, C.ALNUM_INDEX[char]]
        elif reranker is not None:
            scores = reranker.logp(glyphs)[:, reranker.index[char]]
        else:
            scores = np.zeros(len(indices), dtype=np.float32)
        quality[indices] = scores
    return quality, ("train-only-char-cnn+reranker" if cnn is not None else "train-only-mlp-reranker")


def export_library(model_name: str = "wewrite", output_dir: str | Path = MODEL_DIR, char_cnn=None, samples=None):
    if samples is None:
        samples = load()
    train = [s for s in samples if s.split == "train"]
    if not train:
        raise ValueError("no training samples available")
    model = load_model(model_name)
    writers = sorted({s.writer for s in train})
    writer_index = {w: i for i, w in enumerate(writers)}
    char_index = {c: i for i, c in enumerate(CHARSET)}
    entries = []
    for order, s in enumerate(train):
        if s.char not in char_index:
            continue
        strokes = [np.asarray(path, dtype=np.float32).reshape(-1, 2) for path in s.strokes]
        if not strokes or not any(len(path) for path in strokes):
            continue
        entries.append({
            "char": s.char, "writer": s.writer, "rep": s.rep, "strokes": strokes,
            "order": order,
        })
    # Stable ordering makes repeated exports array-for-array reproducible.
    entries.sort(key=lambda e: (char_index[e["char"]], writer_index[e["writer"]], e["rep"], e["order"]))
    quality, quality_model = _quality_scores(entries, char_cnn=char_cnn)

    style_vectors = []
    reference_chars = []
    for writer in writers:
        glyphs, chars = _reference_samples(train, writer)
        style_vectors.append(model.encode_style(glyphs, chars))
        reference_chars.append("".join(chars))
    style_vectors = np.asarray(style_vectors, dtype=np.float32)

    points, glyph_point_offsets, stroke_point_offsets, glyph_stroke_offsets = [], [0], [0], [0]
    entry_char, entry_writer, entry_rep = [], [], []
    for i, entry in enumerate(entries):
        entry_char.append(char_index[entry["char"]])
        entry_writer.append(writer_index[entry["writer"]])
        entry_rep.append(entry["rep"])
        glyph_point_offsets.append(glyph_point_offsets[-1] + sum(len(s) for s in entry["strokes"]))
        glyph_stroke_offsets.append(glyph_stroke_offsets[-1] + len(entry["strokes"]))
        for stroke in entry["strokes"]:
            points.append(stroke)
            stroke_point_offsets.append(stroke_point_offsets[-1] + len(stroke))
    if not points:
        raise ValueError("no non-empty training glyphs")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / f"{LIBRARY_STEM}.npz",
        points=np.concatenate(points, axis=0).astype(np.float32),
        glyph_point_offsets=np.asarray(glyph_point_offsets, dtype=np.int32),
        stroke_point_offsets=np.asarray(stroke_point_offsets, dtype=np.int32),
        glyph_stroke_offsets=np.asarray(glyph_stroke_offsets, dtype=np.int32),
        entry_char=np.asarray(entry_char, dtype=np.int16),
        entry_writer=np.asarray(entry_writer, dtype=np.int16),
        entry_rep=np.asarray(entry_rep, dtype=np.int16),
        quality=quality.astype(np.float32),
        style_vectors=style_vectors,
    )
    metadata = {
        "format": "uji-train-glyph-library-v1",
        "split": "train",
        "source_dataset": "UJI Pen Characters v2 (CC BY 4.0)",
        "source_doi": "10.24432/C5FG8S",
        "model": model_name,
        "glyph_count": len(entries),
        "writer_count": len(writers),
        "writers": writers,
        "characters": list(CHARSET),
        "reference_chars": reference_chars,
        "quality_model": quality_model,
        "quality_weight": 0.5,
        "style_weight": 1.0,
        "note": "Only UJI training writers contribute glyphs or style vectors; user samples remain request-local.",
    }
    (output_dir / f"{LIBRARY_STEM}.json").write_text(json.dumps(metadata, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps({
        "library": str(output_dir / f"{LIBRARY_STEM}.npz"), "glyphs": len(entries),
        "writers": len(writers), "quality_model": quality_model,
        "validation_or_test_glyphs_included": False,
    }, indent=1))
    return metadata


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="wewrite")
    ap.add_argument("--output-dir", default=str(MODEL_DIR))
    ap.add_argument("--char-cnn", default=None, help="Optional train-only CNN checkpoint for alphanumeric quality scores")
    args = ap.parse_args(argv)
    export_library(args.model, args.output_dir, args.char_cnn)


if __name__ == "__main__":
    main()
