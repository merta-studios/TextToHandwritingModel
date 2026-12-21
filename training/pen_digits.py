"""Load the openly licensed Pendigits online-stroke data used for fine-tuning.

The local processed files use the Penstroke NPZ layout and contain Pendigits
samples normalized to 700 font units per writer.  Pendigits is distributed by
UCI under CC BY 4.0 (Alpaydin and Alimoglu, 1998;
https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits).
The samples are converted back to the millimetre box used by this repository.
The source's writer split is retained, but a writer can never occur in more
than one split, including across the UJI and Pendigits sources.

This module deliberately reads only Pendigits.  The Penstroke NPZ also contains
a differently-split copy of UJI; mixing that copy with :mod:`training.data`'s
UJI split would leak validation/test writers.  UJI remains owned by
``training.data`` and Pendigits is the additional, disjoint source.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from fontgen.strokes import BASELINE_Y, ORIGIN, CHAR_INDEX, clip_glyph, resample_glyph

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "penstroke"
NPZ_FILE = DATA_DIR / "dataset.npz"
META_FILE = DATA_DIR / "meta.json"
EXCLUDED_FILE = DATA_DIR / "excluded.json"
SOURCE = "pendigits-orig"


def _median(values, default):
    return float(np.median(values)) if len(values) else float(default)


def _reference_geometry(reference_samples):
    """Target digit size/baseline measured from the repository's UJI train pool."""
    digits = [
        s for s in reference_samples
        if s.split == "train" and len(s.char) == 1 and s.char.isdigit()
    ]
    if not digits:
        return 5.5, BASELINE_Y
    heights, bottoms = [], []
    for sample in digits:
        points = np.concatenate(sample.strokes)
        heights.append(float(np.ptp(points[:, 1])))
        bottoms.append(float(points[:, 1].max()))
    return _median(heights, 5.5), _median(bottoms, BASELINE_Y)


def _writer_geometry(meta, points, stroke_ids, indices):
    """Estimate normalized baseline, cap height and horizontal centre per writer."""
    by_writer = defaultdict(list)
    for i in indices:
        by_writer[meta[i]["writer"]].append(i)
    geometry = {}
    for writer, rows in by_writer.items():
        digit_rows = [i for i in rows if len(meta[i]["char"]) == 1 and meta[i]["char"].isdigit()]
        if not digit_rows:
            digit_rows = rows
        baselines, caps, centres = [], [], []
        for i in digit_rows:
            n = int(meta[i]["n_points"])
            p = points[i, :n]
            if len(p) < 2 or not np.isfinite(p).all():
                continue
            baselines.append(float(p[:, 1].max()))
            caps.append(float(np.ptp(p[:, 1])))
            centres.append(float((p[:, 0].min() + p[:, 0].max()) / 2))
        # All samples contribute to the horizontal centre, not just digits.
        all_centres = []
        for i in rows:
            n = int(meta[i]["n_points"])
            p = points[i, :n]
            if len(p) and np.isfinite(p).all():
                all_centres.append(float((p[:, 0].min() + p[:, 0].max()) / 2))
        geometry[writer] = {
            "baseline": _median(baselines, 0.0),
            "cap": max(_median(caps, 700.0), 1e-6),
            "x_center": _median(all_centres or centres, 0.0),
        }
    return geometry


def load_pendigits(reference_samples, data_dir=DATA_DIR):
    """Return Pendigits ``Sample`` objects in the UJI millimetre frame.

    ``reference_samples`` must contain the UJI samples (before adding
    Pendigits), used only to choose a common physical digit size.  No reference
    sample is copied into the returned data and no writer split is changed.
    """
    data_dir = Path(data_dir)
    npz_file, meta_file = data_dir / "dataset.npz", data_dir / "meta.json"
    if not npz_file.exists() or not meta_file.exists():
        raise FileNotFoundError(
            f"Pendigits processed data not found in {data_dir}; "
            "download the CC BY 4.0 Penstroke dataset or omit --additional-data"
        )
    meta = json.loads(meta_file.read_text(encoding="utf8"))
    excluded = set()
    excluded_file = data_dir / "excluded.json"
    if excluded_file.exists():
        audit = json.loads(excluded_file.read_text(encoding="utf8"))
        excluded = {int(row["index"]) for row in audit.get("excluded", [])}

    # Load each NPZ array once.  NpzFile.__getitem__ decompresses the array on
    # every access, so repeatedly indexing it inside a sample loop is very slow.
    with np.load(npz_file, allow_pickle=False) as archive:
        points = archive["pts"]
        stroke_ids = archive["stroke_ids"]
    if len(meta) != len(points) or len(meta) != len(stroke_ids):
        raise ValueError("Pendigits metadata and NPZ arrays have different lengths")
    indices = [i for i, row in enumerate(meta) if row.get("source") == SOURCE and i not in excluded]
    if not indices:
        raise ValueError(f"no usable {SOURCE} samples found")

    # Check the source split before doing any geometry work.  In particular,
    # never silently turn a writer-level conflict into sample-level leakage.
    writer_splits = defaultdict(set)
    for i in indices:
        writer_splits[meta[i]["writer"]].add(meta[i]["split"])
    conflicts = {w: splits for w, splits in writer_splits.items() if len(splits) != 1}
    if conflicts:
        raise ValueError(f"Pendigits writers occur in multiple splits: {conflicts}")

    # Writer identity is source-independent for split safety.  A writer may
    # occur in both sources only when it belongs to the same split; never let
    # a Pendigits train sample condition on UJI validation/test references.
    reference_writer_splits = defaultdict(set)
    for sample in reference_samples:
        reference_writer_splits[sample.writer].add(sample.split)
    for writer, splits in writer_splits.items():
        reference = reference_writer_splits.get(writer, set())
        if reference and splits != reference:
            raise ValueError(
                f"Pendigits writer {writer!r} conflicts with UJI splits: "
                f"Pendigits={sorted(splits)}, UJI={sorted(reference)}"
            )

    target_height, target_baseline = _reference_geometry(reference_samples)
    geometry = _writer_geometry(meta, points, stroke_ids, indices)
    # Imported lazily to avoid a module cycle: training.data imports this
    # loader only when the optional additional source is requested.
    from training.data import Sample

    samples = []
    for i in indices:
        row = meta[i]
        char = row["char"]
        if char not in CHAR_INDEX:
            continue
        writer = row["writer"]
        split = row["split"]
        if split not in {"train", "val", "test"}:
            raise ValueError(f"unknown Pendigits split {split!r} for {writer}")
        n = int(row["n_points"])
        p = np.asarray(points[i, :n], dtype=np.float64)
        sids = np.asarray(stroke_ids[i, :n])
        if len(p) < 2 or not np.isfinite(p).all() or len(sids) != n:
            continue
        if np.any(sids < 0):
            continue
        g = geometry[writer]
        scale = target_height / g["cap"]
        # Penstroke uses baseline y=0 and y down.  Preserve each writer's
        # relative shape while placing digits in the repository's mm box.
        p[:, 0] = ORIGIN[0] + (p[:, 0] - g["x_center"]) * scale
        p[:, 1] = target_baseline + (p[:, 1] - g["baseline"]) * scale
        strokes = [p[sids == sid] for sid in sorted(set(sids.tolist()))]
        glyph = clip_glyph(resample_glyph(strokes))
        if not glyph or sum(len(s) for s in glyph) < 2:
            continue
        try:
            rep = int(row.get("rep", 0))
        except (TypeError, ValueError):
            rep = 0
        samples.append(Sample(
            char=char,
            writer=writer,
            rep=rep,
            pool="tst" if split == "test" else "trn",
            strokes=glyph,
            split_override=split,
            source=SOURCE,
        ))
    return samples


__all__ = ["DATA_DIR", "SOURCE", "load_pendigits"]
