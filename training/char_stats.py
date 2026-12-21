"""Per-character geometry from training writers, used for photo and text layout.

``top`` and ``bottom`` are bounding-box edges.  ``bottom`` is *not* a baseline
for descenders (g, j, p, q, y, ...), so the stats also carry a baseline estimated
from the other letters in the same writer/session.  Keeping that distinction is
important when generated glyphs are laid out on a common writing line.
"""

import json

import numpy as np

from fontgen.vectorize import STATS_FILE
from training.data import load

# These letters have their lower edge on the writing baseline in the UJI prompt.
# Excluding descenders and punctuation makes the median robust to a few odd glyphs.
BASELINE_CHARS = frozenset("acemnor suvwxz0123456789".replace(" ", ""))


def session_baselines(samples):
    """Estimate one baseline per ``(writer, repetition)`` from baseline letters."""
    by_session = {}
    for sample in samples:
        if sample.char in BASELINE_CHARS:
            points = np.concatenate(sample.strokes)
            by_session.setdefault((sample.writer, sample.rep), []).append(float(points[:, 1].max()))
    return {key: float(np.median(values)) for key, values in by_session.items() if values}


def main():
    samples = [s for s in load() if s.split == "train"]
    baselines = session_baselines(samples)
    fallback = float(np.median(list(baselines.values()))) if baselines else 12.7
    stats = {}
    for c in sorted({s.char for s in samples}):
        glyphs = [s for s in samples if s.char == c]
        points = [np.concatenate(s.strokes) for s in glyphs]
        # Use the session estimate for every character, including descenders.
        # This is a mean in the same box frame as top/bottom, not a per-writer
        # value; the serving layout uses one default writer style.
        baseline_values = [baselines.get((s.writer, s.rep), fallback) for s in glyphs]
        stats[c] = {
            "top": float(np.mean([p[:, 1].min() for p in points])),
            "bottom": float(np.mean([p[:, 1].max() for p in points])),
            "baseline": float(np.mean(baseline_values)),
            "width": float(np.mean([np.ptp(p[:, 0]) for p in points])),
            "cx": float(np.mean([(p[:, 0].min() + p[:, 0].max()) / 2 for p in points])),
        }
    STATS_FILE.write_text(json.dumps(stats, indent=1) + "\n")
    print("wrote", STATS_FILE, len(stats))


if __name__ == "__main__":
    main()
