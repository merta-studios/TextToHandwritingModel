"""Turn a photo of handwriting into approximate pen strokes.

Pipeline: grayscale -> Otsu threshold -> connected components -> group
components into characters by horizontal overlap -> Zhang-Suen thinning ->
trace the one-pixel skeleton into polylines -> map pixels into the box frame
(mm) using per-character reference boxes measured on the training data.

A photo has no timing, so stroke order and direction are guesses (top-left
first). The style encoder was trained on real pen trajectories, so photo
input is a weaker style signal than drawing on the canvas.
"""

from __future__ import annotations

import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

STATS_FILE = Path(__file__).resolve().parent / "model" / "char_stats.json"
MAX_SIDE = 1400


class VectorizeError(ValueError):
    pass


@lru_cache(maxsize=1)
def char_stats() -> dict:
    return json.loads(STATS_FILE.read_text())


def otsu(gray: np.ndarray) -> float:
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    sigma_b[~np.isfinite(sigma_b)] = -np.inf
    if not np.isfinite(sigma_b).any():
        return 127.0
    # There is often a whole plateau between two intensity modes (most
    # importantly a pure black/white image).  argmax picks its first value,
    # commonly zero, which would classify every pixel as background.  The
    # midpoint is a valid threshold throughout the plateau and is much safer.
    best = np.flatnonzero(np.isclose(sigma_b, sigma_b.max()))
    return float(np.mean(best))


def _coarse_background(gray: np.ndarray) -> np.ndarray:
    """Estimate paper brightness without averaging large ink areas to zero.

    A mean downsample is unsafe for a large black character: a tile containing
    mostly ink can produce a near-zero background and then turn paper into ink.
    Use a high percentile in each tile and fill wholly dark tiles from nearby
    valid tiles.  This remains small and dependency-free.
    """
    h, w = gray.shape
    nw, nh = max(1, min(32, w // 16)), max(1, min(32, h // 16))
    # Make sure the grid covers the image, including small images.
    nw, nh = min(nw, w), min(nh, h)
    x_edges = np.linspace(0, w, nw + 1).astype(int)
    y_edges = np.linspace(0, h, nh + 1).astype(int)
    tiles = np.full((nh, nw), np.nan, dtype=float)
    global_light = float(np.percentile(gray, 90))
    for j in range(nh):
        for i in range(nw):
            tile = gray[y_edges[j]:max(y_edges[j] + 1, y_edges[j + 1]),
                        x_edges[i]:max(x_edges[i] + 1, x_edges[i + 1])]
            value = float(np.percentile(tile, 90))
            # A tile consisting almost entirely of dark ink does not describe
            # paper.  Borrow the paper estimate from other tiles instead.
            if value < max(20.0, global_light * 0.35):
                continue
            tiles[j, i] = value
    if not np.isfinite(tiles).any():
        return np.full_like(gray, max(global_light, 1.0), dtype=np.float64)
    # Fill missing tiles by nearest valid tile in grid coordinates.  The grids
    # are at most 32x32, so this is inexpensive and avoids a scipy dependency.
    valid = np.argwhere(np.isfinite(tiles))
    for j, i in np.argwhere(~np.isfinite(tiles)):
        distances = (valid[:, 0] - j) ** 2 + (valid[:, 1] - i) ** 2
        tiles[j, i] = tiles[tuple(valid[np.argmin(distances)])]
    small = Image.fromarray(np.clip(tiles, 1, 255).astype(np.uint8), mode="L")
    return np.asarray(small.resize((w, h), Image.BILINEAR), dtype=np.float64)


def binarize(img: Image.Image) -> np.ndarray:
    img = ImageOps.exif_transpose(img).convert("L")
    scale = MAX_SIDE / max(img.size)
    if scale < 1:
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS)
    gray = np.asarray(img, dtype=np.uint8)
    bg = _coarse_background(gray)
    norm = np.clip(gray / np.maximum(bg, 1) * 255, 0, 255).astype(np.uint8)
    t = otsu(norm)
    ink = norm < min(t, 200)
    if ink.mean() > 0.5:  # light ink on dark paper
        ink = ~ink
    # A pathological uniform image has no useful threshold.  Do not manufacture
    # a full-page stroke; the caller will report that no ink was found.
    if not ink.any() and np.percentile(gray, 10) < 100 and np.percentile(gray, 90) > 180:
        # This fallback also covers very large solid characters for which the
        # coarse background tiles were entirely ink.
        direct = otsu(gray)
        candidate = gray < min(direct, 200)
        if candidate.any() and candidate.mean() <= 0.5:
            ink = candidate
    return ink


def label_components(mask: np.ndarray):
    """8-connected component labelling (two-pass union-find)."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent = [0]

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    ys, xs = np.nonzero(mask)
    for y, x in zip(ys.tolist(), xs.tolist()):
        neigh = []
        for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1)):
            yy, xx = y + dy, x + dx
            if 0 <= yy and 0 <= xx < w and labels[yy, xx]:
                neigh.append(labels[yy, xx])
        if not neigh:
            parent.append(len(parent))
            labels[y, x] = len(parent) - 1
        else:
            roots = {find(n) for n in neigh}
            r = min(roots)
            labels[y, x] = r
            for o in roots:
                parent[o] = r
    lut = np.array([find(i) for i in range(len(parent))], dtype=np.int32)
    return lut[labels]


def zhang_suen(mask: np.ndarray) -> np.ndarray:
    img = np.pad(mask.astype(np.uint8), 1)
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p = img
            P2, P3, P4 = p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:]
            P5, P6, P7 = p[2:, 2:], p[2:, 1:-1], p[2:, :-2]
            P8, P9 = p[1:-1, :-2], p[:-2, :-2]
            seq = [P2, P3, P4, P5, P6, P7, P8, P9, P2]
            B = sum(seq[:8])
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                c1, c2 = P2 * P4 * P6, P4 * P6 * P8
            else:
                c1, c2 = P2 * P4 * P8, P2 * P6 * P8
            core = p[1:-1, 1:-1]
            rm = (core == 1) & (B >= 2) & (B <= 6) & (A == 1) & (c1 == 0) & (c2 == 0)
            if rm.any():
                core[rm] = 0
                changed = True
    return img[1:-1, 1:-1].astype(bool)


N4 = [(-1, 0), (0, -1), (0, 1), (1, 0)]
DIAG = [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def _adjacency(pts):
    """8-neighbour graph without redundant diagonal links (a diagonal step is dropped
    when the two pixels are already joined through a shared 4-neighbour)."""
    adj = {}
    for p in pts:
        n = [(p[0] + dy, p[1] + dx) for dy, dx in N4 if (p[0] + dy, p[1] + dx) in pts]
        for dy, dx in DIAG:
            q = (p[0] + dy, p[1] + dx)
            if q in pts and (p[0] + dy, p[1]) not in pts and (p[0], p[1] + dx) not in pts:
                n.append(q)
        adj[p] = n
    return adj


def _edges(adj):
    """Split the skeleton graph into chains between nodes (pixels of degree != 2)."""
    nodes = {p for p, n in adj.items() if len(n) != 2}
    seen, edges = set(), []

    def walk(a, b):
        path = [a, b]
        seen.add(frozenset((a, b)))
        prev, cur = a, b
        while cur not in nodes:
            nxt = [q for q in adj[cur] if q != prev and frozenset((cur, q)) not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            seen.add(frozenset((prev, cur)))
            path.append(cur)
        return path

    for a in sorted(nodes):
        for b in adj[a]:
            if frozenset((a, b)) not in seen:
                edges.append(walk(a, b))
    for p in sorted(adj):  # closed loops with no node at all (e.g. an "o")
        for b in adj[p]:
            if frozenset((p, b)) not in seen:
                nodes.add(p)
                edges.append(walk(p, b))
    return edges


def _direction(path, at_end, k=5):
    seg = path[-k:] if at_end else path[:k][::-1]
    d = np.subtract(seg[-1], seg[0]).astype(float)
    n = np.linalg.norm(d)
    return d / n if n else d


def trace_skeleton(skel: np.ndarray, spur: int = 6):
    """Skeleton pixels -> polylines in ``(x, y)`` pixel coordinates.

    Each connected component is traced independently.  At a junction the
    straightest continuation is selected using directions pointing *out* of the
    endpoint; consequently a straight continuation has cosine -1.  This detail
    matters: choosing positive cosines joins reversals and leaves straight
    strokes split into many artificial pieces.  Short fragments are discarded
    only when the same component also has a substantial path; a separate dot or
    period component is always retained.
    """
    # Handle components separately so a dot in another component is not mistaken
    # for a spur of the main stroke.
    labels = label_components(skel)
    component_ids = [int(i) for i in np.unique(labels) if i]
    if len(component_ids) > 1:
        strokes = []
        for component in component_ids:
            strokes.extend(trace_skeleton(skel & (labels == component), spur=spur))
        strokes.sort(key=lambda s: s[0, 0] + s[0, 1])
        return strokes

    pts = set(zip(*[a.tolist() for a in np.nonzero(skel)]))
    if not pts:
        return []
    if len(pts) == 1:
        y, x = next(iter(pts))
        return [np.asarray([[x, y]], dtype=np.float64)]
    adj = _adjacency(pts)
    edges = _edges(adj)
    if not edges:
        # A closed loop can have no degree != 2 node after pruning.
        return [np.asarray([(x, y) for y, x in sorted(pts)], dtype=np.float64)]
    deg = {p: len(n) for p, n in adj.items()}
    if len(edges) > 1:
        edges = [e for e in edges if not (len(e) < spur and (deg[e[0]] == 1) != (deg[e[-1]] == 1))]
    edges = [e for e in edges if len(e) >= 2 or len(edges) == 1]
    if not edges:
        return []
    incident = {}
    for i, e in enumerate(edges):
        incident.setdefault(e[0], []).append(i)
        incident.setdefault(e[-1], []).append(i)
    used = [False] * len(edges)

    def free_end(i):
        return len(incident[edges[i][0]]) == 1 or len(incident[edges[i][-1]]) == 1

    strokes = []
    while not all(used):
        cands = [i for i in range(len(edges)) if not used[i]]
        cands.sort(key=lambda i: (not free_end(i), min(edges[i][0][0] + edges[i][0][1], edges[i][-1][0] + edges[i][-1][1])))
        i = cands[0]
        e = edges[i]
        a, b = e[0], e[-1]
        if len(incident[b]) == 1 and len(incident[a]) != 1 or (
            (len(incident[a]) == 1) == (len(incident[b]) == 1) and b[0] + b[1] < a[0] + a[1]
        ):
            e = e[::-1]
        used[i] = True
        path = list(e)
        while True:
            end = path[-1]
            din = _direction(path, True)
            best, best_cos, best_path = None, np.inf, None
            for j in incident.get(end, []):
                if used[j]:
                    continue
                cand = edges[j] if edges[j][0] == end else edges[j][::-1]
                cos = float(np.dot(din, _direction(cand, False)))
                if cos < best_cos:
                    best, best_cos, best_path = j, cos, cand
            # Outward directions of a straight continuation point in opposite
            # directions (cos <= 0).  Do not join a reversal (cos > 0).
            if best is None or best_cos > 0.0:
                break
            used[best] = True
            path += best_path[1:]
        strokes.append(np.array([(x, y) for y, x in path], dtype=np.float64))
    if len(strokes) > 1 and any(len(s) >= 4 for s in strokes):
        strokes = [s for s in strokes if len(s) >= 4]
    strokes.sort(key=lambda s: s[0, 0] + s[0, 1])
    return strokes


def group_components(labels: np.ndarray, min_area: int):
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    boxes = []
    for i, c in zip(ids.tolist(), counts.tolist()):
        if c < min_area:
            continue
        ys, xs = np.nonzero(labels == i)
        boxes.append([xs.min(), xs.max(), ys.min(), ys.max(), [i]])
    boxes.sort(key=lambda b: b[0])
    groups = []
    for b in boxes:
        if groups:
            g = groups[-1]
            overlap = min(g[1], b[1]) - max(g[0], b[0])
            narrow = min(g[1] - g[0], b[1] - b[0]) + 1
            if overlap > 0.3 * narrow:
                g[0], g[1] = min(g[0], b[0]), max(g[1], b[1])
                g[2], g[3] = min(g[2], b[2]), max(g[3], b[3])
                g[4] += b[4]
                continue
        groups.append(b)
    return groups


def _component_atoms(labels: np.ndarray):
    """Return every connected component, including one-pixel dots/periods."""
    ids = [int(i) for i in np.unique(labels) if i]
    atoms = []
    for component in ids:
        ys, xs = np.nonzero(labels == component)
        atoms.append({"ids": [component], "box": [int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())]})
    atoms.sort(key=lambda a: (a["box"][0], a["box"][2], a["box"][1]))
    return atoms


def _atoms_bbox(atoms, start, end):
    boxes = [atoms[i]["box"] for i in range(start, end)]
    return [min(b[0] for b in boxes), max(b[1] for b in boxes),
            min(b[2] for b in boxes), max(b[3] for b in boxes)]


def _segment_cost(atoms, start, end, char, stats, scale):
    x0, x1, y0, y1 = _atoms_bbox(atoms, start, end)
    st = stats[char]
    reference_width = float(st.get("width", max(0.5, (st["bottom"] - st["top"]) * 0.8)))
    expected_w = max(reference_width / scale, 1.0)
    expected_h = max((st["bottom"] - st["top"]) / scale, 1.0)
    # Log errors make a split component and a whole character comparable at
    # different image resolutions.  Width is more informative than height for
    # ascenders and descenders; both are retained to reject bad merges.
    return (2.0 * np.log((x1 - x0 + 2) / (expected_w + 1)) ** 2
            + np.log((y1 - y0 + 2) / (expected_h + 1)) ** 2)


def _segment_atoms(atoms, chars, stats, scale):
    """Monotone DP partition of components into exactly one group per character."""
    n, m = len(chars), len(atoms)
    if m < n:
        raise VectorizeError(
            f"found {m} separate character components but {n} labels; "
            "leave clear gaps between characters or supply a sharper image"
        )
    # A character can have several disconnected pen components (i, !, M, ...).
    # Limit the span to keep the DP cheap on noisy photos while allowing the
    # usual small number of extra components.
    max_span = min(32, max(1, m - n + 1))
    dp = np.full((n + 1, m + 1), np.inf)
    previous = np.full((n + 1, m + 1), -1, dtype=np.int32)
    dp[0, 0] = 0.0
    for k in range(1, n + 1):
        char = chars[k - 1]
        for end in range(k, m + 1):
            # Leave at least one component for every remaining character.
            if m - end < n - k:
                continue
            first = max(k - 1, end - max_span)
            for start in range(first, end):
                if not np.isfinite(dp[k - 1, start]):
                    continue
                value = dp[k - 1, start] + _segment_cost(atoms, start, end, char, stats, scale)
                if value < dp[k, end]:
                    dp[k, end] = value
                    previous[k, end] = start
    if not np.isfinite(dp[n, m]):
        raise VectorizeError("could not align image components with the transcript")
    cuts, end = [], m
    for k in range(n, 0, -1):
        start = int(previous[k, end])
        if start < 0:
            raise VectorizeError("could not align image components with the transcript")
        cuts.append((start, end))
        end = start
    return list(reversed(cuts))


def _fit_image_projection(groups, chars, stats):
    """Fit millimetres/pixel and vertical offset from character top/bottom edges."""
    A, rhs = [], []
    for box, char in zip(groups, chars):
        st = stats[char]
        A.extend([[box[2], 1.0], [box[3], 1.0]])
        rhs.extend([st["top"], st["bottom"]])
    A, rhs = np.asarray(A, dtype=float), np.asarray(rhs, dtype=float)
    try:
        solution, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        scale, offset = float(solution[0]), float(solution[1])
    except np.linalg.LinAlgError:
        scale, offset = 0.0, 0.0
    if not np.isfinite(scale) or scale <= 0:
        heights = np.asarray([g[3] - g[2] + 1 for g in groups], dtype=float)
        reference = np.asarray([stats[c]["bottom"] - stats[c]["top"] for c in chars], dtype=float)
        scale = float(np.median(reference / np.maximum(heights, 1)))
        offset = float(np.median([stats[c]["bottom"] - scale * g[3] for g, c in zip(groups, chars)]))
    return scale, offset


def _initial_image_scale(atoms, chars, stats):
    reference_heights = [max(stats[c]["bottom"] - stats[c]["top"], 0.2) for c in chars]
    heights = [a["box"][3] - a["box"][2] + 1 for a in atoms]
    substantial = [h for h in heights if h >= 8] or heights
    scale = float(np.median(reference_heights) / max(np.median(substantial), 1.0))
    return float(np.clip(scale, 0.002, 2.0))


def vectorize(image_bytes: bytes, labels: str):
    chars = [c for c in labels if not c.isspace()]
    stats = char_stats()
    unknown = [c for c in chars if c not in stats]
    if unknown:
        raise VectorizeError(f"unsupported characters: {''.join(unknown)}")
    if not chars:
        raise VectorizeError("type the characters shown in the photo, left to right")
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
    except Exception as e:  # noqa: BLE001
        raise VectorizeError("could not read the image") from e
    ink = binarize(img)
    ys, xs = np.nonzero(ink)
    if len(ys) == 0:
        raise VectorizeError("no ink found")
    # Crop to ink and shrink so the tallest character is ~90 px, which keeps thinning cheap.
    ink = ink[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    target = 90 * 1.0 / max(ink.shape[0], 1)
    if target < 1:
        im = Image.fromarray(ink.astype(np.uint8) * 255).resize(
            (max(1, int(ink.shape[1] * target)), max(1, int(ink.shape[0] * target))), Image.BILINEAR)
        ink = np.asarray(im) > 96
    labels_img = label_components(ink)
    atoms = _component_atoms(labels_img)
    if not atoms:
        raise VectorizeError("no ink found")

    # Estimate a scale from robust component heights, then alternate monotone
    # transcript-guided segmentation and projection fitting.  Unlike merging
    # the closest pair of groups, this retains disconnected dots and split
    # letters such as M without shifting all subsequent character labels.
    scale = _initial_image_scale(atoms, chars, stats)
    cuts = None
    offset = 0.0
    for _ in range(4):
        cuts = _segment_atoms(atoms, chars, stats, scale)
        groups = [_atoms_bbox(atoms, start, end) for start, end in cuts]
        new_scale, new_offset = _fit_image_projection(groups, chars, stats)
        if not np.isfinite(new_scale) or new_scale <= 0:
            break
        offset = new_offset
        if abs(new_scale - scale) <= 0.01 * scale:
            scale = new_scale
            break
        scale = new_scale
    if cuts is None:
        raise VectorizeError("could not segment the image")
    # Use the final scale for one last segmentation, then refit its projection.
    cuts = _segment_atoms(atoms, chars, stats, scale)
    groups = [_atoms_bbox(atoms, start, end) for start, end in cuts]
    scale, offset = _fit_image_projection(groups, chars, stats)
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(offset):
        raise VectorizeError("could not estimate a reliable image scale")

    samples = []
    for (start, end), g, c in zip(cuts, groups, chars):
        component_ids = [component for atom in atoms[start:end] for component in atom["ids"]]
        m = np.isin(labels_img, component_ids)[g[2]: g[3] + 1, g[0]: g[1] + 1]
        m = np.pad(m, 1)
        paths = trace_skeleton(zhang_suen(m))
        if not paths:
            # Isolated pixels and unusually small marks still represent ink;
            # never silently drop a character and shift later labels.
            ys, xs = np.nonzero(m)
            if len(xs):
                # ``m`` is padded, so these are the same padded coordinates
                # returned by trace_skeleton; do not subtract the padding again.
                paths = [np.stack([xs, ys], axis=1).astype(float)]
        cx_px = (g[0] + g[1]) / 2
        strokes = []
        for p in paths:
            x = (p[:, 0] - 1 + g[0] - cx_px) * scale + stats[c]["cx"]
            y = (p[:, 1] - 1 + g[2]) * scale + offset
            strokes.append(np.stack([x, y], 1).round(3).tolist())
        if not strokes:
            raise VectorizeError(f"could not extract strokes for character {c!r}")
        samples.append({"char": c, "strokes": strokes})
    if len(samples) != len(chars):
        raise VectorizeError("image segmentation did not produce every transcript character")
    return {"samples": samples, "scale_mm_per_px": scale}
