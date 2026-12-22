"""Create aligned, held-out UJI reference/model handwriting comparisons.

The reference and model panels use the same text, writer, style-reference
characters and layout random stream.  Session 1 supplies style only; session 2
is the geometry reference and is never supplied to the model.  Only UJI
validation writers are used by default, so these examples do not tune on test
writers.  The renderer deliberately visualises geometry, not original pen
timing (which UJI does not provide).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fontgen.infer import Model, load_model
from fontgen.service import _is_degenerate, sample
from fontgen.strokes import BASELINE_Y, BOX_H, BOX_W, CHAR_INDEX
from handwriting import expand_text
from training.data import ROOT, load

TEXT = "Hallo Welt!"
SEED = 42
TEMPERATURE = 0.15
CANDIDATES = 8
LINE_WIDTH_MM = 185.0
PREVIEW_WIDTH = 1200
STROKE_WIDTH_MM = 0.44  # neural_handwriting uses 2.2 SVG units at 5 px/mm
STYLE_CHARS = tuple("bcdfghijkm")
MARGIN_MM = 10.0
Y_OFFSET_MM = 8.0
UJI_REVISION = "df16388d36733f53c457390c5e25cffec29ce486"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chamfer_mm(a, b):
    """Symmetric point-cloud Chamfer distance in the original UJI mm frame."""
    if not a or not b:
        return None
    pa, pb = np.concatenate(a), np.concatenate(b)
    distances = np.linalg.norm(pa[:, None] - pb[None, :], axis=-1)
    return float(0.5 * (distances.min(axis=1).mean() + distances.min(axis=0).mean()))


def font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def load_checkpoint(path: Path) -> Model:
    """Load a training checkpoint without exporting or changing serving files."""
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["state"]
    weights = {
        key: value.detach().cpu().numpy().astype(np.float32)
        for key, value in state.items()
    }
    return Model(weights, checkpoint["cfg"])


def generate_lstm(model: Model, chars: list[str], style: np.ndarray,
                  seed: int, candidates: int, temperature: float) -> dict[str, list[np.ndarray]]:
    """LSTM-only best-of-N sampling, including the serving degenerate retry."""
    chars = list(chars)
    sampled = sample(
        style, chars, temperature=temperature, seed=seed,
        candidates=candidates, model=model, hybrid=False,
    )
    glyphs = dict(zip(chars, sampled))
    for attempt in range(1, 4):
        bad = [c for c in chars if _is_degenerate(c, glyphs[c])]
        if not bad:
            break
        replacement = model.generate(
            bad, style, temperature=temperature, seed=seed + 1000 * attempt,
        )
        glyphs.update(dict(zip(bad, replacement)))
    return {
        c: [np.clip(s, [-4, -4], [BOX_W + 4, BOX_H + 4]) for s in glyphs[c]]
        for c in chars
    }


def layout_document(text: str, glyphs: dict, layout_glyphs: dict,
                    seed: int, line_width: float):
    """Lay out actual glyphs using a shared reference glyph for advances.

    ``layout_glyphs`` is the session-2 reference for *both* panels.  Thus width,
    wrapping, cursor movement and all random jitter are identical; only the
    actual stroke geometry differs.  The default production renderer does not
    use this shared-layout mode.
    """
    normalized = expand_text(text)
    stats = json.loads((ROOT / "fontgen/model/char_stats.json").read_text(encoding="utf8"))
    rng = random.Random(seed)
    cursor = 9.0
    line_y = 0.0
    widest = 0.0
    line_count = 1
    laid_out = []
    for ch in normalized:
        if ch == "\n":
            widest = max(widest, cursor)
            cursor = 9.0
            line_y += 29.0
            line_count += 1
            continue
        if ch.isspace():
            cursor += 4.0 if ch == " " else 12.0
            continue
        if ch not in CHAR_INDEX:
            continue
        actual = glyphs[ch]
        layout_glyph = layout_glyphs[ch]
        points = np.concatenate(layout_glyph, axis=0) if layout_glyph else np.zeros((1, 2))
        xmin = float(points[:, 0].min())
        xmax = float(points[:, 0].max())
        width = max(1.4, xmax - xmin)
        if cursor + width + 2 > line_width and cursor > 10:
            widest = max(widest, cursor)
            cursor = 9.0
            line_y += 29.0
            line_count += 1
        info = stats.get(ch, {"baseline": BASELINE_Y})
        sx = rng.uniform(0.95, 1.05)
        sy = rng.uniform(0.97, 1.04)
        slant = rng.uniform(-0.025, 0.025)
        baseline = line_y + BASELINE_Y
        glyph_baseline = float(info.get("baseline", BASELINE_Y))
        transformed = []
        for path in actual:
            path_points = []
            for x, y in np.asarray(path):
                xx = cursor + (float(x) - xmin) * sx
                yy = baseline + (float(y) - glyph_baseline) * sy
                xx += slant * (baseline - yy)
                path_points.append((xx + MARGIN_MM, yy + Y_OFFSET_MM))
            if len(path_points) == 1:
                path_points.append((path_points[0][0] + 0.03, path_points[0][1] + 0.02))
            transformed.append(np.asarray(path_points, dtype=np.float64))
        laid_out.extend(transformed)
        cursor += max(width * rng.uniform(0.93, 1.07) + rng.uniform(1.0, 2.2), 3.5)
    widest = max(widest, cursor)
    canvas = {
        "width": widest + 2 * MARGIN_MM,
        "height": line_count * 29.0 + 13.0,
    }
    return laid_out, canvas


def render_panel(strokes, canvas: dict, width: int) -> Image.Image:
    """Render both panels with the same monoline geometry renderer."""
    scale = width / float(canvas["width"])
    height = max(1, round(float(canvas["height"]) * scale))
    image = Image.new("RGB", (width, height), (255, 254, 250))
    draw = ImageDraw.Draw(image)
    line_width = max(1, round(STROKE_WIDTH_MM * scale))
    for path in strokes:
        points = [(float(x) * scale, float(y) * scale) for x, y in path]
        if len(points) == 1:
            x, y = points[0]
            radius = line_width / 2
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=(32, 37, 43))
        elif len(points) > 1:
            draw.line(points, fill=(32, 37, 43), width=line_width, joint="curve")
    return image


def paired_image(writer: str, reference: Image.Image, generated: Image.Image,
                 style_chars: tuple[str, ...]) -> Image.Image:
    if reference.size != generated.size:
        raise ValueError(f"panel dimensions differ for {writer}: {reference.size} vs {generated.size}")
    panel_w, panel_h = reference.size
    margin = 18
    header_h = 92
    footer_h = 78
    image = Image.new("RGB", (2 * panel_w + 3 * margin, panel_h + header_h + footer_h), "white")
    draw = ImageDraw.Draw(image)
    draw.text((margin, 12), f"{writer}  |  text: {TEXT}", fill=(25, 25, 25), font=font(25))
    draw.text((margin, 48), "UJI validation split; same writer and same layout seed", fill=(80, 80, 80), font=font(17))
    x1, x2 = margin, 2 * margin + panel_w
    image.paste(reference, (x1, header_h))
    image.paste(generated, (x2, header_h))
    draw.rectangle([x1, header_h, x1 + panel_w - 1, header_h + panel_h - 1], outline=(210, 210, 210))
    draw.rectangle([x2, header_h, x2 + panel_w - 1, header_h + panel_h - 1], outline=(210, 210, 210))
    label_y = header_h + panel_h + 8
    draw.text((x1, label_y), "ORIGINAL / REFERENCE — UJI session 2", fill=(20, 20, 20), font=font(18))
    draw.text((x2, label_y), "MODEL ATTEMPT — LSTM-only, same session-1 style", fill=(20, 20, 20), font=font(18))
    draw.text((margin, image.height - 27),
              f"Style references: session 1, {len(style_chars)} glyphs ({''.join(style_chars)}); no test writers",
              fill=(80, 80, 80), font=font(15))
    return image


def make_contact_sheet(images: list[tuple[str, Image.Image]], path: Path) -> None:
    width = 1200
    margin = 18
    header = 54
    rows = []
    for writer, image in images:
        thumb_w = width - 2 * margin
        thumb_h = max(1, round(image.height * thumb_w / image.width))
        rows.append((writer, image.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)))
    height = header + sum(image.height + 24 for _, image in rows) + margin
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 14), "Aligned UJI validation comparisons — original vs model", fill=(20, 20, 20), font=font(24))
    y = header
    for _, image in rows:
        sheet.paste(image, (margin, y))
        y += image.height + 24
    sheet.save(path, optimize=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", default=str(ROOT / "examples/aligned"))
    ap.add_argument("--writers", default=None, help="Comma-separated UJI validation writers; default: all six")
    ap.add_argument("--checkpoint", default=None, help="Optional training checkpoint; never exports it to serving")
    ap.add_argument("--model-name", default="wewrite")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--temperature", type=float, default=TEMPERATURE)
    ap.add_argument("--candidates", type=int, default=CANDIDATES)
    ap.add_argument("--preview-width", type=int, default=PREVIEW_WIDTH)
    args = ap.parse_args(argv)
    if args.candidates < 1 or args.preview_width < 320:
        ap.error("candidates must be positive and preview width at least 320")

    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Refusing to overwrite existing examples in {output}; choose a new output directory")
    output.mkdir(parents=True, exist_ok=True)

    samples = load()
    val_writers = sorted({s.writer for s in samples if s.split == "val"})
    if args.writers:
        writers = args.writers.split(",")
        unknown = set(writers) - set(val_writers)
        if unknown:
            raise SystemExit(f"Only held-out UJI validation writers are allowed; rejected: {sorted(unknown)}")
    else:
        writers = val_writers
    if not writers:
        raise SystemExit("No validation writers selected")

    model = load_checkpoint(Path(args.checkpoint)) if args.checkpoint else load_model(args.model_name)
    target_chars = list(dict.fromkeys(c for c in expand_text(TEXT) if c in CHAR_INDEX))
    if any(c in target_chars for c in STYLE_CHARS):
        raise ValueError("Style characters must be disjoint from the target text")
    by_writer = {}
    for writer in writers:
        by_rep = {1: {}, 2: {}}
        for sample_row in samples:
            if sample_row.writer == writer and sample_row.split == "val" and sample_row.rep in by_rep:
                by_rep[sample_row.rep].setdefault(sample_row.char, sample_row.strokes)
        missing = [c for c in target_chars + list(STYLE_CHARS) if c not in by_rep[1] or c not in by_rep[2]]
        if missing:
            raise ValueError(f"{writer} lacks required UJI glyphs: {missing}")
        by_writer[writer] = by_rep

    entries = []
    contact_images = []
    for writer in writers:
        by_rep = by_writer[writer]
        style_glyphs = [by_rep[1][c] for c in STYLE_CHARS]
        style = model.encode_style(style_glyphs, list(STYLE_CHARS))
        generated = generate_lstm(model, target_chars, style, args.seed, args.candidates, args.temperature)
        reference = {c: by_rep[2][c] for c in target_chars}
        # The reference glyphs define advances for both panels, making the
        # comparison aligned even when the model's glyph widths differ.
        reference_mm, reference_canvas = layout_document(
            TEXT, reference, reference, args.seed, LINE_WIDTH_MM,
        )
        generated_mm, generated_canvas = layout_document(
            TEXT, generated, reference, args.seed, LINE_WIDTH_MM,
        )
        per_character = {c: chamfer_mm(reference[c], generated[c]) for c in target_chars}
        valid_distances = [value for value in per_character.values() if value is not None]
        target_geometry = {
            "metric": "symmetric Chamfer in raw UJI box mm; no calibration; lower is better",
            "chamfer_mm_mean": float(np.mean(valid_distances)) if valid_distances else None,
            "chamfer_mm_per_character": per_character,
            "degenerate_characters": [c for c in target_chars if not generated[c] or not reference[c]],
        }
        if reference_canvas != generated_canvas:
            raise AssertionError("shared layout produced different canvases")
        reference_panel = render_panel(reference_mm, reference_canvas, args.preview_width)
        generated_panel = render_panel(generated_mm, generated_canvas, args.preview_width)
        pair = paired_image(writer, reference_panel, generated_panel, STYLE_CHARS)
        filename = f"{writer}_Hallo_Welt.png"
        path = output / filename
        pair.save(path, optimize=True)
        contact_images.append((writer, pair))
        entries.append({
            "writer": writer,
            "split": "validation",
            "text": TEXT,
            "target_characters": target_chars,
            "reference": {
                "source": "UJI Pen Characters v2",
                "session": 2,
                "sample_ids": [{"writer": writer, "rep": 2, "char": c} for c in target_chars],
            },
            "style": {
                "source": "same writer, UJI session 1",
                "characters": list(STYLE_CHARS),
                "sample_ids": [{"writer": writer, "rep": 1, "char": c} for c in STYLE_CHARS],
                "style_vector_sha256": hashlib.sha256(np.asarray(style, dtype=np.float32).tobytes()).hexdigest(),
            },
            "model_attempt": "LSTM-only best-of-N; no train-only glyph library",
            "target_geometry": target_geometry,
            "files": {filename: sha256(path)},
            "same_text": True,
            "same_writer": True,
            "same_layout_seed": args.seed,
            "shared_layout_reference": "session-2 glyph widths for both panels",
        })
        print(f"saved {path}", flush=True)

    contact_path = output / "contact_sheet.png"
    make_contact_sheet(contact_images, contact_path)
    if args.checkpoint:
        model_info = {
            "name": "training checkpoint",
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": sha256(Path(args.checkpoint)),
            "new_serving_export": False,
            "serving_model_unchanged": True,
        }
    else:
        model_info = {
            "name": args.model_name,
            "npz": f"fontgen/model/{args.model_name}.npz",
            "npz_sha256": sha256(ROOT / "fontgen/model" / f"{args.model_name}.npz"),
            "json": f"fontgen/model/{args.model_name}.json",
            "json_sha256": sha256(ROOT / "fontgen/model" / f"{args.model_name}.json"),
            "new_serving_export": False,
            "serving_model_unchanged": True,
        }
    manifest = {
        "format": "aligned-uji-comparisons-v1",
        "scope": "Original UJI reference beside the model attempt for identical text, glyphs and writer style",
        "split": "validation",
        "validation_writers": writers,
        "test_writers_used": False,
        "user_handwriting_used": False,
        "new_serving_export": False,
        "serving_model_unchanged": True,
        "text": TEXT,
        "settings": {
            "seed": args.seed,
            "temperature": args.temperature,
            "candidates": args.candidates,
            "line_width_mm": LINE_WIDTH_MM,
            "preview_width": args.preview_width,
            "stroke_width_mm": STROKE_WIDTH_MM,
            "layout": "shared session-2 reference advances and identical random stream for both panels",
            "inference": "LSTM-only best-of-N; no glyph library or calibration",
            "repeated_characters": "one reference and one generated glyph per unique character, reused for repeats",
        },
        "geometry_metric": {
            "scope": "validation target glyphs only; session 2 is scored after generation",
            "distance": "symmetric Chamfer in raw UJI box mm; no calibration; lower is better",
            "test_writers_used": False,
        },
        "style": {
            "characters": list(STYLE_CHARS),
            "reference_session": 1,
            "target_session": 2,
            "target_characters_excluded_from_style": target_chars,
        },
        "dataset": {
            "name": "UJI Pen Characters v2",
            "license": "CC BY 4.0",
            "doi": "10.24432/C5FG8S",
            "source_revision": UJI_REVISION,
            "raw_file": "data/ujipenchars2.txt (ignored local data)",
            "raw_file_sha256": sha256(ROOT / "data/ujipenchars2.txt"),
        },
        "model": model_info,
        "examples": entries,
        "contact_sheet": {"file": "contact_sheet.png", "sha256": sha256(contact_path)},
        "limitations": [
            "UJI contains isolated glyphs, not naturally connected text lines; the shared layout is a visualisation aid.",
            "UJI references provide geometry, not original pen timing; timing and stroke-order fidelity are not claimed.",
            "These are validation-writer diagnostics, not test-set tuning and not proof of perfect style transfer.",
            "No serving checkpoint, glyph library or pre-existing example was overwritten.",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf8")
    print(f"saved {output / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
