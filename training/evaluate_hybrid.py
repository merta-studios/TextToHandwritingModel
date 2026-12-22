"""Validate the hybrid inference path on the six held-out validation writers.

Only validation writers are used here.  Session 1 supplies style/calibration
references; session 2 is used only after generation for shape evaluation.  The
exported library itself contains training writers only.  Test writers are not
used for evaluation or model selection.  ``--checkpoint`` evaluates a training
checkpoint directly in NumPy inference and never exports it to serving.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fontgen import calibrate
from fontgen.hybrid import load_library
from fontgen.infer import Model, load_model
from fontgen.rerank import load_reranker
from fontgen.service import sample
from fontgen.strokes import ALNUM
from training.data import load
from training.render import grid
from training.sample_grid import PROMPT


def chamfer(a, b):
    pa, pb = np.concatenate(a), np.concatenate(b)
    d = np.linalg.norm(pa[:, None] - pb[None, :], axis=-1)
    return float(0.5 * (d.min(1).mean() + d.min(0).mean()))


def load_cnn(path):
    if not path:
        return None
    import torch
    from training import classifiers as C

    state = torch.load(path, map_location="cpu")
    net = C.ConvNet(len(C.ALNUM))
    net.load_state_dict(state.get("state", state))
    net.eval()
    return net


def calibrated(glyphs, chars, references, user_glyphs):
    by_char = {}
    for c, g in zip(chars, glyphs):
        by_char.setdefault(c, g)
    common = [c for c in references if c in by_char]
    if not common:
        return glyphs
    params = calibrate.fit(
        [user_glyphs[references.index(c)] for c in common], [by_char[c] for c in common]
    )
    if params is None:
        return glyphs
    return [
        [calibrate.apply_one(np.asarray(path), params) for path in g] if g else g
        for g in glyphs
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="wewrite")
    ap.add_argument("--checkpoint", default=None, help="Optional training checkpoint; evaluate without exporting it")
    ap.add_argument("--char-cnn", default=None, help="Optional train-only independent CNN judge")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hybrid-candidates", type=int, default=4)
    ap.add_argument("--model-candidates", type=int, default=8)
    ap.add_argument("--output", default="runs/hybrid_validation.json")
    ap.add_argument("--sheet", default="runs/hybrid_validation_sheet.png")
    args = ap.parse_args(argv)

    samples = load()
    val_writers = sorted({s.writer for s in samples if s.split == "val"})
    # Deliberately do not build a lookup containing test-writer glyphs.
    by = {}
    for s in samples:
        if s.split == "val":
            by.setdefault(s.writer, {}).setdefault(s.rep, {})[s.char] = s.strokes
    prompt = list(PROMPT)
    targets = [c for c in ALNUM if c not in prompt]
    chars = targets + prompt
    if args.checkpoint:
        import torch

        checkpoint_path = Path(args.checkpoint)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        weights = {
            key: value.detach().cpu().numpy().astype(np.float32)
            for key, value in checkpoint["state"].items()
        }
        model = Model(weights, checkpoint["cfg"])
    else:
        model = load_model(args.model)
    library = load_library()
    if library is None:
        raise RuntimeError("export the training-only glyph library before evaluation")
    reranker = load_reranker()
    cnn = load_cnn(args.char_cnn)
    styles = {
        w: model.encode_style([by[w][1][c] for c in prompt], prompt) for w in val_writers
    }

    def make_set(writer, hybrid, candidates):
        glyphs = sample(
            styles[writer], chars, temperature=0.15, seed=args.seed,
            candidates=candidates, model=model, hybrid=hybrid,
        )
        user_glyphs = [by[writer][1][c] for c in prompt]
        glyphs = calibrated(glyphs, chars, prompt, user_glyphs)
        return dict(zip(chars, glyphs))

    sets = {
        "model_best_of_8": {w: make_set(w, False, args.model_candidates) for w in val_writers},
        "hybrid_best_of_4": {w: make_set(w, True, args.hybrid_candidates) for w in val_writers},
    }
    reference = {w: {c: by[w][2][c] for c in targets} for w in val_writers}

    def metrics(glyph_sets):
        glyphs, labels, distances = [], [], []
        for w in val_writers:
            for c in targets:
                glyphs.append(glyph_sets[w][c])
                labels.append(c)
                distances.append(chamfer(glyph_sets[w][c], by[w][2][c]))
        y = np.asarray([reranker.index[c] for c in labels])
        lp = reranker.logp(glyphs)
        result = {
            "reranker_top1": float((lp.argmax(1) == y).mean()),
            "reranker_requested_logp": float(lp[np.arange(len(y)), y].mean()),
            "chamfer_mm": float(np.mean(distances)),
            "n_glyphs": len(glyphs),
        }
        if cnn is not None:
            from training import classifiers as C

            cy = np.asarray([C.ALNUM_INDEX[c] for c in labels])
            clp = C.predict_logp(cnn, glyphs)
            result.update({
                "independent_cnn_top1": float((clp.argmax(1) == cy).mean()),
                "independent_cnn_requested_logp": float(clp[np.arange(len(cy)), cy].mean()),
            })
        return result

    results = {name: metrics(value) for name, value in sets.items()}
    reference_metrics = metrics(reference)
    output = {
        "split": "validation",
        "model": args.model,
        "checkpoint": args.checkpoint,
        "validation_writers": val_writers,
        "library_split": library.metadata["split"],
        "library_glyphs": library.glyph_count,
        "prompt": prompt,
        "targets": targets,
        "seed": args.seed,
        "methods": results,
        "real_session2_reference": reference_metrics,
        "selection_note": "Session 1 references are used for style/calibration; session 2 is evaluation only. No test writers are used.",
    }
    if args.checkpoint:
        output["checkpoint_sha256"] = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
        output["new_serving_export"] = False
        output["serving_model_unchanged"] = True
    if cnn is not None:
        output["independent_cnn_provenance"] = "trained on training writers only"
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=1), encoding="utf8")

    rows, labels = [], []
    show = list("AEGHQRWbefm")
    for w in val_writers[:3]:
        rows.append([by[w][2][c] for c in show])
        labels.append(f"{w} real")
        for name in ("model_best_of_8", "hybrid_best_of_4"):
            rows.append([sets[name][w][c] for c in show])
            labels.append(f"{w} {name}")
    sheet_path = Path(args.sheet)
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    grid(rows, labels, scale=3, width=1).save(sheet_path)
    print(json.dumps({"output": str(output_path), "sheet": str(sheet_path), "methods": results}, indent=1))


if __name__ == "__main__":
    main()
