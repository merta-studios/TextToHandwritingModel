import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fontgen import calibrate
from fontgen.hybrid import GlyphLibrary, load_library
from fontgen.service import sample
from neural_handwriting import make_document
from training.data import Sample
from training.export_hybrid import export_library


class HybridLibraryTests(unittest.TestCase):
    def test_export_excludes_validation_and_test_samples(self):
        def make_sample(writer, pool):
            return Sample(
                char="a", writer=writer, rep=1, pool=pool,
                strokes=[np.asarray([[2, 10], [4, 6], [7, 6], [8, 10]], dtype=float)],
            )

        synthetic = [
            make_sample("UPV_W01", "trn"),
            make_sample("UJI_W05", "trn"),  # official validation writer
            make_sample("UPV_W99", "tst"),  # official test pool
        ]
        with tempfile.TemporaryDirectory() as directory:
            export_library(output_dir=directory, samples=synthetic)
            metadata = json.loads((Path(directory) / "glyph_library.json").read_text())
            self.assertEqual(metadata["split"], "train")
            self.assertEqual(metadata["glyph_count"], 1)
            self.assertEqual(metadata["writers"], ["UPV_W01"])
            library = GlyphLibrary(directory)
            self.assertEqual(library.glyph_count, 1)
            self.assertEqual(len(library.glyph(0)), 1)

    def test_serving_library_is_deterministic_and_numerical(self):
        library = load_library()
        self.assertIsNotNone(library)
        self.assertEqual(library.metadata["split"], "train")
        self.assertEqual(library.metadata["glyph_count"], library.glyph_count)
        style = np.asarray(json.loads(Path("fontgen/model/default_style.json").read_text())["style"], dtype=np.float32)
        chars = list("Hallo")
        first = sample(style, chars, seed=42, candidates=4)
        second = sample(style, chars, seed=42, candidates=4)
        self.assertEqual(len(first), len(chars))
        for a, b in zip(first, second):
            self.assertTrue(a)
            self.assertEqual(len(a), len(b))
            for pa, pb in zip(a, b):
                self.assertTrue(np.isfinite(pa).all())
                self.assertTrue(np.array_equal(pa, pb))
        # Returned arrays are copies; calibration cannot corrupt the library.
        glyph = library.glyph(0)
        before = glyph[0].copy()
        glyph[0][0, 0] += 100
        self.assertTrue(np.array_equal(library.glyph(0)[0], before))

    def test_lstm_only_comparison_path_remains_available(self):
        style = np.asarray(json.loads(Path("fontgen/model/default_style.json").read_text())["style"], dtype=np.float32)
        glyphs = sample(style, ["a"], seed=3, candidates=1, hybrid=False)
        self.assertEqual(len(glyphs), 1)
        self.assertTrue(glyphs[0])

    def test_reference_only_character_is_included_in_calibration(self):
        reference = [{
            "char": "z",
            "strokes": [[[2, 10], [4, 6], [7, 6], [8, 10], [7, 13]]],
        }]
        with patch("neural_handwriting.calibrate.fit", wraps=calibrate.fit) as fit:
            document = make_document("Hallo", seed=7, candidates=2, style_samples=reference)
        self.assertEqual(fit.call_count, 1)
        self.assertEqual(document["style_reference"], "user-reference")
        self.assertGreater(len(document["strokes"]), 20)


if __name__ == "__main__":
    unittest.main()
