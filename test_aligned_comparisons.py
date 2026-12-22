import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from training.aligned_comparisons import TEXT, chamfer_mm, layout_document, main
from training.data import VAL_WRITERS


ROOT = Path(__file__).resolve().parent
ALIGNED = ROOT / "examples" / "aligned" / "baseline"


class AlignedComparisonTests(unittest.TestCase):
    def test_committed_manifest_has_aligned_validation_provenance_and_hashes(self):
        manifest = json.loads((ALIGNED / "manifest.json").read_text(encoding="utf8"))
        self.assertEqual(manifest["text"], TEXT)
        self.assertFalse(manifest["test_writers_used"])
        self.assertFalse(manifest["user_handwriting_used"])
        self.assertEqual(len(manifest["examples"]), 6)
        self.assertEqual(manifest["style"]["reference_session"], 1)
        self.assertEqual(manifest["style"]["target_session"], 2)
        for entry in manifest["examples"]:
            with self.subTest(writer=entry["writer"]):
                self.assertIn(entry["writer"], VAL_WRITERS)
                self.assertEqual(entry["split"], "validation")
                self.assertEqual(entry["text"], TEXT)
                self.assertEqual(entry["reference"]["session"], 2)
                self.assertIn("same writer", entry["style"]["source"])
                self.assertTrue(set(entry["target_characters"]).isdisjoint(entry["style"]["characters"]))
                self.assertTrue(entry["same_text"])
                self.assertTrue(entry["same_writer"])
                self.assertGreaterEqual(entry["target_geometry"]["chamfer_mm_mean"], 0.0)
                self.assertEqual(set(entry["target_geometry"]["chamfer_mm_per_character"]), set(entry["target_characters"]))
                for filename, expected in entry["files"].items():
                    path = ALIGNED / filename
                    self.assertTrue(path.is_file())
                    self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        contact = manifest["contact_sheet"]
        self.assertEqual(hashlib.sha256((ALIGNED / contact["file"]).read_bytes()).hexdigest(), contact["sha256"])

    def test_shared_layout_is_deterministic_and_independent_of_actual_geometry(self):
        chars = list(dict.fromkeys(c for c in TEXT if c != " "))
        layout = {c: [np.asarray([[6.0, 8.0], [7.0, 9.0]])] for c in chars}
        actual_a = {c: [np.asarray([[6.0, 8.0], [7.0, 9.0]])] for c in chars}
        actual_b = {c: [np.asarray([[6.5, 8.0], [7.5, 9.0]])] for c in chars}
        a, canvas_a = layout_document(TEXT, actual_a, layout, seed=42, line_width=185.0)
        a_again, canvas_a_again = layout_document(TEXT, actual_a, layout, seed=42, line_width=185.0)
        b, canvas_b = layout_document(TEXT, actual_b, layout, seed=42, line_width=185.0)
        self.assertEqual(canvas_a, canvas_a_again)
        self.assertEqual(canvas_a, canvas_b)
        for left, right in zip(a, a_again):
            np.testing.assert_array_equal(left, right)
        self.assertEqual(len(a), len(b))
        self.assertFalse(np.array_equal(a[0], b[0]))

    def test_chamfer_handles_degenerate_glyphs(self):
        glyph = [np.asarray([[0.0, 0.0], [1.0, 1.0]])]
        self.assertEqual(chamfer_mm(glyph, glyph), 0.0)
        self.assertIsNone(chamfer_mm([], glyph))
        self.assertIsNone(chamfer_mm(glyph, []))

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            sentinel = output / "keep.txt"
            sentinel.write_text("keep", encoding="utf8")
            with self.assertRaises(SystemExit):
                main(["--output", str(output), "--writers", "UJI_W05"])
            self.assertEqual(sentinel.read_text(encoding="utf8"), "keep")


if __name__ == "__main__":
    unittest.main()
