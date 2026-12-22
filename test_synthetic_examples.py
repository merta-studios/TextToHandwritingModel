import hashlib
import json
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from api import app


ROOT = Path(__file__).resolve().parent / "examples" / "synthetic"


class SyntheticExampleTests(unittest.TestCase):
    def test_manifest_has_exactly_three_reproducible_examples(self):
        manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf8"))
        self.assertEqual(len(manifest["examples"]), 3)
        self.assertFalse(manifest["serving_exported"])
        client = TestClient(app)
        for entry in manifest["examples"]:
            with self.subTest(example=entry["name"]):
                name = entry["name"]
                for relative, expected in entry["files_sha256"].items():
                    path = ROOT / relative
                    self.assertTrue(path.is_file(), path)
                    self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
                profile = json.loads((ROOT / name / "profile.json").read_text(encoding="utf8"))
                self.assertEqual(profile["format"], "texttohandwriting-style-v1")
                self.assertEqual(len(profile["embedding"]), 64)
                self.assertEqual(len(profile["samples"]), entry["reference_count"])
                response = client.post("/v1/generate", json={
                    "text": "Hallo Welt!",
                    "style_profile": profile,
                    "seed": 42,
                    "temperature": 0.15,
                    "candidates": 8,
                    "line_width_mm": 185,
                    "preview_width": 1200,
                })
                self.assertEqual(response.status_code, 200, response.text)
                saved = json.loads((ROOT / name / "strokes.json").read_text(encoding="utf8"))
                self.assertEqual(response.json()["stroke_data"], saved)


if __name__ == "__main__":
    unittest.main()
