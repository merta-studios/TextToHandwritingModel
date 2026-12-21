import io
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from fontgen.vectorize import (
    VectorizeError,
    _component_atoms,
    _segment_atoms,
    binarize,
    label_components,
    trace_skeleton,
    vectorize,
)


def _png(array):
    buffer = io.BytesIO()
    Image.fromarray(array.astype(np.uint8), mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def _atom(x0, x1, y0, y1, component=1):
    return {"ids": [component], "box": [x0, x1, y0, y1]}


class BinarizationTests(unittest.TestCase):
    def test_black_white_plateau_does_not_classify_all_pixels_as_background(self):
        gray = np.array([[0, 255], [0, 255]], dtype=np.uint8)
        ink = binarize(Image.fromarray(gray, mode="L"))
        self.assertEqual(int(ink.sum()), 2)
        self.assertTrue(np.array_equal(ink, gray == 0))

    def test_large_ink_tiles_do_not_turn_paper_into_ink(self):
        gray = np.full((90, 260), 255, dtype=np.uint8)
        gray[20:65, 10:50] = 0
        gray[20:65, 80:120] = 0
        ink = binarize(Image.fromarray(gray, mode="L"))
        self.assertEqual(int(ink.sum()), 3600)
        self.assertEqual(len(np.unique(label_components(ink))) - 1, 2)

    def test_thin_ink_and_light_ink_on_dark_paper_are_retained(self):
        thin = np.full((90, 260), 255, dtype=np.uint8)
        thin[40:43, 10:250] = 0
        thin_ink = binarize(Image.fromarray(thin, mode="L"))
        self.assertEqual(int(thin_ink.sum()), 720)

        light = np.full((90, 260), 20, dtype=np.uint8)
        light[20:65, 10:50] = 240
        light[20:65, 80:120] = 240
        light_ink = binarize(Image.fromarray(light, mode="L"))
        self.assertEqual(int(light_ink.sum()), 3600)
        self.assertEqual(len(np.unique(label_components(light_ink))) - 1, 2)

    def test_uniform_image_does_not_manufacture_a_full_page_stroke(self):
        for value in (0, 255):
            with self.subTest(value=value):
                ink = binarize(Image.fromarray(np.full((12, 12), value, dtype=np.uint8), mode="L"))
                self.assertFalse(ink.any())


class SkeletonTests(unittest.TestCase):
    def test_isolated_pixel_is_one_point_and_separate_dot_is_not_pruned(self):
        singleton = np.zeros((3, 3), dtype=bool)
        singleton[1, 1] = True
        paths = trace_skeleton(singleton)
        self.assertEqual(len(paths), 1)
        self.assertEqual(paths[0].shape, (1, 2))
        self.assertEqual(paths[0].tolist(), [[1.0, 1.0]])

        skeleton = np.zeros((15, 15), dtype=bool)
        skeleton[np.arange(10), np.arange(10)] = True
        skeleton[12, 12] = True
        paths = trace_skeleton(skeleton)
        self.assertEqual(len(paths), 2)
        self.assertEqual(sorted(len(path) for path in paths), [1, 10])

    def test_crossing_uses_straight_continuation(self):
        skeleton = np.pad(
            np.eye(15, dtype=bool) | np.fliplr(np.eye(15, dtype=bool)), 1
        )
        paths = trace_skeleton(skeleton)
        self.assertEqual(len(paths), 2)
        self.assertEqual([len(path) for path in paths], [15, 15])

    def test_continuous_hairpin_remains_one_stroke(self):
        skeleton = np.zeros((20, 20), dtype=bool)
        for y in range(2, 15):
            skeleton[y, 5] = True
        skeleton[14, 5:8] = True
        for y in range(3, 15):
            skeleton[y, 7] = True
        paths = trace_skeleton(skeleton)
        self.assertEqual(len(paths), 1)
        self.assertEqual(len(paths[0]), 26)

    def test_component_atoms_keep_a_one_pixel_period(self):
        labels = np.zeros((5, 8), dtype=np.int32)
        labels[1:4, 1] = 1
        labels[4, 6] = 2
        atoms = _component_atoms(labels)
        self.assertEqual(len(atoms), 2)
        self.assertEqual(atoms[-1]["box"], [6, 6, 4, 4])


class SegmentationTests(unittest.TestCase):
    def test_dp_assigns_disconnected_components_to_their_transcript_characters(self):
        atoms = [
            _atom(0, 1, 0, 1, 1),       # i dot
            _atom(0, 1, 10, 20, 2),     # i body
            _atom(10, 20, 0, 20, 3),    # M
            _atom(30, 32, 0, 15, 4),    # ! stem
            _atom(30, 32, 20, 22, 5),   # ! dot
        ]
        stats = {
            char: {"top": 0, "bottom": 20, "width": width, "cx": 0}
            for char, width in (("i", 2), ("M", 10), ("!", 2))
        }
        cuts = _segment_atoms(atoms, list("iM!"), stats, scale=1.0)
        self.assertEqual(cuts, [(0, 2), (2, 3), (3, 5)])

    def test_dp_rejects_too_few_components_instead_of_dropping_a_character(self):
        atoms = [_atom(0, 5, 0, 10)]
        stats = {"a": {"top": 0, "bottom": 10, "width": 5, "cx": 2}}
        with self.assertRaises(VectorizeError):
            _segment_atoms(atoms, list("aa"), stats, scale=1.0)

    def test_vectorize_retains_a_tiny_point_when_tracing_returns_no_path(self):
        gray = np.full((10, 10), 255, dtype=np.uint8)
        gray[5, 5] = 0
        expected = vectorize(_png(gray), ".")
        with patch("fontgen.vectorize.trace_skeleton", return_value=[]):
            result = vectorize(_png(gray), ".")
        # The fallback must use padded skeleton coordinates too; otherwise the
        # point is shifted by one pixel in both output axes.
        self.assertEqual(result, expected)
        self.assertEqual(len(result["samples"]), 1)
        self.assertEqual(len(result["samples"][0]["strokes"]), 1)
        self.assertEqual(len(result["samples"][0]["strokes"][0]), 1)


if __name__ == "__main__":
    unittest.main()
