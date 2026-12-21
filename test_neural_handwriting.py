import unittest
from unittest.mock import patch

import numpy as np

from fontgen.strokes import BASELINE_Y
from neural_handwriting import make_document

class TrainedModelTests(unittest.TestCase):
    def test_real_model_generates_reproducible_timed_strokes(self):
        a=make_document('Hallo!',seed=7,candidates=2)
        b=make_document('Hallo!',seed=7,candidates=2)
        self.assertEqual(a,b)
        self.assertEqual(a['format'],'texttohandwriting-strokes-v2')
        self.assertGreater(len(a['strokes']),20)
        times=[p['t_ms'] for p in a['strokes']]
        self.assertEqual(times,sorted(times))
        self.assertGreater(a['canvas']['width'],100)
        self.assertTrue(any(not p['pen_down'] for p in a['strokes']))

    def test_descender_is_aligned_to_baseline_not_bounding_box_bottom(self):
        # A known g with its descender at y=16 must extend below the writing
        # baseline.  Using char_stats[g]["bottom"] as the baseline would put
        # the whole glyph above it and is the original reported bug.
        def fake_sample(style, chars, **kwargs):
            return [[np.asarray([[6.0, 8.0], [6.0, 16.0]])] for _ in chars]

        with patch("neural_handwriting.sample", fake_sample):
            document = make_document("g", seed=1, candidates=1)
        points = np.asarray([[p["x"], p["y"]] for p in document["strokes"] if p["pen_down"]])
        baseline_px = (BASELINE_Y + 8) * 5
        self.assertGreater(points[:, 1].max(), baseline_px + 5)
        self.assertLess(points[:, 1].min(), baseline_px)

if __name__=='__main__': unittest.main()
