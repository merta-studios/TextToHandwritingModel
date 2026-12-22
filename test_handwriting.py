import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from handwriting import make_strokes, render_png, svg_content, expand_text

class HandwritingTests(unittest.TestCase):
    def test_reproducible_and_valid_timing(self):
        a=make_strokes('Hallo Welt!',42); b=make_strokes('Hallo Welt!',42)
        self.assertEqual(a,b)
        times=[p['t_ms'] for p in a['strokes']]
        self.assertEqual(times,sorted(times))
        self.assertTrue(any(p['pen_down'] for p in a['strokes']))

    def test_german_transliteration(self):
        self.assertEqual(expand_text('Grüße ÄÖÜ'), 'Gruesse AeOeUe')
        data=make_strokes('Grüße',1)
        self.assertEqual(data['text'],'Grüße')

    def test_svg_and_multiline(self):
        data=make_strokes('one\ntwo',4)
        svg=svg_content(data)
        self.assertIn('<svg',svg); self.assertIn('<path',svg)
        self.assertGreater(data['canvas']['height'],44)

    def test_png_falls_back_when_cairo_system_library_is_missing(self):
        data=make_strokes('Hallo', 4)
        svg=svg_content(data)
        def missing_cairo(**kwargs):
            raise OSError('libcairo missing')
        broken_cairosvg=types.SimpleNamespace(svg2png=missing_cairo)
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            sys.modules, {'cairosvg': broken_cairosvg}
        ):
            output=Path(directory) / 'handwriting.png'
            thick_output=Path(directory) / 'thick.png'
            render_png(svg, output, width=320)
            render_png(svg.replace('stroke-width="0.72"', 'stroke-width="2.2"'), thick_output, width=320)
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 0)
            from PIL import Image
            def dark_pixels(path):
                return sum(pixel < 100 for pixel in Image.open(path).convert('L').tobytes())
            self.assertGreater(dark_pixels(thick_output), dark_pixels(output))

if __name__=='__main__': unittest.main()
