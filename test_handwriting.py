import unittest
from handwriting import make_strokes, svg_content, expand_text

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

if __name__=='__main__': unittest.main()
