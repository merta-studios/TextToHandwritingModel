import unittest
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

if __name__=='__main__': unittest.main()
