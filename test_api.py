import unittest
from fastapi.testclient import TestClient
from api import app

class APIStyleTests(unittest.TestCase):
    def setUp(self): self.client=TestClient(app)

    def test_health(self):
        r=self.client.get('/v1/health')
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()['style_dimensions'],64)

    def test_strokes_style_profile_roundtrip_to_generation(self):
        samples=[
            {'char':'a','strokes':[[[2,10],[4,6],[7,6],[8,10],[7,13]]]},
            {'char':'e','strokes':[[[2,10],[8,9],[7,7],[4,7],[2,10],[3,13],[7,13]]]},
            {'char':'l','strokes':[[[4,4],[4,13]]]},
        ]
        style=self.client.post('/v1/style/strokes',json={'samples':samples})
        self.assertEqual(style.status_code,200,style.text)
        profile=style.json()
        self.assertEqual(profile['format'],'texttohandwriting-style-v1')
        self.assertEqual(len(profile['embedding']),64)
        result=self.client.post('/v1/generate',json={'text':'Hello','style_profile':profile,'seed':9,'candidates':2})
        self.assertEqual(result.status_code,200,result.text)
        payload=result.json()
        self.assertEqual(payload['stroke_data']['text'],'Hello')
        self.assertGreater(len(payload['stroke_data']['strokes']),30)
        self.assertIn('<svg',payload['preview_svg'])

    def test_profiles_from_multiple_lines_merge_by_distinct_character(self):
        samples=[
            {'char':'a','strokes':[[[2,10],[4,6],[7,6],[8,10],[7,13]]]},
            {'char':'e','strokes':[[[2,10],[8,9],[7,7],[4,7],[2,10],[3,13],[7,13]]]},
        ]
        first=self.client.post('/v1/style/strokes',json={'samples':samples}).json()
        second=self.client.post('/v1/style/strokes',json={'samples':[samples[0],{'char':'l','strokes':[[[4,4],[4,13]]]}]}).json()
        merged=self.client.post('/v1/style/merge',json={'profiles':[first,second]})
        self.assertEqual(merged.status_code,200,merged.text)
        self.assertEqual(merged.json()['reference_chars'],['a','e','l'])
        self.assertEqual(len(merged.json()['samples']),3)

    def test_image_with_transcript_builds_style_profile(self):
        with open('examples/uji_handwriting.png','rb') as image:
            r=self.client.post('/v1/style/image',files={'image':('sample.png',image,'image/png')},
                               data={'transcript':'Hallo Welt! Guten Morgen.'})
        self.assertEqual(r.status_code,200,r.text)
        profile=r.json()
        self.assertEqual(len(profile['embedding']),64)
        self.assertGreaterEqual(len(profile['samples']),10)

    def test_rejects_bad_style_points(self):
        r=self.client.post('/v1/style/strokes',json={'samples':[{'char':'A','strokes':[]}]})
        self.assertEqual(r.status_code,422)

if __name__=='__main__': unittest.main()
