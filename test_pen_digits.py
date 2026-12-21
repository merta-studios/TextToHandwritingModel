import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from training.data import Sample
from training.pen_digits import SOURCE, load_pendigits


class PendigitsSplitTests(unittest.TestCase):
    def _reference(self, writer="UJI_W01", pool="trn"):
        return Sample(
            char="1", writer=writer, rep=1, pool=pool,
            strokes=[np.asarray([[6.8, 5.0], [6.8, 12.7]], dtype=float)],
        )

    def _dataset(self, directory, rows):
        directory = Path(directory)
        points = np.zeros((len(rows), 4, 2), dtype=float)
        stroke_ids = np.zeros((len(rows), 4), dtype=int)
        meta = []
        for i, row in enumerate(rows):
            points[i] = [[0, 0], [10, 0], [10, 10], [0, 10]]
            stroke_ids[i] = [0, 0, 1, 1]
            meta.append({
                "source": SOURCE, "writer": row["writer"], "split": row["split"],
                "char": "1", "n_points": 4, "rep": 1,
            })
        np.savez(directory / "dataset.npz", pts=points, stroke_ids=stroke_ids)
        (directory / "meta.json").write_text(json.dumps(meta))
        return directory

    def test_valid_additional_source_preserves_its_split(self):
        with tempfile.TemporaryDirectory() as directory:
            data = self._dataset(directory, [{"writer": "PD_tra_W01", "split": "train"}])
            samples = load_pendigits([self._reference()], data_dir=data)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].split, "train")
        self.assertEqual(samples[0].source, SOURCE)

    def test_writer_cannot_occur_in_two_pendigits_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            data = self._dataset(directory, [
                {"writer": "PD_tra_W01", "split": "train"},
                {"writer": "PD_tra_W01", "split": "val"},
            ])
            with self.assertRaisesRegex(ValueError, "multiple splits"):
                load_pendigits([self._reference()], data_dir=data)

    def test_writer_cannot_conflict_with_uji_split(self):
        with tempfile.TemporaryDirectory() as directory:
            # UJI_W05 is a validation writer by default in training.data.
            reference = self._reference(writer="UJI_W05")
            self.assertEqual(reference.split, "val")
            data = self._dataset(directory, [{"writer": "UJI_W05", "split": "train"}])
            with self.assertRaisesRegex(ValueError, "conflicts with UJI splits"):
                load_pendigits([reference], data_dir=data)


if __name__ == "__main__":
    unittest.main()
