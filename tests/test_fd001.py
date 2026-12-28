import io
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from cmapss import data
from cmapss.features import feature_table
from scripts.fetch_fd001 import FILES, unpack


def line(engine, cycle, value=1):
    return f"{engine}  {cycle}  " + " ".join([str(value)] * 24) + "  \n"


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "sample.txt"

    def test_read_and_align(self):
        self.path.write_text(line(2, 1) + line(1, 2) + line(1, 1))
        x = data.read_trajectories(self.path, 2)
        self.assertEqual(x.shape, (3, 26))
        self.path.write_text("30\n31\n")
        y = data.test_endpoints(x.iloc[::-1], self.path)
        self.assertEqual(y.cycle.tolist(), [2, 1])
        self.assertEqual(y.failure_30.tolist(), [1, 0])
        self.path.write_text("30\n")
        with self.assertRaises(ValueError):
            data.test_endpoints(x, self.path)

    def test_bad_rows(self):
        for text in [
            line(1, 1) * 2,
            line(1, 2),
            line(1, 1, "nan"),
            line(1, 1, "inf"),
            "1 1 4\n",
        ]:
            with self.subTest(text=text):
                self.path.write_text(text)
                with self.assertRaises(ValueError):
                    data.read_trajectories(self.path, 1)

    def test_labels(self):
        x = pd.DataFrame({"engine_id": [1] * 32 + [2, 2], "cycle": [*range(1, 33), 1, 2]})
        labels = data.training_targets(x)
        self.assertEqual(labels.rul.tolist(), [*range(31, 0, -1), 1])
        self.assertEqual(labels.failure_30.tolist(), [0] + [1] * 31)

    def test_no_future_or_engine_leakage(self):
        x = pd.DataFrame(
            {
                "engine_id": [1, 1, 1, 1, 2],
                "cycle": [1, 2, 3, 4, 1],
                "sensor_1": [2, 4, 8, 10, 90],
                "rul": [9, 8, 7, 6, 8],
            }
        )
        f = feature_table(x, ["sensor_1"], (3,))
        self.assertNotIn("rul", f)
        self.assertEqual(f.sensor_1_slope_3.tolist(), [0, 2, 3, 3, 0])
        self.assertEqual(f.sensor_1_mean_3.tolist(), [2, 3, 14 / 3, 22 / 3, 90])
        x.loc[3, "sensor_1"] = 10000
        g = feature_table(x, ["sensor_1"], (3,))
        pd.testing.assert_frame_equal(f.drop(3), g.drop(3))

    def test_extraction_is_selective(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            for name in FILES:
                archive.writestr("nested/" + name, "synthetic")
            archive.writestr("../unexpected.txt", "unused")
        dest = self.root / "raw"
        unpack(buf.getvalue(), dest)
        self.assertEqual(set(p.name for p in dest.iterdir()), set(FILES))
        self.assertFalse((self.root / "unexpected.txt").exists())
        (dest / FILES[0]).write_text("different")
        with self.assertRaises(FileExistsError):
            unpack(buf.getvalue(), dest)
