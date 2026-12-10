"""test_errors.collect_errors 的契约：存够 limit 张、文件名带真值和预测。"""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from captcha_net import CaptchaNet
from test_errors import collect_errors, find_latest_params

OUT_DIR = Path(__file__).resolve().parents[1] / "runs" / "_smoke_errors"


class CollectErrorsTest(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(OUT_DIR, ignore_errors=True)
        self.net = CaptchaNet(input_dim=(1, 16, 40))
        rng = np.random.default_rng(0)
        self.x = rng.random((16, 1, 16, 40))
        self.t = rng.integers(0, 10, (16, 4))

    def tearDown(self):
        shutil.rmtree(OUT_DIR, ignore_errors=True)

    def test_saves_at_most_limit(self):
        result = collect_errors(self.net, self.x, self.t, OUT_DIR, limit=5)
        self.assertEqual(result["scanned"], 16)
        self.assertLessEqual(result["saved"], 5)
        self.assertEqual(len(list(OUT_DIR.glob("*.png"))), result["saved"])
        self.assertTrue((OUT_DIR / "report.txt").is_file())

    def test_filenames_carry_truth_and_prediction(self):
        collect_errors(self.net, self.x, self.t, OUT_DIR, limit=3)
        for path in sorted(OUT_DIR.glob("*.png")):
            parts = path.stem.split("_")
            self.assertEqual(len(parts), 3, path.name)          # 序号_真值_预测
            self.assertEqual(len(parts[1]), 4)
            self.assertEqual(len(parts[2]), 4)


class FindLatestParamsTest(unittest.TestCase):
    """用 workspace 内的临时目录，避免系统 Temp 在沙箱里清理失败。"""

    BASE = Path(__file__).resolve().parents[1] / "runs" / "_smoke_find"

    def setUp(self):
        shutil.rmtree(self.BASE, ignore_errors=True)
        self.BASE.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.BASE, ignore_errors=True)

    def test_none_when_no_runs(self):
        self.assertIsNone(find_latest_params(self.BASE))

    def test_picks_newest(self):
        older = self.BASE / "a" / "params.pkl"
        newer = self.BASE / "b" / "params.pkl"
        older.parent.mkdir()
        newer.parent.mkdir()
        older.write_bytes(b"x")
        newer.write_bytes(b"x")
        os.utime(older, (1_600_000_000, 1_600_000_000))
        os.utime(newer, (1_600_000_100, 1_600_000_100))
        self.assertEqual(find_latest_params(self.BASE), newer)

    def test_skips_underscore_dirs(self):
        hidden = self.BASE / "_demo" / "params.pkl"
        hidden.parent.mkdir()
        hidden.write_bytes(b"x")
        os.utime(hidden, (1_700_000_000, 1_700_000_000))
        self.assertIsNone(find_latest_params(self.BASE))


if __name__ == "__main__":
    unittest.main()
