"""train.py 的冒烟测试：极小数据跑 1 个 epoch，确认流程能走通并落盘。"""

import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import train

OUT_DIR = Path(__file__).resolve().parents[1] / "runs" / "_smoke_test"


class TrainSmokeTest(unittest.TestCase):
    def test_one_epoch_cnn(self):
        shutil.rmtree(OUT_DIR, ignore_errors=True)
        try:
            summary = train.main(
                [
                    "--model", "cnn",
                    "--train-size", "64",
                    "--val-size", "32",
                    "--test-size", "32",
                    "--epochs", "1",
                    "--out", str(OUT_DIR),
                ]
            )
            self.assertEqual(len(summary["history"]), 1)
            self.assertTrue(0.0 <= summary["best_val_acc"] <= 1.0)
            self.assertTrue(0.0 <= summary["test_acc"] <= 1.0)
            self.assertTrue((OUT_DIR / "params.pkl").is_file())
            self.assertTrue((OUT_DIR / "history.json").is_file())
        finally:
            shutil.rmtree(OUT_DIR, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
