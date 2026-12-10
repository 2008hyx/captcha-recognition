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


class EarlyStopTest(unittest.TestCase):
    def test_patience_zero_never_stops(self):
        self.assertFalse(train.should_stop(100, 0))

    def test_stops_when_counter_reaches_patience(self):
        self.assertFalse(train.should_stop(1, 2))
        self.assertTrue(train.should_stop(2, 2))
        self.assertTrue(train.should_stop(3, 2))

    def test_char_accuracy_is_between_zero_and_one(self):
        import numpy as np

        from captcha_net import CaptchaNet

        np.random.seed(0)
        net = CaptchaNet(input_dim=(1, 16, 40))
        rng = np.random.default_rng(0)
        x = rng.random((4, 1, 16, 40))
        t = rng.integers(0, 10, (4, 4))
        value = train.char_accuracy(net, x, t)
        self.assertGreaterEqual(value, 0.0)
        self.assertLessEqual(value, 1.0)


    def test_target_accuracy_stops_after_first_epoch(self):
        shutil.rmtree(OUT_DIR, ignore_errors=True)
        try:
            summary = train.main(
                [
                    "--model", "cnn",
                    "--train-size", "64",
                    "--val-size", "32",
                    "--test-size", "32",
                    "--epochs", "5",
                    "--target-acc", "0.0",      # 0 一定达到，第一轮就该停
                    "--out", str(OUT_DIR),
                ]
            )
            self.assertEqual(len(summary["history"]), 1)
            self.assertIn("目标", summary["stop_reason"])
        finally:
            shutil.rmtree(OUT_DIR, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
