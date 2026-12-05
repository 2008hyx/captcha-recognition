"""训练流程的端到端冒烟测试：能跑完、能落盘、指标在合理区间。"""

import contextlib
import io
import json
import shutil
import sys
import uuid
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import train

TMP_ROOT = Path(__file__).resolve().parents[1] / ".tmp"
TMP_ROOT.mkdir(exist_ok=True)


def unique_dir(prefix: str) -> Path:
    """用普通 mkdir 而不是 mkdtemp：mkdtemp 会建出受限 ACL 的目录，沙箱里写不进。"""
    path = TMP_ROOT / f"{prefix}-{uuid.uuid4().hex[:8]}"
    path.mkdir()
    return path


class TrainSmokeTest(unittest.TestCase):
    def test_end_to_end(self):
        out = unique_dir("train")
        self.addCleanup(lambda: shutil.rmtree(out, ignore_errors=True))

        with contextlib.redirect_stdout(io.StringIO()):
            code = train.main(
                [
                    "--model",
                    "mlp",
                    "--epochs",
                    "2",
                    "--batch-size",
                    "16",
                    "--train-size",
                    "64",
                    "--val-size",
                    "16",
                    "--test-size",
                    "16",
                    "--out",
                    str(out),
                ]
            )

        self.assertEqual(code, 0)
        self.assertTrue((out / "params.pkl").is_file())

        history = json.loads((out / "history.json").read_text(encoding="utf-8"))
        self.assertEqual(len(history), 2)
        for record in history:
            self.assertGreaterEqual(record["val_accuracy"], 0.0)
            self.assertLessEqual(record["val_accuracy"], 1.0)

        config = json.loads((out / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["model"]["model"], "mlp")
        self.assertEqual(config["model"]["input_dim"], [1, 32, 120])

    def test_rejects_oversized_split(self):
        out = unique_dir("train")
        self.addCleanup(lambda: shutil.rmtree(out, ignore_errors=True))

        with self.assertRaises(ValueError):
            train.main(
                [
                    "--epochs",
                    "1",
                    "--train-size",
                    "60000",
                    "--val-size",
                    "1000",
                    "--test-size",
                    "8",
                    "--out",
                    str(out),
                ]
            )


if __name__ == "__main__":
    unittest.main()


class OptimizerTest(unittest.TestCase):
    def test_unknown_optimizer_rejected(self):
        with self.assertRaises(ValueError):
            train.make_optimizer("rmsprop?", 0.1)

    def test_sgd_update_changes_params(self):
        params = {"W": np.zeros((3, 3)), "b": np.zeros(3)}
        grads = {"W": np.ones((3, 3)), "b": np.ones(3)}
        train.make_optimizer("sgd", 0.1).update(params, grads)
        np.testing.assert_allclose(params["W"], -0.1)
        np.testing.assert_allclose(params["b"], -0.1)
