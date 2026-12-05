"""参数存取的测试：往返一致、原地写回（层的引用不能断）。"""

import sys
import uuid
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import checkpoint
from captcha_mlp import CaptchaTwoLayerNet

TMP_ROOT = Path(__file__).resolve().parents[1] / ".tmp"
TMP_ROOT.mkdir(exist_ok=True)


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.net = CaptchaTwoLayerNet(input_dim=(1, 2, 2), hidden_size=5)
        self.x = np.random.rand(3, 1, 2, 2)
        self.config = {
            "model": "mlp",
            "input_dim": [1, 2, 2],
            "length": 4,
            "charset": "0123456789",
            "hidden_size": 5,
            "seed": 0,
        }

    def _temp_path(self) -> Path:
        path = TMP_ROOT / f"params-{uuid.uuid4().hex[:8]}.pkl"
        self.addCleanup(lambda: path.exists() and path.unlink())
        return path

    def test_save_and_load_roundtrip(self):
        path = self._temp_path()
        checkpoint.save_params(path, self.net, self.config)

        params, config = checkpoint.load_params(path)
        self.assertEqual(config["model"], "mlp")
        self.assertGreater(Path(path).stat().st_size, 0)
        for name, value in self.net.params.items():
            np.testing.assert_array_equal(params[name], value)

    def test_copy_params_restores_predictions(self):
        np.random.seed(1)
        other = CaptchaTwoLayerNet(input_dim=(1, 2, 2), hidden_size=5)
        expected = self.net.predict(self.x)
        self.assertFalse(np.allclose(expected, other.predict(self.x)))

        checkpoint.copy_params(other, self.net.params)
        np.testing.assert_allclose(expected, other.predict(self.x), atol=1e-12)

    def test_copy_params_is_in_place(self):
        """写回必须原地进行，否则层里持有的还是旧数组。"""
        before = self.net.params["W1"]
        checkpoint.copy_params(self.net, {k: v.copy() for k, v in self.net.params.items()})
        self.assertIs(self.net.params["W1"], before)

    def test_rejects_shape_mismatch(self):
        with self.assertRaises(ValueError):
            checkpoint.copy_params(self.net, {"W1": np.zeros((1, 1))})

    def test_rejects_unknown_parameter(self):
        with self.assertRaises(KeyError):
            checkpoint.copy_params(self.net, {"W9": np.zeros(1)})


if __name__ == "__main__":
    unittest.main()
