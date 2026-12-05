"""推理接口的测试：存下来的参数能恢复成可用的模型。"""

import sys
import uuid
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import checkpoint
import predict
from captcha_mlp import CaptchaTwoLayerNet

TMP_ROOT = Path(__file__).resolve().parents[1] / ".tmp"
TMP_ROOT.mkdir(exist_ok=True)


class PredictTest(unittest.TestCase):
    def test_load_model_and_predict_text(self):
        np.random.seed(0)
        net = CaptchaTwoLayerNet(input_dim=(1, 2, 2), hidden_size=4)
        config = {
            "model": "mlp",
            "input_dim": [1, 2, 2],
            "length": 4,
            "charset": "0123456789",
            "hidden_size": 4,
            "seed": 0,
        }

        path = TMP_ROOT / f"predict-{uuid.uuid4().hex[:8]}.pkl"
        self.addCleanup(lambda: path.exists() and path.unlink())
        checkpoint.save_params(path, net, config)

        loaded, loaded_config = predict.load_model(path)
        text = predict.predict_array(loaded, loaded_config, np.random.rand(2, 2))

        self.assertEqual(len(text), 4)
        self.assertTrue(text.isdigit())

    def test_batch_input_also_accepted(self):
        np.random.seed(0)
        net = CaptchaTwoLayerNet(input_dim=(1, 2, 2), hidden_size=4)
        config = {"charset": "0123456789"}

        single = predict.predict_array(net, config, np.random.rand(2, 2))
        batched = predict.predict_array(net, config, np.random.rand(1, 2, 2))
        self.assertEqual(len(single), 4)
        self.assertEqual(len(batched), 4)


if __name__ == "__main__":
    unittest.main()
