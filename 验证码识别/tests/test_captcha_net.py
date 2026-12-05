"""CaptchaNet 的形状契约、梯度正确性与过拟合能力测试。"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from captcha_net import CaptchaNet


def batch(n=4, seed=0, height=32, width=120):
    rng = np.random.default_rng(seed)
    return rng.random((n, 1, height, width)), rng.integers(0, 10, (n, 4))


class ShapeTest(unittest.TestCase):
    def test_default_forward_shapes(self):
        x, t = batch()
        net = CaptchaNet(seed=0)
        score = net.forward(x)
        self.assertEqual(score.shape, (4, 40))
        probs = net.predict(x)
        self.assertEqual(probs.shape, (4, 4, 10))
        np.testing.assert_allclose(probs.sum(axis=2), 1.0, rtol=1e-6)

    def test_flat_size_matches_manual_arithmetic(self):
        # 32x120 --conv(3,pad1)--> 32x120 --pool--> 16x60 --conv--> 16x60 --pool--> 8x30
        net = CaptchaNet(seed=0)
        self.assertEqual(net.flat_size, 32 * 8 * 30)

    def test_param_count(self):
        net = CaptchaNet(seed=0)
        self.assertEqual(net.num_params(), 993_128)
        self.assertEqual(net.params["W4"].shape, (128, 40))

    def test_loss_is_finite_positive(self):
        x, t = batch()
        net = CaptchaNet(seed=0)
        loss = net.loss(x, t)
        self.assertTrue(np.isfinite(loss))
        self.assertGreater(loss, 0.0)

    def test_gradient_shapes_match_params(self):
        x, t = batch()
        net = CaptchaNet(seed=0)
        grads = net.gradient(x, t)
        self.assertEqual(set(grads), set(net.params))
        for name, value in grads.items():
            self.assertEqual(value.shape, net.params[name].shape, name)


class GradientTest(unittest.TestCase):
    """用数值微分校验反向传播——对应鱼书 ch05 的 gradient_check。"""

    def setUp(self):
        self.net = CaptchaNet(input_dim=(1, 16, 40), seed=3)
        self.x, self.t = batch(3, seed=2, height=16, width=40)
        self.grads = self.net.gradient(self.x, self.t)

    def _numeric(self, name, index, eps=1e-3):
        param = self.net.params[name]
        original = param[index]
        param[index] = original + eps
        plus = self.net.loss(self.x, self.t)
        param[index] = original - eps
        minus = self.net.loss(self.x, self.t)
        param[index] = original
        return (plus - minus) / (2 * eps)

    def test_matches_numeric_on_output_layer(self):
        for index in [(3, 17), (0, 39)]:
            numeric = self._numeric("W4", index)
            analytic = self.grads["W4"][index]
            self.assertAlmostEqual(numeric, analytic, delta=1e-4)

    def test_matches_numeric_on_hidden_layer(self):
        numeric = self._numeric("W3", (10, 7))
        analytic = self.grads["W3"][(10, 7)]
        self.assertAlmostEqual(numeric, analytic, delta=1e-4)


class LearningTest(unittest.TestCase):
    def test_overfit_eight_samples(self):
        """8 张图必须能训到全对：记不住就是层连接或 reshape 错了，不是模型太小。"""
        rng = np.random.default_rng(0)
        x = rng.random((8, 1, 16, 40))
        t = rng.integers(0, 10, (8, 4))
        net = CaptchaNet(input_dim=(1, 16, 40), seed=1)

        first = net.loss(x, t)
        for _ in range(200):
            grads = net.gradient(x, t)
            for name, param in net.params.items():
                param -= 0.1 * grads[name]

        self.assertEqual(net.accuracy(x, t), 1.0)
        self.assertLess(net.loss(x, t), first * 0.1)

    def test_save_load_roundtrip(self):
        x, _ = batch(2, seed=5, height=16, width=40)
        net = CaptchaNet(input_dim=(1, 16, 40), seed=7)
        before = net.predict(x)

        fd, path = tempfile.mkstemp(suffix=".pkl")
        os.close(fd)
        try:
            net.save_params(path)

            other = CaptchaNet(input_dim=(1, 16, 40), seed=99)
            self.assertFalse(np.allclose(before, other.predict(x), atol=1e-3))

            other.load_params(path)
            np.testing.assert_allclose(before, other.predict(x), rtol=0, atol=1e-6)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass


if __name__ == "__main__":
    unittest.main()
