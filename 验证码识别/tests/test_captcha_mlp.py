"""CaptchaTwoLayerNet 的形状、梯度与学习能力测试。"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from captcha_mlp import CaptchaTwoLayerNet


def batch(n=4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((n, 1, 32, 120)), rng.integers(0, 10, (n, 4))


class ShapeTest(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.net = CaptchaTwoLayerNet()
        self.x, self.t = batch()

    def test_predict_shape(self):
        self.assertEqual(self.net.predict(self.x).shape, (4, 40))

    def test_loss_is_finite_positive(self):
        loss = self.net.loss(self.x, self.t)
        self.assertTrue(np.isfinite(loss))
        self.assertGreater(loss, 0.0)

    def test_gradient_shapes_match_params(self):
        grads = self.net.gradient(self.x, self.t)
        self.assertEqual(set(grads), set(self.net.params))
        for name, value in grads.items():
            self.assertEqual(value.shape, self.net.params[name].shape, name)

    def test_accuracy_is_one_when_labels_come_from_predictions(self):
        predicted = self.net.predict(self.x).reshape(4, 4, 10).argmax(axis=2)
        self.assertEqual(self.net.accuracy(self.x, predicted), 1.0)

    def test_one_wrong_position_counts_as_wrong(self):
        predicted = self.net.predict(self.x).reshape(4, 4, 10).argmax(axis=2)
        predicted[0, 2] = (predicted[0, 2] + 1) % 10
        self.assertAlmostEqual(self.net.accuracy(self.x, predicted), 0.75)

    def test_rejects_wrong_input_size(self):
        with self.assertRaises(ValueError):
            self.net.predict(np.zeros((2, 1, 28, 28)))


class GradientCheckTest(unittest.TestCase):
    def test_backprop_matches_numerical_gradient(self):
        """鱼书 ch04 的 gradient_check，用极小的网络才跑得动。"""
        np.random.seed(1)
        net = CaptchaTwoLayerNet(input_dim=(1, 2, 2), length=4, num_classes=10, hidden_size=3)
        rng = np.random.default_rng(0)
        x = rng.random((2, 1, 2, 2))
        t = rng.integers(0, 10, (2, 4))

        numeric = net.numerical_gradient(x, t)
        analytic = net.gradient(x, t)
        for name in analytic:
            np.testing.assert_allclose(analytic[name], numeric[name], rtol=1e-4, atol=1e-6)


class OverfitTest(unittest.TestCase):
    def test_eight_samples(self):
        """8 张图必须能训到全对：学不动就是层连接或 reshape 错了。"""
        np.random.seed(2)
        net = CaptchaTwoLayerNet()
        rng = np.random.default_rng(0)
        x = rng.random((8, 1, 32, 120))
        t = rng.integers(0, 10, (8, 4))

        first = net.loss(x, t)
        for _ in range(300):
            grads = net.gradient(x, t)
            for name, param in net.params.items():
                param -= 0.1 * grads[name]

        self.assertEqual(net.accuracy(x, t), 1.0)
        self.assertLess(net.loss(x, t), first * 0.1)


if __name__ == "__main__":
    unittest.main()
