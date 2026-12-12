"""CaptchaNet 的装配契约：层的顺序、每层的输出形状、参数量。

不测 loss/gradient —— 这个文件里还没有它们。
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from captcha_net import CaptchaNet

# OrderedDict 的键顺序 = forward 的执行顺序
EXPECTED_LAYERS = [
    "Conv1",
    "Relu1",
    "Pool1",
    "Conv2",
    "Relu2",
    "Conv3",
    "Relu3",
    "Affine4",
    "BatchNorm1",
    "Relu4",
    "Affine5",
]


def batch(n=4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((n, 1, 32, 120))


class AssemblyTest(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.net = CaptchaNet()

    def test_layer_order_is_forward_order(self):
        self.assertEqual(list(self.net.layers), EXPECTED_LAYERS)

    def test_forward_shape(self):
        self.assertEqual(self.net.forward(batch()).shape, (4, 40))

    def test_predict_shape_and_probabilities(self):
        probs = self.net.predict(batch())
        self.assertEqual(probs.shape, (4, 4, 10))
        np.testing.assert_allclose(probs.sum(axis=2), 1.0, rtol=1e-6)

    def test_shape_flow_through_layers(self):
        """每一层的输出形状，和手算的尺寸算术对上。"""
        x = batch(2)
        shapes = {}
        for name, layer in self.net.layers.items():
            x = layer.forward(x)
            shapes[name] = x.shape

        self.assertEqual(shapes["Conv1"], (2, 16, 32, 120))
        self.assertEqual(shapes["Pool1"], (2, 16, 16, 60))
        self.assertEqual(shapes["Conv2"], (2, 32, 16, 60))
        self.assertEqual(shapes["Conv3"], (2, 64, 16, 60))
        self.assertEqual(shapes["Affine4"], (2, 128))
        self.assertEqual(shapes["BatchNorm1"], (2, 128))
        self.assertEqual(shapes["Affine5"], (2, 40))

    def test_flat_size_matches_manual_arithmetic(self):
        # 32x120 -> conv -> pool -> conv -> conv(64) -> 16x60，再乘 64 个通道
        self.assertEqual(self.net.flat_size, 64 * 16 * 60)

    def test_param_shapes(self):
        expected = {
            "W1": (16, 1, 3, 3),
            "b1": (16,),
            "W2": (32, 16, 3, 3),
            "b2": (32,),
            "W3": (64, 32, 3, 3),
            "b3": (64,),
            "W4": (61440, 128),
            "b4": (128,),
            "gamma1": (128,),
            "beta1": (128,),
            "W5": (128, 40),
            "b5": (40,),
        }
        self.assertEqual({k: v.shape for k, v in self.net.params.items()}, expected)

    def test_params_are_the_ones_layers_hold(self):
        """层里拿到的必须是同一份数组，否则后面更新参数时层看不到变化。"""
        self.assertIs(self.net.layers["Conv1"].W, self.net.params["W1"])
        self.assertIs(self.net.layers["Conv3"].W, self.net.params["W3"])
        self.assertIs(self.net.layers["Affine5"].W, self.net.params["W5"])

    def test_custom_input_size(self):
        net = CaptchaNet(input_dim=(1, 16, 40))
        x = np.random.rand(2, 1, 16, 40)
        self.assertEqual(net.forward(x).shape, (2, 40))
        # 16x40 -> pool -> 8x20 -> conv(64) -> 8x20，再乘 64 个通道
        self.assertEqual(net.flat_size, 64 * 8 * 20)

    def test_custom_num_classes(self):
        """数字+字母 36 类时，输出维度和 predict 形状要跟着变。"""
        net = CaptchaNet(num_classes=36)
        self.assertEqual(net.forward(batch()).shape, (4, 4 * 36))
        self.assertEqual(net.predict(batch()).shape, (4, 4, 36))


class LearningTest(unittest.TestCase):
    """补上 loss/gradient/accuracy 之后的契约：学得动、梯度对、口径对。"""

    def setUp(self):
        np.random.seed(0)
        self.net = CaptchaNet(input_dim=(1, 16, 40))
        rng = np.random.default_rng(0)
        self.x = rng.random((3, 1, 16, 40))
        self.t = rng.integers(0, 10, (3, 4))

    def test_accuracy_counts_whole_word(self):
        predicted = np.argmax(self.net.forward(self.x).reshape(-1, 4, 10), axis=2)
        self.assertEqual(self.net.accuracy(self.x, predicted), 1.0)

        predicted[0, 2] = (predicted[0, 2] + 1) % 10   # 只错一位
        self.assertAlmostEqual(self.net.accuracy(self.x, predicted), 2 / 3)

    def test_accuracy_with_36_classes(self):
        """accuracy 里不能硬编码类别数，36 类也要算对。"""
        net = CaptchaNet(input_dim=(1, 16, 40), num_classes=36)
        x = np.random.default_rng(0).random((2, 1, 16, 40))
        predicted = np.argmax(net.forward(x).reshape(-1, 4, 36), axis=2)
        self.assertEqual(net.accuracy(x, predicted), 1.0)

    def test_gradient_matches_numeric(self):
        grads = self.net.gradient(self.x, self.t)

        def numeric(name, index, eps=1e-5):
            param = self.net.params[name]
            old = param[index]
            param[index] = old + eps
            plus = self.net.loss(self.x, self.t)
            param[index] = old - eps
            minus = self.net.loss(self.x, self.t)
            param[index] = old
            return (plus - minus) / (2 * eps)

        for name, index in (("W1", (3, 0, 1, 2)), ("W2", (5, 2, 1, 1))):
            self.assertAlmostEqual(numeric(name, index), grads[name][index], delta=1e-4)

    def test_overfit_eight_samples(self):
        rng = np.random.default_rng(0)
        x = rng.random((8, 1, 16, 40))
        t = rng.integers(0, 10, (8, 4))
        net = CaptchaNet(input_dim=(1, 16, 40))

        for _ in range(200):
            grads = net.gradient(x, t)
            for name, param in net.params.items():
                param -= 0.1 * grads[name]

        self.assertEqual(net.accuracy(x, t), 1.0)


if __name__ == "__main__":
    unittest.main()
