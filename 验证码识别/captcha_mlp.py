"""两层全连接网络：把鱼书的 TwoLayerNet 改造成「四个字符位置」的版本。

与 ``ch05/two_layer_net.py`` 的差异只有三处，其余逐行对应：

1. 输入尺寸 784 → 3840（32×120 整图摊平），所以 ``predict`` 里多一次 reshape；
2. 输出尺寸 10 → 40（4 个位置 × 10 类），所以 ``loss`` 里多两次 reshape；
3. ``accuracy`` 从「这一个标签对不对」变成「四个位置全对才算对」。

对外接口与 :class:`captcha_net.CaptchaNet` 完全一致（predict / loss / accuracy /
gradient），所以训练脚本可以无差别替换模型：先用这个把学习闭环跑通，再换成卷积版。
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from common.gradient import numerical_gradient
from common.layers import Affine, Relu, SoftmaxWithLoss

DEFAULT_INPUT_DIM = (1, 32, 120)


class CaptchaTwoLayerNet:
    """``(N,1,32,120)`` -> 分数 ``(N,40)``；``predict`` 不做 softmax，与书一致。"""

    def __init__(
        self,
        input_dim: tuple[int, int, int] = DEFAULT_INPUT_DIM,
        length: int = 4,
        num_classes: int = 10,
        hidden_size: int = 100,
        weight_init_std: float = 0.01,
    ) -> None:
        self.input_dim = tuple(input_dim)
        self.input_size = int(np.prod(self.input_dim))
        self.length = length
        self.num_classes = num_classes
        self.output_size = length * num_classes

        # 初始化权重（与书一致：统一 std、全局随机源）
        self.params: dict[str, np.ndarray] = {}
        self.params["W1"] = weight_init_std * np.random.randn(self.input_size, hidden_size)
        self.params["b1"] = np.zeros(hidden_size)
        self.params["W2"] = weight_init_std * np.random.randn(hidden_size, self.output_size)
        self.params["b2"] = np.zeros(self.output_size)

        # 生成层
        self.layers = OrderedDict()
        self.layers["Affine1"] = Affine(self.params["W1"], self.params["b1"])
        self.layers["Relu1"] = Relu()
        self.layers["Affine2"] = Affine(self.params["W2"], self.params["b2"])

        self.lastLayer = SoftmaxWithLoss()

    def _flatten(self, x: np.ndarray) -> np.ndarray:
        flat = x.reshape(x.shape[0], -1)
        if flat.shape[1] != self.input_size:
            raise ValueError(
                f"输入展平后应为 {self.input_size} 维，实际 {flat.shape[1]} 维；"
                f"请检查 input_dim 与图像尺寸是否一致"
            )
        return flat

    def predict(self, x: np.ndarray) -> np.ndarray:
        """返回未过 softmax 的分数，形状 ``(N, length*num_classes)``。"""
        out = self._flatten(x)
        for layer in self.layers.values():
            out = layer.forward(out)
        return out

    def loss(self, x: np.ndarray, t: np.ndarray) -> float:
        """交叉熵：``(N,4,10)`` 摊平成 ``(N*4,10)``，等价于按字符平均。"""
        score = self.predict(x)
        return float(self.lastLayer.forward(score.reshape(-1, self.num_classes), t.reshape(-1)))

    def accuracy(self, x: np.ndarray, t: np.ndarray) -> float:
        """整图准确率：四位全对才算对。"""
        score = self.predict(x)
        predicted = np.argmax(score.reshape(-1, self.length, self.num_classes), axis=2)
        return float(np.mean((predicted == t).all(axis=1)))

    def numerical_gradient(self, x: np.ndarray, t: np.ndarray) -> dict[str, np.ndarray]:
        """数值微分（鱼书 ch04）。参数一多就慢得离谱，只用于小样本校验。"""
        loss_W = lambda _W: self.loss(x, t)

        grads: dict[str, np.ndarray] = {}
        grads["W1"] = numerical_gradient(loss_W, self.params["W1"])
        grads["b1"] = numerical_gradient(loss_W, self.params["b1"])
        grads["W2"] = numerical_gradient(loss_W, self.params["W2"])
        grads["b2"] = numerical_gradient(loss_W, self.params["b2"])
        return grads

    def gradient(self, x: np.ndarray, t: np.ndarray) -> dict[str, np.ndarray]:
        """反向传播。``lastLayer`` 输出 ``(N*4,10)``，先 reshape 回 ``(N,40)`` 再回传。"""
        # forward
        self.loss(x, t)

        # backward
        dout = self.lastLayer.backward(1)
        dout = dout.reshape(x.shape[0], -1)

        layers = list(self.layers.values())
        layers.reverse()
        for layer in layers:
            dout = layer.backward(dout)

        grads: dict[str, np.ndarray] = {}
        grads["W1"], grads["b1"] = self.layers["Affine1"].dW, self.layers["Affine1"].db
        grads["W2"], grads["b2"] = self.layers["Affine2"].dW, self.layers["Affine2"].db
        return grads


if __name__ == "__main__":
    np.random.seed(0)
    net = CaptchaTwoLayerNet()
    x = np.random.rand(2, 1, 32, 120)
    print("输入:", x.shape, "-> 分数:", net.predict(x).shape)
    print("参数:", {k: v.shape for k, v in net.params.items()})
    print("参数总量:", f"{sum(v.size for v in net.params.values()):,}")
