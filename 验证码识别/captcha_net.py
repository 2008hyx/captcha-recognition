"""多头 CNN：Conv → ReLU → Pool → Conv → ReLU → Pool → Affine → ReLU → Affine。

结构对应《深度学习入门》第 7 章的 SimpleConvNet，只改两处：

1. 多了一层卷积（字符有旋转和位移，单层卷积的表达不够）；
2. 最后一层输出 ``length * num_classes``，再 reshape 成 ``(N, length, num_classes)``，
   四个字符位置各有一个分类头，共享同一个卷积骨干。

输入约定：``(N, 1, H, W)``，默认 ``(N, 1, 32, 120)``，与 CreatImage.make_batch 对齐。
"""

from __future__ import annotations

import pickle
from collections import OrderedDict

import numpy as np

from common.functions import softmax
from common.layers import Affine, Convolution, Pooling, Relu, SoftmaxWithLoss

DEFAULT_INPUT_DIM = (1, 32, 120)
DEFAULT_CONV_PARAM = {"filter_num1": 16, "filter_num2": 32, "filter_size": 3, "pad": 1, "stride": 1}


def _conv_output(size: int, kernel: int, pad: int, stride: int) -> int:
    return (size + 2 * pad - kernel) // stride + 1


class CaptchaNet:
    """``(N,1,32,120)`` -> ``(N,4,10)`` 的概率输出。"""

    def __init__(
        self,
        input_dim: tuple[int, int, int] = DEFAULT_INPUT_DIM,
        length: int = 4,
        num_classes: int = 10,
        conv_param: dict | None = None,
        hidden_size: int = 128,
        seed: int | None = None,
    ) -> None:
        conv_param = dict(DEFAULT_CONV_PARAM if conv_param is None else conv_param)
        rng = np.random.default_rng(seed)
        channels, height, width = input_dim
        kernel = conv_param["filter_size"]
        pad = conv_param["pad"]
        stride = conv_param["stride"]
        fn1 = conv_param["filter_num1"]
        fn2 = conv_param["filter_num2"]

        # 尺寸算术：每次 conv(pad=1, stride=1) 不变，pool(2) 减半。
        h1 = _conv_output(height, kernel, pad, stride)
        w1 = _conv_output(width, kernel, pad, stride)
        h2 = _conv_output(h1 // 2, kernel, pad, stride)
        w2 = _conv_output(w1 // 2, kernel, pad, stride)
        flat = fn2 * (h2 // 2) * (w2 // 2)

        self.input_dim = input_dim
        self.length = length
        self.num_classes = num_classes
        self.flat_size = flat

        # He 初始值（ReLU 配套），对应鱼书 6.2 节。
        self.params: dict[str, np.ndarray] = {}
        self.params["W1"] = rng.standard_normal((fn1, channels, kernel, kernel)) * np.sqrt(
            2.0 / (channels * kernel * kernel)
        )
        self.params["b1"] = np.zeros(fn1)
        self.params["W2"] = rng.standard_normal((fn2, fn1, kernel, kernel)) * np.sqrt(
            2.0 / (fn1 * kernel * kernel)
        )
        self.params["b2"] = np.zeros(fn2)
        self.params["W3"] = rng.standard_normal((flat, hidden_size)) * np.sqrt(2.0 / flat)
        self.params["b3"] = np.zeros(hidden_size)
        self.params["W4"] = rng.standard_normal((hidden_size, length * num_classes)) * np.sqrt(
            2.0 / hidden_size
        )
        self.params["b4"] = np.zeros(length * num_classes)

        self.layers = OrderedDict()
        self.layers["Conv1"] = Convolution(self.params["W1"], self.params["b1"], stride, pad)
        self.layers["Relu1"] = Relu()
        self.layers["Pool1"] = Pooling(pool_h=2, pool_w=2, stride=2)
        self.layers["Conv2"] = Convolution(self.params["W2"], self.params["b2"], stride, pad)
        self.layers["Relu2"] = Relu()
        self.layers["Pool2"] = Pooling(pool_h=2, pool_w=2, stride=2)
        self.layers["Affine3"] = Affine(self.params["W3"], self.params["b3"])
        self.layers["Relu3"] = Relu()
        self.layers["Affine4"] = Affine(self.params["W4"], self.params["b4"])
        self.last_layer = SoftmaxWithLoss()

        # 参数名 → 持有该层 dW/db 的层对象，backward 后从这里取梯度。
        self.param_layers = {
            "W1": self.layers["Conv1"],
            "b1": self.layers["Conv1"],
            "W2": self.layers["Conv2"],
            "b2": self.layers["Conv2"],
            "W3": self.layers["Affine3"],
            "b3": self.layers["Affine3"],
            "W4": self.layers["Affine4"],
            "b4": self.layers["Affine4"],
        }

    # ------------------------------------------------------------------ #
    def forward(self, x: np.ndarray, train_flg: bool = False) -> np.ndarray:
        """返回未过 softmax 的分数，形状 ``(N, length * num_classes)``。"""
        out = x
        for layer in self.layers.values():
            out = layer.forward(out)
        return out

    def predict(self, x: np.ndarray) -> np.ndarray:
        """返回 ``(N, length, num_classes)`` 的概率。"""
        score = self.forward(x, train_flg=False)
        probs = softmax(score.reshape(-1, self.num_classes))
        return probs.reshape(len(x), self.length, self.num_classes)

    def loss(self, x: np.ndarray, t: np.ndarray) -> float:
        """交叉熵：把 (N,4,10) 摊平成 (N*4,10) 再算，等价于「按字符平均」。"""
        score = self.forward(x, train_flg=True)
        labels = t.reshape(-1)
        return float(self.last_layer.forward(score.reshape(-1, self.num_classes), labels))

    def accuracy(self, x: np.ndarray, t: np.ndarray) -> float:
        """整图准确率：四位全对才算对。"""
        predicted = np.argmax(self.predict(x), axis=2)
        return float(np.mean((predicted == t).all(axis=1)))

    def char_accuracy(self, x: np.ndarray, t: np.ndarray) -> float:
        """逐位准确率。"""
        predicted = np.argmax(self.predict(x), axis=2)
        return float(np.mean(predicted == t))

    def gradient(self, x: np.ndarray, t: np.ndarray) -> dict[str, np.ndarray]:
        """反向传播。``last_layer`` 的输出是 (N*4,10)，要 reshape 回 (N, 40) 再往回传。"""
        self.loss(x, t)

        dout = self.last_layer.backward(1)
        dout = dout.reshape(len(x), -1)

        for layer in reversed(list(self.layers.values())):
            dout = layer.backward(dout)

        grads: dict[str, np.ndarray] = {}
        for key, layer in self.param_layers.items():
            grads[key] = layer.dW if key.startswith("W") else layer.db
        return grads

    # ------------------------------------------------------------------ #
    def num_params(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    def param_report(self) -> list[tuple[str, tuple[int, ...], int]]:
        return [(name, p.shape, int(p.size)) for name, p in self.params.items()]

    def save_params(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self.params, f, -1)

    def load_params(self, path: str) -> None:
        with open(path, "rb") as f:
            loaded = pickle.load(f)
        for key, value in loaded.items():
            if key not in self.params:
                raise KeyError(f"checkpoint 里有未知参数 {key}")
            if self.params[key].shape != value.shape:
                raise ValueError(
                    f"{key} 形状不一致: 当前 {self.params[key].shape}, 文件 {value.shape}"
                )
            self.params[key][...] = value


if __name__ == "__main__":
    net = CaptchaNet()
    dummy = np.random.rand(2, 1, 32, 120)
    score = net.forward(dummy)
    print("输入:", dummy.shape, "-> 分数:", score.shape)
    print("概率:", net.predict(dummy).shape)
    print("参数总量:", f"{net.num_params():,}")
    for name, shape, count in net.param_report():
        print(f"  {name}: {shape}  {count:,}")
