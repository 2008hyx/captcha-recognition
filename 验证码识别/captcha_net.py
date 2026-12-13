"""拼装好的层：打开这个文件，从上往下读，就是网络的搭建顺序。

读法：

1. ``__init__`` 先算尺寸（卷积不变、池化减半），再建 ``params``，
   最后**按 forward 的执行顺序**把层一个个挂进 ``OrderedDict``；
2. ``forward`` 只做一件事：按 ``OrderedDict`` 的顺序调用每一层的 ``forward``；
3. ``predict`` 在 ``forward`` 之后补上 softmax 和 reshape，得到四个位置的概率。

输入约定：``(N, 1, H, W)``，默认 ``(N, 1, 32, 120)``，与 CreatImage.make_batch 对齐。

学习用的部分（loss / gradient / 参数更新）不在这里 —— 那是下一步要自己写的东西。
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from common.functions import softmax
from common.layers import Affine, BatchNormalization, Convolution, Pooling, Relu, SoftmaxWithLoss

DEFAULT_INPUT_DIM = (1, 32, 120)
DEFAULT_CONV_PARAM = {
    "filter_num1": 32,
    "filter_num2": 64,
    "filter_num3": 96,
    "filter_size": 3,
    "pad": 1,
    "stride": 1,
}


def _conv_output(size: int, kernel: int, pad: int, stride: int) -> int:
    """卷积后的边长：(size + 2*pad - kernel) / stride + 1。"""
    return (size + 2 * pad - kernel) // stride + 1


class CaptchaNet:
    """``(N,1,32,120)`` -> 分数 ``(N,40)``；``predict`` 再给出 ``(N,4,10)`` 的概率。"""

    def __init__(
        self,
        input_dim: tuple[int, int, int] = DEFAULT_INPUT_DIM,
        length: int = 4,
        num_classes: int = 10,
        conv_param: dict | None = None,
        hidden_size: int = 128,
        weight_init_std: float = 0.01,
    ) -> None:
        conv_param = dict(DEFAULT_CONV_PARAM if conv_param is None else conv_param)
        channels, height, width = input_dim
        kernel = conv_param["filter_size"]
        pad = conv_param["pad"]
        stride = conv_param["stride"]
        fn1 = conv_param["filter_num1"]
        fn2 = conv_param["filter_num2"]
        fn3 = conv_param["filter_num3"]

        # ---- 尺寸算术（鱼书 ch07 的 im2col 那节就是干这个的）----------------
        # 32x120 --conv(32)--> 32x120 --pool--> 16x60
        #        --conv(64)--> 16x60  --conv(96)--> 16x60 --flat--> 92160
        h1 = _conv_output(height, kernel, pad, stride)
        w1 = _conv_output(width, kernel, pad, stride)
        h2 = _conv_output(h1 // 2, kernel, pad, stride)
        w2 = _conv_output(w1 // 2, kernel, pad, stride)
        flat = fn3 * h2 * w2  # 96 * 16 * 60 = 92160

        self.input_dim = input_dim
        self.length = length
        self.num_classes = num_classes
        self.flat_size = flat
        self.hidden_size = hidden_size

        # ---- 参数（与书一致：统一 std、全局随机源）--------------------------
        self.params: dict[str, np.ndarray] = {}
        self.params["W1"] =  np.sqrt(2.0 / (channels * kernel * kernel))  * np.random.randn(fn1, channels, kernel, kernel)
        self.params["b1"] = np.zeros(fn1)
        self.params["W2"] = np.sqrt(2.0 / (fn1 * kernel * kernel)) * np.random.randn(fn2, fn1, kernel, kernel)
        self.params["b2"] = np.zeros(fn2)
        # 卷积：W1、W2 不动，新增 W3
        self.params["W3"] = np.sqrt(2.0 / (fn2 * kernel * kernel)) * np.random.randn(fn3, fn2, kernel, kernel)
        self.params["b3"] = np.zeros(fn3)
        # 全连接：原 W3/W4 顺延为 W4/W5
        self.params["W4"] = np.sqrt(2.0 / flat) * np.random.randn(flat, hidden_size)
        self.params["b4"] = np.zeros(hidden_size)
        self.params["gamma1"] = np.ones(hidden_size)   # BatchNorm 缩放
        self.params["beta1"] = np.zeros(hidden_size)   # BatchNorm 平移
        self.params["W5"] = np.sqrt(2.0 / hidden_size) * np.random.randn(hidden_size, length * num_classes)
        self.params["b5"] = np.zeros(length * num_classes)

        # ---- 层：顺序 = forward 的执行顺序 ---------------------------------
        self.layers = OrderedDict()
        self.layers["Conv1"] = Convolution(self.params["W1"], self.params["b1"], stride, pad)
        self.layers["Relu1"] = Relu()
        self.layers["Pool1"] = Pooling(pool_h=2, pool_w=2, stride=2)
        self.layers["Conv2"] = Convolution(self.params["W2"], self.params["b2"], stride, pad)
        self.layers["Relu2"] = Relu()
        self.layers["Conv3"] = Convolution(self.params["W3"], self.params["b3"], stride, pad)
        self.layers["Relu3"] = Relu()
        self.layers["Affine4"] = Affine(self.params["W4"], self.params["b4"])
        self.layers["BatchNorm1"] = BatchNormalization(
            self.params["gamma1"], self.params["beta1"],
            running_mean=np.zeros(hidden_size), running_var=np.ones(hidden_size),
        )
        self.layers["Relu4"] = Relu()
        self.layers["Affine5"] = Affine(self.params["W5"], self.params["b5"])

        self.lastLayer = SoftmaxWithLoss()

    def forward(self, x: np.ndarray, train_flg: bool = False) -> np.ndarray:
        """按 ``OrderedDict`` 顺序往前传。BatchNorm 需要 train_flg（训练 True / 预测 False）。"""
        for name, layer in self.layers.items():
            if name.startswith("BatchNorm"):
                x = layer.forward(x, train_flg)
            else:
                x = layer.forward(x)
        return x

    def predict(self, x: np.ndarray) -> np.ndarray:
        """返回 ``(N, length, num_classes)`` 的概率（用 running 统计）。"""
        score = self.forward(x, train_flg=False)
        probs = softmax(score.reshape(-1, self.num_classes))
        return probs.reshape(x.shape[0], self.length, self.num_classes)

    def loss(self, x, t):
        score = self.forward(x, train_flg=True)  # 训练用 batch 统计
        return float(self.lastLayer.forward(score.reshape(-1, self.num_classes), t.reshape(-1)))

    def accuracy(self, x, t):
        score = self.forward(x, train_flg=False)  # 评估用 running 统计
        predicted = np.argmax(score.reshape(-1, self.length, self.num_classes), axis=2)
        return float(np.mean((predicted == t).all(axis=1)))  # .all 是匹配 length 位全对

    def gradient(self, x, t):
        self.loss(x, t)  # 前向 + 建好 lastLayer 的内部状态

        dout = self.lastLayer.backward(1)  # (N*4, 10)
        dout = dout.reshape(len(x), -1)  # (N, 40)  ← 少了这行必崩

        layers=list(self.layers.values())
        layers.reverse()
        for layer in layers:
            dout = layer.backward(dout)

        grads = {}
        grads["W1"], grads["b1"] = self.layers["Conv1"].dW, self.layers["Conv1"].db
        grads["W2"], grads["b2"] = self.layers["Conv2"].dW, self.layers["Conv2"].db
        grads["W3"], grads["b3"] = self.layers["Conv3"].dW, self.layers["Conv3"].db  # 新增
        grads["W4"], grads["b4"] = self.layers["Affine4"].dW, self.layers["Affine4"].db
        grads["gamma1"], grads["beta1"] = self.layers["BatchNorm1"].dgamma, self.layers["BatchNorm1"].dbeta
        grads["W5"], grads["b5"] = self.layers["Affine5"].dW, self.layers["Affine5"].db
        return grads

if __name__ == "__main__":
    np.random.seed(0)
    net = CaptchaNet()
    x = np.random.rand(2, 1, 32, 120)

    print(f"输入           {x.shape}")
    for name, layer in net.layers.items():
        x = layer.forward(x)
        print(f"{name:<8}{type(layer).__name__:<14}-> {x.shape}")
    print(f"predict        {net.predict(np.random.rand(2, 1, 32, 120)).shape}")
