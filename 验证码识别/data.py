"""数据装配：把 MNIST 像素池变成「训练流」和「固定的验证/测试集」。

三条约定：

1. 训练集**边训边造**（每次调用 ``make_batch`` 都重新随机旋转、抖动），
   等于无限样本；
2. 验证集和测试集**只造一次**并固定下来——否则每个 epoch 的准确率会抖，
   容易把采样噪声当成模型退步；
3. 训练池、验证池、测试池互不相交（靠切分下标保证），避免"同一个数字换个
   角度又出现"造成的虚高。
"""

from __future__ import annotations

import numpy as np

from CreatImage import make_batch
from dataset.mnist import load_mnist


def load_pool(split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """返回 ``(x (N,784) uint8 0~255, y (N,) uint8)``。"""
    (x_train, y_train), (x_test, y_test) = load_mnist(flatten=True, normalize=False)
    return (x_train, y_train) if split == "train" else (x_test, y_test)


def make_fixed(
    x_pool: np.ndarray,
    y_pool: np.ndarray,
    n: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """造一批固定的样本，同 seed 同结果。用于验证集和测试集。"""
    rng = np.random.default_rng(seed)
    return make_batch(x_pool, y_pool, batch=n, rng=rng)


def batch_stream(
    x_pool: np.ndarray,
    y_pool: np.ndarray,
    batch_size: int,
    seed: int = 0,
):
    """无限产出训练 batch，每次都是新随机组合。"""
    rng = np.random.default_rng(seed)
    while True:
        yield make_batch(x_pool, y_pool, batch=batch_size, rng=rng)
