"""验证码出图与判分的纯逻辑。

从 human_check.py 中抽出网站运行所需的最小部分，供 captcha_web.py 复用：
load_pool / make_question / parse_answer / judge。出图复用 CreatImage.make_batch。
"""

from __future__ import annotations

import numpy as np

LENGTH = 4
DIGITS = "0123456789"


def load_pool(split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """载入 MNIST 原始像素池（0~255）。惰性导入，测试时不会读 55MB 的 pkl。"""
    from dataset.mnist import load_mnist

    (x_train, y_train), (x_test, y_test) = load_mnist(flatten=True, normalize=False)
    return (x_train, y_train) if split == "train" else (x_test, y_test)


def make_question(
    x_pool: np.ndarray,
    y_pool: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, str]:
    """生成一道题，返回 ``(图为 float32 (H,W)，真值字符串)``。"""
    from CreatImage import make_batch

    images, labels = make_batch(x_pool, y_pool, batch=1, rng=rng)
    truth = "".join(DIGITS[int(d)] for d in labels[0])
    return images[0, 0], truth


def parse_answer(text: str, length: int = LENGTH) -> str | None:
    """校验作答：必须正好 ``length`` 位数字，否则返回 None。"""
    text = (text or "").strip()
    if len(text) != length or not text.isdigit():
        return None
    return text


def judge(guess: str | None, truth: str) -> bool:
    """整图判定：每一位都对才算对。"""
    return guess is not None and guess == truth
