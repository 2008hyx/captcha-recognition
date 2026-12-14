"""验证码出图与判分的纯逻辑。

从 human_check.py 中抽出网站运行所需的最小部分，供 captcha_web.py 复用：
load_pool / make_question / parse_answer / judge。出图复用 render_captcha.make_batch。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# 网站是独立子目录，字体渲染器在上一级（验证码识别/）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from render_captcha import CHARSET, decode, make_batch

LENGTH = 4


def load_pool(split: str = "train"):
    """（已切换字体渲染，不再需要 MNIST 池；保留签名以兼容调用）"""
    return None, None


def make_question(
    x_pool: np.ndarray,
    y_pool: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, str]:
    """生成一道题，返回 ``(图为 float32 (H,W)，真值字符串)``。``x_pool/y_pool`` 已不用，保留兼容。"""
    images, labels = make_batch(batch=1, rng=rng)
    return images[0, 0], decode(labels[0])


def parse_answer(text: str, length: int = LENGTH) -> str | None:
    """校验作答：必须正好 ``length`` 位、且都在字符集里，否则返回 None。小写自动转大写。"""
    text = (text or "").strip().upper()
    if len(text) != length or any(c not in CHARSET for c in text):
        return None
    return text


def judge(guess: str | None, truth: str) -> bool:
    """整图判定：每一位都对才算对。"""
    return guess is not None and guess == truth
