"""参数存取。

一个坑：``net.params`` 里的数组对象被各个层（Affine / Convolution）直接持有。
所以「恢复参数」必须**原地写回**（``param[...] = value``），不能替换字典里的
引用，否则层还在用旧数组，预测结果会静默地停留在初始化状态。
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


def save_params(path: str | Path, net, config: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"params": net.params, "config": config}, f, -1)
    return path


def load_params(path: str | Path) -> tuple[dict[str, np.ndarray], dict]:
    with open(path, "rb") as f:
        payload = pickle.load(f)
    if "params" not in payload or "config" not in payload:
        raise ValueError(f"不是本项目的参数文件: {path}")
    return payload["params"], payload["config"]


def copy_params(net, params: dict[str, np.ndarray]) -> None:
    """把 ``params`` 原地写进 ``net``，保持层持有的数组引用不变。"""
    for name, value in params.items():
        if name not in net.params:
            raise KeyError(f"参数文件里有未知参数 {name}")
        if net.params[name].shape != value.shape:
            raise ValueError(
                f"{name} 形状不一致：模型 {net.params[name].shape}，文件 {value.shape}"
            )
        net.params[name][...] = value
