"""推理入口：从 ``params.pkl`` 恢复模型，识别单张图片或跑一批 demo。

用法::

    python predict.py --demo 10
    python predict.py --image a.png b.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

import data
from checkpoint import copy_params, load_params
from train import build_model


def load_model(params_path: str | Path):
    params, cfg = load_params(params_path)
    net = build_model(cfg)
    copy_params(net, params)
    return net, cfg


def predict_array(net, cfg: dict, image: np.ndarray) -> str:
    """``image`` 为 ``(H,W)`` 或 ``(1,H,W)`` 的 0~1 浮点图，返回识别文本。"""
    if image.ndim == 2:
        image = image[None, None, :, :]
    elif image.ndim == 3:
        image = image[None, ...]
    score = net.predict(image)
    indices = np.argmax(score.reshape(1, net.length, net.num_classes), axis=2)[0]
    return "".join(cfg["charset"][int(index)] for index in indices)


def predict_file(net, cfg: dict, path: str | Path) -> str:
    height, width = cfg["input_dim"][1], cfg["input_dim"][2]
    gray = Image.open(path).convert("L")
    if gray.size != (width, height):
        gray = gray.resize((width, height), Image.Resampling.BILINEAR)
    return predict_array(net, cfg, np.asarray(gray, dtype=np.float32) / 255.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="识别四位验证码图片")
    parser.add_argument("--params", default="runs/mlp/params.pkl")
    parser.add_argument("--image", nargs="*", default=[], help="图片路径，可多张")
    parser.add_argument("--demo", type=int, default=0, help="随机生成 N 张并对照真值")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args(argv)

    if not args.image and args.demo <= 0:
        parser.error("至少给 --image 或 --demo")

    net, cfg = load_model(args.params)

    if args.demo > 0:
        x_pool, y_pool = data.load_pool("test")
        images, labels = data.make_fixed(x_pool, y_pool, args.demo, seed=args.seed)
        correct = 0
        for index in range(args.demo):
            truth = "".join(cfg["charset"][int(d)] for d in labels[index])
            guess = predict_array(net, cfg, images[index, 0])
            correct += guess == truth
            print(f"{'OK ' if guess == truth else 'ERR'}  真值 {truth}  预测 {guess}")
        print(f"\n{correct}/{args.demo} 正确（{correct / args.demo:.2%}）")
        return 0

    for path in args.image:
        print(f"{path}: {predict_file(net, cfg, path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
