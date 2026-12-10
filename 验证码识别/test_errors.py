"""收集模型认错的样本：生成数据 -> 推理 -> 错误样本落盘，供人工核验。

用法::

    python test_errors.py --model cnn --params runs/cnn-8k/params.pkl --limit 10

输出目录里每张图命名 ``序号_真值_预测.png``，另有一份 ``report.txt`` 记录逐位置信度。
人工核验的判断标准：人一眼能认出来的，是模型的问题；人也认不出的，是题面本身的歧义。
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from CreatImage import make_batch
from common.functions import softmax
from dataset.mnist import load_mnist


def build_model(name: str, hidden_size: int = 128):
    np.random.seed(0)
    if name == "mlp":
        from captcha_mlp import CaptchaTwoLayerNet

        return CaptchaTwoLayerNet(hidden_size=hidden_size)
    from captcha_net import CaptchaNet

    return CaptchaNet(hidden_size=hidden_size)


def load_params(net, path: str | Path) -> None:
    with open(path, "rb") as f:
        saved = pickle.load(f)
    if isinstance(saved, dict) and "params" in saved:   # 新版 checkpoint 带模型信息
        saved = saved["params"]
    for key, value in saved.items():
        net.params[key][...] = value      # 原地赋值，层里持有的才是同一份数组


def predict_probs(net, x: np.ndarray, batch_size: int = 200) -> np.ndarray:
    """返回 ``(N, length, num_classes)`` 的概率；兼容 MLP（predict 返回分数）。"""
    chunks = []
    for start in range(0, len(x), batch_size):
        out = net.predict(x[start:start + batch_size])
        if out.ndim == 2:
            out = softmax(out).reshape(-1, net.length, net.num_classes)
        chunks.append(out)
    return np.concatenate(chunks)


def collect_errors(net, x: np.ndarray, t: np.ndarray, out_dir: str | Path, limit: int = 10) -> dict:
    """扫描 ``x``，把认错的样本存成 png，最多存 ``limit`` 张。"""
    probs = predict_probs(net, x)
    predicted = probs.argmax(axis=2)
    confidence = probs.max(axis=2)

    wrong = np.where((predicted != t).any(axis=1))[0]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        f"扫描 {len(x)} 张 | 整图准确率 {float((predicted == t).all(axis=1).mean()):.4f} | "
        f"错误 {len(wrong)} 个"
    ]
    for rank, index in enumerate(wrong[:limit]):
        truth = "".join(str(int(d)) for d in t[index])
        guess = "".join(str(int(d)) for d in predicted[index])
        image = Image.fromarray((np.clip(x[index, 0], 0, 1) * 255).astype(np.uint8))
        image.resize((240, 64), Image.NEAREST).save(out_dir / f"{rank:03d}_{truth}_{guess}.png")
        lines.append(
            f"{rank:03d}  真值 {truth}  预测 {guess}  逐位置信度 "
            + " ".join(f"{c:.2f}" for c in confidence[index])
        )

    (out_dir / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    return {
        "scanned": int(len(x)),
        "errors": int(len(wrong)),
        "saved": int(min(len(wrong), limit)),
        "lines": lines,
    }


def find_latest_params(base: str | Path = "runs") -> Path | None:
    """在 runs/ 下找最新的 params.pkl，跳过名字以 _ 开头的临时目录。"""
    base = Path(base)
    if not base.is_dir():
        return None
    candidates = []
    for entry in base.iterdir():
        if not entry.is_dir() or entry.name.startswith("_"):
            continue
        params = entry / "params.pkl"
        if params.is_file():
            candidates.append(params)
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="收集错例供人工核验")
    parser.add_argument("--model", choices=["cnn", "mlp"], default="cnn")
    parser.add_argument("--params", default=None, help="参数文件；不填则自动选 runs/ 下最新的")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--scan", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--out", default="runs/errors")
    args = parser.parse_args(argv)

    params_path = Path(args.params) if args.params else find_latest_params()
    if params_path is None:
        raise SystemExit("没找到 runs/*/params.pkl——先跑一次 train.py 训出参数")
    print(f"使用参数: {params_path}", flush=True)

    (_, _), (x_test, y_test) = load_mnist(flatten=True, normalize=False)
    x, t = make_batch(x_test, y_test, batch=args.scan, rng=np.random.default_rng(args.seed))

    # 优先用训练时写下的 config.json 复原模型结构，避免 hidden_size 对不上
    config_path = params_path.parent / "config.json"
    config = {}
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    model_name = config.get("model", args.model)
    hidden_size = int(config.get("hidden_size", 128))

    net = build_model(model_name, hidden_size)
    load_params(net, params_path)

    out_path = Path(args.out)
    if out_path.exists():
        shutil.rmtree(out_path, ignore_errors=True)   # 清空旧错例，避免和新结果混在一起

    result = collect_errors(net, x, t, out_path, limit=args.limit)
    print("\n".join(result["lines"]))
    print(f"\n共存 {result['saved']} 张到 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
