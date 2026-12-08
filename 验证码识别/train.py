"""训练脚本：默认 CNN，也可以用 --model mlp 跑两层全连接做对照。

流程（和原来的 MLP 版一样）：
    读数据 -> 切训练/验证/测试 -> 每步造 batch -> 反向传播 -> 更新参数
    -> 每个 epoch 算验证集准确率 -> 结束前测一次测试集 -> 存参数

用法::

    python train.py                          # CNN，4000 张，3 个 epoch
    python train.py --epochs 1 --train-size 640    # 冒烟，十几秒
    python train.py --model mlp               # 退回两层全连接
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from CreatImage import make_batch
from common.optimizer import Adam
from dataset.mnist import load_mnist


def build_model(name: str, hidden_size: int = 100):
    np.random.seed(0)
    if name == "mlp":
        from captcha_mlp import CaptchaTwoLayerNet

        return CaptchaTwoLayerNet(hidden_size=hidden_size)
    from captcha_net import CaptchaNet

    return CaptchaNet(hidden_size=hidden_size)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="训练四位数字验证码识别模型")
    parser.add_argument("--model", choices=["cnn", "mlp"], default="cnn")
    parser.add_argument("--train-size", type=int, default=4000)
    parser.add_argument("--val-size", type=int, default=500)
    parser.add_argument("--test-size", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--hidden-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/cnn")
    args = parser.parse_args(argv)

    (x_all, y_all), (x_test, y_test) = load_mnist(flatten=True, normalize=False)
    x_tr, y_tr = x_all[:args.train_size], y_all[:args.train_size]
    x_va = x_all[args.train_size:args.train_size + args.val_size]
    y_va = y_all[args.train_size:args.train_size + args.val_size]

    # 验证/测试集只造一次，种子固定，跨 epoch 才可比
    x_val, t_val = make_batch(x_va, y_va, batch=args.val_size, rng=np.random.default_rng(args.seed + 1))
    x_te, t_te = make_batch(x_test, y_test, batch=args.test_size, rng=np.random.default_rng(args.seed + 2))
    print(f"训练 {len(x_tr)} 张 / 验证 {len(x_val)} 张 / 测试 {len(x_te)} 张", flush=True)

    net = build_model(args.model, args.hidden_size)
    optimizer = Adam(lr=args.lr)
    rng = np.random.default_rng(args.seed)
    steps = max(1, len(x_tr) // args.batch_size)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    best_acc = -1.0
    best_params = None

    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        total = 0.0
        for _ in range(steps):
            x, t = make_batch(x_tr, y_tr, batch=args.batch_size, rng=rng)
            grads = net.gradient(x, t)
            total += float(net.lastLayer.loss)      # gradient 内部算过，别再跑一遍前向
            optimizer.update(net.params, grads)

        val_acc = net.accuracy(x_val, t_val)
        record = {
            "epoch": epoch,
            "train_loss": round(total / steps, 4),
            "val_acc": round(val_acc, 4),
            "seconds": round(time.perf_counter() - started, 1),
        }
        history.append(record)
        print(
            f"epoch {epoch}/{args.epochs} | loss {record['train_loss']:.4f} | "
            f"val {val_acc:.4f} | {record['seconds']:.1f}s",
            flush=True,
        )
        if val_acc > best_acc:
            best_acc = val_acc
            best_params = {k: v.copy() for k, v in net.params.items()}

    test_acc = net.accuracy(x_te, t_te)
    print(f"最佳验证 {best_acc:.4f} | 测试 {test_acc:.4f}", flush=True)

    with open(out_dir / "params.pkl", "wb") as f:
        pickle.dump(best_params, f, -1)
    (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(
        json.dumps({**vars(args), "best_val_acc": best_acc, "test_acc": test_acc}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"参数已存到 {out_dir / 'params.pkl'}", flush=True)

    return {"best_val_acc": best_acc, "test_acc": test_acc, "history": history}


if __name__ == "__main__":
    main()
