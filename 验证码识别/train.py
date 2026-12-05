"""训练入口：把数据、模型、训练循环、评估、保存拼在一起。

用法::

    python train.py --model mlp --epochs 10 --train-size 20000
    python train.py --model cnn --epochs 20 --train-size 10000 --lr 0.01

每个 epoch 结束在固定验证集上评估，保留验证集最好的那一轮参数；
训练结束后用这份参数测一次测试集，并把 ``params.pkl`` 写进 ``--out`` 目录。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import data
from captcha_mlp import CaptchaTwoLayerNet
from captcha_net import CaptchaNet
from checkpoint import copy_params, save_params
from common.optimizer import AdaGrad, Adam, Momentum, SGD

DEFAULT_CHARSET = "0123456789"


def make_optimizer(name: str, lr: float):
    """对应鱼书 ch06 的 optimizer.py：SGD / Momentum / AdaGrad / Adam。"""
    table = {
        "sgd": lambda: SGD(lr=lr),
        "momentum": lambda: Momentum(lr=lr),
        "adagrad": lambda: AdaGrad(lr=lr),
        "adam": lambda: Adam(lr=lr),
    }
    if name not in table:
        raise ValueError(f"未知优化器: {name}（可选 {'/'.join(table)}）")
    return table[name]()


def build_model(cfg: dict):
    """按配置造模型；两个模型接口一致，训练循环不关心具体是哪个。"""
    name = cfg["model"]
    kwargs = dict(
        input_dim=tuple(cfg["input_dim"]),
        length=cfg["length"],
        num_classes=len(cfg["charset"]),
    )
    if name == "mlp":
        np.random.seed(cfg["seed"])
        return CaptchaTwoLayerNet(hidden_size=cfg["hidden_size"], **kwargs)
    if name == "cnn":
        return CaptchaNet(seed=cfg["seed"], **kwargs)
    raise ValueError(f"未知模型: {name}（可选 mlp / cnn）")


def prepare_data(args: argparse.Namespace) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    x_pool, y_pool = data.load_pool("train")
    x_test_pool, y_test_pool = data.load_pool("test")

    need = args.train_size + args.val_size
    if need > len(x_pool):
        raise ValueError(f"train_size + val_size = {need} 超过训练池 {len(x_pool)}")

    # 三个池子互不相交
    x_val_pool, y_val_pool = x_pool[: args.val_size], y_pool[: args.val_size]
    x_tr_pool = x_pool[args.val_size : need]
    y_tr_pool = y_pool[args.val_size : need]

    x_val, t_val = data.make_fixed(x_val_pool, y_val_pool, args.val_size, seed=args.seed + 1)
    x_test, t_test = data.make_fixed(x_test_pool, y_test_pool, args.test_size, seed=args.seed + 2)
    return {
        "train": (x_tr_pool, y_tr_pool),
        "val": (x_val, t_val),
        "test": (x_test, t_test),
    }


def train(cfg: dict, args: argparse.Namespace, out_dir: Path) -> dict:
    sets = prepare_data(args)
    net = build_model(cfg)
    x_val, t_val = sets["val"]

    steps_per_epoch = max(1, args.train_size // args.batch_size)
    stream = data.batch_stream(
        sets["train"][0], sets["train"][1], args.batch_size, seed=args.seed
    )
    optimizer = make_optimizer(args.optimizer, args.lr)

    best: dict = {"val_accuracy": -1.0, "epoch": 0, "params": None}
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        for _ in range(steps_per_epoch):
            x, t = next(stream)
            grads = net.gradient(x, t)
            optimizer.update(net.params, grads)

        val_loss = net.loss(x_val, t_val)
        val_acc = net.accuracy(x_val, t_val)
        elapsed = time.perf_counter() - started
        record = {
            "epoch": epoch,
            "val_loss": round(float(val_loss), 4),
            "val_accuracy": round(float(val_acc), 4),
            "seconds": round(elapsed, 2),
        }
        history.append(record)
        print(
            f"epoch {epoch:3d}/{args.epochs} | val_loss {val_loss:.3f} | "
            f"val_acc {val_acc:.4f} | {elapsed:.1f}s",
            flush=True,
        )

        if val_acc > best["val_accuracy"]:
            best = {
                "val_accuracy": float(val_acc),
                "epoch": epoch,
                "params": {name: value.copy() for name, value in net.params.items()},
            }

    copy_params(net, best["params"])
    x_test, t_test = sets["test"]
    test_loss = float(net.loss(x_test, t_test))
    test_acc = float(net.accuracy(x_test, t_test))
    save_params(out_dir / "params.pkl", net, cfg)

    print(f"\n最佳 epoch: {best['epoch']} (val_acc {best['val_accuracy']:.4f})")
    print(f"测试集: acc {test_acc:.4f} / loss {test_loss:.4f}（{len(x_test)} 张）", flush=True)

    return {
        "model": cfg["model"],
        "best_epoch": best["epoch"],
        "best_val_accuracy": round(best["val_accuracy"], 4),
        "test_accuracy": round(test_acc, 4),
        "test_loss": round(test_loss, 4),
        "history": history,
        "params": str(out_dir / "params.pkl"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="训练四位验证码识别模型")
    parser.add_argument("--model", choices=["mlp", "cnn"], default="mlp")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--optimizer", choices=["sgd", "momentum", "adagrad", "adam"], default="sgd")
    parser.add_argument("--lr", type=float, default=None, help="不填则按优化器与模型给默认值")
    parser.add_argument("--train-size", type=int, default=20000)
    parser.add_argument("--val-size", type=int, default=1000)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--hidden-size", type=int, default=100, help="仅 mlp 生效")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="输出目录，默认 runs/<model>")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.lr is None:
        if args.optimizer == "adam":
            args.lr = 0.01 if args.model == "mlp" else 0.001
        else:
            args.lr = 0.5 if args.model == "mlp" else 0.01
    if args.out is None:
        args.out = f"runs/{args.model}"

    cfg = {
        "model": args.model,
        "input_dim": [1, 32, 120],
        "length": 4,
        "charset": DEFAULT_CHARSET,
        "hidden_size": args.hidden_size,
        "seed": args.seed,
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    result = train(cfg, args, out_dir)
    (out_dir / "history.json").write_text(
        json.dumps(result["history"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "model": cfg,
                "train": {
                    "optimizer": args.optimizer,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "train_size": args.train_size,
                    "val_size": args.val_size,
                    "test_size": args.test_size,
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
