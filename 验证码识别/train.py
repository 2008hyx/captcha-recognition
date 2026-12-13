"""训练脚本：默认 CNN，也可以用 --model mlp 跑两层全连接做对照。

流程（和原来的 MLP 版一样）：
    读数据 -> 切训练/验证/测试 -> 每步造 batch -> 反向传播 -> 更新参数
    -> 每个 epoch 算验证集准确率 -> 结束前测一次测试集 -> 存参数

用法::

    python train.py                          # CNN，4000 张，最多 10 轮，连续 3 轮不涨就停
    python train.py --train-size 10000 --epochs 20    # 更多数据，最多 20 轮
    python train.py --target-acc 0.9         # 验证集到 90% 就停
    python train.py --patience 0             # 关掉早停，跑满轮数
    python train.py --train-size 640 --epochs 1       # 冒烟，十几秒
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from common.optimizer import Adam
from render_captcha import NUM_CLASSES, make_batch


def build_model(hidden_size: int = 100, num_classes: int = NUM_CLASSES):
    from captcha_net import CaptchaNet

    np.random.seed(0)
    return CaptchaNet(hidden_size=hidden_size, num_classes=num_classes)


def char_accuracy(net, x: np.ndarray, t: np.ndarray) -> float:
    """逐位准确率：四个位置里猜对的比率（调参看它，比整图更灵敏）。"""
    out = net.predict(x)
    if out.ndim == 2:                       # MLP 的 predict 返回 (N, 40) 分数
        out = out.reshape(-1, net.length, net.num_classes)
    return float(np.mean(np.argmax(out, axis=2) == t))


def should_stop(since_best: int, patience: int) -> bool:
    """验证集连续 ``patience`` 轮没提升就停；``patience<=0`` 表示不早停。"""
    return patience > 0 and since_best >= patience


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="训练四位数字+字母验证码识别模型")
    parser.add_argument("--train-size", type=int, default=4000,
                        help="每个 epoch 生成的样本数（字体渲染，数据无限）")
    parser.add_argument("--val-size", type=int, default=500)
    parser.add_argument("--test-size", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--hidden-size", type=int, default=100)
    parser.add_argument("--rot", type=float, default=15.0, help="字符旋转幅度（度），越大越难")
    parser.add_argument("--jitter", type=int, default=3, help="字符水平位移抖动（像素）")
    parser.add_argument("--noise", type=float, default=0.05, help="椒盐噪声占比（0~1）")
    parser.add_argument("--lines", type=int, default=3, help="干扰线条数")
    parser.add_argument(
        "--patience", type=int, default=3,
        help="验证集连续多少轮没提升就停；0 表示不早停（默认 3）",
    )
    parser.add_argument(
        "--target-acc", type=float, default=1.0,
        help="验证集整图准确率达到该值就停；默认 1.0 表示只在 100%% 时才触发",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/cnn")
    args = parser.parse_args(argv)

    # 验证/测试集只造一次，种子固定，跨 epoch 才可比
    x_val, t_val = make_batch(
        batch=args.val_size, rot=args.rot, jitter=args.jitter,
        noise=args.noise, lines=args.lines, rng=np.random.default_rng(args.seed + 1),
    )
    x_te, t_te = make_batch(
        batch=args.test_size, rot=args.rot, jitter=args.jitter,
        noise=args.noise, lines=args.lines, rng=np.random.default_rng(args.seed + 2),
    )
    print(f"每 epoch {args.train_size} 张 / 验证 {len(x_val)} 张 / 测试 {len(x_te)} 张", flush=True)

    net = build_model(args.hidden_size, NUM_CLASSES)
    optimizer = Adam(lr=args.lr)
    rng = np.random.default_rng(args.seed)
    steps = max(1, args.train_size // args.batch_size)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    best_acc = -1.0
    best_params = None
    since_best = 0
    stop_reason = "跑满轮数"

    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        total = 0.0
        for _ in range(steps):
            x, t = make_batch(
                batch=args.batch_size, rot=args.rot, jitter=args.jitter,
                noise=args.noise, lines=args.lines, rng=rng,
            )
            grads = net.gradient(x, t)
            total += float(net.lastLayer.loss)      # gradient 内部算过，别再跑一遍前向
            optimizer.update(net.params, grads)

        val_acc = net.accuracy(x_val, t_val)
        val_char = char_accuracy(net, x_val, t_val)
        improved = val_acc > best_acc
        if improved:
            best_acc = val_acc
            best_params = {k: v.copy() for k, v in net.params.items()}
            since_best = 0
        else:
            since_best += 1

        record = {
            "epoch": epoch,
            "lr": optimizer.lr,
            "train_loss": round(total / steps, 4),
            "val_acc": round(val_acc, 4),
            "val_char_acc": round(val_char, 4),
            "best_val_acc": round(best_acc, 4),
            "seconds": round(time.perf_counter() - started, 1),
        }
        history.append(record)
        print(
            f"epoch {epoch:3d}/{args.epochs} | lr {optimizer.lr:.0e} | loss {record['train_loss']:.4f} | "
            f"val {val_acc:.4f} | char {val_char:.4f} | best {best_acc:.4f} | {record['seconds']:.1f}s",
            flush=True,
        )

        if val_acc >= args.target_acc:
            stop_reason = f"达到目标验证准确率 {val_acc:.4f}"
            print(f"提前停止：{stop_reason}", flush=True)
            break

        if should_stop(since_best, args.patience):
            stop_reason = f"验证集连续 {since_best} 轮未提升（patience={args.patience}）"
            print(f"提前停止：{stop_reason}", flush=True)
            break

    # 测试必须用"将被保存"的那份最佳参数，否则报出来的 test_acc 和 params.pkl 对不上
    if best_params is not None:
        for key, value in best_params.items():
            net.params[key][...] = value

    test_acc = net.accuracy(x_te, t_te)
    print(f"最佳验证 {best_acc:.4f} | 测试 {test_acc:.4f} | 停止原因：{stop_reason}", flush=True)

    # 保存参数 + BN 的 running 统计（predict 要用，否则加载后 BN 归一化不对）
    checkpoint = {"params": best_params, "bn_running": {}}
    for name, layer in net.layers.items():
        if name.startswith("BatchNorm"):
            checkpoint["bn_running"][name] = {
                "mean": layer.running_mean.copy(),
                "var": layer.running_var.copy(),
            }

    with open(out_dir / "params.pkl", "wb") as f:
        pickle.dump(checkpoint, f, -1)
    (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                **vars(args),
                "best_val_acc": best_acc,
                "test_acc": test_acc,
                "epochs_run": len(history),
                "stop_reason": stop_reason,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"参数已存到 {out_dir / 'params.pkl'}", flush=True)

    return {
        "best_val_acc": best_acc,
        "test_acc": test_acc,
        "history": history,
        "stop_reason": stop_reason,
    }


if __name__ == "__main__":
    main()
