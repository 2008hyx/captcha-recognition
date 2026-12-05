"""人工检验工具：出题 → 人工作答 → 立即判分 → 汇总统计。

用途不只是"好不好玩"：它给这套合成数据定一个**人类上限**。模型到 97% 时，
先看人能到多少——如果人也只有 95%，那差的两个点就不是模型的问题，是题本身有歧义。

用法::

    python human_check.py                 # 10 题，开窗口
    python human_check.py --count 20      # 20 题
    python human_check.py --selftest      # 不开窗口，只验证生成链路

退出（Esc 或关窗口）时会在终端打印整图准确率、逐位准确率和错题列表。
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field

import numpy as np

LENGTH = 4
DIGITS = "0123456789"


# --------------------------------------------------------------------------- #
# 纯逻辑：可测试的部分
# --------------------------------------------------------------------------- #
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
    """校验人工作答：必须正好 ``length`` 位数字，否则返回 None。"""
    text = (text or "").strip()
    if len(text) != length or not text.isdigit():
        return None
    return text


def judge(guess: str | None, truth: str) -> bool:
    """整图判定：每一位都对才算对。"""
    return guess is not None and guess == truth


@dataclass
class Scoreboard:
    """记录每一题的（真值、作答），最后给出两个口径的准确率。"""

    length: int = LENGTH
    rows: list[tuple[str, str | None]] = field(default_factory=list)

    def record(self, truth: str, guess: str | None) -> None:
        self.rows.append((truth, guess))

    @property
    def total(self) -> int:
        return len(self.rows)

    @property
    def correct(self) -> int:
        return sum(1 for truth, guess in self.rows if judge(guess, truth))

    def word_accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    def char_accuracy(self) -> float:
        if not self.rows:
            return 0.0
        hits = 0
        for truth, guess in self.rows:
            if not guess:
                continue
            hits += sum(1 for a, b in zip(truth, guess) if a == b)
        return hits / (self.total * self.length)

    def mistakes(self) -> list[tuple[str, str | None]]:
        return [(truth, guess) for truth, guess in self.rows if not judge(guess, truth)]

    def summary(self) -> dict[str, object]:
        return {
            "题目数": self.total,
            "答对": self.correct,
            "整图准确率": round(self.word_accuracy(), 4),
            "逐位准确率": round(self.char_accuracy(), 4),
        }


# --------------------------------------------------------------------------- #
# 界面
# --------------------------------------------------------------------------- #
class CheckApp:
    """Tkinter 窗口：一张图、一个输入框、一行反馈。"""

    def __init__(self, x_pool, y_pool, count: int, rng, scale: int = 4) -> None:
        import tkinter as tk

        self._tk = tk
        self.window = tk.Tk()
        self.window.title("验证码人工检验")
        self.window.resizable(False, False)
        self.window.configure(padx=16, pady=12, bg="#fafafa")

        self.x_pool = x_pool
        self.y_pool = y_pool
        self.count = count
        self.rng = rng
        self.scale = scale
        self.board = Scoreboard()
        self.asked = 0
        self.truth = ""
        self.reviewing = False
        self.busy = False
        self._finished = False
        self._photo = None

        font_zh = ("Microsoft YaHei", 11)
        self.image_label = tk.Label(self.window, bg="#fafafa")
        self.image_label.pack()

        self.progress = tk.Label(self.window, text="", font=font_zh, bg="#fafafa", fg="#555")
        self.progress.pack(pady=(10, 2))

        self.entry = tk.Entry(
            self.window,
            font=("Consolas", 22),
            width=6,
            justify="center",
            relief="solid",
            bd=1,
        )
        self.entry.pack(pady=6)
        self.entry.focus_set()

        self.feedback = tk.Label(
            self.window,
            text="输入 4 位数字后按回车",
            font=font_zh,
            bg="#fafafa",
            fg="#777",
        )
        self.feedback.pack(pady=(2, 0))

        self.window.bind("<Return>", lambda _event: self.on_enter())
        self.window.bind("<Escape>", lambda _event: self.finish())
        self.window.protocol("WM_DELETE_WINDOW", self.finish)

        self.next_question()

    # -- 流程 ------------------------------------------------------------- #
    def next_question(self) -> None:
        if self.asked >= self.count:
            self.finish()
            return
        image, truth = make_question(self.x_pool, self.y_pool, self.rng)
        self.asked += 1
        self.truth = truth
        self.reviewing = False
        self.busy = False
        self.show_image(image)
        self.entry.delete(0, "end")
        self.entry.focus_set()
        self.feedback.config(text="输入 4 位数字后按回车", fg="#777")
        self.update_progress()

    def on_enter(self) -> None:
        if self._finished or self.busy:
            return
        if self.reviewing:
            self.next_question()
            return

        answer = parse_answer(self.entry.get())
        if answer is None:
            self.feedback.config(text="请输入 4 位数字", fg="#c0392b")
            return

        self.board.record(self.truth, answer)
        self.entry.delete(0, "end")

        if judge(answer, self.truth):
            self.busy = True
            self.feedback.config(text="✅ 正确", fg="#27ae60")
            self.window.after(220, self.next_question)
        else:
            self.reviewing = True
            self.feedback.config(
                text=f"❌ 错了，正确答案是 {self.truth}    （回车继续）",
                fg="#c0392b",
            )
        self.update_progress()

    def update_progress(self) -> None:
        self.progress.config(
            text=f"第 {self.asked} / {self.count} 题    已答对 {self.board.correct} / {self.board.total}"
        )

    def show_image(self, image: np.ndarray) -> None:
        from PIL import Image, ImageTk

        array = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
        pil = Image.fromarray(array).resize(
            (image.shape[1] * self.scale, image.shape[0] * self.scale),
            Image.Resampling.LANCZOS,
        )
        self._photo = ImageTk.PhotoImage(pil)
        self.image_label.config(image=self._photo)

    # -- 收尾 ------------------------------------------------------------- #
    def finish(self) -> None:
        if self._finished:
            return
        self._finished = True

        from tkinter import messagebox

        summary = self.board.summary()
        lines = "\n".join(f"{key}: {value}" for key, value in summary.items())
        print("\n" + "=" * 34)
        print(lines)
        mistakes = self.board.mistakes()
        if mistakes:
            shown = ", ".join(f"{truth}->{guess or '未答'}" for truth, guess in mistakes)
            print(f"错题: {shown}")
        print("=" * 34)
        messagebox.showinfo("本次结果", lines)
        self.window.destroy()

    def run(self) -> None:
        self.window.mainloop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="人工检验验证码生成质量")
    parser.add_argument("--count", type=int, default=10, help="题目数量")
    parser.add_argument("--seed", type=int, default=None, help="固定后每次题目相同")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--scale", type=int, default=4, help="显示放大倍数")
    parser.add_argument("--selftest", action="store_true", help="不开窗口，只验证生成链路")
    args = parser.parse_args(argv)

    x_pool, y_pool = load_pool(args.split)
    rng = np.random.default_rng(args.seed)

    if args.selftest:
        for index in range(3):
            image, truth = make_question(x_pool, y_pool, rng)
            print(f"[{index}] shape={image.shape} dtype={image.dtype} truth={truth}")
        return 0

    CheckApp(x_pool, y_pool, args.count, rng, scale=args.scale).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
