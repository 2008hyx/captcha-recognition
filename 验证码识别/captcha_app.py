"""验证码识别浮窗：加载训练好的参数，作为客户端和本地验证码网站对话。

做法：工具自己 `GET /captcha.png`（不是截屏），解码缩放回 32×120，交给模型识别，
浮窗显示结果；点「填入」就把答案 `POST /check` 提交判分，点「否」换一张。

用法::

    python captcha_web.py                 # 先起网站（默认 8000，在 网站/ 目录下）
    python captcha_app.py                 # 再起浮窗，自动加载 runs/ 最新参数
    python captcha_app.py --rounds 100    # 不窗口，只连跑 100 张报线上准确率
    python captcha_app.py --url http://127.0.0.1:9000    # 网站换了端口时指定

纯逻辑（可测试）在文件上半部分，Tkinter 窗口只是外壳。
"""

from __future__ import annotations

import argparse
import http.cookiejar
import io
import json
import sys
import tkinter as tk
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

# 复用 test_errors 里现成的装配/加载/预测，不重写
from test_errors import build_model, find_latest_params, load_params, predict_probs

DEFAULT_URL = "http://127.0.0.1:8000"


# --------------------------------------------------------------------------- #
# 纯逻辑：可测试的部分
# --------------------------------------------------------------------------- #
def load_trained_net(runs_dir: str = "runs"):
    """读 ``runs_dir`` 下最新 params + config.json，复原模型。返回 ``(net, params_path)``。"""
    params_path = find_latest_params(runs_dir)
    if params_path is None:
        raise SystemExit("没找到 runs/*/params.pkl——先跑一次 train.py 训出参数")

    config_path = params_path.parent / "config.json"
    config = {}
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    model_name = config.get("model", "cnn")
    hidden_size = int(config.get("hidden_size", 128))

    net = build_model(model_name, hidden_size)
    load_params(net, params_path)
    return net, params_path


def make_opener() -> urllib.request.OpenerDirector:
    """带 CookieJar 的 opener：GET /captcha.png 存 cookie，POST /check 自动带上。"""
    jar = http.cookiejar.CookieJar()
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))


def png_to_input(png_bytes: bytes, width: int = 120, height: int = 32) -> np.ndarray:
    """网站返回的放大 PNG → ``(1,1,height,width)`` float32 ∈[0,1]。"""
    from PIL import Image

    with Image.open(io.BytesIO(png_bytes)) as im:
        im = im.convert("L")
        im = im.resize((width, height), Image.Resampling.BOX)  # 降采样用 BOX，最保真
        arr = np.asarray(im, dtype=np.float32)
    return (arr / 255.0).reshape(1, 1, height, width)


def recognize(net, x: np.ndarray) -> tuple[str, np.ndarray]:
    """``(1,1,32,120)`` → ``('1234', 逐位置信度 shape(4,))``。"""
    probs = predict_probs(net, x)[0]  # (4, 10)
    digits = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    answer = "".join(str(int(d)) for d in digits)
    return answer, conf


def fetch_and_recognize(opener, net, base_url: str) -> tuple[str, np.ndarray]:
    """GET /captcha.png → 解码 → 识别。返回 ``(answer, conf)``。"""
    with opener.open(f"{base_url}/captcha.png", timeout=10) as resp:
        png = resp.read()
    return recognize(net, png_to_input(png))


def submit(opener, answer: str, base_url: str) -> dict:
    """POST /check，返回服务器判分 dict（ok / status / message）。"""
    data = urllib.parse.urlencode({"answer": answer}).encode("utf-8")
    with opener.open(f"{base_url}/check", data=data, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_rounds(opener, net, n: int, base_url: str) -> dict:
    """连跑 ``n`` 张（阻塞式）：拉图→识别→提交→统计整图准确率。

    注意：服务器判分接口不回传真值，所以只能统计「整图对错」，没有逐位口径。
    """
    correct = 0
    for _ in range(n):
        answer, _ = fetch_and_recognize(opener, net, base_url)
        result = submit(opener, answer, base_url)
        if result.get("ok"):
            correct += 1
    return {"correct": correct, "total": n, "word_acc": correct / n if n else 0.0}


# --------------------------------------------------------------------------- #
# Tkinter 浮窗（外壳）
# --------------------------------------------------------------------------- #
class App:
    """始终置顶的小窗口：显示识别结果，[填入] 提交、[否] 换一张、[连跑100] 批量统计。"""

    def __init__(self, net, opener, base_url: str) -> None:
        self.net = net
        self.opener = opener
        self.base_url = base_url
        self.correct = 0
        self.total = 0
        self.answer: str | None = None

        self.root = tk.Tk()
        self.root.title("验证码识别浮窗")
        self.root.attributes("-topmost", True)
        self.root.resizable(False, False)

        self.answer_var = tk.StringVar(value="----")
        self.conf_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="")
        self.score_var = tk.StringVar(value="线上识别率 --/--")

        self._build_ui()
        self.next_question()

    def _build_ui(self) -> None:
        tk.Label(self.root, textvariable=self.answer_var, font=("Consolas", 36, "bold")).pack(
            pady=(14, 0)
        )
        tk.Label(self.root, textvariable=self.conf_var, font=("Consolas", 9), fg="#999").pack()
        tk.Label(self.root, textvariable=self.status_var, font=("Microsoft YaHei", 11)).pack(
            pady=(6, 0)
        )
        tk.Label(self.root, textvariable=self.score_var, font=("Microsoft YaHei", 10),
                 fg="#4f7cff").pack(pady=(2, 0))

        row = tk.Frame(self.root)
        row.pack(pady=12)
        self.fill_btn = tk.Button(row, text="填入", width=8, command=self.fill)
        self.fill_btn.pack(side="left", padx=6)
        self.skip_btn = tk.Button(row, text="否", width=8, command=self.next_question)
        self.skip_btn.pack(side="left", padx=6)
        self.bench_btn = tk.Button(row, text="连跑100", width=8, command=self.benchmark)
        self.bench_btn.pack(side="left", padx=6)

    def run(self) -> None:
        self.root.mainloop()

    def next_question(self) -> None:
        try:
            answer, conf = fetch_and_recognize(self.opener, self.net, self.base_url)
        except Exception:
            self.answer_var.set("----")
            self.status_var.set("连不上网站：先跑 python captcha_web.py")
            return
        self.answer = answer
        self.answer_var.set(answer)
        self.conf_var.set("  ".join(f"{c:.2f}" for c in conf))
        self.status_var.set("")

    def fill(self) -> None:
        if not self.answer:
            return
        try:
            result = submit(self.opener, self.answer, self.base_url)
        except Exception as exc:
            self.status_var.set(f"提交失败：{exc}")
            return
        self.total += 1
        if result.get("ok"):
            self.correct += 1
            self.status_var.set("✅ 正确")
        else:
            self.status_var.set(f"❌ {result.get('message', '错误')}")
        self._update_score()
        self.next_question()  # token 已消费，自动换一张

    def benchmark(self, n: int = 100) -> None:
        self._bench_remaining = n
        for btn in (self.fill_btn, self.skip_btn, self.bench_btn):
            btn.config(state="disabled")
        self._bench_step()

    def _bench_step(self) -> None:
        if self._bench_remaining <= 0:
            self.status_var.set("连跑完成")
            for btn in (self.fill_btn, self.skip_btn, self.bench_btn):
                btn.config(state="normal")
            return
        try:
            answer, conf = fetch_and_recognize(self.opener, self.net, self.base_url)
            result = submit(self.opener, answer, self.base_url)
            self.total += 1
            if result.get("ok"):
                self.correct += 1
            self.answer_var.set(answer)
            self.conf_var.set("  ".join(f"{c:.2f}" for c in conf))
        except Exception as exc:
            self.status_var.set(f"出错：{exc}")
        self._bench_remaining -= 1
        self._update_score()
        self.root.after(1, self._bench_step)  # 分片跑，不冻结窗口

    def _update_score(self) -> None:
        if self.total:
            self.score_var.set(
                f"线上识别率 {self.correct}/{self.total} ({self.correct / self.total:.1%})"
            )


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description="验证码识别浮窗（客户端）")
    parser.add_argument("--url", default=DEFAULT_URL, help="网站地址，默认 %(default)s")
    parser.add_argument("--runs-dir", default="runs", help="参数目录，默认 %(default)s")
    parser.add_argument("--rounds", type=int, default=None, help="不窗口，只连跑 N 张报线上准确率")
    args = parser.parse_args(argv)

    net, params_path = load_trained_net(args.runs_dir)
    print(f"加载参数：{params_path}", flush=True)
    opener = make_opener()

    if args.rounds:
        stats = run_rounds(opener, net, args.rounds, args.url)
        print(
            f"线上整图准确率：{stats['correct']}/{stats['total']} = {stats['word_acc']:.1%}",
            flush=True,
        )
        return 0

    App(net, opener, args.url).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
