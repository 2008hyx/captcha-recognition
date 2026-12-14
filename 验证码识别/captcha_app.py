"""验证码识别浮窗（做法 2：截屏识别 + 自动定位 + 自动填入）。

用法::

    python captcha_app.py                 # 起浮窗，点「自动识别」即可，无需手动框选
    python captcha_app.py --rounds 100    # 无窗口：连跑 100 张报线上准确率（做法1）

自动识别：整屏截图 → 用 OpenCV 找最大的黑色矩形（验证码黑底）→ 缩到 32×120 →
识别 → 显示 + 复制到剪贴板。自动填入：用 ctypes 模拟「点输入框 → 粘贴 → 回车」，
不需要第三方库（pyautogui 装不上，改用 Windows 标准库）。

若自动定位失败（比如页面有别的黑色块），可点「手动选区域」拖拽框选兜底。
"""

from __future__ import annotations

import argparse
import http.cookiejar
import io
import json
import sys
import time
import tkinter as tk
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from test_errors import build_model, find_latest_params, load_params, predict_probs
from render_captcha import NUM_CLASSES, decode

DEFAULT_URL = "http://127.0.0.1:8000"

# 输入框相对验证码底部的偏移（CSS 像素，浏览器 100% 缩放时的经验值）。
# 网站里输入框在验证码下方：hint(8+15) + row 上边距(16) + 输入框半高(22) ≈ 61。
INPUT_OFFSET_Y = 61

# 自动填入的置信度门槛：四个位置里最低的那个要大于它才提交，否则点「换一张」。
# 0.85 太高了：模型整图 ~93%、字符 ~99.6% 都猜对，但 softmax 分经常偏低（校准不足），
# 很多「其实认对」的图最低分 < 0.85，导致没事就点「换一张」。实测 0.5 时刷新率从
# ~40% 降到 ~8%，提交正确率仍有 ~93%。想「永不换图、直接提交」就设 0。
CONF_THRESHOLD = 0.5
# 「换一张」按钮中心相对「提交」按钮底部的偏移（CSS 像素：margin-top 12 + 半高约 16）。
REFRESH_OFFSET_Y = 28
# 自动填入最多连续尝试几次，防止一直不达标导致死循环。
MAX_TRIES = 20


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
    hidden_size = int(config.get("hidden_size", 128))

    net = build_model(hidden_size, NUM_CLASSES)
    load_params(net, params_path)
    return net, params_path


def pil_to_input(image, width: int = 120, height: int = 32) -> np.ndarray:
    """PIL 图（任意尺寸）→ ``(1,1,height,width)`` float32 ∈[0,1]。"""
    from PIL import Image

    im = image.convert("L").resize((width, height), Image.Resampling.BOX)
    arr = np.asarray(im, dtype=np.float32)
    return (arr / 255.0).reshape(1, 1, height, width)


def png_to_input(png_bytes: bytes, width: int = 120, height: int = 32) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(png_bytes)) as im:
        return pil_to_input(im, width, height)


def recognize(net, x: np.ndarray) -> tuple[str, np.ndarray]:
    """``(1,1,32,120)`` → ``('1234', 逐位置信度 shape(4,))``。"""
    probs = predict_probs(net, x)[0]  # (4, 10)
    digits = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    answer = decode(digits)
    return answer, conf


def locate_captcha(rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    """在整屏截图里找黑底验证码区域，返回 ``(x, y, w, h)``（物理像素）或 None。

    依据：验证码是页面上最大的、宽高比约 3.75:1 的纯黑连通块。
    """
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 40, 255, cv2.THRESH_BINARY_INV)  # 黑→白
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best, best_area = None, 0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if h == 0 or not (2.5 <= w / h <= 5.0):  # 只认接近 3.75:1 的横条
            continue
        if w * h > best_area:
            best_area = w * h
            best = (x, y, w, h)
    return best


def locate_submit_button(rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    """找页面上的蓝色「提交」按钮，返回 ``(x, y, w, h)`` 或 None。

    按钮颜色 ``#4f7cff``（RGB 79,124,255）是页面唯一的实心蓝块；输入框焦点边框
    虽然也是这个色，但只是一圈细线，面积远小于按钮，取最大蓝色连通块即可。
    """
    import cv2

    r = rgb[:, :, 0].astype(int)
    g = rgb[:, :, 1].astype(int)
    b = rgb[:, :, 2].astype(int)
    mask = ((b > 180) & (r < 140) & (g < 190)).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if w * h < 400:  # 太小，不是按钮
        return None
    return (x, y, w, h)


# --------------------------------------------------------------------------- #
# 做法 1 的 HTTP 逻辑（保留，供 --rounds 线上准确率）
# --------------------------------------------------------------------------- #
def make_opener() -> urllib.request.OpenerDirector:
    jar = http.cookiejar.CookieJar()
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))


def fetch_and_recognize(opener, net, base_url: str) -> tuple[str, np.ndarray]:
    with opener.open(f"{base_url}/captcha.png", timeout=10) as resp:
        png = resp.read()
    return recognize(net, png_to_input(png))


def submit(opener, answer: str, base_url: str) -> dict:
    data = urllib.parse.urlencode({"answer": answer}).encode("utf-8")
    with opener.open(f"{base_url}/check", data=data, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_rounds(opener, net, n: int, base_url: str) -> dict:
    correct = 0
    for _ in range(n):
        answer, _ = fetch_and_recognize(opener, net, base_url)
        result = submit(opener, answer, base_url)
        if result.get("ok"):
            correct += 1
    return {"correct": correct, "total": n, "word_acc": correct / n if n else 0.0}


# --------------------------------------------------------------------------- #
# 做法 2 的截屏 + 自动填入（Windows ctypes，无需第三方库）
# --------------------------------------------------------------------------- #
def grab_screen_rgb() -> np.ndarray:
    """整屏截图，返回 (H, W, 3) uint8 RGB。"""
    from PIL import ImageGrab

    return np.array(ImageGrab.grab())


def _click(x: int, y: int) -> None:
    import ctypes

    user32 = ctypes.windll.user32
    user32.SetCursorPos(x, y)
    time.sleep(0.1)
    user32.mouse_event(0x0002, 0, 0, 0, 0)  # 左键按下
    user32.mouse_event(0x0004, 0, 0, 0, 0)  # 左键抬起


def _ctrl_v() -> None:
    import ctypes

    user32 = ctypes.windll.user32
    user32.keybd_event(0x11, 0, 0, 0)  # Ctrl 按下
    user32.keybd_event(0x56, 0, 0, 0)  # V 按下
    user32.keybd_event(0x56, 0, 0x0002, 0)  # V 抬起
    user32.keybd_event(0x11, 0, 0x0002, 0)  # Ctrl 抬起


def _enter() -> None:
    import ctypes

    user32 = ctypes.windll.user32
    user32.keybd_event(0x0D, 0, 0, 0)
    user32.keybd_event(0x0D, 0, 0x0002, 0)


def _setup_dpi() -> float:
    """让进程 DPI 感知（截图/鼠标/Tk 坐标统一到物理像素），返回 CSS→物理 系数。

    必须在 ``tk.Tk()`` 之前调用，否则 SetCursorPos 会把物理坐标当逻辑坐标
    再放大一次，导致点击位置整体偏右下。
    """
    import ctypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PER_MONITOR_DPI_AWARE
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
    try:
        return ctypes.windll.user32.GetDpiForSystem() / 96.0
    except Exception:
        return 1.0


# --------------------------------------------------------------------------- #
# Tkinter 浮窗（做法 2 外壳）
# --------------------------------------------------------------------------- #
class App:
    def __init__(self, net, conf_threshold: float = CONF_THRESHOLD) -> None:
        self.dpi_scale = _setup_dpi()  # 必须在 tk.Tk() 之前，统一物理像素坐标
        self.net = net
        self.conf_threshold = conf_threshold
        self.answer: str | None = None
        self.captcha_bbox: tuple[int, int, int, int] | None = None
        self._auto_running = False
        self._auto_try = 0

        self.root = tk.Tk()
        self.root.title("验证码识别浮窗")
        self.root.attributes("-topmost", True)
        self.root.resizable(False, False)

        self.answer_var = tk.StringVar(value="----")
        self.conf_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="点「单次识别」看一张，或「自动填入」连续跑")
        self.region_var = tk.StringVar(value="区域：自动")

        self._build_ui()

    def _build_ui(self) -> None:
        tk.Label(self.root, textvariable=self.answer_var, font=("Consolas", 36, "bold")).pack(
            pady=(14, 0)
        )
        tk.Label(self.root, textvariable=self.conf_var, font=("Consolas", 9), fg="#999").pack()
        tk.Label(self.root, textvariable=self.status_var, font=("Microsoft YaHei", 10)).pack(
            pady=(6, 0)
        )
        tk.Label(self.root, textvariable=self.region_var, font=("Microsoft YaHei", 9),
                 fg="#888").pack(pady=(2, 0))

        row = tk.Frame(self.root)
        row.pack(pady=12)
        tk.Button(row, text="单次识别", width=9, command=self.recognize_once).pack(
            side="left", padx=3
        )
        tk.Button(row, text="填入", width=5, command=self.fill_once).pack(
            side="left", padx=3
        )
        tk.Button(row, text="自动填入", width=9, command=self.auto_fill).pack(
            side="left", padx=3
        )
        tk.Button(row, text="手动选区域", width=10, command=self.select_region).pack(
            side="left", padx=3
        )

    def run(self) -> None:
        self.root.mainloop()

    # -- 单次识别 -------------------------------------------------------- #
    def recognize_once(self) -> None:
        try:
            rgb = grab_screen_rgb()
            bbox = locate_captcha(rgb)
        except Exception as exc:
            self.status_var.set(f"定位失败：{exc}")
            return
        if bbox is None:
            self.status_var.set("没找到验证码区域，点「手动选区域」")
            return

        x, y, w, h = bbox
        self.captcha_bbox = bbox
        self.region_var.set(f"区域：自动 ({x},{y}) {w}x{h}px")

        try:
            from PIL import Image

            crop = Image.fromarray(rgb[y:y + h, x:x + w])
            answer, conf = recognize(self.net, pil_to_input(crop))
        except Exception as exc:
            self.status_var.set(f"识别失败：{exc}")
            return

        self.answer = answer
        self.answer_var.set(answer)
        self.conf_var.set("  ".join(f"{c:.2f}" for c in conf) + f"   最低 {conf.min():.2f}")
        self.status_var.set("已识别，点「填入」提交")
        self._copy_to_clipboard(answer)

    def _copy_to_clipboard(self, text: str) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(text)

    # -- 填入（一次，用当前已识别答案） ----------------------------------- #
    def fill_once(self) -> None:
        if not self.answer:
            self.status_var.set("先点「单次识别」")
            return
        try:
            self._do_fill(self.answer)
            self.status_var.set(f"已填入 {self.answer} 并提交，去浏览器看判分")
        except Exception as exc:
            self.status_var.set(f"填入失败：{exc}")

    def _input_position(self, rgb: np.ndarray) -> tuple[int, int] | None:
        """返回输入框中心 (x, y) 物理坐标；优先按钮定位，兜底验证码估算。"""
        scale = self.dpi_scale
        btn = locate_submit_button(rgb)
        if btn is not None:
            bx, by, _, bh = btn
            return int(bx - 83 * scale), int(by + bh / 2)
        if self.captcha_bbox is not None:
            x, y, w, h = self.captcha_bbox
            return int(x + w / 2 - 37 * scale), int(y + h + INPUT_OFFSET_Y * scale)
        return None

    def _do_fill(self, answer: str) -> None:
        """点输入框 → 粘贴答案 → 回车提交。"""
        rgb = grab_screen_rgb()
        pos = self._input_position(rgb)
        if pos is None:
            raise RuntimeError("找不到输入框")
        ix, iy = pos
        self.status_var.set(f"点击位置 ({ix},{iy})")
        _click(ix, iy)
        time.sleep(0.2)
        _ctrl_v()
        time.sleep(0.15)
        _enter()

    # -- 自动填入（点一下开始循环，最低置信度 > 门槛才填，否则换一张） ------ #
    def auto_fill(self) -> None:
        if self._auto_running:  # 再点一次 = 停止
            self._auto_running = False
            self.status_var.set("已停止自动填入")
            return
        self._auto_running = True
        self._auto_try = 0
        self.status_var.set("自动填入开始…")
        self._auto_step()

    def _auto_step(self) -> None:
        if not self._auto_running:
            return
        self._auto_try += 1
        if self._auto_try > MAX_TRIES:
            self._auto_running = False
            self.status_var.set(f"连试 {MAX_TRIES} 次都没到 {int(self.conf_threshold * 100)}%，停手")
            return

        from PIL import Image

        try:
            rgb = grab_screen_rgb()
            bbox = locate_captcha(rgb)
            if bbox is None:
                self.status_var.set("没找到验证码，点「手动选区域」")
                self._auto_running = False
                return
            x, y, w, h = bbox
            self.captcha_bbox = bbox
            crop = Image.fromarray(rgb[y:y + h, x:x + w])
            answer, conf = recognize(self.net, pil_to_input(crop))
        except Exception as exc:
            self.status_var.set(f"识别失败：{exc}")
            self._auto_running = False
            return

        self.answer = answer
        self.answer_var.set(answer)
        self.conf_var.set("  ".join(f"{c:.2f}" for c in conf) + f"   最低 {conf.min():.2f}")
        self._copy_to_clipboard(answer)

        if conf.min() > self.conf_threshold:
            try:
                self._do_fill(answer)
            except Exception as exc:
                self.status_var.set(f"填入失败：{exc}")
                self._auto_running = False
                return
            self.status_var.set(f"已填入 {answer}（第 {self._auto_try} 次，最低 {conf.min():.2f}）")
            self._auto_running = False
        else:
            self.status_var.set(
                f"第 {self._auto_try} 次：{answer} 最低 {conf.min():.2f} < {self.conf_threshold}，换一张"
            )
            try:
                self._click_refresh(rgb)
            except Exception as exc:
                self.status_var.set(f"点换一张失败：{exc}")
                self._auto_running = False
                return
            self.root.after(600, self._auto_step)  # 等新图渲染后继续

    def _click_refresh(self, rgb: np.ndarray) -> None:
        """点「换一张」按钮：它和验证码一样在卡片正中，纵向在提交按钮下方。"""
        btn = locate_submit_button(rgb)
        if btn is None:
            raise RuntimeError("找不到提交按钮")
        bx, by, bw, bh = btn
        scale = self.dpi_scale
        if self.captcha_bbox is not None:
            cx, _, cw, _ = self.captcha_bbox
            center_x = cx + cw / 2                # 验证码中心 = 卡片中心
        else:
            center_x = bx + bw / 2 - 79 * scale   # 兜底：提交按钮中心往左 79
        _click(int(center_x), int(by + bh + REFRESH_OFFSET_Y * scale))

    # -- 手动兜底 -------------------------------------------------------- #
    def select_region(self) -> None:
        from PIL import Image, ImageGrab, ImageTk

        try:
            full = ImageGrab.grab()
        except Exception as exc:
            self.status_var.set(f"截屏失败：{exc}")
            return

        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        scale = min(screen_w / full.width, screen_h / full.height, 1.0)
        disp_w = max(1, int(full.width * scale))
        disp_h = max(1, int(full.height * scale))
        disp = full.resize((disp_w, disp_h), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(disp)

        top = tk.Toplevel(self.root)
        top.title("拖拽框选验证码区域，Esc 取消")
        top.attributes("-topmost", True)
        canvas = tk.Canvas(top, width=disp_w, height=disp_h, cursor="crosshair")
        canvas.pack()
        canvas.create_image(0, 0, anchor="nw", image=photo)
        canvas.photo = photo

        state: dict = {"start": None, "rect": None}

        def on_press(event) -> None:
            state["start"] = (event.x, event.y)
            state["rect"] = None

        def on_drag(event) -> None:
            if state["rect"] is not None:
                canvas.delete(state["rect"])
            x0, y0 = state["start"]
            state["rect"] = canvas.create_rectangle(x0, y0, event.x, event.y,
                                                    outline="red", width=2)

        def on_release(event) -> None:
            x0, y0 = state["start"]
            x1, y1 = event.x, event.y
            left, top_px = int(min(x0, x1) / scale), int(min(y0, y1) / scale)
            right, bottom = int(max(x0, x1) / scale), int(max(y0, y1) / scale)
            self.captcha_bbox = (left, top_px, right - left, bottom - top_px)
            self.region_var.set(f"区域：手动 ({left},{top_px}) "
                                f"{right - left}x{bottom - top_px}px")
            top.destroy()
            self.status_var.set("区域已保存，点「自动识别」")

        def on_cancel(_event) -> None:
            top.destroy()
            self.status_var.set("已取消")

        canvas.bind("<ButtonPress-1>", on_press)
        canvas.bind("<B1-Motion>", on_drag)
        canvas.bind("<ButtonRelease-1>", on_release)
        top.bind("<Escape>", on_cancel)


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description="验证码识别浮窗（截屏，做法2）")
    parser.add_argument("--url", default=DEFAULT_URL, help="--rounds 时的网站地址")
    parser.add_argument("--runs-dir", default="runs", help="参数目录，默认 %(default)s")
    parser.add_argument("--rounds", type=int, default=None, help="不窗口，连跑 N 张报线上准确率")
    parser.add_argument("--conf-threshold", type=float, default=CONF_THRESHOLD,
                        help="自动填入的置信度门槛，默认 %(default)s；设 0 表示永不换图")
    args = parser.parse_args(argv)

    net, params_path = load_trained_net(args.runs_dir)
    print(f"加载参数：{params_path}", flush=True)

    if args.rounds:
        opener = make_opener()
        stats = run_rounds(opener, net, args.rounds, args.url)
        print(
            f"线上整图准确率：{stats['correct']}/{stats['total']} = {stats['word_acc']:.1%}",
            flush=True,
        )
        return 0

    App(net, conf_threshold=args.conf_threshold).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
