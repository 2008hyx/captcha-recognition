"""captcha_app 的纯逻辑 + HTTP 往返测试（不读 55MB MNIST、不开窗口）。

HTTP 部分用一个精简的线程内服务器复刻网站的 ``/captcha.png`` 与 ``/check`` 契约，
验证 captcha_app 的「取图→识别→提交」链路。不 import ``网站/`` 项目，因为根目录和
``网站/`` 各有同名模块（CreatImage / dataset），混进同一个 sys.path 会互相遮蔽。
"""

import http.cookiejar
import http.server
import io
import json
import pickle
import shutil
import sys
import threading
import unittest
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import captcha_app as app
from captcha_net import CaptchaNet
from render_captcha import NUM_CLASSES

COOKIE = "captcha_token"
TRUTH = "1234"


def _png_bytes(image: np.ndarray, scale: int = 4) -> bytes:
    """(H,W) float ∈[0,1] → 放大 PNG 字节流（复刻网站的 image_to_png）。"""
    from PIL import Image

    arr = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
    pil = Image.fromarray(arr).resize(
        (image.shape[1] * scale, image.shape[0] * scale), Image.Resampling.LANCZOS
    )
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()


class MiniHandler(http.server.BaseHTTPRequestHandler):
    """极简版验证码服务器：出图 + 判分，行为对齐 网站/captcha_web.py。"""

    def log_message(self, *args) -> None:
        pass

    def do_GET(self) -> None:
        if self.path.split("?")[0] == "/captcha.png":
            token = f"tok{self.server.counter}"
            self.server.counter += 1
            self.server.truths[token] = self.server.truth
            png = _png_bytes(np.full((32, 120), 0.5, dtype=np.float32))
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png)))
            self.send_header("Set-Cookie", f"{COOKIE}={token}; Path=/; HttpOnly")
            self.end_headers()
            self.wfile.write(png)
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if self.path.split("?")[0] == "/check":
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length).decode("utf-8", "replace")
            answer = (urllib.parse.parse_qs(raw).get("answer") or [None])[0]
            token = None
            for part in (self.headers.get("Cookie", "") or "").split(";"):
                part = part.strip()
                if part.startswith(COOKIE + "="):
                    token = part[len(COOKIE) + 1:]
            truth = self.server.truths.pop(token, None)
            if truth is None:
                result = {"ok": False, "status": "expired", "message": "失效"}
            elif answer == truth:
                result = {"ok": True, "status": "correct", "message": "正确"}
            else:
                result = {"ok": False, "status": "wrong", "message": "错误"}
            body = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)


class PngToInputTest(unittest.TestCase):
    def test_constant_roundtrip(self):
        """常量图放大再缩回，仍是常量（量化误差 < 0.01）。"""
        img = np.full((32, 120), 0.5, dtype=np.float32)
        x = app.png_to_input(_png_bytes(img))
        self.assertEqual(x.shape, (1, 1, 32, 120))
        self.assertGreaterEqual(float(x.min()), 0.0)
        self.assertLessEqual(float(x.max()), 1.0)
        self.assertLess(float(np.abs(x - 127 / 255).max()), 0.01)


class PilToInputTest(unittest.TestCase):
    def test_any_size_to_model_input(self):
        """任意尺寸 PIL 图 → (1,1,32,120) 灰度 ∈[0,1]，常量图输出仍是常量。"""
        from PIL import Image

        img = Image.new("L", (240, 64), 128)  # 模拟浏览器 240x64 显示
        x = app.pil_to_input(img)
        self.assertEqual(x.shape, (1, 1, 32, 120))
        self.assertGreaterEqual(float(x.min()), 0.0)
        self.assertLessEqual(float(x.max()), 1.0)
        self.assertLess(float(np.abs(x - 128 / 255).max()), 0.01)

    def test_rgb_image_is_grayscaled(self):
        from PIL import Image

        img = Image.new("RGB", (240, 64), (0, 0, 0))
        x = app.pil_to_input(img)
        self.assertEqual(x.shape, (1, 1, 32, 120))
        self.assertLess(float(x.max()), 0.01)


class LocateCaptchaTest(unittest.TestCase):
    def test_finds_largest_black_rect(self):
        """白底里一块 240x64 黑矩形 + 一个黑色杂点，应定位到黑矩形。"""
        rgb = np.full((600, 800, 3), 255, dtype=np.uint8)
        rgb[200:264, 100:340] = 0      # 验证码黑底
        rgb[400:410, 50:60] = 0        # 杂点（宽高比不对，应被过滤）
        self.assertEqual(app.locate_captcha(rgb), (100, 200, 240, 64))

    def test_no_black_returns_none(self):
        rgb = np.full((600, 800, 3), 255, dtype=np.uint8)
        self.assertIsNone(app.locate_captcha(rgb))

    def test_locate_submit_button_by_blue(self):
        """蓝色按钮 #4f7cff 在白底上，应被定位到；白色背景不应误判。"""
        rgb = np.full((600, 800, 3), 255, dtype=np.uint8)
        rgb[300:335, 400:466] = (79, 124, 255)  # 按钮 66x35
        self.assertEqual(app.locate_submit_button(rgb), (400, 300, 66, 35))

    def test_locate_submit_button_no_blue_returns_none(self):
        rgb = np.full((600, 800, 3), 255, dtype=np.uint8)
        self.assertIsNone(app.locate_submit_button(rgb))


class RecognizeTest(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.net = CaptchaNet()

    def test_answer_and_confidence_format(self):
        x = np.random.default_rng(0).random((1, 1, 32, 120)).astype(np.float32)
        answer, conf = app.recognize(self.net, x)
        self.assertEqual(len(answer), 4)
        self.assertTrue(answer.isdigit())
        self.assertEqual(conf.shape, (4,))
        self.assertTrue(np.all(conf >= 0.0) and np.all(conf <= 1.0))


class LoadTrainedNetTest(unittest.TestCase):
    def setUp(self):
        # find_latest_params 是在「父目录」里找各「子目录」下的 params.pkl，
        # 所以这里建 parent/run1/ 两级结构。
        self.parent = Path("runs") / "apptest"
        self.run = self.parent / "run1"
        shutil.rmtree(self.parent, ignore_errors=True)
        self.run.mkdir(parents=True, exist_ok=True)
        np.random.seed(0)
        net = CaptchaNet(hidden_size=16, num_classes=NUM_CLASSES)
        with open(self.run / "params.pkl", "wb") as f:
            pickle.dump(net.params, f)
        (self.run / "config.json").write_text(
            '{"model": "cnn", "hidden_size": 16}', encoding="utf-8"
        )

    def tearDown(self):
        shutil.rmtree(self.parent, ignore_errors=True)

    def test_loads_latest_and_rebuilds_structure(self):
        net, path = app.load_trained_net(str(self.parent))
        # 和「新建的同结构模型」比对形状，而不是硬编码某层维度，
        # 这样 captcha_net.py 结构怎么改（加宽/加层）这里都不会错。
        expected = CaptchaNet(hidden_size=16, num_classes=NUM_CLASSES)
        self.assertEqual(net.hidden_size, 16)
        self.assertEqual(
            {k: v.shape for k, v in net.params.items()},
            {k: v.shape for k, v in expected.params.items()},
        )
        self.assertEqual(Path(path), self.run / "params.pkl")


class BnRunningTest(unittest.TestCase):
    def test_bn_running_stats_restored(self):
        """BN 的 running 统计必须随 checkpoint 保存并恢复，否则 predict 归一化错乱。"""
        net = CaptchaNet(hidden_size=16, num_classes=36)
        x = np.random.default_rng(0).random((8, 1, 32, 120)).astype(np.float32)
        net.forward(x, train_flg=True)  # 产生非默认的 running 统计
        expected = net.layers["BatchNorm1"].running_mean.copy()

        checkpoint = {
            "params": {k: v for k, v in net.params.items()},
            "bn_running": {
                "BatchNorm1": {
                    "mean": net.layers["BatchNorm1"].running_mean.copy(),
                    "var": net.layers["BatchNorm1"].running_var.copy(),
                }
            },
        }
        out = Path("runs") / "_bn_test.pkl"
        try:
            with open(out, "wb") as f:
                pickle.dump(checkpoint, f)
            fresh = CaptchaNet(hidden_size=16, num_classes=36)
            app.load_params(fresh, out)
            np.testing.assert_array_equal(fresh.layers["BatchNorm1"].running_mean, expected)
        finally:
            out.unlink(missing_ok=True)


class HttpRoundTripTest(unittest.TestCase):
    """真实起一个线程内服务器，走一遍「取图→识别→提交」的完整链路。"""

    def setUp(self):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MiniHandler)
        self.server.truths = {}
        self.server.counter = 0
        self.server.truth = TRUTH
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.port}"

        jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(jar)
        )
        self.jar = jar
        np.random.seed(0)
        self.net = CaptchaNet()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def _token(self):
        for cookie in self.jar:
            if cookie.name == COOKIE:
                return cookie.value
        raise AssertionError("未收到 captcha cookie")

    def test_fetch_and_recognize_plumbing(self):
        answer, conf = app.fetch_and_recognize(self.opener, self.net, self.base)
        self.assertEqual(len(answer), 4)
        self.assertTrue(answer.isdigit())
        self.assertEqual(conf.shape, (4,))

    def test_submit_true_answer_returns_ok(self):
        app.fetch_and_recognize(self.opener, self.net, self.base)
        token = self._token()
        truth = self.server.truths[token]
        self.assertEqual(truth, TRUTH)

        result = app.submit(self.opener, truth, self.base)
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], "correct")

    def test_submit_wrong_answer_returns_wrong(self):
        app.fetch_and_recognize(self.opener, self.net, self.base)
        result = app.submit(self.opener, "9999", self.base)
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "wrong")

    def test_run_rounds_counts(self):
        stats = app.run_rounds(self.opener, self.net, 2, self.base)
        self.assertEqual(stats["total"], 2)
        self.assertIn(stats["correct"], (0, 1, 2))
        self.assertAlmostEqual(stats["word_acc"], stats["correct"] / 2)


if __name__ == "__main__":
    unittest.main()
