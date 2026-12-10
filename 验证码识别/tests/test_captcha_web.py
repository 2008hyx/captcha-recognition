"""captcha_web 的纯逻辑 + HTTP 往返测试（不读 55MB 的 MNIST）。

HTTP 测试用 fake_pool 注入假像素池，真实启动一个线程内服务器，
用 urllib + CookieJar 走一遍「取图 → 拿 cookie → 提交 → 判分」的完整链路。
"""

import http.cookiejar
import sys
import threading
import unittest
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import captcha_web as cw


def fake_pool(n: int = 60, seed: int = 0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (n, 784), dtype=np.uint8), rng.integers(0, 10, n)


class StoreTest(unittest.TestCase):
    def test_put_get_pop(self):
        store = cw.CaptchaStore()
        store.put("abc", "1234")
        self.assertEqual(store.get("abc"), "1234")
        self.assertEqual(store.pop("abc"), "1234")
        self.assertIsNone(store.get("abc"))

    def test_missing_token(self):
        store = cw.CaptchaStore()
        self.assertIsNone(store.get("nope"))
        self.assertIsNone(store.pop("nope"))


class TokenTest(unittest.TestCase):
    def test_length_and_hex(self):
        token = cw.new_token()
        self.assertEqual(len(token), 32)
        int(token, 16)  # 纯十六进制

    def test_unique(self):
        self.assertNotEqual(cw.new_token(), cw.new_token())


class ImageToPngTest(unittest.TestCase):
    def test_returns_png_bytes(self):
        x_pool, y_pool = fake_pool()
        from human_check import make_question

        image, _ = make_question(x_pool, y_pool, np.random.default_rng(0))
        png = cw.image_to_png(image)
        self.assertTrue(png.startswith(b"\x89PNG"))
        self.assertGreater(len(png), 100)

    def test_scaled_size(self):
        from PIL import Image
        import io

        x_pool, y_pool = fake_pool()
        from human_check import make_question

        image, _ = make_question(x_pool, y_pool, np.random.default_rng(0))
        png = cw.image_to_png(image, scale=4)
        with Image.open(io.BytesIO(png)) as im:
            self.assertEqual(im.size, (120 * 4, 32 * 4))


class EvaluateTest(unittest.TestCase):
    def setUp(self):
        self.store = cw.CaptchaStore()
        self.store.put("tok", "1234")

    def test_correct(self):
        result = cw.evaluate(self.store, "tok", "1234")
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], "correct")
        self.assertEqual(result["message"], "正确")

    def test_wrong(self):
        result = cw.evaluate(self.store, "tok", "1235")
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "wrong")
        self.assertEqual(result["message"], "错误")

    def test_invalid_answer(self):
        for bad in ("12", "12345", "abcd", ""):
            with self.subTest(bad=bad):
                store = cw.CaptchaStore()
                store.put("tok", "1234")
                result = cw.evaluate(store, "tok", bad)
                self.assertEqual(result["status"], "invalid")

    def test_expired_token(self):
        result = cw.evaluate(self.store, "ghost", "1234")
        self.assertEqual(result["status"], "expired")
        result_none = cw.evaluate(self.store, None, "1234")
        self.assertEqual(result_none["status"], "expired")

    def test_token_consumed_once(self):
        cw.evaluate(self.store, "tok", "1234")
        self.assertIsNone(self.store.get("tok"))
        again = cw.evaluate(self.store, "tok", "1234")
        self.assertEqual(again["status"], "expired")


class HttpRoundTripTest(unittest.TestCase):
    """真实 HTTP 往返：GET 页面 / GET 图片 / POST 判分。"""

    def setUp(self):
        self.store = cw.CaptchaStore()
        self.server = cw.make_server(port=0, pool=fake_pool(), store=self.store)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

        jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(jar)
        )
        self.base = f"http://127.0.0.1:{self.port}"
        self.jar = jar

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def _cookie_token(self):
        for cookie in self.jar:
            if cookie.name == cw.COOKIE:
                return cookie.value
        raise AssertionError("未收到 captcha cookie")

    def _post(self, answer):
        data = urllib.parse.urlencode({"answer": answer}).encode("utf-8")
        with self.opener.open(f"{self.base}/check", data=data, timeout=5) as resp:
            import json

            return json.loads(resp.read().decode("utf-8"))

    def test_page_serves_html(self):
        with self.opener.open(f"{self.base}/", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            body = resp.read().decode("utf-8")
        self.assertIn("验证码", body)
        self.assertIn('id="answer"', body)

    def test_captcha_sets_cookie_and_is_png(self):
        with self.opener.open(f"{self.base}/captcha.png", timeout=5) as resp:
            self.assertEqual(resp.headers["Content-Type"], "image/png")
            png = resp.read()
        self.assertTrue(png.startswith(b"\x89PNG"))
        self.assertTrue(self._cookie_token())

    def test_correct_answer_returns_ok(self):
        self.opener.open(f"{self.base}/captcha.png", timeout=5)
        token = self._cookie_token()
        truth = self.store.get(token)
        self.assertIsNotNone(truth)

        result = self._post(truth)
        self.assertTrue(result["ok"])
        self.assertEqual(result["message"], "正确")

    def test_wrong_answer_returns_wrong(self):
        self.opener.open(f"{self.base}/captcha.png", timeout=5)
        token = self._cookie_token()
        truth = self.store.get(token)
        wrong = "".join("9" if d != "9" else "0" for d in truth)

        result = self._post(wrong)
        self.assertFalse(result["ok"])
        self.assertEqual(result["message"], "错误")


if __name__ == "__main__":
    unittest.main()
