"""验证码网站：本地 HTTP 服务，出图 → 输入 → 判分。

复用同目录 CreatImage.make_batch 生成四位数字验证码图片（即「creatimage 接口」），
浏览器展示图片与一个输入框，提交后与真值比对，返回「正确 / 错误」。

无需安装 Flask 等 Web 框架（仅依赖 numpy / Pillow）。

用法::

    python captcha_web.py               # 默认 http://127.0.0.1:8000
    python captcha_web.py --port 9000   # 指定端口
    python captcha_web.py --selftest    # 不启动服务，只验证「出图→判分」链路
"""

from __future__ import annotations

import argparse
import io
import json
import secrets
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from captcha import LENGTH, load_pool, make_question, parse_answer, judge

# 出图放大倍数：32x120 的灰度图放大到 128x480，浏览器里再按 240x64 显示，更清晰。
SCALE = 4
COOKIE = "captcha_token"


# --------------------------------------------------------------------------- #
# 纯逻辑：可测试的部分
# --------------------------------------------------------------------------- #
class CaptchaStore:
    """token → 真值 的内存映射。每个 token 只允许判一次，判完即删。"""

    def __init__(self) -> None:
        self._truths: dict[str, str] = {}

    def put(self, token: str, truth: str) -> None:
        self._truths[token] = truth

    def get(self, token: str) -> str | None:
        return self._truths.get(token)

    def pop(self, token: str) -> str | None:
        return self._truths.pop(token, None)


def image_to_png(image: np.ndarray, scale: int = SCALE) -> bytes:
    """把单张灰度图 (H, W) float32 ∈[0,1] 转成放大后的 PNG 字节流。"""
    from PIL import Image

    array = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
    pil = Image.fromarray(array).resize(
        (image.shape[1] * scale, image.shape[0] * scale),
        Image.Resampling.LANCZOS,
    )
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()


def new_token() -> str:
    return secrets.token_hex(16)


def evaluate(store: CaptchaStore, token: str | None, raw_answer: str | None) -> dict:
    """比对作答与真值，返回可 JSON 化的判分结果。

    status 取值：correct / wrong / invalid / expired。
    """
    if not token:
        return {"ok": False, "status": "expired", "message": "验证码已失效，请刷新重试"}
    truth = store.pop(token)
    if truth is None:
        return {"ok": False, "status": "expired", "message": "验证码已失效，请刷新重试"}

    guess = parse_answer(raw_answer or "", LENGTH)
    if guess is None:
        return {"ok": False, "status": "invalid", "message": "请输入 4 位数字"}
    if judge(guess, truth):
        return {"ok": True, "status": "correct", "message": "正确"}
    return {"ok": False, "status": "wrong", "message": "错误"}


# --------------------------------------------------------------------------- #
# HTTP 处理
# --------------------------------------------------------------------------- #
class CaptchaHandler(BaseHTTPRequestHandler):
    """处理单个请求。pool / rng / store 由 make_server 注入到按次创建的子类上。"""

    pool: tuple[np.ndarray, np.ndarray]
    rng: np.random.Generator
    store: CaptchaStore

    def log_message(self, *args) -> None:  # 关闭默认的访问日志，保持终端干净
        pass

    # -- 路由 ------------------------------------------------------------- #
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send_html()
        elif path == "/captcha.png":
            self._send_captcha()
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if urlparse(self.path).path == "/check":
            self._handle_check()
        else:
            self.send_error(404)

    # -- 各端点 ------------------------------------------------------------ #
    def _send_html(self) -> None:
        body = INDEX_HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_captcha(self) -> None:
        x_pool, y_pool = self.pool
        image, truth = make_question(x_pool, y_pool, self.rng)
        token = new_token()
        self.store.put(token, truth)

        png = image_to_png(image)
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(png)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Set-Cookie", f"{COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax"
        )
        self.end_headers()
        self.wfile.write(png)

    def _handle_check(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length).decode("utf-8", "replace")
        answer = (parse_qs(raw).get("answer") or [None])[0]
        result = evaluate(self.store, self._read_cookie_token(), answer)

        body = json.dumps(result, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # -- 工具 -------------------------------------------------------------- #
    def _read_cookie_token(self) -> str | None:
        cookie = self.headers.get("Cookie", "")
        for part in cookie.split(";"):
            part = part.strip()
            if part.startswith(COOKIE + "="):
                return part[len(COOKIE) + 1:]
        return None


def make_server(
    port: int = 8000,
    split: str = "train",
    seed: int | None = None,
    pool: tuple[np.ndarray, np.ndarray] | None = None,
    store: CaptchaStore | None = None,
) -> ThreadingHTTPServer:
    """构造并返回一个已绑定地址的服务器（不启动 serve_forever）。

    ``pool`` / ``store`` 开放注入，便于测试时用假数据替代 55MB 的 MNIST。
    """
    if pool is None:
        pool = load_pool(split)
    store = store or CaptchaStore()

    handler = type(
        "ConfiguredCaptchaHandler",
        (CaptchaHandler,),
        {"pool": pool, "rng": np.random.default_rng(seed), "store": store},
    )
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


# --------------------------------------------------------------------------- #
# 页面
# --------------------------------------------------------------------------- #
INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>验证码</title>
<style>
  * { box-sizing: border-box; }
  body {
    font-family: "Microsoft YaHei", system-ui, sans-serif;
    background: #f5f6f8; margin: 0; min-height: 100vh;
    display: flex; align-items: center; justify-content: center;
  }
  .card {
    background: #fff; border-radius: 12px; width: 340px; padding: 30px 32px;
    box-shadow: 0 8px 30px rgba(0,0,0,.08); text-align: center;
  }
  h1 { font-size: 20px; color: #333; margin: 0 0 4px; }
  .sub { font-size: 13px; color: #999; margin-bottom: 18px; }
  .captcha-box {
    display: inline-block; border: 1px solid #e3e6ea; border-radius: 8px;
    overflow: hidden; cursor: pointer; line-height: 0;
  }
  .captcha-box img { display: block; width: 240px; height: 64px; }
  .hint { font-size: 12px; color: #aab; margin-top: 8px; }
  input[type=text] {
    width: 150px; padding: 10px 12px; font-size: 20px; letter-spacing: 5px;
    text-align: center; border: 1px solid #d5d9de; border-radius: 8px; outline: none;
  }
  input[type=text]:focus { border-color: #4f7cff; }
  button { border: none; border-radius: 8px; cursor: pointer; font-size: 15px; }
  .row { margin-top: 16px; display: flex; gap: 8px; justify-content: center; align-items: center; }
  #submit { background: #4f7cff; color: #fff; padding: 10px 18px; }
  #submit:hover { background: #3b68f0; }
  #refresh { background: #eef1f5; color: #444; padding: 8px 14px; margin-top: 12px; }
  .feedback { margin-top: 14px; min-height: 22px; font-size: 15px; font-weight: 600; }
  .ok { color: #27ae60; }
  .bad { color: #c0392b; }
</style>
</head>
<body>
  <div class="card">
    <h1>验证码</h1>
    <div class="sub">请输入图中 4 位数字</div>
    <div class="captcha-box" title="点击换一张"><img id="captcha" src="/captcha.png" alt="验证码"></div>
    <div class="hint">点击图片或按钮可换一张</div>
    <div class="row">
      <input type="text" id="answer" maxlength="4" inputmode="numeric"
             autocomplete="off" placeholder="4 位数字">
      <button id="submit" type="button">提交</button>
    </div>
    <button id="refresh" type="button">换一张</button>
    <div class="feedback" id="feedback"></div>
  </div>
<script>
  const img = document.getElementById('captcha');
  const answer = document.getElementById('answer');
  const feedback = document.getElementById('feedback');

  function reload() {
    img.src = '/captcha.png?t=' + Date.now();
    answer.value = '';
    feedback.textContent = '';
    feedback.className = 'feedback';
  }
  img.addEventListener('click', reload);
  document.getElementById('refresh').addEventListener('click', reload);

  function submit() {
    const value = answer.value.trim();
    fetch('/check', {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: 'answer=' + encodeURIComponent(value)
    })
      .then(r => r.json())
      .then(data => {
        feedback.textContent = (data.ok ? '✅ ' : '❌ ') + data.message;
        feedback.className = 'feedback ' + (data.ok ? 'ok' : 'bad');
        if (data.ok) { setTimeout(reload, 1200); }
        else if (data.status === 'wrong') { setTimeout(reload, 900); }
      });
  }
  document.getElementById('submit').addEventListener('click', submit);
  answer.addEventListener('keydown', e => { if (e.key === 'Enter') submit(); });
  answer.focus();
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    # 中文系统之外的 console（如 cp437）打印中文可能抛 UnicodeEncodeError，
    # 这里统一降级为替换字符，避免启动信息导致脚本崩溃。
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description="验证码网站（本地服务）")
    parser.add_argument("--port", type=int, default=8000, help="监听端口，默认 8000")
    parser.add_argument("--seed", type=int, default=None, help="固定随机种子（调试用）")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--selftest", action="store_true", help="不启动服务，只验证出图与判分链路")
    parser.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    args = parser.parse_args(argv)

    if args.selftest:
        store = CaptchaStore()
        x_pool, y_pool = load_pool(args.split)
        rng = np.random.default_rng(args.seed)
        for index in range(3):
            image, truth = make_question(x_pool, y_pool, rng)
            token = new_token()
            store.put(token, truth)
            result = evaluate(store, token, truth)
            assert result["ok"] is True, result
            print(f"[{index}] truth={truth} 判分={result['message']}")
        print("selftest OK")
        return 0

    try:
        server = make_server(port=args.port, split=args.split, seed=args.seed)
    except OSError as exc:
        print(
            f"无法监听端口 {args.port}：{exc}\n"
            f"端口可能已被占用，换一个试试：python captcha_web.py --port {args.port + 1}",
            file=sys.stderr,
            flush=True,
        )
        return 1

    host, port = server.server_address
    url = f"http://{host}:{port}"
    print(f"验证码网站已启动：{url}  （Ctrl+C 退出）", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
