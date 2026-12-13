"""字体验证码渲染器（阶段 D）：用 PIL 字体现场渲染随机字符，替代已归档的 MNIST 拼接。

输出格式和旧的 CreatImage.make_batch 完全一致，模型无需改动：
    imgs  : (batch, 1, canvas_h, canvas_w) float32 ∈[0,1]，白字(≈1)黑底(0)
    labels: (batch, length) int64，值是 CHARSET 里的下标（0..NUM_CLASSES-1）

数据完全随机生成，不读任何数据集（mnist.pkl 不再需要），每次调用都是新的。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 字符集：数字 + 大写字母。去掉了 O 和 I（和 0、1 太像，真实验证码通常也删）
CHARSET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
NUM_CLASSES = len(CHARSET)

# Windows 常见字体，按优先级逐个尝试；一个都找不到就退回 PIL 默认位图字体。
_FONT_CANDIDATES = [
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/calibri.ttf",
]

# 字体大小（像素），相对 28x28 的字格，取几个不同档位增加多样性。
_FONT_SIZES = (20, 22, 24, 26)


def _load_fonts() -> list[ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    """加载所有可用的字体×大小组合；全失败则退回默认字体。"""
    fonts = []
    for path in _FONT_CANDIDATES:
        if not Path(path).is_file():
            continue
        for size in _FONT_SIZES:
            try:
                fonts.append(ImageFont.truetype(path, size))
            except Exception:
                pass
    return fonts or [ImageFont.load_default()]


def render_glyph(char: str, font, glyph: int = 28) -> Image.Image:
    """把单个字符画进 ``(glyph, glyph)`` 的灰度图，白字黑底、居中。"""
    img = Image.new("L", (glyph, glyph), 0)
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), char, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (glyph - w) / 2 - bbox[0]
    y = (glyph - h) / 2 - bbox[1]
    draw.text((x, y), char, fill=255, font=font)
    return img


def _stamp(canvas: np.ndarray, glyph_img: np.ndarray, y0: int, x0: int) -> None:
    """把 glyph（白字黑底）按「取亮」方式盖到画布上，模拟透明背景。

    真实验证码里，相邻字符重叠时是笔画叠加（谁白都算白），而不是后画的字符
    带着不透明黑底把前面的笔画抹掉。所以用 ``np.maximum``：白笔画叠加，黑色
    背景（0）不会覆盖已有笔画。
    """
    h, w = glyph_img.shape
    region = canvas[y0:y0 + h, x0:x0 + w]
    np.maximum(region, glyph_img, out=region)


def make_batch(
    batch: int = 64,
    length: int = 4,
    canvas_h: int = 32,
    canvas_w: int = 120,
    glyph: int = 28,
    rot: float = 15,
    jitter: int = 3,
    pitch: int = 18,
    noise: float = 0.05,
    lines: int = 3,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """渲染一批验证码。返回 ``(imgs (B,1,H,W) float32, labels (B,length) int64)``。

    ``noise`` 是椒盐噪声的像素占比（0~1）；``lines`` 是干扰线条数。
    """
    if rng is None:
        rng = np.random.default_rng()
    fonts = _load_fonts()

    width = glyph * length + 8      # 28*4+8 = 120，左右各 4px 边距（和旧版一致）
    pad_v = (canvas_h - glyph) // 2  # 垂直居中

    imgs = np.zeros((batch, 1, canvas_h, width), dtype=np.float32)
    labels = np.zeros((batch, length), dtype=np.int64)

    for b in range(batch):
        for pos in range(length):
            idx = int(rng.integers(0, NUM_CLASSES))
            font = fonts[int(rng.integers(0, len(fonts)))]
            glyph_img = render_glyph(CHARSET[idx], font, glyph)
            angle = float(rng.uniform(-rot, rot))
            rotated = glyph_img.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=0)
            x0 = 4 + pos * pitch + int(rng.integers(-jitter, jitter + 1))
            _stamp(imgs[b, 0], np.asarray(rotated, dtype=np.float32), pad_v, x0)
            labels[b, pos] = idx

    for b in range(batch):
        if noise > 0:  # 椒盐噪声：随机把一些像素设成随机灰度
            mask = rng.random((canvas_h, width)) < noise
            imgs[b, 0][mask] = rng.integers(0, 256, int(mask.sum()))
        if lines > 0:  # 干扰线：浅色线段，模拟真实验证码的干扰
            pil = Image.fromarray(imgs[b, 0].astype(np.uint8))
            draw = ImageDraw.Draw(pil)
            for _ in range(lines):
                x0, y0 = int(rng.integers(0, width)), int(rng.integers(0, canvas_h))
                x1, y1 = int(rng.integers(0, width)), int(rng.integers(0, canvas_h))
                draw.line((x0, y0, x1, y1), fill=int(rng.integers(120, 256)),
                          width=int(rng.integers(1, 3)))
            imgs[b, 0] = np.asarray(pil, dtype=np.float32)

    return imgs / 255.0, labels


def decode(labels) -> str:
    """把标签（下标）数组还原成字符字符串，如 ``[0,10,35] -> '0AZ'``。"""
    arr = np.asarray(labels).reshape(-1)
    return "".join(CHARSET[int(i)] for i in arr)


def preview(n: int = 16, cols: int = 4, save_path: str | None = None,
            rng: np.random.Generator | None = None, show: bool = True,
            noise: float = 0.05, lines: int = 3):
    """生成 ``n`` 张，拼成网格图展示（白字黑底），标题是真值。

    ``save_path`` 给定时另存为 PNG；``show=False`` 时不弹窗（测试/无显示环境用）。
    返回 matplotlib 的 Figure，方便调用方继续处理或关闭。
    """
    import matplotlib.pyplot as plt

    imgs, labels = make_batch(batch=n, noise=noise, lines=lines, rng=rng)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 1.2))
    axes = np.asarray(axes).reshape(-1)
    for i in range(n):
        axes[i].imshow(imgs[i, 0], cmap="gray", vmin=0.0, vmax=1.0)
        axes[i].set_title(decode(labels[i]), fontsize=11)
        axes[i].axis("off")
    for i in range(n, len(axes)):
        axes[i].axis("off")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
        print(f"已保存到 {save_path}", flush=True)
    if show:
        plt.show()
    return fig


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="预览字体验证码渲染结果")
    parser.add_argument("--n", type=int, default=16, help="生成张数，默认 16")
    parser.add_argument("--save", default=None, help="另存为 PNG 的路径（可选）")
    parser.add_argument("--no-show", action="store_true", help="不弹窗，只打印/存文件")
    parser.add_argument("--noise", type=float, default=0.05, help="椒盐噪声占比")
    parser.add_argument("--lines", type=int, default=3, help="干扰线条数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子，默认 0")
    args = parser.parse_args()
    preview(n=args.n, save_path=args.save, rng=np.random.default_rng(args.seed),
            show=not args.no_show, noise=args.noise, lines=args.lines)
