import numpy as np
from PIL import Image

def make_batch(x_pool, labels_pool, batch=64, canvas_h=32, glyph=28,
               rot=8, jitter=3, rng=None):
    """从 MNIST 原始像素池随机拼 4 位数字。

    x_pool      : (N, 784) uint8，0~255
    labels_pool : (N,) 整数标签
    返回        : (imgs (batch,1,canvas_h,120) float32 ∈[0,1],
                   labels (batch,4) int64)
    """
    if rng is None:
        rng = np.random.default_rng()

    width = glyph * 4 + 8            # 28*4+8 = 120，左右各 4px 边距
    pad_v = (canvas_h - glyph) // 2  # 32-28 → 2，垂直居中

    imgs = np.zeros((batch, 1, canvas_h, width), dtype=np.float32)
    labels = np.zeros((batch, 4), dtype=np.int64)

    idx = rng.integers(0, len(x_pool), (batch, 4))
    for b in range(batch):
        for pos in range(4):
            k = idx[b, pos]
            glyph_img = Image.fromarray(
                x_pool[k].reshape(glyph, glyph).astype(np.uint8)
            )
            angle = rng.uniform(-rot, rot)
            rotated = glyph_img.rotate(
                angle, resample=Image.Resampling.BICUBIC, fillcolor=0
            )

            x0 = 4 + pos * glyph + int(rng.integers(-jitter, jitter + 1))
            imgs[b, 0, pad_v:pad_v + glyph, x0:x0 + glyph] = np.asarray(rotated)
            labels[b, pos] = labels_pool[k]

    return imgs / 255.0, labels