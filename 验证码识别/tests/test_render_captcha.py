"""render_captcha 字体渲染器的契约测试。"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from render_captcha import CHARSET, NUM_CLASSES, decode, make_batch, preview


class MakeBatchTest(unittest.TestCase):
    def test_shape_and_dtype(self):
        imgs, labels = make_batch(batch=8, rng=np.random.default_rng(0))
        self.assertEqual(imgs.shape, (8, 1, 32, 120))
        self.assertEqual(imgs.dtype, np.float32)
        self.assertEqual(labels.shape, (8, 4))
        self.assertEqual(labels.dtype, np.int64)

    def test_value_range_and_not_blank(self):
        imgs, _ = make_batch(batch=8, rng=np.random.default_rng(0))
        self.assertGreaterEqual(float(imgs.min()), 0.0)
        self.assertLessEqual(float(imgs.max()), 1.0)
        self.assertGreater(float(imgs.max()), 0.5)  # 有笔画，不是全黑

    def test_labels_within_charset(self):
        _, labels = make_batch(batch=16, rng=np.random.default_rng(0))
        self.assertTrue(np.all(labels >= 0) and np.all(labels < NUM_CLASSES))

    def test_same_seed_same_output(self):
        a, la = make_batch(batch=4, rng=np.random.default_rng(7))
        b, lb = make_batch(batch=4, rng=np.random.default_rng(7))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(la, lb)

    def test_different_seed_different_output(self):
        a, _ = make_batch(batch=4, rng=np.random.default_rng(1))
        b, _ = make_batch(batch=4, rng=np.random.default_rng(2))
        self.assertFalse(np.array_equal(a, b))

    def test_noise_and_lines(self):
        """加噪点和干扰线后，形状和值域不变。"""
        imgs, _ = make_batch(batch=4, noise=0.05, lines=3, rng=np.random.default_rng(0))
        self.assertEqual(imgs.shape, (4, 1, 32, 120))
        self.assertGreaterEqual(float(imgs.min()), 0.0)
        self.assertLessEqual(float(imgs.max()), 1.0)


class StampTest(unittest.TestCase):
    def test_overlap_keeps_previous_strokes(self):
        """重叠合成必须「取亮」：后一个字符的黑底不能抹掉前一个字符的白笔画。

        回归 bug：旧实现用直接赋值 ``canvas[...] = glyph``，后一个字符的不透明
        黑底会把前一个字符的右侧笔画整块抹掉（F 只剩竖杠像 1）。
        """
        from render_captcha import _load_fonts, _stamp, render_glyph

        font = _load_fonts()[0]
        a = np.asarray(render_glyph("M", font, 28), dtype=np.float32)  # 宽字符
        b = np.asarray(render_glyph("1", font, 28), dtype=np.float32)  # 窄字符，黑底

        canvas = np.zeros((28, 60), dtype=np.float32)
        _stamp(canvas, a, 0, 0)      # 第一个放左边
        _stamp(canvas, b, 0, 14)     # 第二个右移 14px，重叠 14px

        # 第一个字符的所有白像素合成后必须仍然 > 0（没被 b 的黑底抹掉）
        self.assertTrue(np.all(canvas[:, 0:28][a > 0] > 0))
        # 第二个字符的白像素也都盖上了
        self.assertTrue(np.all(canvas[:, 14:42][b > 0] > 0))

    def test_stamp_is_union(self):
        """取亮合成等价于两个字符白像素的并集。"""
        from render_captcha import _load_fonts, _stamp, render_glyph

        font = _load_fonts()[0]
        a = np.asarray(render_glyph("M", font, 28), dtype=np.float32)
        b = np.asarray(render_glyph("W", font, 28), dtype=np.float32)

        canvas = np.zeros((28, 42), dtype=np.float32)
        _stamp(canvas, a, 0, 0)
        _stamp(canvas, b, 0, 14)

        expected = np.maximum(
            np.pad(a, ((0, 0), (0, 14))),   # a 在左，右补 0 到宽 42
            np.pad(b, ((0, 0), (14, 0))),   # b 在右，左补 0 到宽 42
        )
        np.testing.assert_array_equal(canvas, expected)


class DecodeTest(unittest.TestCase):
    def test_charset_definition(self):
        self.assertEqual(len(CHARSET), NUM_CLASSES)
        self.assertEqual(CHARSET[0], "0")
        self.assertEqual(CHARSET[10], "A")
        self.assertEqual(CHARSET[-1], "Z")

    def test_decode(self):
        self.assertEqual(decode(np.array([0, 10, 33])), "0AZ")
        self.assertEqual(decode([1, 2, 3, 4]), "1234")


class PreviewTest(unittest.TestCase):
    def test_preview_saves_png(self):
        import matplotlib.pyplot as plt

        out = Path("_preview_test.png")
        try:
            fig = preview(n=4, save_path=str(out), rng=np.random.default_rng(0), show=False)
            plt.close(fig)
            self.assertTrue(out.is_file())
            self.assertGreater(out.stat().st_size, 1000)  # 不是空文件
        finally:
            out.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
