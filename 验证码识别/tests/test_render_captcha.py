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


class DecodeTest(unittest.TestCase):
    def test_charset_definition(self):
        self.assertEqual(len(CHARSET), NUM_CLASSES)
        self.assertEqual(CHARSET[0], "0")
        self.assertEqual(CHARSET[10], "A")
        self.assertEqual(CHARSET[-1], "Z")

    def test_decode(self):
        self.assertEqual(decode(np.array([0, 10, 35])), "0AZ")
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
