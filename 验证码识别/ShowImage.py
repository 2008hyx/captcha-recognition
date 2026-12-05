# 文件：D:\workplace\学习\MNIST四位拼接\preview_mnist4.py
# ① 最顶部：导包 + 把鱼书源码根目录加进模块搜索路径
import os,sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

sys.path.append(os.path.dirname(os.path.abspath(__file__)))                 # 让 from dataset.mnist ... 找得到
from dataset.mnist import load_mnist

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']   # 标题中文不显示方块

# ② 紧跟其后：取 0~255 原始像素（normalize=False 是硬要求）
(x_train, t_train), (x_test, t_test) = load_mnist(flatten=True, normalize=False)

# ③ 中间：上一轮那个 make_batch 函数，整段原样粘在这里，一个字别改
def make_batch(x_pool, labels_pool, batch=64, canvas_h=32, glyph=28, rot=12):
    imgs = np.zeros((batch, 1, canvas_h, glyph * 4 + 8), dtype=np.float32)  # 边距各 4px
    labels = np.zeros((batch, 4), dtype=np.int64)

    idx = np.random.randint(0, len(x_pool), (batch, 4))
    for b in range(batch):
        for pos in range(4):
            k = idx[b, pos]
            glyph_img = Image.fromarray(x_pool[k].reshape(28, 28).astype(np.uint8))
            angle = np.random.uniform(-rot, rot)
            rotated = glyph_img.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=0)

            x0 = 4 + pos * glyph
            imgs[b, 0, 2:30, x0:x0+28] = np.array(rotated)      # 垂直居中贴入
            labels[b, pos] = labels_pool[k]
    return imgs / 255.0, labels                                    # ← 上轮给的原函数体

# ④ 最末尾：主入口。查看代码只能放这里，且必须在 make_batch 调用之后
if __name__ == '__main__':
    imgs, labs = make_batch(x_train, t_train, batch=16)   # 先生成，才有东西可看
    print(imgs.shape, labs.shape)          # (16,1,32,128)  (16,4)
    print(imgs.dtype, imgs.min(), imgs.max())             # float32  0.0  1.0
    print('第0张标签：', ''.join(map(str, labs[0])))

    plt.imshow(imgs[0, 0], cmap='gray', vmin=0, vmax=1)  # 单张：取第0张、去掉通道轴
    plt.title(''.join(map(str, labs[0])))
    plt.axis('off')
    plt.show()

    # 想一次看 16 张，把上面 4 行换成下面这段（可选）
    fig, axes = plt.subplots(4, 4, figsize=(14, 5))
    for i, ax in enumerate(axes.ravel()):
        ax.imshow(imgs[i, 0], cmap='gray', vmin=0, vmax=1)
        ax.set_title(''.join(map(str, labs[i])))
        ax.axis('off')
    plt.tight_layout()
    # plt.savefig('mnist4_preview.png', dpi=150)   # 落盘，随时能翻
    plt.show()
