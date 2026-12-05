# 四位验证码识别（numpy 版）

跟着《深度学习入门：基于Python的理论与实现》做的一个练习项目：用 MNIST 的数字拼成
四位验证码，训练一个能认它的网络。

所有层都来自书里的 `common/`，没有用任何深度学习框架——目的就是把书上的东西亲手拼一遍。

## 目录

| 文件 | 作用 |
|---|---|
| `CreatImage.py` | 从 MNIST 像素池拼四位图（随机旋转 + 位置抖动） |
| `dataset/mnist.py` | 鱼书的 MNIST 读取器（`mnist.pkl` 需自行下载，不入库） |
| `common/` | 鱼书的层与优化器：Relu / Affine / Convolution / Pooling / SoftmaxWithLoss / SGD / Adam |
| `captcha_mlp.py` | 两层全连接（TwoLayerNet 的四头版），快速基线 |
| `captcha_net.py` | 两层卷积 + 多头分类 |
| `data.py` | 训练流、固定验证集/测试集 |
| `checkpoint.py` | 参数存取（原地写回） |
| `train.py` | 训练入口 |
| `predict.py` | 推理入口 |
| `human_check.py` | 人工检验工具，用来测这套题的人类上限 |
| `ShowImage.py` | 人眼预览拼接效果 |

## 快速开始

```powershell
cd 'D:\ds workplace\验证码识别'

python human_check.py --count 10                  # 先看看题长什么样
python train.py --model mlp --epochs 10 --train-size 20000
python predict.py --demo 10
```

跑测试（在仓库根目录）：

```powershell
python -m unittest discover -s "验证码识别/tests"
```

## 当前实测

| 模型 | 数据 | 整图准确率 | 耗时 |
|---|---|---|---|
| `mlp` | 20000 张 × 10 epoch | 60.3% | 约 60 秒 |
| `cnn` | 3000 张 × 3 epoch | 5.7% | 约 79 秒/epoch |

`mlp` 明显还没收敛（曲线还在爬），调到 20–30 个 epoch 预计能到 70% 上下。
它是全连接，对位置变化敏感——这也正好说明为什么后面要上卷积。

`cnn` 在 numpy 下约 1.5 秒/步（batch 64），全量 6 万张要 20 多分钟一个 epoch，
当前不适合做大实验。真要上规模，得换 PyTorch。

## 几个约定

- 图像统一是 `(N, 1, 32, 120)`，值域 `0~1`；
- 四位数字，字符集 `0123456789`，一位一个分类头；
- 训练集边训边造（无限样本），验证/测试集用固定 seed 只造一次；
- 训练池、验证池、测试池互不相交。
