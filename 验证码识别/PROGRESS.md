# 验证码识别 —— 项目进度与要点

> 最后更新：2026-12-11。基于《深度学习入门》（鱼书）的学习项目。

## 一句话状态

训练框架完整（数据 → 模型 → 训练 → 评估 → 错例人工核验）。CNN 在 MNIST 四位拼接上
10000 张 × 16 轮达到：验证 77.6% / 测试 79.4% / 逐位 94%。人眼能认出错例 → 瓶颈是
模型没学够（不是旋转太难）。**下一步：加宽加数据。**

## 文件地图（D:\ds workplace\验证码识别\）

| 文件 | 作用 |
|---|---|
| `CreatImage.py` | 生成器：MNIST 四位拼接，32×120，rot=8 / jitter=3，seed 可复现 |
| `captcha_net.py` | CNN 装配：Conv(16)→Pool→Conv(32)→Pool→Affine(7680→hidden)→Affine(→40)，He 初始化 |
| `captcha_mlp.py` | MLP 对照（TwoLayerNet 风格，loss/gradient/accuracy 齐） |
| `common/` | 鱼书层实现（MIT，原样复制） |
| `train.py` | 训练：Adam 1e-3、早停（默认 patience=3）、`--rot/--jitter/--target-acc`、落盘 |
| `test_errors.py` | 收集错例：自动选最新 params、清空旧图、存 `runs/errors/真值_预测.png` |
| `human_check.py` | 人工检验工具（测人类上限，Tk 窗口） |
| `tests/` | 50 个单测（网站相关 15 个已随网站迁出） |

> 网站（`captcha_web.py` 及其依赖）已打包迁移到 `D:\ds workplace\网站\`，独立运行，见该目录。

## 关键结论 / 决策（别重新踩）

1. **0.01 初始化会让深层网络信号塌缩**（logits std 1e-4，SGD 1000 步不动）；必须用 He `sqrt(2/n)`。
2. **val ≈ char⁴**（0.94⁴≈0.78≈实测 77.6%）→ 提升瓶颈在单字符准确率，不在整串对齐。
3. 错例混淆对：8↔5、9↔8、3↔9、7↔2、0↔4；且模型在错的位置置信度偏低（0.3~0.7）。
4. **人眼能认出错例** → 是模型没学够，不是数据太难。下一步加宽加数据，不是降 rot。
5. 生成数据在内存现造、用完即丢，**不落盘、不改 mnist.pkl**；训练只改 `params`，不改代码。
6. 数值梯度校验用 eps≈1e-5（ReLU 拐点会污染大 eps）。
7. 测试集只在最后看一次；早停用验证集整图准确率（`--patience`）。

## 下一步（已决定）

```powershell
python train.py --train-size 20000 --hidden-size 256 --epochs 20 --target-acc 0.9 --out runs/cnn-20k256
```

- 若 char 卡在 96% 上不去 → 再考虑加卷积层，或换真实验证码渲染器（阶段 D）。
- 若 val 到 90% → 跑 `test_errors.py` 看剩余错例，进入难度阶梯（干扰线/噪点）。

## 环境与约定

- Python 3.14，纯 numpy（**无 torch**；沙箱装不上 torch）。
- 仓库规则（AGENTS.md）：每次改动一个 commit + 对应测试；Conventional Commits。
- 未跟踪遗留：`common/multi_layer_net.py`、`common/multi_layer_net_extend.py`、`common/trainer.py`（未引用，待决定去留）。
