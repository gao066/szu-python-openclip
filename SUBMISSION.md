# NumPy OpenCLIP 图文检索 — 期末项目提交

**报告人**：高晨翔　**学号**：2025681114
**课程**：Python 程序设计（深圳大学 人工智能学院）
**指导教师**：舒婷

## 本仓库完成的内容

在课程骨架的基础上，只使用 NumPy、Pillow 与 Python 标准库，补全了九处与模型数值直接相关的计算
（共 45 处 `raise NotImplementedError`），其余已给出的步骤与调用结构保持不变：

| 练习 | 位置 | 内容 |
| --- | --- | --- |
| TODO-01 | `image_encoder.py · ImageEncoder.patchify` | 224×224 → 7×7 个 32×32 patch，展平为 [B,49,3072] |
| TODO-02 | `MultiHeadAttention.split_heads` | [B,L,D] → [B,H,L,64] |
| TODO-03 | `MultiHeadAttention.__call__` | Q/K/V、缩放点积、稳定 softmax、多头合并 |
| TODO-04 | `TransformerBlock.__call__` | pre-LN 与两条残差 |
| TODO-05 | `ImageEncoder.embed` | patch 投影、CLS 拼接、位置编码 |
| TODO-06 | `ImageEncoder.__call__` | 12 层前向、CLS 池化、投影与 L2 归一化 |
| TODO-07 | `text_encoder.py · TextEncoder.__call__` | 因果 12 层、EOT 池化、文本投影 |
| TODO-08 | `clip.py · CLIP.similarity` | 双向余弦相似度矩阵 |
| TODO-09 | `clip.py · CLIP.contrastive_loss` | 对称 CLIP 交叉熵 |

## 验收结果

```
$ python test.py --check
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2922595728106223e-05
T2I-01 ~ T2I-05 PASS
I2T-01 ~ I2T-05 PASS
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

图像与文本特征均与教师 FP32 参考在 `rtol=5e-4, atol=5e-5` 内一致。

## 实验报告

- [`report/main.pdf`](report/main.pdf)：9 页（封面 + 7 页正文 + 批阅页），中文正文，使用学院 LaTeX 模板
- `report/main.tex`、`report/figs/`：报告源码与插图，XeLaTeX 编译

## 权重文件未入库

`openclip.npz` 为 613 MB，超过 GitHub 单文件 100 MB 的限制，因此没有提交到仓库。
从课程资料中取到该文件后，放到本目录（与 `test.py` 同级）即可运行。
如需随仓库分发，可改用 Git LFS：

```powershell
git lfs track "openclip.npz"
git add .gitattributes openclip.npz
git commit -m "add weights via lfs"
```

## 运行环境与命令

Python 3.13 / NumPy 2.5.5 / Pillow 13.0。建议限制 BLAS 线程数，
默认线程下小矩阵乘法会被线程调度开销主导，实测慢约十倍：

```powershell
$env:OPENBLAS_NUM_THREADS = "4"
python test.py --check                                   # 参考与十例校验
python test.py --text "a giant panda eating bamboo"      # 以文搜图
python test.py --image "demo_data/images/xxx.jpg"        # 以图搜文
python test.py --interactive                             # 连续交互
```

参考耗时（4 线程）：模型加载 1.17 s，单张图片 1.12 s，单条文本 0.79 s。
