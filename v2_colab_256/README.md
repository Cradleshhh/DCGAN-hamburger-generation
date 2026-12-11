# Burger StyleGAN2-ADA (256×256 → 1024×1024) — v2 升级版

在保留原课程项目（MATLAB DCGAN 128×128 + Real-ESRGAN）全部历史文件与 Git 记录的前提下，新增 `v2_colab_256/` 工程，使用 **PyTorch + StyleGAN2-ADA + Google Colab L4 GPU** 将原生生成分辨率提升至 **256×256**，并在本地结合 **判别器 D + 结构完整度双门槛筛选** 与 **Real-ESRGAN 4× 超分**，最终产出 **25/25** 全员精品 **1024×1024** 汉堡图像及 **5120×5120** 拼贴大图。

## 核心改进对比

| 维度 | v1（原课程版本） | v2（Colab + 本地精筛超分版） |
| :--- | :--- | :--- |
| **框架** | MATLAB R2024a (`dlnetwork`) | PyTorch + `NVlabs/stylegan2-ada-pytorch` |
| **模型架构** | 6 级转置卷积 DCGAN + LSGAN + FM | **StyleGAN2-ADA**（Mapping Network + 风格调制卷积 + ADA 自适应增强） |
| **原生分辨率** | 128×128（超分至 512） | **256×256 原生输出**（超分至 **1024×1024**） |
| **训练策略** | 从零训练 | **256×256 预训练权重迁移学习** + 水平翻转 (`mirror=1`) + ADA (`target=0.6`) |
| **数据集规模** | 963 张 (`Burger_v2`) | **1,436 张**（`Burger_v2` + Food-101 汉堡 + Bing 爬取，经 CLIP 过滤 + `rembg` 去背白底居中 + pHash 去重） |
| **评估指标** | FID | **FID50k = 17.1106**，**KID50k = 0.001825**（600 kimg） |
| **筛选与超分** | D 评分筛选 + 512 超分 | **D 分数 + 面包结构/白底纯净度双门槛筛选** + `realesrgan-x4plus` 4× → **1024×1024** + **5120×5120** 大图 |

## 实验结果（L4 GPU, 600 kimg）

- `560 kimg`: `FID50k = 18.3106`, `KID50k = 0.002136`
- `580 kimg`: `FID50k = 17.7193`, `KID50k = 0.001872`
- **`600 kimg` (Best)**: **`FID50k = 17.1106`**, **`KID50k = 0.001825`**

## 目录结构

```
v2_colab_256/
├── README.md
├── scripts/
│   ├── prepare_dataset.py      # 数据集扩充、CLIP 过滤、rembg 去背、256×256 白底居中、去重
│   ├── train_stylegan2_ada.py  # StyleGAN2-ADA 迁移学习训练（含 PyTorch 2.x/Pillow 10+ 兼容补丁）
│   ├── generate_and_eval.py    # 256×256 样本生成、潜空间插值 GIF、FID/KID 曲线绘制
│   └── curate_and_upscale.py   # 本地 D 分数 + 结构完整度双门槛筛选 + Real-ESRGAN 4× 超分 (1024×1024)
└── results/
    ├── fid_kid_curve_v2.png            # FID50k / KID50k 收敛曲线
    ├── burger_interpolation_256.gif    # 潜空间平滑渐变动画
    ├── curated_256/                    # 精筛 25 张 256×256 样本 + 5×5 拼贴 + scores.json
    └── curated_1024/                   # Real-ESRGAN 4× 超分 1024×1024 样本 + 5120×5120 大图
```

## 精筛 1024×1024 展示（5×5 拼贴预览）

![Curated 1024x1024 5x5 Montage](results/curated_1024/montage_5x5_1024_preview.jpg)
