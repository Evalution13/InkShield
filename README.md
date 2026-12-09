# InkShield

**Writing Style Protection Against Unauthorized Handwriting Mimicry**

Jian Xiong · Wenbo Jiang · Zihan Wang · Rui Zhang · Wenshu Fan · Hongwei Li · Guowen Xu

[论文（arXiv）](https://arxiv.org/abs/2607.26976) · [项目主页](https://evalution13.github.io/InkShield/) · [方案图 PDF](docs/assets/inkshield-method.pdf) · [完整复现指南](docs/REPRODUCE.md)

InkShield 在公开手写参考图前保护作者的书写风格。方法通过诱饵作者选择与冻结生成替代模型优化，使参考图上的保护扰动集中在笔画边缘，从而减少风格模仿并保留参考图的视觉质量。在 One-DM 的 IAM 实验中，两个独立评估器的平均 Top-5 作者检索率由 **36.52%** 降至 **8.79%**。

[![InkShield 方法流程](docs/assets/inkshield-method.png)](docs/assets/inkshield-method.pdf)

## 目录

- [快速开始](#快速开始)
- [表 1 复现结果](#表-1-复现结果)
- [项目结构](#项目结构)
- [引用](#引用)

## 快速开始

建议使用 Linux x86-64、Python 3.10 和 CUDA GPU。先安装 [Git LFS](https://git-lfs.com/)，再克隆代码与实验资产。

~~~bash
git lfs install
git clone https://github.com/Evalution13/InkShield.git
cd InkShield
git lfs pull
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip check
cp configs/table1.env configs/table1.local.env
~~~

按[资源说明](docs/ASSETS.md)准备 IAM64 和外部模型，然后按[完整复现指南](docs/REPRODUCE.md)配置路径并运行。两个作者评估器的原始 checkpoint 与历史生成归档随仓库提供。

- **复算论文数值**：恢复历史产物后运行 `bash scripts/run_main.sh evaluate`，再以 `inkshield.table1 summarize --check-paper` 对照论文。
- **从模型重新生成**：运行 `bash scripts/run_main.sh reproduce`。设置 `LIMIT_WRITERS=2 LIMIT_WORDS=4` 可先检查小样本的生成、保护和评估流程。

## 表 1 复现结果

### 历史产物复算

默认配置在独立服务器验收通过。Clean 和 InkShield 各涉及 161 位作者和 12,880 张查询图，以下两行的 **19 个数值**在论文报告精度下全部吻合。

| 方法 | ResNet50 Top-1 / Top-5 ↓ | DeepWriter Top-1 / Top-5 ↓ | CER ↓ | HWD ↓ | FID ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 13.20% / 38.73% | 10.68% / 34.31% | 15.51% | 1.862 | 123.43 |
| InkShield | **2.12% / 9.21%** | **1.93% / 8.37%** | 17.40% | 2.157 | 137.17 |

InkShield 的参考图隐蔽性指标为 LPIPS **0.0078**、PSNR **33.44 dB**、SSIM **0.9856**、BgAbs **0.0000**、BgE **0.00%**。原始摘要和论文对照值可见 [`expected/`](expected/)。

### 全量新生成

两组各 12,880 张图均通过精确路径及逐图解码检查。

| 方法 | ResNet50 Top-1 / Top-5 ↓ | DeepWriter Top-1 / Top-5 ↓ | CER ↓ | HWD ↓ | FID ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 13.27% / 38.75% | 10.71% / 34.31% | 15.52% | 1.862 | 123.44 |
| InkShield | **2.37% / 9.70%** | **2.00% / 8.91%** | 17.48% | 2.117 | 136.60 |

## 项目结构

| 目录 | 内容 |
| --- | --- |
| [`inkshield/`](inkshield/) | 保护优化、One-DM 生成、作者检索、隐蔽性、CER 和图像质量指标 |
| [`scripts/`](scripts/) · [`configs/`](configs/) | 批处理入口与实验环境配置 |
| [`manifests/`](manifests/) | 161 张固定参考、805 张检索图库、80 个词和 P95 映射 |
| [`weights/`](weights/) · [`artifacts/`](artifacts/) | 作者分类器和历史产物归档，使用 Git LFS |
| [`expected/`](expected/) · [`tests/`](tests/) | 论文对照值、历史汇总和复现协议测试 |
| [`docs/`](docs/) · [`third_party/`](third_party/) | 复现文档、方案图、项目主页与第三方推理代码 |

## 引用

~~~bibtex
@article{xiong2026inkshield,
  title   = {InkShield: Writing Style Protection Against Unauthorized Handwriting Mimicry},
  author  = {Xiong, Jian and Jiang, Wenbo and Wang, Zihan and Zhang, Rui
             and Fan, Wenshu and Li, Hongwei and Xu, Guowen},
  journal = {arXiv preprint arXiv:2607.26976},
  year    = {2026}
}
~~~
