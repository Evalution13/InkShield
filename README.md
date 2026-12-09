# InkShield: Writing Style Protection Against Unauthorized Handwriting Mimicry

Jian Xiong, Wenbo Jiang, Zihan Wang, Rui Zhang, Wenshu Fan, Hongwei Li, Guowen Xu

[论文（arXiv:2607.26976）](https://arxiv.org/abs/2607.26976)

## 项目概述

InkShield 用于保护公开手写参考图中的作者书写风格。它选择风格距离处于第 95 百分位附近的诱饵作者，用冻结的 One-DM 替代模型优化保护扰动，并将扰动限制在笔画边缘。在 IAM 的 One-DM 实验中，两种评估器的平均 Top-5 原作者检索率从 36.52% 降至 8.79%。

## 方法框架

[![InkShield 方法框架，点击查看原始 PDF](docs/assets/inkshield-method.png)](docs/assets/inkshield-method.pdf)

[查看或下载原始方案图 PDF](docs/assets/inkshield-method.pdf)

## 项目结构

~~~text
InkShield/
├── inkshield/        保护优化、One-DM 生成与评估代码
├── scripts/          数据检查、生成和评估入口
├── configs/          实验配置模板
├── manifests/        固定参考图、检索图库、OOV-U 词表和 P95 映射
├── weights/          ResNet50 和 DeepWriter 原始分类器权重
├── artifacts/        表 1 历史生成图和保护扰动归档
├── expected/         论文对照值和历史评估汇总
├── tests/            复现协议检查
└── docs/             方案图、资源来源和复现指南
~~~

## 环境安装

建议使用 Linux x86-64、Python 3.10 和 CUDA GPU。权重与历史归档由 [Git LFS](https://git-lfs.com/) 管理。

~~~bash
git lfs install
git clone https://github.com/Evalution13/InkShield.git
cd InkShield
git lfs pull
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip check
cp configs/table1.env configs/table1.local.env
~~~

按[资源说明](docs/ASSETS.md)准备 IAM64 和外部模型，将本地路径填入 `configs/table1.local.env`。四份输入清单的来源与构造方法见[清单说明](manifests/README.md)。

## 实验复现

参照[完整复现指南](docs/REPRODUCE.md)准备输入后，可以复算历史产物，或独立运行生成、保护和评估。两条路径分别使用以下入口。

~~~bash
# 恢复历史产物，并在配置中填写生成图和保护参考图的目录后
CONFIG=configs/table1.local.env RUN_ID=table1_archived bash scripts/run_main.sh evaluate

# 从模型和数据重新生成
CONFIG=configs/table1.local.env RUN_ID=table1_fresh bash scripts/run_main.sh reproduce
~~~

用 `python -m inkshield.table1 summarize --evaluation <输出目录>/evaluation --check-paper` 核对历史复算结果。新生成流程支持 `LIMIT_WRITERS=2 LIMIT_WORDS=4` 的小样本检查。

## 表 1 结果

### 历史产物复算

同一默认配置在独立服务器验收通过。Clean 和 InkShield 各有 161 位作者、12,880 张查询图，**19 个数值**与最终版论文表 1 在报告精度下一致。

| 方法 | ResNet50 Top-1 / Top-5 ↓ | DeepWriter Top-1 / Top-5 ↓ | CER ↓ | HWD ↓ | FID ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 13.20% / 38.73% | 10.68% / 34.31% | 15.51% | 1.862 | 123.43 |
| InkShield | 2.12% / 9.21% | 1.93% / 8.37% | 17.40% | 2.157 | 137.17 |

InkShield 参考图的 LPIPS 为 0.0078，PSNR 为 33.44 dB，SSIM 为 0.9856，BgAbs 为 0.0000，BgE 为 0.00%。见[论文对照 CSV](expected/paper_table1.csv)。

### 全量新生成

两组各 12,880 张图均通过精确路径和逐张解码检查。新生成结果单独列示。

| 方法 | ResNet50 Top-1 / Top-5 ↓ | DeepWriter Top-1 / Top-5 ↓ | CER ↓ | HWD ↓ | FID ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 13.27% / 38.75% | 10.71% / 34.31% | 15.52% | 1.862 | 123.44 |
| InkShield | 2.37% / 9.70% | 2.00% / 8.91% | 17.48% | 2.117 | 136.60 |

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
