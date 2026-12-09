# InkShield 表 1 复现

本仓库包含论文表 1 的 **Clean** 与 **InkShield P95** 两行。每组在 One-DM 的 OOV-U 协议上评估 161 位作者、每人 80 个词。作者检索使用每位作者 5 张，共 805 张真实 gallery 图像。

| 方法 | ResNet50 Top-1 / Top-5 | DeepWriter Top-1 / Top-5 | LPIPS | PSNR | SSIM | BgAbs | BgE | CER | HWD | FID |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 13.20% / 38.73% | 10.68% / 34.31% | — | — | — | — | — | 15.51% | 1.862 | 123.43 |
| InkShield | 2.12% / 9.21% | 1.93% / 8.37% | 0.0078 | 33.44 | 0.9856 | 0.0000 | 0.00% | 17.40% | 2.157 | 137.17 |

## 安装

建议使用 Linux x86-64、Python 3.10 和一张 CUDA GPU。下列命令使用 PyTorch 2.1 的 CUDA 11.8 wheel。运行前用 `nvidia-smi` 确认驱动和设备可用。整组生成按词批量处理 161 个风格条件，显存不足时先跑小样本。减少完整实验的批次大小会改变采样轨迹。

```bash
git lfs install
git lfs pull
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
cp configs/table1.env configs/table1.local.env
```

在 `configs/table1.local.env` 中配置数据和模型路径。默认目录结构、数据下载、VAE、TrOCR、HWD、Inception 以及首次运行所需的 TorchVision 权重见[资源准备说明](ASSETS.md)。两份论文使用的作者评估器已随仓库提供，启动脚本会校验 SHA-256。四份固定实验输入及其构造方法见 [manifests/README.md](../manifests/README.md)。

## 用原始实验产物复算两行

这个入口使用论文实验保存的 Clean 和 InkShield 生成图像，并从 IAM64-new 和归档中的像素差重建 161 张保护参考图。归档只带生成输出、扰动和参考图像素校验信息。恢复会验证每张原始与保护后参考图的灰度像素 SHA-256。评估仍需要完整的 IAM64-new 测试集，以计算每位作者的 HWD 和 FID。

```bash
python -m inkshield.restore_archived \
  --data-root /absolute/path/to/IAM64-new \
  --output outputs/archived_inputs

CLEAN_GEN_DIR=outputs/archived_inputs/generated/clean \
PROTECTED_GEN_DIR=outputs/archived_inputs/generated/inkshield \
PROTECTED_REF_ROOT=outputs/archived_inputs/references \
CONFIG=configs/table1.local.env RUN_ID=table1_archived CARD=0 \
bash scripts/run_main.sh evaluate

python -m inkshield.table1 summarize \
  --evaluation outputs/table1_archived/evaluation --check-paper
```

`--check-paper` 比较按论文精度舍入后的单元格并列出差异。结果在 `outputs/table1_archived/table1.csv`，逐图和逐作者指标及日志在同一运行目录。`expected/archived/` 保存原实验的指标摘要，可在不加载模型的情况下验证取列、单位和舍入。

```bash
python -m inkshield.table1 summarize --evaluation expected/archived --check-paper
```

## 从模型和输入重新生成

使用官方预处理数据中的 clean Laplace 图像。发布脚本将 clean 样式固定为参考清单中的一张图，使用种子 1001 和 50 步 DDIM；保护实验使用每位作者的 4 个 clean 伪目标、P95 诱饵、80 步边缘掩膜优化、16/255 扰动预算和 LPIPS 阈值 0.005。PGD 的随机起点、历史 Clean 的逐词参考及采样状态、硬件和算子实现都可能影响数值。需要对照投稿数字时，先走原始产物复算入口，再记录重新生成的结果与差值。

```bash
CONFIG=configs/table1.local.env CARD=0 bash scripts/run_main.sh preflight
CONFIG=configs/table1.local.env RUN_ID=table1_smoke CARD=0 \
  LIMIT_WRITERS=2 LIMIT_WORDS=4 bash scripts/run_main.sh reproduce
CONFIG=configs/table1.local.env RUN_ID=table1_fresh CARD=0 \
  bash scripts/run_main.sh reproduce
```

小样本的数值仅用于连通性检查。要把保护阶段的伪目标固定为历史 Clean，执行完整规模的重新生成，并在调用时设置 `CLEAN_GEN_DIR=outputs/archived_inputs/generated/clean`。每组完整结果必须包含精确的 12,880 个 `<writer>/<word>.png` 路径。运行目录需使用新的 `RUN_ID`。

## 独立服务器验收

发布版的默认评估流程已在独立服务器上验证，两行的 19 个数值与最终版论文在报告精度下一致。2 位作者 × 4 个词的小样本走通全部阶段，全量新生成结果及论文值见[仓库首页](../README.md#表-1-复现结果)。作者检索默认批大小为 64。FID 在样本数导致协方差秩不足时使用中心化特征的 SVD。

## 指标口径

- Top-1 和 Top-5 为按作者平均的源作者检索率。gallery 特征按作者聚合，ResNet50 和 DeepWriter 分别计算。
- 隐蔽性指标仅比较原始与保护后的参考图。BgE 在表中乘以 100。
- CER 来自 TrOCR，使用原实验 `cer_mean`，表中乘以 100。
- HWD 取 `mean_writer_hwd`。FID 取 `mean_writer_fid_crop64`，按作者计算后取均值。质量脚本的 BFID 列可供查阅。
- `python -m unittest discover -s tests -p test_table1_protocol.py` 验证实验清单、论文汇总及缺图检查。

控制服务器的 AI 可使用[第三方复现任务说明](SERVER_REPRODUCTION_PROMPT.md)。
