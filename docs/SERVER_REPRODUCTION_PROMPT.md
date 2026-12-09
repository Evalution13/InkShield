# 服务器复现检查清单（适用于人工操作或 AI 代理）

本清单用于在新目录或独立服务器上完成 InkShield 的完整复现与核验。

## 1. 准备代码与本地配置

1. 将仓库克隆或复制到新的独立工作目录，避免修改服务器上的原始数据或已有结果。
2. 阅读根目录 [`README.md`](../README.md)、[`docs/ASSETS.md`](ASSETS.md)、[`docs/REPRODUCE.md`](REPRODUCE.md) 以及 [`manifests/README.md`](../manifests/README.md)。
3. 可直接复用服务器现有的 IAM64-new、IAM64_laplace、One-DM checkpoint、Stable Diffusion v1.5 VAE、TrOCR、HWD、Inception 以及 TorchVision 缓存，无需重复下载。
4. 使用本仓库自带的 `third_party/One-DM` 推理源码，仅将官方字符模板和语料文件复制或软链接到 `third_party/One-DM/data/`。
5. 复制 `configs/table1.env` 为 `configs/table1.local.env`，填入本地路径和独立输出目录 `OUTPUT_ROOT`，并执行 `export CONFIG=configs/table1.local.env`。

## 2. 环境与资产核验

1. 记录服务器环境信息：GPU 型号、Python 版本、PyTorch / CUDA 版本、`python -m pip check` 结果及实际模型路径。
2. 校验 Git LFS 权重与归档完整性：

   ```bash
   (cd weights && sha256sum -c SHA256SUMS.txt)
   (cd artifacts && sha256sum -c SHA256SUMS.txt)
   ```

3. 校验数据集、Laplace 输入与四份清单（161 份参考图、805 张 gallery、80 个词、161 条目标池映射）：

   ```bash
   CARD=0 bash scripts/run_main.sh preflight
   ```

## 3. 归档输入恢复与评估核验（可选）

如需验证归档产物的评估结果，可恢复 `artifacts/table1_exact_inputs.zip`（或将路径指向服务器已有对应目录），验证每组 12,880 张查询图后运行评估与汇总对比：

```bash
python -m inkshield.restore_archived \
  --data-root /path/to/IAM64-new \
  --output outputs/archived_inputs

CLEAN_GEN_DIR=outputs/archived_inputs/generated/clean \
PROTECTED_GEN_DIR=outputs/archived_inputs/generated/inkshield \
PROTECTED_REF_ROOT=outputs/archived_inputs/references \
RUN_ID=archived_eval CARD=0 \
  bash scripts/run_main.sh evaluate

python -m inkshield.table1 summarize \
  --evaluation outputs/archived_eval/evaluation \
  --check-paper
```

## 4. 端到端新生成复现

使用独立的 `RUN_ID`，按顺序运行小样本冒烟与全量复现（不要将归档复算、小样本和全量结果混报）：

```bash
# 小样本冒烟（2 名作者 × 4 个词）
RUN_ID=smoke CARD=0 LIMIT_WRITERS=2 LIMIT_WORDS=4 \
  bash scripts/run_main.sh reproduce

# 全量端到端复现（资源与时间充足时）
RUN_ID=full_run CARD=0 bash scripts/run_main.sh reproduce
```

## 5. 输出汇总要求

复现完成后，按三类结果（归档复算、小样本冒烟、全量复现）分别整理并附上：
- 实际运行的命令与日志目录
- 生成的 `table1.csv` 与汇总差异检查结果
- 校验通过的图像数量
- 遇到的兼容性问题；若耗时阶段未能完成，注明最后完成的步骤及具体报错输出
