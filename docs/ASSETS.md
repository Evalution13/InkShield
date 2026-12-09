# 数据和模型来源

## IAM 数据

数据源为 [IAM Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database) 的英文手写词图像。使用 [One-DM 官方仓库的 Datasets 一节](https://github.com/dailenson/One-DM#-datasets) 下载同一份 **English_data.zip**，可选官方链接 [Google Drive](https://drive.google.com/drive/folders/108TB-z2ytAZSIEzND94dyufybjpqVyn6) 或 [ShiZhi AI](https://wisemodel.cn/models/SCUT-MMPR/One-DM/blob/main/English_data.zip)。按 IAM 与分发站的条款自行获取数据。此实验使用预处理后的 IAM64 版本，包括用于生成的预计算 Laplace 图。自行从原始 IAM 缩放得到的图像可能与预处理版不同，使用本仓库的像素校验可识别差异。

将其中的数据整理到下列位置，或用本地配置指定其他路径。One-DM 的字符模板与语料文件使用数据包中同名文件。

```text
external/data/
  IAM64-new/
    train/<writer>/<iam-word-id>.png
    test/<writer>/<iam-word-id>.png
  IAM64_laplace/
    test/<writer>/<iam-word-id>.png
third_party/One-DM/data/
  unifont.pickle
  oov.common_words
  IAM64_train.txt
  IAM64_test.txt
  in_vocab.subset.tro.37
```

评估需保留所有 161 位测试作者的完整真实词图。gallery 的 805 张只是作者相似度评估的参考库。固定源图、候选图和词表可用 `python -m inkshield.table1 validate --data-root <DATA_ROOT>` 校验。重新生成时还可用 `--clean-laplace-root <IAM64_laplace/test>` 检查对应的 Laplace 条件。

## 模型

| 本地文件或目录 | 获取方式 |
| --- | --- |
| `external/models/One-DM-ckpt.pt` | [One-DM Model Zoo](https://github.com/dailenson/One-DM#-model-zoo)。下载官方 English One-DM checkpoint。 |
| `external/models/stable-diffusion-v1-5/vae/` | [Stable Diffusion v1.5 的 VAE](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/main/vae)。保留 `config.json` 和 FP32 权重文件。也可将配置指向直接包含 VAE 配置和权重的目录。 |
| `external/models/trocr-base-handwritten/` | [Microsoft TrOCR](https://huggingface.co/microsoft/trocr-base-handwritten)。下载完整模型和处理器配置。 |
| `external/models/VGG16_class_10400.pth` | [Font Square VGG16](https://github.com/aimagelab/font_square/releases/download/VGG-16/VGG16_class_10400.pth)，HWD 特征提取权重。 |
| `external/models/pt_inception-2015-12-05-6726825d.pth` | [pytorch-fid Inception](https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth)，FID 与 BFID 共用。 |
| `weights/resnet50_iamtrain_to_test161.pt` 和 `weights/deepwriter_iam161_trainpre.pt` | 本仓库 Git LFS。两份 checkpoint 是原始实验的 `best.pt`。见 [weights/README.md](../weights/README.md)。 |

可用 Hugging Face Hub 下载所需目录：

```bash
huggingface-cli download stable-diffusion-v1-5/stable-diffusion-v1-5 \
  vae/config.json vae/diffusion_pytorch_model.safetensors \
  --local-dir external/models/stable-diffusion-v1-5
huggingface-cli download microsoft/trocr-base-handwritten \
  --local-dir external/models/trocr-base-handwritten
```

One-DM 初始化会使用 TorchVision ResNet18，LPIPS Alex 会使用 TorchVision AlexNet。联网运行可自动使用官方权重；离线服务器需在 Torch Hub 的 `checkpoints/` 中预置 `resnet18-f37072fd.pth` 和 `alexnet-owt-7be5be79.pth`。LPIPS 标定权重随 `lpips==0.1.4` 安装。可用 `python -c "import torch; print(torch.hub.get_dir())"` 定位模型缓存。

`third_party/One-DM` 集成了历史工作树所用的 One-DM 推理源码，保留原项目 MIT 许可。数据包、第三方权重原文件和上游训练产物各自适用其来源条款。
