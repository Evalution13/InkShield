# Data and Model Assets

This guide explains how to download, organize, and verify the external datasets and model checkpoints required by InkShield.

## IAM Dataset

Experiments use English word images from the [IAM Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database).

1. Download the preprocessed **English_data.zip** archive from one of the official sources (subject to the providers' terms):
   - [One-DM GitHub repository](https://github.com/dailenson/One-DM#-datasets)
   - [Google Drive](https://drive.google.com/drive/folders/108TB-z2ytAZSIEzND94dyufybjpqVyn6)
   - [WiseModel](https://wisemodel.cn/models/SCUT-MMPR/One-DM/blob/main/English_data.zip)

2. Arrange the extracted files in the default directory layout below (or point `configs/table1.local.env` to your own paths):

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

   Keep the full `IAM64-new/test/` split for HWD and FID evaluation.

3. Validate the local dataset and Laplace inputs against the repository manifests:

   ```bash
   python -m inkshield.table1 validate \
     --data-root /path/to/IAM64-new \
     --clean-laplace-root /path/to/IAM64_laplace/test
   ```

   If you only plan to run `evaluate` mode on pre-generated images, you can omit `--clean-laplace-root`.

## Model Checkpoints

| Default path | Source |
| --- | --- |
| `external/models/One-DM-ckpt.pt` | English checkpoint from the [One-DM Model Zoo](https://github.com/dailenson/One-DM#-model-zoo). |
| `external/models/stable-diffusion-v1-5/vae/` | [Stable Diffusion v1.5 VAE](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/main/vae) (`config.json` and FP32 weights). `STABLE_DIFFUSION_PATH` may point to either the parent directory or the `vae/` directory directly. |
| `external/models/trocr-base-handwritten/` | Full model and processor files from [Microsoft TrOCR](https://huggingface.co/microsoft/trocr-base-handwritten). |
| `external/models/VGG16_class_10400.pth` | [Font Square VGG16](https://github.com/aimagelab/font_square/releases/download/VGG-16/VGG16_class_10400.pth) weights for HWD. |
| `external/models/pt_inception-2015-12-05-6726825d.pth` | [pytorch-fid Inception](https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth) weights for FID and BFID. |
| `weights/resnet50_iamtrain_to_test161.pt`<br>`weights/deepwriter_iam161_trainpre.pt` | Writer retrieval evaluator checkpoints stored via Git LFS. Verify with [`weights/SHA256SUMS.txt`](../weights/SHA256SUMS.txt). |

You can download the Hugging Face models with `huggingface-cli`:

```bash
huggingface-cli download stable-diffusion-v1-5/stable-diffusion-v1-5 \
  vae/config.json vae/diffusion_pytorch_model.safetensors \
  --local-dir external/models/stable-diffusion-v1-5

huggingface-cli download microsoft/trocr-base-handwritten \
  --local-dir external/models/trocr-base-handwritten
```

## Offline Cache Notes

Use assets from the listed providers and pin the upstream revision or release. The runner verifies the two shipped evaluator weights against `weights/SHA256SUMS.txt`. For external One-DM, VAE, TrOCR, HWD, Inception, and One-DM glyph assets, verify provider digests when available. Record the source revision and SHA-256 of each externally validated file in your experiment log. A locally computed digest identifies the file used in a run; it does not authenticate the download.

InkShield's tensor checkpoints use weights-only loading. If a legacy checkpoint is rejected, obtain a tensor state dictionary from the provider and verify it before use. Keep `unifont.pickle` from the verified official One-DM distribution, as the upstream loader still deserializes this file. Use a supported PyTorch version when handling external checkpoints.

One-DM initializes TorchVision ResNet18, and LPIPS uses the TorchVision AlexNet backbone. When running on a machine without internet access, place `resnet18-f37072fd.pth` and `alexnet-owt-7be5be79.pth` inside Torch Hub's `checkpoints/` directory. Locate that directory with:

```bash
python -c "import torch; print(torch.hub.get_dir())"
```

LPIPS calibration weights are bundled with `lpips==0.1.4`.

## Licenses

The InkShield code is released under the [MIT License](../LICENSE). The bundled One-DM inference code retains its [upstream MIT license](../third_party/One-DM/LICENSE). Datasets and third-party model weights are governed by their respective providers' terms.
