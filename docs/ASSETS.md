# Data and Model Assets

## IAM data

The experiments use English word images from the [IAM Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database). Obtain the preprocessed **English_data.zip** from the [official One-DM repository](https://github.com/dailenson/One-DM#-datasets), [Google Drive](https://drive.google.com/drive/folders/108TB-z2ytAZSIEzND94dyufybjpqVyn6), or [WiseModel](https://wisemodel.cn/models/SCUT-MMPR/One-DM/blob/main/English_data.zip). Follow the data providers’ terms. The release uses the prepared IAM64 images and the precomputed Laplace images from One-DM. Reference checksums in the archive detect differences introduced by preprocessing.

Arrange the files as shown or set equivalent paths in `configs/table1.local.env`.

~~~text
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
~~~

Keep the full real-image test split for HWD and FID. The 805 gallery images are used to build the writer retrieval gallery. Validate the fixed references and gallery against your local data with `python -m inkshield.table1 validate --data-root /path/to/IAM64-new`. Add `--clean-laplace-root /path/to/IAM64_laplace/test` to check the Laplace reference inputs for a fresh run.

## Models

| Default path | Source |
| --- | --- |
| `external/models/One-DM-ckpt.pt` | Official English checkpoint from the [One-DM Model Zoo](https://github.com/dailenson/One-DM#-model-zoo). |
| `external/models/stable-diffusion-v1-5/vae/` | [Stable Diffusion v1.5 VAE](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/main/vae). Keep `config.json` and the FP32 weights. The configuration can also point directly to a directory containing those files. |
| `external/models/trocr-base-handwritten/` | [Microsoft TrOCR](https://huggingface.co/microsoft/trocr-base-handwritten). Download the full model and processor files. |
| `external/models/VGG16_class_10400.pth` | [Font Square VGG16](https://github.com/aimagelab/font_square/releases/download/VGG-16/VGG16_class_10400.pth) weights for HWD. |
| `external/models/pt_inception-2015-12-05-6726825d.pth` | [pytorch-fid Inception](https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth) weights for FID and BFID. |
| `weights/resnet50_iamtrain_to_test161.pt` and `weights/deepwriter_iam161_trainpre.pt` | Original Table 1 evaluator checkpoints. Retrieve them with Git LFS and verify the [published SHA-256 values](../weights/SHA256SUMS.txt). |

The Hugging Face CLI can download the model directories.

~~~bash
huggingface-cli download stable-diffusion-v1-5/stable-diffusion-v1-5 \
  vae/config.json vae/diffusion_pytorch_model.safetensors \
  --local-dir external/models/stable-diffusion-v1-5
huggingface-cli download microsoft/trocr-base-handwritten \
  --local-dir external/models/trocr-base-handwritten
~~~

One-DM initializes TorchVision ResNet18, and LPIPS uses the TorchVision AlexNet backbone. If you run offline, place `resnet18-f37072fd.pth` and `alexnet-owt-7be5be79.pth` in Torch Hub’s `checkpoints/` directory. Use `python -c "import torch; print(torch.hub.get_dir())"` to locate it. The LPIPS calibration weights ship with `lpips==0.1.4`.

The bundled One-DM inference source retains its [upstream MIT license](../third_party/One-DM/LICENSE). The dataset and third-party checkpoints are subject to their respective providers’ terms.
