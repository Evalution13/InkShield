# InkShield: Writing Style Protection Against Unauthorized Handwriting Mimicry

[![arXiv: 2607.26976](https://img.shields.io/badge/arXiv-2607.26976-b31b1b.svg)](https://arxiv.org/abs/2607.26976) [![License: See notices](https://img.shields.io/badge/License-See%20notices-e1ad0e.svg)](#license) [![Python 3.10](https://img.shields.io/badge/Python-3.10-3776ab.svg)](requirements.txt)

## Table of Contents

- [Overview](#overview)
- [Results](#results)
- [Framework Architecture](#framework-architecture)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Evaluation](#evaluation)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Citation](#citation)
- [License](#license)

## Overview

InkShield protects handwriting references before they are shared publicly. It uses a decoy writer to guide a small perturbation along ink-stroke edges, making the released reference less useful for reproducing the original writer’s style while preserving its appearance. The comparison below shows how different protections affect the reference image, where they apply perturbations, and the handwriting generated for the same word.

![One-DM comparison of Clean, DiffusionGuard, PhotoGuard, StyleGuard, Anti-DreamBooth, and InkShield](figure/figure3.png)

*Figure 3. Qualitative comparison on One-DM for the word “planets.” Rows show the reference images, masks or perturbations, and resulting generations.*

## Results

The release reproduces the **Clean** and **InkShield P95** rows of Table 1 on IAM OOV-U. Each run evaluates 161 writers and 80 words per writer, for **12,880 generated images per condition**. Across the two independent writer evaluators, mean Top-1 and Top-5 source-writer retrieval fell from **11.94% / 36.52%** to **2.03% / 8.79%**.

### Archived reproduction

Re-evaluation of the archived experiment outputs matched all **19 reported values** in Table 1 at the paper’s precision.

| Method | ResNet50 Top-1 / Top-5 ↓ | DeepWriter Top-1 / Top-5 ↓ | CER ↓ | HWD ↓ | FID ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 13.20% / 38.73% | 10.68% / 34.31% | 15.51% | 1.862 | 123.43 |
| InkShield | **2.12% / 9.21%** | **1.93% / 8.37%** | 17.40% | 2.157 | 137.17 |

| Method | LPIPS ↓ | PSNR (dB) ↑ | SSIM ↑ | BgAbs ↓ | BgE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| InkShield | 0.0078 | 33.44 | 0.9856 | 0.0000 | 0.00% |

### Fresh generation

A new end-to-end run generated 12,880 images per condition. Every expected writer–word path was present, and every image was decoded.

| Method | ResNet50 Top-1 / Top-5 ↓ | DeepWriter Top-1 / Top-5 ↓ | CER ↓ | HWD ↓ | FID ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 13.27% / 38.75% | 10.71% / 34.31% | 15.52% | 1.862 | 123.44 |
| InkShield | **2.37% / 9.70%** | **2.00% / 8.91%** | 17.48% | 2.117 | 136.60 |

## Framework Architecture

InkShield selects a decoy writer near the 95th percentile of style distance. A frozen One-DM surrogate and cached clean generations guide the optimization. An edge mask restricts the updates to ink-stroke boundaries, while a perturbation budget and a perceptual penalty limit changes to the reference image.

![InkShield framework showing decoy writer selection, a stroke-edge mask, and frozen surrogate optimization](figure/figure2.png)

*Figure 2. InkShield turns a clean handwriting reference into a protected reference before release.*

## Installation

Use Linux x86-64, Python 3.10, Bash, a CUDA-capable GPU and [Git LFS](https://git-lfs.com/). The commands below use the CUDA 11.8 PyTorch wheels.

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
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
~~~

1. Follow the [data and model preparation guide](docs/ASSETS.md) to obtain the preprocessed IAM64 data, One-DM checkpoint, Stable Diffusion v1.5 VAE, TrOCR, HWD and Inception weights. For fresh generation, also prepare the precomputed IAM64 Laplace images and One-DM character data.
2. Check the two original writer-classifier checkpoints retrieved by Git LFS.

   ~~~bash
   (cd weights && sha256sum -c SHA256SUMS.txt)
   ~~~

3. Copy the [configuration template](configs/table1.env) and set your paths. Run the commands below from the repository root.

   ~~~bash
   cp configs/table1.env configs/table1.local.env
   export CONFIG=configs/table1.local.env
   ~~~

## Quick Start

Use a new `RUN_ID` for each run. The paths below assume the default `OUTPUT_ROOT=outputs`.

1. Check the dataset manifests, Laplace inputs and required paths.

   ~~~bash
   CARD=0 bash scripts/run_main.sh preflight
   ~~~

2. Run a smoke test with two writers and four words. This produces eight query images per condition and runs generation, protection and evaluation.

   ~~~bash
   RUN_ID=table1_smoke CARD=0 LIMIT_WRITERS=2 LIMIT_WORDS=4 \
     bash scripts/run_main.sh reproduce
   ~~~

3. Run the full benchmark. The script renders Clean queries, protects the selected references, renders new queries from the protected references and evaluates both conditions.

   ~~~bash
   RUN_ID=table1_fresh CARD=0 bash scripts/run_main.sh reproduce
   ~~~

The summary is written to `outputs/table1_fresh/table1.csv`. For the paper-value check, use the archived evaluation below. Fresh results can vary with the random start, sampling trajectory and compute environment.

## Evaluation

### Re-evaluate the archived Table 1 experiment

This workflow uses the released archive of historical Clean and InkShield outputs and restores the 161 protected references from the original IAM images and their stored pixel differences. It requires the full IAM64-new test split and the evaluation models. The restoration script verifies reference pixel checksums before writing the restored images.

~~~bash
# Use the same CONFIG exported during installation.
source "$CONFIG"
archive_root="$OUTPUT_ROOT/archived_inputs"

python -m inkshield.restore_archived \
  --data-root "$DATA_ROOT" \
  --output "$archive_root"

CLEAN_GEN_DIR="$archive_root/generated/clean" \
PROTECTED_GEN_DIR="$archive_root/generated/inkshield" \
PROTECTED_REF_ROOT="$archive_root/references" \
RUN_ID=table1_archived CARD=0 bash scripts/run_main.sh evaluate

python -m inkshield.table1 summarize \
  --evaluation "$OUTPUT_ROOT/table1_archived/evaluation" \
  --check-paper
~~~

The check compares rounded values with [`expected/paper_table1.csv`](expected/paper_table1.csv) and prints any discrepancies. The runner writes `table1.csv`, component summaries and logs under the run directory. To verify table assembly without loading any models, run `python -m inkshield.table1 summarize --evaluation expected/archived --check-paper`.

### Metrics and outputs

| Output directory | Metrics | Protocol |
| --- | --- | --- |
| `evaluation/mimicry/` | ResNet50 and DeepWriter Top-1 / Top-5 | Source-writer retrieval, averaged across writers. The gallery contains five real references per writer. The default batch size is 64. |
| `evaluation/stealth/inkshield/` | LPIPS, PSNR, SSIM, BgAbs and BgE | Compare clean and protected references. Table 1 reports background energy as a percentage. |
| `evaluation/content/` | Character error rate (CER) | TrOCR recognizes generated words. Table 1 reports the mean CER as a percentage. |
| `evaluation/quality/` | HWD and FID | Compare generated and real images per writer, then average across writers. Table 1 uses `mean_writer_hwd` and `mean_writer_fid_crop64`. |

## Configuration

Set asset paths in `configs/table1.local.env`. The table lists the variables most commonly changed across systems.

| Variable | Purpose |
| --- | --- |
| `DATA_ROOT` | Directory containing `IAM64-new/test/<writer>/` as `$DATA_ROOT/test/<writer>/`. |
| `CLEAN_LAPLACE_ROOT` | Precomputed Laplace images under `IAM64_laplace/test/<writer>/`, required for fresh generation. |
| `INKSHIELD_ONEDM_ROOT`, `ONE_DM_CHECKPOINT`, `STABLE_DIFFUSION_PATH` | One-DM code and character data, the One-DM checkpoint, and the Stable Diffusion v1.5 VAE. |
| `TROCR_PATH`, `HWD_WEIGHTS`, `INCEPTION_WEIGHTS` | OCR, HWD and Inception model paths. |
| `RESNET50_CHECKPOINT`, `DEEPWRITER_CHECKPOINT` | Exact writer evaluators. The defaults point to the shipped Git LFS files. |
| `CLEAN_GEN_DIR`, `PROTECTED_GEN_DIR`, `PROTECTED_REF_ROOT` | Existing queries and references for archived evaluation. Leave these unset for a fresh run. |
| `RUN_ID`, `OUTPUT_ROOT`, `CARD` | Run name, output location and visible GPU. |
| `LIMIT_WRITERS`, `LIMIT_WORDS` | Smaller subsets for diagnostics. Full Table 1 runs use 161 and 80. |

The scripts fix the released P95 protocol. One-DM defaults to seed 1001 and 50 DDIM steps. InkShield uses four cached clean pseudo-targets per writer, 80 masked optimization steps, a perturbation budget of 16/255, a step size of 2/255, and an LPIPS threshold of 0.005. The [manifest guide](manifests/README.md) describes how each input list was constructed.

## Project Structure

~~~text
InkShield/
├── inkshield/    # Protection, One-DM generation, and evaluation
├── scripts/      # End-to-end and per-stage entry points
├── configs/      # Configuration templates
├── manifests/    # Frozen references, gallery, words, and P95 mappings
├── weights/      # Original ResNet50 and DeepWriter checkpoints
├── artifacts/    # Archived experiment outputs and reference differences
├── expected/     # Published metrics and archived evaluator summaries
├── figure/       # Original PDFs and full-resolution README figures
└── docs/         # Assets and reproducibility documentation
~~~

## Citation

~~~bibtex
@article{xiong2026inkshield,
  title   = {InkShield: Writing Style Protection Against Unauthorized Handwriting Mimicry},
  author  = {Xiong, Jian and Jiang, Wenbo and Wang, Zihan and Zhang, Rui
             and Fan, Wenshu and Li, Hongwei and Xu, Guowen},
  journal = {arXiv preprint arXiv:2607.26976},
  year    = {2026}
}
~~~

## License

The bundled [One-DM code](third_party/One-DM/LICENSE) is distributed under its upstream MIT license. Other third-party assets are subject to their providers’ terms. See the [asset sources](docs/ASSETS.md) for details. The repository currently has no top-level license declaration for the InkShield code.
