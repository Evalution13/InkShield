# InkShield: Writing Style Protection Against Unauthorized Handwriting Mimicry

[![arXiv: 2607.26976](https://img.shields.io/badge/arXiv-2607.26976-b31b1b.svg)](https://arxiv.org/abs/2607.26976) [![License: MIT](https://img.shields.io/badge/License-MIT-e1ad0e.svg)](LICENSE) [![Python 3.10](https://img.shields.io/badge/Python-3.10-3776ab.svg)](requirements.txt)

## Table of Contents

- [Overview](#overview)
- [Framework Architecture](#framework-architecture)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Evaluation](#evaluation)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Citation](#citation)
- [License](#license)

## Overview

InkShield protects personal handwriting styles against unauthorized style mimicry by optimizing handwritten reference images. This repository provides the complete experiment workflow: preparing data and model assets, building decoy writer pools, optimizing reference images, generating handwritten words, and evaluating the resulting outputs.

![Overview of reference images, perturbation maps (shared linear scale across the five protection methods), and handwritten word generations](figure/figure3.png)

## Framework Architecture

The InkShield pipeline consists of four stages:

1. **Decoy writer selection**: Ranks candidate writers by style distance from each source writer and selects a target decoy at a configured percentile.
2. **Surrogate-guided optimization**: Uses a frozen One-DM surrogate together with cached word generations to guide updates to the reference image.
3. **Stroke-edge masking**: Restricts perturbations to stroke boundaries while a perturbation budget and perceptual penalty keep visual changes small.
4. **Generation and evaluation**: Conditions handwritten word generation on the reference images and evaluates writer similarity, visual stealth, text readability, and image quality.

![InkShield framework architecture showing decoy writer selection, stroke-edge masking, and surrogate optimization](figure/figure2.png)

## Installation

**Requirements**: Linux x86-64, Python 3.10, Bash, a CUDA-capable GPU, and [Git LFS](https://git-lfs.com/). The commands below use PyTorch wheels for CUDA 11.8.

```bash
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
```

Then prepare the external assets and local configuration from the repository root:

1. Download and organize the IAM64 images, Laplace inputs, One-DM data files, and model checkpoints following the [data and model guide](docs/ASSETS.md).
2. Verify the evaluator checkpoints fetched through Git LFS:

   ```bash
   (cd weights && sha256sum -c SHA256SUMS.txt)
   ```

3. Copy the configuration template and set your local paths:

   ```bash
   cp configs/table1.env configs/table1.local.env
   export CONFIG=configs/table1.local.env
   ```

## Quick Start

Run all commands from the repository root with `CONFIG=configs/table1.local.env` set. Use a unique `RUN_ID` for each run.

1. **Verify assets and manifests**:

   ```bash
   CARD=0 bash scripts/run_main.sh preflight
   ```

2. **Run a quick smoke test** (2 writers, 4 words):

   ```bash
   RUN_ID=smoke CARD=0 LIMIT_WRITERS=2 LIMIT_WORDS=4 \
     bash scripts/run_main.sh reproduce
   ```

3. **Run the full end-to-end pipeline** (161 writers, 80 words):

   ```bash
   RUN_ID=full_run CARD=0 bash scripts/run_main.sh reproduce
   ```

All outputs are written to `outputs/<RUN_ID>/`, including generated images, optimized references, evaluation summaries, stage logs, an environment snapshot (`environment.txt`), and a summary CSV (`table1.csv`).

### Running Individual Stages

Each stage can also be executed independently:

| Stage | Script | Purpose |
| --- | --- | --- |
| Decoy pool | [`scripts/build_target_pool.sh`](scripts/build_target_pool.sh) | Build a writer decoy pool from style prototypes |
| Reference optimization | [`scripts/run_protection.sh`](scripts/run_protection.sh) | Optimize reference images with stroke-edge masking |
| Word generation | [`scripts/run_generation.sh`](scripts/run_generation.sh) | Generate handwritten words with One-DM |
| Evaluation | [`scripts/run_evaluation.sh`](scripts/run_evaluation.sh) | Run all four evaluation suites |

For detailed reproduction steps—including restoring and re-evaluating archived inputs—see the [reproduction guide](docs/REPRODUCE.md).

## Evaluation

The end-to-end pipeline runs all evaluation metrics automatically. To run the evaluation stage alone on existing outputs (using the `<writer>/<word>.png` layout), point your configuration to the generated and reference directories and run:

```bash
RUN_ID=evaluation_run CARD=0 bash scripts/run_main.sh evaluate
```

| Output directory | Metrics | Description |
| --- | --- | --- |
| `evaluation/mimicry/` | ResNet50 and DeepWriter Top-1 / Top-5 | Writer retrieval against a five-image gallery per writer, averaged across writers. |
| `evaluation/stealth/` | LPIPS, PSNR, SSIM, BgAbs, BgE | Visual similarity and background perturbation between original and optimized reference images. |
| `evaluation/content/` | Character Error Rate (CER) | Text recognition accuracy on generated words using TrOCR. |
| `evaluation/quality/` | Handwriting Distance (HWD), FID | Table 1 uses per-writer HWD and `crop64` FID against real IAM images, averaged across writers. |

The official evaluation verifies the same author–word query grid in both conditions and checks that both quality evaluations use identical real-reference files. The [published Table 1 reference CSV](expected/paper_table1.csv) contains the Clean and InkShield rows. `inkshield.table1 summarize --check-paper` checks the 19 rounded values in those two rows. Use the [archived inputs](docs/REPRODUCE.md#re-evaluating-archived-inputs) for this comparison. Fresh generation uses Laplace conditions computed from the saved protected PNGs and can produce different scores.

Figure 3 uses one linear perturbation scale across the five protection methods. The per-image perturbation previews written by reference optimization are individually normalized.

To evaluate custom directories or run a single metric suite (`mimicry`, `stealth`, `content`, or `quality`), use the [evaluation CLI](inkshield/evaluation/cli.py):

```bash
python -m inkshield.evaluation.cli --help
```

## Configuration

Configure local asset paths and runtime options in `configs/table1.local.env`:

| Variable | Purpose |
| --- | --- |
| `DATA_ROOT`, `CLEAN_LAPLACE_ROOT` | Preprocessed IAM64 images and precomputed Laplace inputs |
| `INKSHIELD_ONEDM_ROOT`, `ONE_DM_CHECKPOINT`, `STABLE_DIFFUSION_PATH` | One-DM code/data directory, generator checkpoint, and Stable Diffusion v1.5 VAE |
| `RESNET50_CHECKPOINT`, `DEEPWRITER_CHECKPOINT` | Writer retrieval evaluator checkpoints |
| `TROCR_PATH`, `HWD_WEIGHTS`, `INCEPTION_WEIGHTS` | TrOCR, VGG16 (HWD), and Inception (FID) model paths |
| `RUN_ID`, `OUTPUT_ROOT`, `DEVICE`, `CARD` | Run name, output directory, compute device, and GPU index |
| `LIMIT_WRITERS`, `LIMIT_WORDS` | Subset sizes for quick smoke tests (defaults: `161` and `80`) |
| `ONEDM_SEED`, `ONEDM_WORKERS`, `QUALITY_BATCH_SIZE` | Random seed, data loader workers, and quality-evaluation batch size |
| `CLEAN_GEN_DIR`, `PROTECTED_GEN_DIR`, `PROTECTED_REF_ROOT` | Optional input paths when running `evaluate` mode on pre-generated outputs |

Additional configuration references:

- **One-DM architecture**: [`configs/onedm_iam64.yaml`](configs/onedm_iam64.yaml)
- [`scripts/run_protection.sh`](scripts/run_protection.sh) supplies the optimization CLI arguments. [`configs/inkshield_p95.yaml`](configs/inkshield_p95.yaml) documents the protocol.
- **Dataset and evaluation manifests**: [`manifests/README.md`](manifests/README.md)

## Project Structure

```text
InkShield/
├── inkshield/    # Reference optimization, word generation, and evaluation modules
├── scripts/      # End-to-end and per-stage shell scripts
├── configs/      # Runtime templates and model configurations
├── manifests/    # Reference, gallery, word list, and decoy pool manifests
├── weights/      # Writer evaluator checkpoints (Git LFS)
├── artifacts/    # Archived experiment inputs (Git LFS)
├── expected/     # Reference metric summaries for verification
├── figure/       # Paper figures (PNG and source PDFs)
└── docs/         # Asset preparation and reproduction guides
```

## Citation

```bibtex
@article{xiong2026inkshield,
  title   = {InkShield: Writing Style Protection Against Unauthorized Handwriting Mimicry},
  author  = {Xiong, Jian and Jiang, Wenbo and Wang, Zihan and Zhang, Rui
             and Fan, Wenshu and Li, Hongwei and Xu, Guowen},
  journal = {arXiv preprint arXiv:2607.26976},
  year    = {2026}
}
```

## License

The InkShield code is released under the [MIT License](LICENSE). The bundled [One-DM code](third_party/One-DM/LICENSE) retains its upstream MIT license, and third-party datasets and model checkpoints are governed by their respective providers' terms (see [docs/ASSETS.md](docs/ASSETS.md)).
