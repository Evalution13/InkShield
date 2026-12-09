# InkShield: Writing Style Protection Against Unauthorized Handwriting Mimicry

[![arXiv: 2607.26976](https://img.shields.io/badge/arXiv-2607.26976-b31b1b.svg)](https://arxiv.org/abs/2607.26976) [![License: See notices](https://img.shields.io/badge/License-See%20notices-e1ad0e.svg)](#license) [![Python 3.10](https://img.shields.io/badge/Python-3.10-3776ab.svg)](requirements.txt)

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

InkShield studies how reference images influence handwriting style transfer. The repository provides the experiment workflow for preparing data and references, optimizing perturbations, generating handwritten words, and evaluating the outputs. The comparison below shows reference images, perturbation patterns, and generated words under different settings.

![Comparison of reference images, perturbation patterns, and handwritten generations](figure/figure3.png)

## Framework Architecture

The framework ranks candidate writers by style distance and selects a decoy at a specified percentile. A frozen One-DM surrogate uses cached generations to guide the optimization. A stroke-edge mask restricts the update region, and the perturbation budget and perceptual penalty control how much the reference can change. The resulting reference images provide conditioning inputs for generation and are evaluated alongside their original counterparts.

![InkShield framework showing writer selection, stroke-edge masking, and surrogate optimization](figure/figure2.png)

## Installation

Use Linux x86-64, Python 3.10, Bash, a CUDA-capable GPU, and [Git LFS](https://git-lfs.com/). The example uses PyTorch wheels for CUDA 11.8.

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
~~~

1. Follow the [data and model guide](docs/ASSETS.md) to prepare the preprocessed IAM64 images, Laplace inputs, One-DM character data, and required model weights.
2. Verify the evaluator checkpoints obtained through Git LFS.

   ~~~bash
   (cd weights && sha256sum -c SHA256SUMS.txt)
   ~~~

3. Copy the [configuration template](configs/table1.env) and set the input and model paths for your machine. Run the following commands from the repository root.

   ~~~bash
   cp configs/table1.env configs/table1.local.env
   export CONFIG=configs/table1.local.env
   ~~~

## Quick Start

Start with the configuration included in the repository. Use a separate `RUN_ID` for each run.

1. Check that the data manifests, reference inputs, and model paths are available.

   ~~~bash
   CARD=0 bash scripts/run_main.sh preflight
   ~~~

2. Run a small end-to-end check with two writers and four words.

   ~~~bash
   RUN_ID=smoke CARD=0 LIMIT_WRITERS=2 LIMIT_WORDS=4 \
     bash scripts/run_main.sh reproduce
   ~~~

3. Run the full protocol with the configured manifests. The runner executes generation, reference optimization, and evaluation in dependency order.

   ~~~bash
   RUN_ID=full_run CARD=0 bash scripts/run_main.sh reproduce
   ~~~

The default output directory is `outputs/<RUN_ID>/`. It contains generated images, reference outputs, evaluation files, stage logs, and an environment record. The runner also writes a summary CSV named `table1.csv`.

## Evaluation

The end-to-end runner evaluates the generated images and reference pairs automatically. To run evaluation separately, set `CLEAN_GEN_DIR` and `PROTECTED_GEN_DIR` to the generated image directories and `PROTECTED_REF_ROOT` to the corresponding reference directory. Generated images use the `<writer>/<word>.png` layout. The repository provides a [step-by-step guide](docs/REPRODUCE.md) for preparing archived inputs and checking the summary.

~~~bash
RUN_ID=evaluation_run CARD=0 bash scripts/run_main.sh evaluate
~~~

| Output directory | Metrics | Evaluation procedure |
| --- | --- | --- |
| `evaluation/mimicry/` | ResNet50 and DeepWriter Top-1 / Top-5 | Retrieve the source writer using a gallery of five real references per writer. Average retrieval rates across writers. |
| `evaluation/stealth/` | LPIPS, PSNR, SSIM, BgAbs, BgE | Compare each reference image with its optimized counterpart and measure changes in the background. |
| `evaluation/content/` | Character error rate (CER) | Recognize generated words with TrOCR and compare the predictions with the expected text. |
| `evaluation/quality/` | Handwriting Distance (HWD), FID | Compare generated images with real IAM images per writer, then average across writers. |

The [evaluation CLI](inkshield/evaluation/cli.py) also exposes the individual metrics. Run `python -m inkshield.evaluation.cli --help` for available commands.

## Configuration

Set local data and model paths in `configs/table1.local.env`. Keep the reference manifests, evaluation gallery, and word list fixed when comparing runs. The [manifest guide](manifests/README.md) explains how these inputs were constructed.

| Setting | Purpose |
| --- | --- |
| `DATA_ROOT`, `CLEAN_LAPLACE_ROOT` | Preprocessed IAM64 images and the precomputed Laplace reference directory. |
| `INKSHIELD_ONEDM_ROOT`, `ONE_DM_CHECKPOINT`, `STABLE_DIFFUSION_PATH` | One-DM code and character data, generator checkpoint, and VAE path. |
| `RESNET50_CHECKPOINT`, `DEEPWRITER_CHECKPOINT` | Writer evaluator checkpoints. |
| `TROCR_PATH`, `HWD_WEIGHTS`, `INCEPTION_WEIGHTS` | Text recognition and image quality model paths. |
| `RUN_ID`, `OUTPUT_ROOT`, `CARD` | Run identifier, output location, and visible GPU. |
| `LIMIT_WRITERS`, `LIMIT_WORDS` | Dataset subset sizes for a small end-to-end check. |
| `ONEDM_SEED`, `ONEDM_WORKERS`, `QUALITY_BATCH_SIZE` | Generation seed, data-loading workers, and quality-evaluation batch size. |

The scripts under [`scripts/`](scripts/) provide per-stage entry points for [candidate pool construction](scripts/build_target_pool.sh), [reference optimization](scripts/run_protection.sh), [generation](scripts/run_generation.sh), and [evaluation](scripts/run_evaluation.sh). Generator architecture settings are in [`configs/onedm_iam64.yaml`](configs/onedm_iam64.yaml), and the optimization arguments are in the reference optimization script.

## Project Structure

~~~text
InkShield/
├── inkshield/    # Reference optimization, generation, and evaluation
├── scripts/      # End-to-end and per-stage commands
├── configs/      # Runtime and model configuration
├── manifests/    # References, gallery, word list, and candidate assignments
├── weights/      # Writer evaluator checkpoints
├── artifacts/    # Archived experiment outputs
├── expected/     # Reference metrics for verification
├── figure/       # Project figures and source PDFs
└── docs/         # Data preparation and reproduction guides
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

The bundled [One-DM code](third_party/One-DM/LICENSE) is distributed under its upstream MIT license. Third-party data and model weights are subject to their respective providers’ terms. See the [asset guide](docs/ASSETS.md) for details. The repository currently has no top-level license declaration for the InkShield code.
