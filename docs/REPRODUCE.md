# Reproduction Guide

This guide walks through reproducing the InkShield workflow—either from scratch, stage by stage, or by re-evaluating the archived experiment inputs.

## Prerequisites

1. Set up the Python/CUDA environment as described in [Installation](../README.md#installation).
2. Download and arrange the datasets and model checkpoints following [Data and Model Assets](ASSETS.md).
3. Copy `configs/table1.env` to `configs/table1.local.env`, fill in your local paths, and export the config path:

   ```bash
   export CONFIG=configs/table1.local.env
   ```

4. Run the preflight check to verify all required files and manifests:

   ```bash
   CARD=0 bash scripts/run_main.sh preflight
   ```

## End-to-End Reproduction (Fresh Run)

1. **Smoke test** (2 writers, 4 words) to verify the full pipeline end to end:

   ```bash
   RUN_ID=smoke CARD=0 LIMIT_WRITERS=2 LIMIT_WORDS=4 \
     bash scripts/run_main.sh reproduce
   ```

2. **Full reproduction** (161 writers, 80 OOV-U words = 12,880 generated images per condition):

   ```bash
   RUN_ID=full_run CARD=0 bash scripts/run_main.sh reproduce
   ```

Each run writes its outputs to `outputs/<RUN_ID>/`, including generated images, optimized references, evaluation results, logs, an environment record, and `table1.csv`.

> **Tip**: To reuse an existing directory of unperturbed word generations during optimization and evaluation, set `CLEAN_GEN_DIR=/path/to/generated/clean` before running `reproduce`. Expected image layout: `<writer>/<word>.png`.

## Running Individual Stages

If you only need a specific stage of the pipeline, run the corresponding script from the repository root:

- **Build decoy target pool**: `RUN_ID=pool_run CARD=0 bash scripts/build_target_pool.sh`
- **Optimize references**: `RUN_ID=opt_run CARD=0 bash scripts/run_protection.sh`
- **Generate handwritten words**: `RUN_ID=gen_run CARD=0 bash scripts/run_generation.sh [clean|inkshield]`
- **Evaluate outputs**: `RUN_ID=eval_run CARD=0 bash scripts/run_evaluation.sh`
- **Run a single metric suite**: `python -m inkshield.evaluation.cli {mimicry|stealth|content|quality} --help`

## Re-evaluating Archived Inputs

The repository includes an archived bundle (`artifacts/table1_exact_inputs.zip`, stored via Git LFS) containing pre-generated word images and signed pixel deltas for reconstructing the optimized reference images.

1. Verify the archive checksum:

   ```bash
   (cd artifacts && sha256sum -c SHA256SUMS.txt)
   ```

2. Restore the generated images and reconstruct the reference images (pixel hashes are checked automatically against your local IAM64 images):

   ```bash
   python -m inkshield.restore_archived \
     --data-root /path/to/IAM64-new \
     --output outputs/archived_inputs
   ```

3. Run the evaluation suite on the restored directories:

   ```bash
   CLEAN_GEN_DIR=outputs/archived_inputs/generated/clean \
   PROTECTED_GEN_DIR=outputs/archived_inputs/generated/inkshield \
   PROTECTED_REF_ROOT=outputs/archived_inputs/references \
   RUN_ID=archived_eval CARD=0 \
     bash scripts/run_main.sh evaluate
   ```

4. Compare the recomputed summary against the [reference CSV](../expected/paper_table1.csv):

   ```bash
   python -m inkshield.table1 summarize \
     --evaluation outputs/archived_eval/evaluation \
     --check-paper
   ```

## Protocol Notes and Tests

- **Generation defaults**: Seed `1001`, 50 DDIM steps (`eta=0`), conditioned on one reference image per writer with precomputed Laplace inputs.
- **Evaluation defaults**: Writer retrieval uses an 805-image gallery (5 real images per writer) with batch size `64`. FID uses an SVD-based formulation on centered features when the covariance matrix is rank-deficient.
- **Unit tests**: Verify the manifests, table assembly, and image-grid checks without requiring a GPU:

  ```bash
  python -m unittest discover -s tests -p test_table1_protocol.py
  ```

See [Configuration](../README.md#configuration) for the full list of environment variables.
