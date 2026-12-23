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

From the repository root, use the same `RUN_ID` for the stages that exchange outputs:

```bash
export CONFIG=configs/table1.local.env RUN_ID=staged_run CARD=0
bash scripts/run_generation.sh clean
bash scripts/run_protection.sh
bash scripts/run_generation.sh inkshield
bash scripts/run_evaluation.sh
```

Clean generation supplies the cached words used in reference optimization. Set `CLEAN_GEN_DIR` to reuse an existing complete cache. The shell scripts read paths and runtime settings from `CONFIG`. Protection hyperparameters are passed by `scripts/run_protection.sh`; `configs/inkshield_p95.yaml` is a protocol reference and is not loaded by that script. For a subset run, use the Quick Start runner to create the subset manifests before running individual stages.

To inspect a newly built decoy pool, run `RUN_ID=pool_run CARD=0 bash scripts/build_target_pool.sh`. This writes a candidate CSV under the run directory. Official runs use the fixed manifest. To inspect a single metric's options, run `python -m inkshield.evaluation.cli <metric> --help`.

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

- Generation defaults to seed `1001`, 50 DDIM steps (`eta=0`), and one IAM reference per writer. Protection expects a 64-pixel-high PNG. Generation keeps the leftmost 352 columns of wider references and logs the discarded width. The historical reference assets include three 384-pixel-wide images, with 971 nonzero perturbation pixels in the discarded columns in total.
- Clean uses the supplied IAM Laplace files. New InkShield runs compute the condition and image statistics from the decoded protected PNG. Start a fresh output directory when reference conditions change. `--skip_existing` requires a matching `reference_conditions.json` in an existing output directory. The check validates reference inputs. RNG state is managed by the existing generation logic.
- Writer retrieval uses an 805-image gallery (5 real images per writer) with batch size `64`. HWD uses the configured quality batch size. Table 1 averages per-writer `crop64` FID values. FID uses a centered-feature SVD in the low-rank case and requires at least two valid samples per set. Use at least two words per writer for an evaluated subset.
- `--check-paper` compares the archived Clean and InkShield rows to the 19 published values. Figure 3 uses a shared linear perturbation scale across the five protection methods. Optimization previews use per-image normalization.
- With `pytest` installed, run the CPU regression tests and original release tests from the repository root.

  ```bash
  CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider
  ```

See [Configuration](../README.md#configuration) for the full list of environment variables.
