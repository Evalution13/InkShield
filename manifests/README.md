# Evaluation Manifests

This directory contains the fixed manifests used across reference optimization, handwritten word generation, and evaluation. All image paths are relative to `IAM64-new/test` using forward slashes (`/`), and each writer ID matches its dataset subdirectory name.

| File | Entries | Description |
| --- | ---: | --- |
| `canonical_one_reference_161.csv` | 161 | One source reference image per writer (`writer,image,relative_path`) used as the style conditioning input. |
| `gallery_five_reference_161.csv` | 805 | Five real reference images per writer forming the writer-retrieval gallery (a source reference may also appear in the gallery). |
| `oovu_words.txt` | 80 | Fixed list of 80 out-of-vocabulary words (one per line, preserving capitalization and order) used for word generation. |
| `target_pool_far_p95.csv` | 161 | Source-to-decoy writer assignments at the 95th style-distance percentile (`far_p95`), recording the decoy writer, image, and rank. |

## Decoy Pool Construction

To select a decoy target for each source writer:

1. Extract low-frequency (image) and high-frequency (Laplace) style features from 64-pixel-tall writer images using One-DM.
2. Normalize and aggregate features into per-writer prototypes.
3. Compute pairwise cosine distances (weighted `2:1` for low vs. high frequency), exclude the source writer, and sort candidates from nearest to farthest.
4. Select the decoy writer near the 95th percentile and pick its image closest to that writer's prototype.

You can rebuild a target pool into a new output directory or validate all four manifests against your local dataset:

```bash
CONFIG=configs/table1.local.env RUN_ID=p95_pool_audit bash scripts/build_target_pool.sh
python -m inkshield.table1 validate --data-root /path/to/IAM64-new
```

The default workflow uses the prebuilt `target_pool_far_p95.csv` manifest in this directory.
