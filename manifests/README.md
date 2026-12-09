# Table 1 Manifests

Image paths are relative to `IAM64-new/test` and use forward slashes. A writer ID matches the corresponding dataset directory name.

| Manifest | Entries | Construction |
| --- | ---: | --- |
| `canonical_one_reference_161.csv` | 161 | Retains `writer,image,relative_path` from the original `onedm_one_ref_161.csv`. The source reference for each writer was checked against the original P95 run’s `metrics.csv`. |
| `gallery_five_reference_161.csv` | 805 | Retains the writer, clean relative path and reference slot from `diffpen_clean5_refset_161.csv`. The file preserves five real gallery images per writer in their original order. The 805 paths match the Table 3 gallery. A canonical protection reference may also appear in the gallery. |
| `oovu_words.txt` | 80 | Preserves the capitalization and order of the original One-DM OOV-U word list. Two copies from the original runs were cross-checked. The release uses one word per line. |
| `target_pool_far_p95.csv` | 161 | Selects the `far_p95` records from `target_pool_onedm_extreme_p010305_959799.csv`. Each source writer, decoy writer, decoy image and rank agrees with the corresponding original protection record. |

## Decoy pool construction

One-DM extracts low-frequency and high-frequency style features from 64-pixel-tall writer images. The high-frequency input comes from the image’s Laplace transform. Features are normalized and aggregated into writer prototypes. The resulting cosine distances are weighted 2:1 and sorted from nearest to farthest after excluding the source writer. The protocol selects a decoy near the 95th percentile and takes the decoy image closest to its writer prototype.

~~~bash
CONFIG=configs/table1.local.env RUN_ID=p95_pool_audit bash scripts/build_target_pool.sh
python -m inkshield.table1 validate --data-root /path/to/IAM64-new
~~~

The audit script writes a rebuilt pool to a fresh output directory. The original experiment took its P95 records from a multi-slot build that assigned distinct ranks to percentile slots. The reproduction workflow uses the archived mappings provided here.
