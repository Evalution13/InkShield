# Reproducing Table 1

The release covers Clean and InkShield P95 on One-DM. Each condition evaluates 12,880 OOV-U outputs across 161 IAM writers and 80 words. The two writer evaluators share an 805-image gallery with five real references per writer.

1. Install the [Python and CUDA environment](../README.md#installation) and prepare the [data and model assets](ASSETS.md).
2. To check the published numbers, follow [archived re-evaluation](../README.md#re-evaluate-the-archived-table-1-experiment). The archive provides generated outputs and protected reference differences. The restoration command checks the clean and restored reference hashes before evaluation.
3. To generate new results from the models, follow [Quick Start](../README.md#quick-start). A smoke test with two writers and four words exercises generation, protection and evaluation. Use a different run name for the full experiment.

The archived and fresh runs were tested on an independent server. The archived check matched all 19 reported values. The fresh run passed the expected path and image-decoding checks. The [published metrics CSV](../expected/paper_table1.csv) is the reference for the archived check.

## Protocol details

- For fresh generation, use the precomputed clean Laplace images. The released script conditions Clean on one fixed reference per writer, uses seed 1001 and 50 DDIM steps by default, and builds the protected references with the configured P95 protocol.
- For a full fresh protection and generation run that uses the historical Clean queries as cached pseudo-targets, set `CLEAN_GEN_DIR=outputs/archived_inputs/generated/clean` after restoring the archive. The protection and evaluation stages read that cache. The expected query layout is `<writer>/<word>.png`.
- The default retrieval batch size is 64 for both evaluators. FID uses an equivalent formulation based on the SVD of centered features when the covariance estimate is rank-deficient.
- `python -m unittest discover -s tests -p test_table1_protocol.py` checks the fixed protocol, paper table assembly and missing-query detection.

See the [configuration reference](../README.md#configuration) for input paths and run controls.
