# Archived Experiment Inputs

`table1_exact_inputs.zip` is managed with Git LFS and provides a self-contained bundle for verifying evaluation metrics without re-running generation:

- Pre-generated handwritten word images (12,880 images per condition)
- Signed grayscale pixel deltas and SHA-256 pixel checksums to reconstruct the 161 optimized reference images from your local IAM64 test images

## Download and Verification

```bash
git lfs install
git lfs pull
(cd artifacts && sha256sum -c SHA256SUMS.txt)
```

Expected hashes are listed in [`SHA256SUMS.txt`](SHA256SUMS.txt). For step-by-step instructions to restore and evaluate the archive, see [Re-evaluating Archived Inputs](../docs/REPRODUCE.md#re-evaluating-archived-inputs).
