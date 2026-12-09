# Writer Evaluator Checkpoints

This directory stores the two pretrained writer-retrieval checkpoints used for mimicry evaluation:

- `resnet50_iamtrain_to_test161.pt`: ResNet50 initialized from ImageNet, pretrained on IAM training writers, and fine-tuned on the 161 IAM test writers.
- `deepwriter_iam161_trainpre.pt`: Dual-stream DeepWriter pretrained on IAM training writers and fine-tuned on the same 161 test writers.

Both models exclude the 805 gallery images during fine-tuning, select checkpoints by validation Top-1 accuracy, and use pre-classification embeddings for retrieval.

## Download and Verification

These `.pt` files are managed with Git LFS. After cloning the repository, download and verify them with:

```bash
git lfs install
git lfs pull
(cd weights && sha256sum -c SHA256SUMS.txt)
```

Expected hashes are listed in [`SHA256SUMS.txt`](SHA256SUMS.txt).
