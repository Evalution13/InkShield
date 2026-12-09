# 作者分类器权重

- `resnet50_iamtrain_to_test161.pt` 为 ImageNet 初始化后在 IAM 训练作者上预训练，再在论文 161 名测试作者上微调的 ResNet50。
- `deepwriter_iam161_trainpre.pt` 为完整双流 DeepWriter，先在 IAM 训练作者上预训练，再在相同的 161 名作者上微调。

两者微调都排除了用于检索的 805 张 gallery 图。按开发集 Top-1 选择 checkpoint，检索用的是分类头前的嵌入。这里保存历史主实验的原始 checkpoint，包含网络参数和所需模型配置。使用 [SHA256SUMS.txt](SHA256SUMS.txt) 校验。

推送本仓库前运行 `git lfs install`，然后用 Git 添加并推送。`.gitattributes` 已将两份 `.pt` 与实验归档配置为 Git LFS。通过 Git 克隆的读者运行 `git lfs pull` 以获取权重文件。
