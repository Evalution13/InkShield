# 给服务器 AI 的第三方复现任务

> 你是独立复现者。请在服务器上把发布包复制到一个新的目录，将它当成刚从 GitHub 克隆的唯一代码来源。阅读根目录 README、资源说明和四份清单。可以使用服务器现有的 IAM64-new、IAM64_laplace、One-DM checkpoint、Stable Diffusion VAE、TrOCR、HWD、Inception 和 TorchVision 缓存，无需重复下载。使用发布包的 third_party/One-DM 推理源码，只将官方字符模板和语料文件复制或链接至其中的 data/。将资产路径写到发布包自己的 `configs/table1.local.env`，将输出写到新目录。不要修改原数据、原项目或已生成的实验结果。
>
> 先核对四份清单及两个作者分类器的 SHA-256，记录 GPU、Python、PyTorch/CUDA、`pip check` 和实际模型路径。核对 161 个 canonical 参考、805 个 gallery、80 个词、161 条 P95 映射。用发布包归档恢复两组历史生成图和 161 张保护参考，调用 `bash scripts/run_main.sh evaluate` 完整重算两行。若要节省解包空间，也可以把本地配置指向服务器现有的原始论文 Clean、P95 生成和 P95 保护参考目录。任何一种方式都要验证两组各 12,880 个精确查询路径，指标必须用发布包重算。运行 `python -m inkshield.table1 summarize --evaluation <本次输出>/evaluation --check-paper`，逐项报告舍入差异及错误。
>
> 用不同的 `RUN_ID` 调用 `preflight`，再用 `LIMIT_WRITERS=2 LIMIT_WORDS=4` 走通 `reproduce`；有足够 GPU 和时间则去掉限制跑全量。不要把历史复算、小样本和全量新生成混报。最终附三类结果的运行命令、日志目录、`table1.csv`、汇总差异、已验证的图片数，以及任何兼容性问题。若无法完成耗时阶段，请说明最后完成的步骤和具体失败输出。
