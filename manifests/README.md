# 表 1 实验清单

所有图像路径相对于 `IAM64-new/test`，用正斜杠分隔。作者编号是数据集的目录名。公开清单包含相对路径和实验选择，不含贡献者的机器路径。

| 文件 | 大小 | 构造方式 |
| --- | ---: | --- |
| `canonical_one_reference_161.csv` | 161 行 | 从表 1 历史保护运行使用的 `onedm_one_ref_161.csv` 保留 `writer,image,relative_path`。历史协议为每位作者使用一张固定 clean 参考。发布时将路径与原始 P95 `metrics.csv` 的输入逐项核对。 |
| `gallery_five_reference_161.csv` | 805 行 | 从原始检索清单 `diffpen_clean5_refset_161.csv` 提取真实图像的 `clean_relative_path`、作者和 `ref_slot`，去掉路径前缀和生成模型专用字段。每位作者 5 张，并保留原顺序。805 条路径与表 3 的 gallery 清单逐项吻合。保护参考与 gallery 可重合。 |
| `oovu_words.txt` | 80 行 | 从历史 One-DM OOV-U 实验的 `oovu_words.txt` 复制原顺序和大小写，规范为 LF 和每行一个词。两份历史归档的词及顺序已交叉核对。 |
| `target_pool_far_p95.csv` | 161 行 | 从原始 `target_pool_onedm_extreme_p010305_959799.csv` 保留 `target_slot=far_p95` 的记录。每条的源作者、诱饵作者、诱饵图和排名与 P95 原始保护日志的逐参考图记录一致。 |

## 目标池构造

用 One-DM checkpoint 为测试分区的每个作者提取低频与高频风格特征。图像缩放到 64 像素高，高频条件由 Laplace 提取。对每个作者分别归一化聚合两种特征形成原型。两种余弦距离按 2:1 加权，候选排除源作者，按加权距离从近到远排序。按实验的取整规则选择靠近第 95 百分位的候选，在该作者内选加权距离最接近原型的代表图。

```bash
CONFIG=configs/table1.local.env RUN_ID=p95_pool_audit bash scripts/build_target_pool.sh
```

辅助脚本将重算结果写到新目录。论文实验从原始多槽位构建结果中过滤出 P95，构建器处理多个分位点索引时会防止重复分配。完整评估默认使用上表的已核对发布清单。

```bash
python -m inkshield.table1 validate --data-root /absolute/path/to/IAM64-new
```
