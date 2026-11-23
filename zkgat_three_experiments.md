# zkGAT 三项补充实验要求

## 一、统一要求

- 在 `/home/pzh/project` 中检查现有代码、数据、模型、配置和实验日志，自行实现、运行并完成下述三个实验。无需读取论文。
- 全部使用 **Cora、Citeseer、PubMed、PPI（完整 295 图）、OGBN-Arxiv**，沿用主实验的完整图、节点特征、原始模型参数与预处理；PPI 保持原有图边界。
- 新增代码、适配层、配置、独立运行入口、构建产物、证明、日志和结果，**全部位于 `src/supplementary_experiments/`**。该目录以外的主实验、对比实验及已有数据和结果一律不改动。优先只读调用和复用现有 GAT、固定点前向、LogUp、KZG、CUDA、消融和独立验证代码。
- 同一实验的各方案使用相同数据与中间值、相同证明目标、安全参数、计算设备和计时口径。完整保留各方案所需的约束、承诺及一致性证明。
- 三项实验串行执行，支持 SSH 断开后继续运行，日志实时落盘。**每个正式配置成功运行一次即可**；发现代码错误直接修复，只继续执行需要补齐的配置，不重复成功项。

## 二、实验 1：FP32 与固定点 GAT 的量化误差

- 对五个完整数据集，使用**同一原始 FP32 模型权重、架构及输入**，分别执行 FP32 GAT 与当前 zkGAT 的真实固定点 GAT。
- 两条路径都执行**完整多层、多头推理**。固定点路径直接复用项目实际的量化、指数映射、归一化、舍入、层间处理及输出反量化；FP32 路径使用相同的 GAT 计算语义。FP32 参考权重取自真实原始模型，不使用随机参数或反量化参数冒充原始 FP32 权重。
- 对齐全部节点、全部输出类别的最终 logits，统计 **MAE、RMSE、Max Absolute Error、Relative L2 Error**。PPI 汇总全部 295 图的 logits；同时保存各数据集输出维度和必要的原始输出记录。
- 输出 `results/quantization_error.csv`，**五个数据集各一行**。本实验只做前向计算，不生成 ZK 证明。

## 三、实验 2：Multi-column Lookup 与 Feature Folding

五个完整数据集统一使用**第一隐藏层第 0 头、完整宽度 `d=8`**，比较：

1. **Direct Lookup**：复用现有逐坐标源特征查表（w/o FF）。
2. **Multi-column Lookup**：以源节点索引、源注意力分数和全部 8 个投影特征坐标构造**完整多列元组**，实现真实的随机元组压缩、LogUp、KZG 和元组与原始承诺的绑定。
3. **Feature Folding（zkGAT）**：复用现有特征折叠、联合源索引认证及折叠一致性证明。

- 三种方法都要认证相同的源索引、源注意力分数、全部投影特征和源重数；完整计入相关约束、辅助见证、承诺和证明开销。
- Multi-column Lookup 与 Feature Folding 均可以采用一个 LogUp 论证、`N+m` 个逻辑查表位置。通过**真实元组宽度、边侧特征见证规模、额外一致性证明和运行成本**比较二者，不将相同的查表位置误记为 Feature Folding 的独有收益。
- 记录 **Commit、Prove、Verify、Proof Size**，以及查表论证数量、逻辑查表位置、元组宽度、边侧特征见证数量、辅助多项式及承诺数量。
- 输出 `results/multicolumn_lookup.csv`，**5 数据集 × 3 方案 = 15 行**。每项证明均须独立 `VERIFY_OK`。

## 四、实验 3：批量 KZG 打开与 Shared Neighborhood

五个完整数据集统一使用**第一隐藏层第 0 头、`d=8`**，比较：

1. **Independent Verification**：复用现有 w/o SN，分别证明注意力分母和加权聚合的两套目标邻域求和。
2. **Independent + Batched KZG Openings**：保留两套独立累加及全部原始求和约束，对其中**同一求值点**的 KZG 打开声明进行真实的随机批量打开与验证；其余打开关系保持原样。
3. **Shared Neighborhood（zkGAT）**：复用现有共享邻域验证，在累加前组合两种边级贡献，以一套共享前缀证明相同的两项求和声明，并保留独立的完整聚合认证。

- 三种方法使用同一份真实注意力值、边顺序、目标节点分组及邻域边界，完整计入其证明成本；KZG 批量打开必须遵循真实的承诺固定与随机挑战顺序。
- **通用随机线性组合两项求和声明，若采用相同的边级合并与共享前缀递推，即与 zkGAT 构造等价。不得将它改名后重复作为独立对照。** 这里的第二种方案明确是“独立累加后的 KZG 批量打开”，不将其称为求和关系的随机批处理。
- 记录 **Commit、Prove、Verify、Proof Size**，以及分组求和论证数量、边级累加状态数、辅助多项式数、KZG 承诺数与打开证明数。
- 输出 `results/neighborhood_comparison.csv`，**5 数据集 × 3 方案 = 15 行**。每项证明均须独立 `VERIFY_OK`。

## 五、运行及结果交付

- 先定位并复用项目真实实现，在新目录内建立三个实验的独立运行入口，随后**直接串行完成全部正式实验**。不重新训练模型，不运行已有端到端主实验；仅复用数据、证明范围、版本和验证记录一致的成功机制结果。
- 统一统计 `commit_time_s`、`prove_time_s`、`verify_time_s`、`proof_size_bytes`。Commit 和 Prove 分开计时；Verify 包含证明解析；不计入 Setup、数据加载和可复用模型承诺。
- **PPI 完整运行 295 图**。逐图产生证明时，将 295 图的 Commit、Prove、Verify 时间及 Proof Size 分别求和，且每份证明都独立 `VERIFY_OK`；其他方案采用完全相同的汇总口径。
- 每个数据集分别计算 **Prove 加速比、Commit/Verify/Proof Size 的变化比例、特征见证或累加状态的减少比例**。保存全部真实测量值和对照分析。
- 新增目录内必须保存三个实验的源代码、运行脚本、正式日志、有效证明和独立验证记录，并生成：

```text
src/supplementary_experiments/results/
├── quantization_error.csv
├── multicolumn_lookup.csv
├── neighborhood_comparison.csv
├── comparison_summary.csv
└── final_report.md
```

- `final_report.md` 汇总五个完整数据集上的三项实验、全部对照结果、加速比、验证记录和可直接用于论文的结果表格。

**验收标准：三个实验均已实现并完成正式运行，五个完整数据集全部覆盖，所有证明独立 `VERIFY_OK`，全部结果与日志落盘，原主实验和对比实验不变。**
