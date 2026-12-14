# 研究一 CPU 实验入口

以下命令从仓库根目录执行。论文模型、数据和计时口径见数学技术笔记第 12–13 章。

## 实际入口与产物

| 阶段 | 源码或命令 | 产物与口径 |
| --- | --- | --- |
| 数据、检查点和模型登记 | `scripts/prepare_research1.py`，`src/data/`，`gatzk_registry_register` | `artifacts/checkpoints/`、`artifacts/data/` 和 `artifacts/verifier_registry/`，对应 §3、§12.2–12.3 |
| SRS 容量与可信设置 | `gatzk_run --print-srs-capacity`，`gatzk_srs_setup` | `artifacts/srs/` 下的容量清单、SRS 清单和设置耗时，对应 §5、§8.3 |
| 前向、见证与完整原布局证明 | `src/model/gat.cpp`，`src/protocol/{trace,prover,quotients}.cpp`，`gatzk_run` | 实际 `proof.bin`、`run_manifest.json`、`verifier_report.json`，对应 §4–8 |
| 独立验证 | `src/protocol/verifier.cpp`，`gatzk_run verify` | 读取序列化证明和已认证登记。对应 §9、§12.8 |
| 机制共用算子输入 | `prepare_research1.py prepare-module`，`src/mechanism/real_input.cpp` | `artifacts/mechanism_inputs/` 下的私有完整首层首头输入、公开元数据和准备日志，对应 §12.5.1–12.5.2 |
| 机制与 CRPC | `src/mechanism/shared_neighborhood.cpp`，`src/protocol/{weighted_sum,crpc}.cpp` | 完整 Cora 的组件验收位于 `tests/`，对应 §6.1、§6.6、§7.4 |
| 实验编排和统计 | `scripts/run_research1.py` | `results/research1/<session>/ledger.json`、每次测量的日志、资源记录和原生产物，对应 §12.4–12.9、§13 |
| 数值保真度 | `run_research1.py fidelity`，`scripts/research1_fidelity.py` | `results/research1/<session>/fidelity/`；完整整数输出逐项一致并通过独立验证后，计算 E2b/E2c |
| zkGPT 普通整数一致性 | `run_research1.py zkgpt-forward`，`comparison/zkGPT/gat_adapter/` | `results/research1/<session>/zkgpt_forward/`；仅记录普通整数前向，端到端比较另需证明资格验收 |

## 准备与预检

先按根 README 构建主工程。Python 数值保真度和 zkGPT 整数一致性检查使用 NumPy。浮点参考读取原浮点 checkpoint，评价使用原数据集测试划分。

```bash
python3 -B scripts/prepare_research1.py checkpoint cora
python3 -B scripts/prepare_research1.py prepare-module cora
python3 -B scripts/run_research1.py plan
python3 -B scripts/run_research1.py preflight --cell cora-original
```

`checkpoint` 读取项目 Git 历史保存的原模型文件并校验完整性。删除过历史对象的 checkout 可用 `--checkpoint-source` 指定原模型目录。`graph` 仅在需要重建合法缓存时执行。PPI 的准备入口需要原登记的 875,660 条边，且每个节点有一个自环。现有原始图与缓存核得 850,576 条合规边。使用 `graph ppi --data-root <登记缓存父目录>` 核验另行提供的原登记缓存。

`prepare-module` 处理完整图的第一隐藏层第一头。PPI 执行时将全部 295 个分量按公开编号提交给原生程序。`head.bin` 含私有中间量，随同私有目录保管。

原布局的受信 SRS 尚未部署时，在正式运行前由操作者执行设置和登记。编译容量清单不生成 SRS。两条产生可信设置和登记的命令须由具备相应授权的操作者运行。

```bash
python3 -B scripts/prepare_research1.py compile-srs cora
python3 -B scripts/prepare_research1.py setup-srs cora
python3 -B scripts/prepare_research1.py register cora
```

`register` 生成 `artifacts/verifier_registry/cora/candidate_registry.txt`。操作者独立认证候选文件与模型后，在自有运行配置中填写路径 `verifier_registry_path` 和已认证的 `verifier_registry_digest`。可把这些运行配置放在同一个目录并用 `--configs` 指定。

## 测量与结果台账

预检列出每个实际单元的阻塞原因。当前完整网络只具备原布局原生入口。整数分子布局还需集成完整七域证明。整数 Shared Neighborhood 已有受控 Cora 组件验证，正式模块还需建立受信操作数承诺发行及对应 SRS。模块验证所需的期望承诺摘要来自独立认证方。外部系统须先完成真实全图的同声明认证和独立验证。

统一资源条件由运行者在采集前固定。`run` 为符合条件的单元生成实际测量，同时在台账记下其余单元的阻塞状态。以原布局 Cora 为例，下列环境变量取正式选定的核心列表、时间限制和内存限制。

```bash
python3 -B scripts/run_research1.py run --cell cora-original --session cora-cpu \
  --cpus "$RESEARCH1_CPUS" --timeout-seconds "$RESEARCH1_TIMEOUT_SECONDS" --memory-limit-gib "$RESEARCH1_MEMORY_GIB"
python3 -B scripts/run_research1.py summarize --ledger results/research1/cora-cpu/ledger.json
```

基准计划默认三次测量。结构、线程和图规模按第 12 章去重。汇总使用实际通过验证的测量，成对比较只使用相同块和相同计时边界。`select-pubmed-control` 依据已完成的 Cora 配对先导台账固定对照。

## 外部 CPU 对照当前可执行检查

```bash
cmake -S comparison/zkGPT -B comparison/zkGPT/build/cpu -DZKGPT_ENABLE_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build comparison/zkGPT/build/cpu --parallel 2 --target zkgpt_gat_prover zkgpt_gat_verifier
python3 -B scripts/run_research1.py zkgpt-forward --dataset cora --session cora-zkgpt-forward \
  --cpus "$RESEARCH1_CPUS" --timeout-seconds "$RESEARCH1_TIMEOUT_SECONDS" --memory-limit-gib "$RESEARCH1_MEMORY_GIB"
```

EZKL 的 ARM64 CPU CLI 检查使用 `cargo check --locked --no-default-features --features ezkl --bin ezkl`，在 `comparison/ezkl/` 执行，可通过 `CARGO_TARGET_DIR` 指向可写构建目录。现有 GAT 正式脚本依赖 GPU admission。CPU 候选尚需原生资源清单、官方 SRS、CPU 设置与真实独立验证。DeepProve 提供基于 BN254 HyperKZG 的 CPU LLM 证明路径。本项目仍缺 DeepProve 对完整稀疏邻域、登记整数算术和已登记私有模型的同声明适配。 [DeepProve 原生文档](https://github.com/Lagrange-Labs/deep-prove/blob/master/zkml/README.md)
