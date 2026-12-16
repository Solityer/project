# 研究一 CPU 主实验

以下命令从项目根目录执行。第 12 章默认计划有 19 个完整网络配置和 32 个算子配置，按三个先导测量块安排 57 次完整网络、96 次算子测量。最大线程档与固定线程档重合时复用同一个配置。

| 阶段 | 入口或源码 | 产物 |
| --- | --- | --- |
| 图预处理与模型登记（§3、§12.2–12.3） | `prepare_research1.py graph/checkpoint/configure/register`、`src/data/loader.cpp`、`gatzk_registry_register` | `artifacts/data/`、`artifacts/checkpoints/`、`artifacts/research1_configs/`、`artifacts/verifier_registry/` |
| 工作域容量及可信设置（§5、§8.3） | `prepare_research1.py compile-srs/setup-srs`、`gatzk_run --print-srs-capacity`、`gatzk_srs_setup` | `artifacts/srs/` 下实际容量、编译清单、SRS 和设置时间 |
| GAT 前向及规范列（§4–5） | `src/model/gat.cpp`、`src/protocol/trace.cpp` | 完整 logits、协议见证和承诺 |
| 关系、商、屏蔽、开口与编码（§6–8） | `src/protocol/{schema,challenges,crpc,psq,prover,quotients,proof_codec}.cpp`、`gatzk_run` | `proof.bin`、`run_manifest.json` |
| 独立验证（§9、§12.9） | `gatzk_run verify`、`src/protocol/verifier.cpp` | 以已认证登记解析证明，保存实际验证报告 |
| 机制算子（§12.5.1–12.5.2） | `prepare_research1.py prepare-module`、`src/mechanism/{real_input,feature_folding,shared_neighborhood}.cpp` | 登记首层首头的完整图输入和准备日志，私有 `head.bin` 保存在权限受限的目录 |
| 正式运行、资源和汇总（§12.4–12.9） | `run_research1.py`、`research1_fidelity.py` | `results/research1/<session>/ledger.json` 和 `summary.json`，每次测量留存日志、资源记录、证明、E4 与浮点评价 |

## 构建与准备

```bash
cmake -S . -B build/research1-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/research1-cpu --parallel 4
python3 -B scripts/run_research1.py plan
python3 -B scripts/run_research1.py preflight
```

`graph <dataset>` 读取真实数据与既定划分，并在缺少合规缓存时尝试生成缓存。`checkpoint <dataset>` 校验现有固定检查点。六个 Cora 结构档的 `configure` 生成固定、单独编号的参数包，用于同一真实图上的证明复杂度测量。定点保真度只评价主配置的五套原模型。

完整网络的每个 A0–A3 配置独立登记。线程档共用 Cora A3 配置，PubMed 等价对照使用先导选中的 A0、A1 或 A2。以下是 Cora 原布局的实际准备顺序。

```bash
python3 -B scripts/prepare_research1.py configure cora --cell cora-original --srs-id cora_research1_srs
python3 -B scripts/prepare_research1.py compile-srs cora --config artifacts/research1_configs/cora-original.cfg
python3 -B scripts/prepare_research1.py setup-srs cora --config artifacts/research1_configs/cora-original.cfg
python3 -B scripts/prepare_research1.py register cora --config artifacts/research1_configs/cora-original.cfg
```

`compile-srs` 编译公开容量清单。`setup-srs` 显式执行受信设置，使用 CSPRNG 随机生成秘密并验证 SRS 实体；重复使用要求当前编译清单、域和正式 SRS 身份匹配。`register` 由掌握合法固定模型的登记者离线执行。它从真实模型生成登记产物，由独立工具重建公开声明和安全预算后，将审核通过的登记摘要写入该命令管理的运行配置。在线运行按预先固定的摘要读取登记。

PPI 保留 56,944 节点、875,660 边和 295 图块的登记规模。当前本地缓存 818,716 行、其中 25,084 行为自环，经原生去重且只补缺失自环后为 850,576 边。预检保留登记不匹配及其来源证据，覆盖完整 PPI 的配置等待与原登记一致的边集和模型来源。

## 先导、正式测量与汇总

正式执行前固定相同 CPU 核列表、内存和超时。预检列明每个配置的协议、登记或数据阻塞。所有选中的配置就绪后，`run` 才开始采样。可用 `--cell` 选择单个配置，或用 `--pilot` 选择完整的 Cora A0 至 A3，获得 PubMed 复核的预先选择。

```bash
python3 -B scripts/run_research1.py run --pilot --session "$RESEARCH1_PILOT" \
  --cpus "$RESEARCH1_CPUS" --timeout-seconds "$RESEARCH1_TIMEOUT_SECONDS" --memory-limit-gib "$RESEARCH1_MEMORY_GIB"
python3 -B scripts/run_research1.py run --session "$RESEARCH1_SESSION" \
  --pilot-ledger "results/research1/$RESEARCH1_PILOT/ledger.json" \
  --cpus "$RESEARCH1_CPUS" --timeout-seconds "$RESEARCH1_TIMEOUT_SECONDS" --memory-limit-gib "$RESEARCH1_MEMORY_GIB"
python3 -B scripts/run_research1.py summarize --ledger "results/research1/$RESEARCH1_SESSION/ledger.json"
```

默认三个先导块用于描述性统计。配对比较要求相同认证范围、实际结果身份和计时边界；完整前向与见证融合时记录完整请求时间。完整网络证明接受后，数值保真度重用序列化证明中的输出，校验 E4 后在既定测试划分计算分类指标，并在所有登记节点上计算 logits MAE。阶段时间用于解释同一次测量的成本，各阶段可能重叠。

当前正式矩阵预检仍会列出整数分子主协议、机制授权与部分关系、PPI 注册边集以及真实 SRS 登记等未就绪项目。原布局可独立准备和运行。
