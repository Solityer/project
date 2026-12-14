# zkGAT

**Zero-Knowledge Verifiable Inference for Graph Attention Networks**

zkGAT 对图注意力网络（Graph Attention Network，GAT）的推理计算生成零知识证明，并独立验证证明。图由节点和节点之间的边组成；GAT 根据节点及其邻居的信息计算节点表示和预测结果。本项目面向训练完成后的 GAT 推理，训练脚本用于准备模型参数。

## 主要功能与整体流程

- 支持 Cora、CiteSeer、PubMed、PPI 和 OGBN-Arxiv 数据集。
- Feature Folding 将多个特征坐标合并到一条证明路径中处理；Shared Neighborhood 在共享的证明路径中处理邻居归一化与聚合约束。
- 生成推理证明、独立验证，并导出证明文件和运行清单。

运行流程：准备数据和模型参数，以及 SRS（结构化参考字符串，证明系统使用的参数文件）→ 执行 GAT 推理 → 生成证明 → 验证证明 → 保存输出。

## 环境要求与构建

研究一 CPU 构建使用 DGX Spark ARM64 Linux、C++20 编译器、CMake、Ninja、GNU Make、Git、Python 3、OpenSSL 开发文件以及 Clang。CMake 在构建目录中获取并构建固定版本的 MCL，优先使用本地 Git 对象，再从上游获取。

```bash
cmake -S . -B build/research1-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DGATZK_ENABLE_CUDA_BACKEND=OFF
cmake --build build/research1-cpu --parallel 4
```

主工程使用 [MCL](https://github.com/herumi/mcl/tree/d1a53d4e1b4ef184c48adb3194db037695f97ad8) 的 BLS12-381 字段、群和配对实现，以 [BSD 3-Clause](https://github.com/herumi/mcl/blob/d1a53d4e1b4ef184c48adb3194db037695f97ad8/COPYRIGHT) 授权发布。

## 原布局 CPU 对照

原布局完整网络对照默认使用 Cora（数学技术笔记 §12.5.3）。实验使用已经登记的整数模型参数、完整图缓存、可信 SRS 和验证器登记文件。`configs/cora_secure.cfg` 记录输入路径及可信登记摘要。其他数据集可单独做预检。

```bash
python3 scripts/run_original_layout.py
python3 scripts/run_original_layout.py --dataset ppi
```

预检检查图形状、组件边界、预处理身份和预置文件。运行时由原生程序认证 SRS 和登记材料。资产齐备后，按确定的重复次数运行原布局对照：

```bash
python3 scripts/run_original_layout.py --run --repetitions 3
```

每次调用输出 `results/original_layout/<session>/status.json`。证明运行同时保存 `rep-<n>.log`、`rep-<n>.resource.txt` 和 `rep-<n>/single/` 下的 `proof.bin`、`run_manifest.json`、`verifier_report.json`。成功计数要求 CPU 序列化证明通过独立验证，完整整数 logits 与参考一致，安全预算通过。原生时间字段保留旧布局的计时口径。本入口仍需以 §12.8 计时边界验收后才能纳入正式性能比较。

当前 CPU 实验矩阵、数据与设置准备、对照验收和结果台账见 [研究一 CPU 实验入口](docs/research1_cpu.md)。旧 CUDA 机制实验仅作历史记录。 [历史机制实验](docs/mechanism_ablation.md)

## 项目结构与代码阅读

```text
src/
├── data/        数据加载
├── model/       GAT 计算
├── mechanism/   Feature Folding 和 Shared Neighborhood
└── protocol/    trace、证明、验证和产物导出
configs/         数据集、证明和 SRS 配置
scripts/         数据准备、模型参数包和运行脚本
include/         C++ 接口
```

按一次推理的执行顺序阅读：

1. [src/main.cpp](src/main.cpp)：从 `main` 查看命令行入口和各阶段的组织。
2. [src/data/loader.cpp](src/data/loader.cpp)：从 `load_dataset` 查看数据集加载。
3. [src/model/gat.cpp](src/model/gat.cpp)：从 `forward_note_style` 查看 GAT 前向计算。
4. [src/protocol/trace.cpp](src/protocol/trace.cpp)：从 `build_trace` 查看证明所需计算轨迹（trace）的构建。
5. [src/protocol/prover.cpp](src/protocol/prover.cpp)：从 `prove` 查看证明生成。
6. [src/protocol/verifier.cpp](src/protocol/verifier.cpp)：从 `verify` 查看独立证明验证。
7. [src/protocol/artifact_export.cpp](src/protocol/artifact_export.cpp)：从 `export_run_artifacts` 查看证明和运行产物的导出。

Feature Folding 和 Shared Neighborhood 的实现分别位于 [src/mechanism/feature_folding.cpp](src/mechanism/feature_folding.cpp) 和 [src/mechanism/shared_neighborhood.cpp](src/mechanism/shared_neighborhood.cpp)。
