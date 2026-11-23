#!/usr/bin/env python3
"""Build the complete supplementary-experiment CSVs and Chinese final report."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from collect_results import (
    Collection,
    CollectionError,
    DEFAULT_RESULTS_ROOT,
    SUPPLEMENT_ROOT,
    collect_all,
    write_csv_results,
)


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        if value == float("inf"):
            return "∞"
        if value == float("-inf"):
            return "−∞"
        return f"{value:.{digits}f}"
    return str(value)


def _scientific(value: Any) -> str:
    if isinstance(value, float):
        if value == float("inf"):
            return "∞"
        if value == float("-inf"):
            return "−∞"
        return f"{value:.3e}"
    return _fmt(value)


def _integer(value: Any) -> str:
    if value is None or value == "":
        return "—"
    return f"{int(value):,}"


def _md(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _from_results(relative_path: str) -> str:
    path = Path(relative_path)
    if path.parts and path.parts[0] in {"build", "logs", "runtime", "tests"}:
        return (Path("..") / path).as_posix()
    return path.as_posix()


def _link(label: str, relative_path: str) -> str:
    return f"[{label}]({_from_results(relative_path)})"


def _table(headers: tuple[str, ...], rows: list[tuple[Any, ...]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(_md(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def _formal_evidence(row: dict[str, Any], detail: dict[str, Any]) -> str:
    links = [
        _link("proof", detail["proof_path"]),
        _link("statement", detail["statement_path"]),
        _link("Prove receipt", detail["prove_receipt_path"]),
        _link("independent Verify receipt", detail["verify_receipt_path"]),
        _link("SRS preflight receipt", row["srs_preflight_path"]),
        _link("canonical score-source sidecar", row["canonical_score_source_path"]),
        _link("score-source receipt", row["canonical_score_source_receipt_path"]),
        _link("actual score-source producer binary", row["canonical_score_source_producer_path"]),
        _link("score-source preparation log", row["canonical_score_source_log_path"]),
        _link("Prove log", detail["prove_log_path"]),
        _link("Verify log", detail["verify_log_path"]),
        _link("prepared input", row["prepared_bundle_path"]),
        _link("input metadata", row["prepared_metadata_path"]),
        _link("prepare receipt", row["prepare_receipt_path"]),
        _link("prepare log", row["prepare_log_path"]),
        _link("context snapshot", row["context_manifest_path"]),
        _link("frozen build manifest", row["protocol_build_manifest_path"]),
        _link("protocol source manifest", row["protocol_source_manifest_path"]),
        _link("native core library", row["native_core_library_path"]),
        _link("native core source manifest", row["native_core_source_manifest_path"]),
        _link("native core provenance header", row["native_core_provenance_header_path"]),
    ]
    if row.get("edge_count_provenance_path"):
        links.append(_link("raw/normalized edge-count provenance", row["edge_count_provenance_path"]))
    return " / ".join(links)


def _quantization_section(collection: Collection) -> str:
    rows: list[tuple[Any, ...]] = []
    for row in collection.quant_rows:
        details = collection.quant_details[row["dataset"]]
        raw = details["raw_outputs"]
        evidence_links = [
            _link("manifest", details["manifest_path"]),
            _link("run log", row["run_log_path"]),
            _link("FP32 logits", raw["fp32_logits"]),
            _link("fixed signed logits", raw["fixed_logits_signed"]),
            _link("fixed dequantized logits", raw["fixed_logits_dequantized"]),
            _link("context snapshot", row["context_manifest_path"]),
        ]
        if row.get("edge_count_provenance_path"):
            evidence_links.append(_link("raw/normalized edge-count provenance", row["edge_count_provenance_path"]))
        evidence = " / ".join(evidence_links)
        rows.append((
            row["dataset"], _integer(row["node_count"]), _integer(row["raw_edge_count"]),
            _integer(row["normalized_edge_count"]), row["graph_count"],
            row["output_dim"], _scientific(row["mae"]), _scientific(row["rmse"]),
            _scientific(row["max_absolute_error"]), _scientific(row["relative_l2_error"]), evidence,
        ))
    return "\n".join((
        "## 实验 1：FP32 与固定点 GAT 的量化误差",
        "",
        "两条路径使用同一数据、原始 FP32 检查点与完整多层多头架构。表中指标由 FP32 logits 与已保存的定点有符号 logits、反量化 logits逐元素重新计算；检查原始数组的 dtype、shape、字节数与 SHA-256，并逐项核对反量化值等于有符号值除以 `S_out=16`。PPI 汇总全部 295 张图。完整 logits 数组的路径和哈希保存在 CSV 与逐数据集清单中。",
        "",
        "表中规范化边数是 FP32/固定点前向共同使用的完整 canonical 图边数。OGBN-Arxiv 原始缓存有 1,166,243 条非空边行且不含自环；按配置为 169,343 个节点各补一个自环后，前向与证明使用的规范化 `E=1,335,586`。原始边行数不是规范化图的 E。其他数据集没有在本次输入清单中单独记录规范化前的原始边行数，故该列留空。",
        "",
        _table(("数据集", "节点", "原始边行数", "规范化边数", "图数", "类别数", "MAE", "RMSE", "最大绝对误差", "Relative L2", "原始记录"), rows),
        "",
        "相对 L2 误差按 `||FP32−fixed||₂ / ||FP32||₂` 计算；参考范数与误差范数同时为零时记为 0，否则参考范数为零时记为无穷。误差按实际结果报告，不将较大的相对误差描述为精确或准确。",
    ))


def _lookup_section(collection: Collection) -> str:
    rows: list[tuple[Any, ...]] = []
    scheme_labels = {
        "direct_lookup": "Direct Lookup",
        "multi_column_lookup": "Multi-column Lookup",
        "feature_folding": "Feature Folding",
    }
    for row in collection.exp2_rows:
        detail = collection.formal_details[("lookup", row["dataset"], row["scheme"])]
        rows.append((
            row["dataset"], _integer(row["node_count"]), _integer(row["raw_edge_count"]),
            _integer(row["normalized_edge_count"]), row["graph_count"], scheme_labels[row["scheme"]],
            _fmt(row["commit_time_s"]), _fmt(row["prove_time_s"]), _fmt(row["verify_time_s"]),
            _fmt(row["proof_size_bytes"] / 1_000_000.0, 2),
            _fmt(row["statement_size_bytes"] / 1_000.0, 2),
            row["lookup_argument_count"], _integer(row["logical_lookup_positions"]), row["tuple_width"],
            _integer(row["edge_feature_witness_count"]), _integer(row["edge_score_witness_count"]),
            row["source_commitment_count"], row["auxiliary_polynomial_count"],
            row["auxiliary_commitment_count"], row["commitment_count"], row["opening_group_count"],
            row["opening_claim_count"],
            _formal_evidence(row, detail),
        ))
    return "\n".join((
        "## 实验 2：Multi-column Lookup 与 Feature Folding",
        "",
        "每行是同一完整数据集上的一个第一隐藏层第 0 头、宽度 `d=8` 的真实机制证明，并由独立 Verify 验证。Commit/Prove 分别来自 Prove receipt，Verify 来自独立 Verify receipt；Verify 包含 public statement 和完整 proof 的读取、解析、解码与验证，但不含 SRS 加载。Proof Size 是 `proof.bin` 的实测字节数，包含原生完整序列化证明及其 commitments/openings，不含 public statement、SRS 或私有输入；Statement 大小单独列示。`1 MB=1,000,000 bytes`，`1 KB=1,000 bytes`。",
        "",
        "`E` 列为证明语句实际使用的规范化边数；OGBN-Arxiv 的 1,166,243 条原始缓存边行加 169,343 个必需自环后为 `E=1,335,586`。原始边行数不是图 E；未单独提供原始边行数的其他数据集以空值显示。",
        "",
        "Direct 的 9 条路由对应 `9×(N+E)` 个逻辑查表位置；Multi-column 与 Feature Folding 各 1 条路由，对应 `N+E` 个位置。三者均完整计入边侧特征与分数见证、辅助多项式、KZG 承诺和打开组；相同的查表位置不是 Feature Folding 的独有收益。",
        "",
        _table(("数据集", "节点", "原始边行数", "规范化边数", "图数", "方案", "Commit (s)", "Prove (s)", "Verify (s)", "Proof (MB)", "Statement (KB)", "查表论证数", "逻辑查表位置", "元组宽度", "边侧特征见证数", "边侧分数见证数", "源承诺数", "辅助多项式数", "辅助承诺数", "总承诺数", "打开组数", "打开 claims 数", "证明与验证记录"), rows),
    ))


def _neighborhood_section(collection: Collection) -> str:
    rows: list[tuple[Any, ...]] = []
    scheme_labels = {
        "independent_verification": "Independent Verification",
        "independent_batched_kzg": "Independent + Batched KZG Openings",
        "shared_neighborhood": "Shared Neighborhood",
    }
    for row in collection.exp3_rows:
        detail = collection.formal_details[("neighborhood", row["dataset"], row["scheme"])]
        breakdown = (f"源{row['original_source_polynomials']} / 聚合{row['derived_aggregate_polynomials']} / "
                     f"PSQ{row['psq_auxiliary_polynomials']} / 路由{row['route_auxiliary_polynomials']} / "
                     f"混合{row['mixing_polynomials']}")
        rows.append((
            row["dataset"], _integer(row["node_count"]), _integer(row["raw_edge_count"]),
            _integer(row["normalized_edge_count"]), row["graph_count"], scheme_labels[row["scheme"]],
            _fmt(row["commit_time_s"]), _fmt(row["prove_time_s"]), _fmt(row["verify_time_s"]),
            _fmt(row["proof_size_bytes"] / 1_000_000.0, 2),
            _fmt(row["statement_size_bytes"] / 1_000.0, 2),
            row["logical_sum_equation_count"], row["physical_prefix_state_count"],
            _integer(row["logical_accumulation_states"]), breakdown,
            row["auxiliary_polynomial_count"], row["auxiliary_commitment_count"],
            row["commitment_count"], row["opening_group_count"], row["opening_claim_count"],
            _formal_evidence(row, detail),
        ))
    return "\n".join((
        "## 实验 3：批量 KZG 打开与 Shared Neighborhood",
        "",
        "三种方案使用同一份真实注意力值、边序与目标节点分组。第二种方案保留两套独立累加及原始求和约束，只批量打开同一求值点的 KZG 声明；它没有把两项求和关系做随机线性组合。三种方案都保留两个逻辑求和目标（den 与 aggregate）；Shared Neighborhood 将其映射到一个物理共享前缀状态，因此逻辑方程数为 2，而物理 PSQ 前缀状态数为 1。",
        "",
        "`E` 列为证明语句实际使用的规范化边数；OGBN-Arxiv 的 1,166,243 条原始缓存边行加 169,343 个必需自环后为 `E=1,335,586`。原始边行数与规范化图 E 分列记录。",
        "",
        "累加状态数按实际物理前缀状态计：Independent Verification 与 Batched KZG 各有两个状态、共 `2E`；Shared Neighborhood 共用一个状态、为 `E`。Shared Neighborhood 实际库存为 44 个 commitments、9 个 opening groups、31 个 opening claims、fold degree 总和 22。多项式分项依次为原始源、派生聚合、PSQ、路由和混合。PPI 的每项方案各对完整 295 图生成一份证明，共六份 PPI 证明，非逐图生成。",
        "",
        _table(("数据集", "节点", "原始边行数", "规范化边数", "图数", "方案", "Commit (s)", "Prove (s)", "Verify (s)", "Proof (MB)", "Statement (KB)", "逻辑求和方程数", "物理前缀状态数", "边级累加状态数", "多项式数 (源/聚合/PSQ/路由/混合)", "辅助多项式数", "辅助承诺数", "KZG 承诺数", "打开证明组数", "打开 claims 数", "证明与验证记录"), rows),
    ))


def _comparison_section(collection: Collection) -> str:
    labels = {
        "direct_lookup": "Direct", "multi_column_lookup": "Multi-column", "feature_folding": "Feature Folding",
        "independent_verification": "Independent", "independent_batched_kzg": "Batched KZG", "shared_neighborhood": "Shared Neighborhood",
    }
    rows: list[tuple[Any, ...]] = []
    for pair in collection.pair_rows:
        baseline = labels[pair["baseline_scheme"]]
        candidate = labels[pair["candidate_scheme"]]
        exp = "实验 2" if pair["experiment"] == "lookup" else "实验 3"
        resource = f"{_integer(pair['baseline_resource_count'])} → {_integer(pair['candidate_resource_count'])}"
        size_mb = f"{_fmt(pair['baseline_proof_size_bytes'] / 1_000_000.0, 2)} → {_fmt(pair['candidate_proof_size_bytes'] / 1_000_000.0, 2)}"
        rows.append((
            pair["dataset"], exp, f"{baseline} → {candidate}",
            f"{_fmt(pair['baseline_commit_time_s'])} → {_fmt(pair['candidate_commit_time_s'])}",
            _fmt(pair["commit_change_pct"]), _fmt(pair["prove_speedup"], 3), _fmt(pair["prove_change_pct"]),
            f"{_fmt(pair['baseline_verify_time_s'])} → {_fmt(pair['candidate_verify_time_s'])}",
            _fmt(pair["verify_change_pct"]), size_mb, _fmt(pair["proof_size_change_pct"]),
            resource, _fmt(pair["resource_reduction_pct"]),
            f"{pair['baseline_commitment_count']} → {pair['candidate_commitment_count']}",
            _fmt(pair["commitment_change_pct"]),
        ))
    return "\n".join((
        "## 全部成对对照结果",
        "",
        "本表覆盖五个数据集上的 30 个非平凡方案对照。Prove 加速比为 `基线 Prove / 候选 Prove`；Commit、Prove、Verify、Proof Size 与承诺变化率为 `100×(候选/基线−1)`；特征见证或累加状态减少率为 `100×(1−候选/基线)`。正的耗时/大小变化表示候选增加，正的资源减少率表示候选资源更少。CSV 保留未舍入的完整精度。",
        "",
        _table(("数据集", "实验", "基线 → 候选", "Commit(s)基线→候选", "Commit变化(%)", "Prove加速比", "Prove变化(%)", "Verify(s)基线→候选", "Verify变化(%)", "Proof(MB)基线→候选", "Proof变化(%)", "见证/状态基线→候选", "资源减少(%)", "承诺数基线→候选", "承诺变化(%)"), rows),
    ))


def _negative_validation_section(collection: Collection) -> str:
    rows: list[tuple[Any, ...]] = []
    for (experiment, dataset, scheme), detail in sorted(collection.formal_details.items()):
        gate = detail.get("nonformal_tamper_validation")
        if gate is None:
            continue
        mutation_list = ", ".join(f"{name}: {status}" for name, status in gate["mutations"])
        evidence = " / ".join((
            _link("negative-validation manifest", gate["manifest_path"]),
            _link("summary", gate["summary_path"]),
            _link("test log", gate["log_path"]),
        ))
        rows.append((experiment, dataset, scheme, gate["mutation_count"],
                     "全部拒绝" if gate["all_rejected"] else "未全部拒绝",
                     mutation_list, gate["summary_sha256"], evidence))
    return "\n".join((
        "## Cora Verify-only 负例验证",
        "",
        "本节只汇报 cell manifest 明确声明的非正式 Verify-only 变异测试，不计入正式证明数量，也不代表额外的 Prove/Verify 配置。每组都校验负例清单绑定的正式 proof、statement、独立 Verify receipt SHA-256，并校验 summary 与日志的实际文件哈希；只有 summary 中声明的每个变异均被拒绝且日志记录零退出码时才收录。",
        "",
        _table(("实验", "数据集", "方案", "变异数", "结果", "变异与验证结果", "summary SHA-256", "证据链接"), rows),
    ))


def _provenance_section(collection: Collection) -> str:
    rows: list[tuple[Any, ...]] = []
    for experiment, dataset, scheme in sorted(collection.formal_details):
        detail = collection.formal_details[(experiment, dataset, scheme)]
        manifest = detail["cell_manifest"]
        row = next(x for x in (collection.exp2_rows if experiment == "lookup" else collection.exp3_rows)
                   if x["dataset"] == dataset and x["scheme"] == scheme)
        failed = detail["failed_attempts"]
        if failed:
            failure_parts = []
            for item in failed:
                attempt_root = Path(detail["manifest_path"]).parent
                attempt_state = (attempt_root / item["attempt_state_path"]).as_posix() if item.get("attempt_state_path") else ""
                evidence = []
                if attempt_state:
                    evidence.append(_link("attempt state", attempt_state))
                if item.get("prove_log_path"):
                    evidence.append(_link("failed Prove log", item["prove_log_path"]))
                if item.get("verify_log_path") and item.get("verify_log_sha256"):
                    evidence.append(_link("failed Verify log", item["verify_log_path"]))
                elif item.get("verify_exit_code") is None:
                    evidence.append("Verify 未运行")
                else:
                    evidence.append(f"Verify 日志缺失（exit={item['verify_exit_code']}）")
                suffix = " / " + " / ".join(evidence) if evidence else ""
                failure_parts.append(
                    f"{item['attempt_id']} {item['status']} exit(Prove={item['prove_exit_code']},Verify={item['verify_exit_code']}): {item['failure_reason']}{suffix}"
                )
            failure_notes = "; ".join(failure_parts)
        else:
            failure_notes = "无失败尝试"
        producer_evidence = (
            f"{row['canonical_score_source_producer_sha256']}@{row['canonical_score_source_producer_path']}"
        )
        if row["canonical_score_source_producer_recorded_path"] != row["canonical_score_source_producer_path"]:
            producer_evidence += f" (receipt path={row['canonical_score_source_producer_recorded_path']})"
        evidence_links = [
            _link("cell manifest", detail["manifest_path"]),
            _link("proof", detail["proof_path"]),
            _link("statement", detail["statement_path"]),
            _link("Prove receipt", detail["prove_receipt_path"]),
            _link("Verify receipt", detail["verify_receipt_path"]),
            _link("SRS preflight receipt", row["srs_preflight_path"]),
            _link("canonical score-source sidecar", row["canonical_score_source_path"]),
            _link("score-source receipt", row["canonical_score_source_receipt_path"]),
            _link("actual score-source producer binary", row["canonical_score_source_producer_path"]),
            _link("score-source preparation log", row["canonical_score_source_log_path"]),
            _link("Prove log", detail["prove_log_path"]),
            _link("Verify log", detail["verify_log_path"]),
            _link("prepared bundle", row["prepared_bundle_path"]),
            _link("prepared metadata", row["prepared_metadata_path"]),
            _link("prepare receipt", row["prepare_receipt_path"]),
            _link("prepare log", row["prepare_log_path"]),
            _link("context manifest", row["context_manifest_path"]),
            _link("build manifest", row["protocol_build_manifest_path"]),
            _link("protocol source manifest", row["protocol_source_manifest_path"]),
            _link("core library", row["native_core_library_path"]),
            _link("core source manifest", row["native_core_source_manifest_path"]),
            _link("core provenance header", row["native_core_provenance_header_path"]),
        ]
        if row.get("edge_count_provenance_path"):
            evidence_links.append(_link("raw/normalized edge-count provenance", row["edge_count_provenance_path"]))
        evidence = " / ".join(evidence_links)
        rows.append((
            experiment, dataset, scheme, f"{row['backend']} / {row['device']}",
            f"{row['binary_sha256']} / {row['binary_path']}",
            f"protocol={row['source_fingerprint']} / runner={row['orchestrator_source_fingerprint']}",
            f"{row['context_snapshot_id']} / {row['context_snapshot_sha256']}",
            f"bundle={row['real_input_bundle_sha256']} / metadata={row['real_input_metadata_sha256']} / score-file={row['canonical_score_source_sha256']} / score-semantic={row['canonical_score_source_semantic_sha256']} / producer={producer_evidence} / receipt={row['canonical_score_source_receipt_sha256']} / prep-log={row['canonical_score_source_log_sha256']}",
            f"{row['srs_id']} / {row['srs_manifest_sha256']} / range_bits={row['srs_max_range_bits']}",
            row["seed_sha256"], row["proof_sha256"],
            f"{row['selected_attempt_id']} / {row['attempt_count']} total / {row['failed_attempt_count']} failed; {row['resume_scope']}; {failure_notes}",
            evidence,
        ))
    return "\n".join((
        "## 构建、运行与证明来源",
        "",
        "下表逐项列出 30 个完整正式证明单元的 CUDA 设备、实际二进制 SHA-256、实验源码指纹、冻结源码快照、真实输入与其元数据哈希、规范分数侧车、SRS 身份/清单哈希/六资源容量预检收据，以及见证种子哈希。只报告种子哈希，不输出种子内容。每行都链接到原证明、语句、Prove 收据、独立 Verify 收据、数据集 SRS 预检收据及两份日志。`VERIFY_OK` 由独立验证器成功返回后写入日志与控制器清单；收集器再次校验进程退出码、标记、收据接收状态、证明/语句摘要和证明文件实际字节数。",
        "",
        "Prove/Verify 的具体尝试历史记录了失败原因、退出码和最终选用的已验证尝试；成功的配置只在所选成功项中统计一次。若某项经历过失败或 SSH 恢复，表内保留其尝试数量、失败数量和恢复范围。",
        "",
        _table(("实验", "数据集", "方案", "后端/设备", "二进制 SHA-256/路径", "协议源码/runner 指纹", "冻结上下文 ID/SHA-256", "输入 bundle/metadata/score-source SHA-256", "SRS ID/SHA-256", "种子 SHA-256", "证明 SHA-256", "尝试/失败/恢复范围", "原始证据"), rows),
    ))


def _build_versions_section(collection: Collection) -> str:
    groups: dict[tuple[str, str, str, str, str, str], dict[str, Any]] = {}
    rows = collection.exp2_rows + collection.exp3_rows
    for row in rows:
        key = (
            row["binary_sha256"], row["source_fingerprint"], row["native_core_source_tree_sha256"],
            row["compiler_id"] + " " + row["compiler_version"], row["cuda_version"],
            row["protocol_build_flags"] + " | " + row["link_flags"],
        )
        entry = groups.setdefault(key, {
            "binary_path": row["binary_path"], "build_manifest_path": row["protocol_build_manifest_path"],
            "source_manifest_path": row["protocol_source_manifest_path"], "native_core_library_path": row["native_core_library_path"],
            "build_type": row["build_type"], "cells": [],
            "core_manifest_counts": f"{row['native_core_manifest_file_count']} / {row['native_core_captured_overlap_count']}",
        })
        entry["cells"].append(f"{row['experiment']}/{row['dataset']}/{row['scheme']}")
    table_rows = []
    for key, entry in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1])):
        binary_sha, protocol_sha, core_sha, compiler, cuda, _flags = key
        links = " / ".join((
            _link("build manifest", entry["build_manifest_path"]),
            _link("source manifest", entry["source_manifest_path"]),
            _link("native core library", entry["native_core_library_path"]),
        ))
        table_rows.append((
            binary_sha, protocol_sha, core_sha, compiler, cuda, entry["build_type"],
            entry["core_manifest_counts"], _integer(len(entry["cells"])), ", ".join(sorted(entry["cells"])), links,
        ))
    return "\n".join((
        "## 全局冻结构建版本",
        "",
        f"以下按实际二进制 SHA-256、协议编译输入树指纹、原生核心源码树指纹、编译器/CUDA 版本和完整编译/链接命令分组。协议适配层与原生核心使用独立的源码指纹，原生核心指纹不能覆盖新加入的补充实验协议翻译单元。协议构建清单中的 {collection.protocol_pin_compatibility['source_change']['unchanged_compiled_inputs'] + 1} 项编译输入均逐项校验 SHA-256/字节数和冻结副本；原生核心完整源码清单为 {max(int(row['native_core_manifest_file_count']) for row in rows)} 项，核心库、清单文件和嵌入式树指纹均以冻结摘要绑定，且与本次编译输入中属于 `native_core_input` 的重叠项逐项核对（表中列出完整清单数/重叠核对数）。完整原生核心源码树不由补充实验编译副本重新计算。",
        "",
        _table(("二进制 SHA-256", "协议源码树 SHA-256", "原生核心源码树 SHA-256", "编译器", "CUDA", "构建类型", "核心清单项/重叠核对项", "单元数", "正式单元", "构建证据"), table_rows),
    ))


def _protocol_pin_compatibility_section(collection: Collection, compatibility_sha256: str) -> str:
    evidence = collection.protocol_pin_compatibility
    old_pin = evidence["old_pin"]
    fixed_pin = evidence["batched_kzg_fix_pin"]
    change = evidence["source_change"]
    links = " / ".join((
        _link("compatibility record", "protocol_pin_compatibility.json"),
        _link("freeze audit", evidence["evidence"]["audit_path"]),
        _link("exp3.cpp diff", evidence["evidence"]["diff_path"]),
        _link("old build manifest", old_pin["build_manifest_path"]),
        _link("old source manifest", old_pin["source_manifest_path"]),
        _link("old selected pointer", old_pin["selected_path"]),
        _link("fixed build manifest", fixed_pin["build_manifest_path"]),
        _link("fixed source manifest", fixed_pin["source_manifest_path"]),
        _link("fixed selected pointer", fixed_pin["selected_path"]),
    ))
    return "\n".join((
        "## 批量 KZG 单点构建修复与跨版本兼容证据",
        "",
        f"正式单元固定使用两个经过清单验证的构建：原构建用于 25 个单元；命名修复构建只用于五个数据集的 `neighborhood/independent_batched_kzg`。新构建仅替换 `protocol/exp3.cpp` 中 `prove_independent_batched` 的通道提交顺序：每通道先提交 PSQ、再提交路由，并仍在所有通道 PSQ 承诺完成后采样公共 `zeta`。在 {change['unchanged_compiled_inputs']} 项保持一致的编译输入之外，唯一变化文件为 `{change['path']}`（SHA-256 `{change['old_sha256']}` → `{change['new_sha256']}`）。冻结审计还确认原生核心库/源码、编译器、CUDA、编译与链接命令及捕获的构建配置哈希均保持一致；全局旧 selected 指针未更改。",
        "",
        f"机器可读兼容记录 SHA-256：`{compatibility_sha256}`。验证后的版本分配为旧构建 {evidence['formal_cell_assignment']['old_pin_cells']} 个单元、新修复构建 {evidence['formal_cell_assignment']['batched_kzg_fix_cells']} 个单元。",
        "",
        links,
    ))


def generate_markdown(collection: Collection, csv_hashes: dict[str, str], compatibility_sha256: str) -> str:
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ppi_cells = sum(1 for row in collection.exp2_rows + collection.exp3_rows if row["dataset"] == "ppi")
    quant_note = next((f"Cora Relative L2={row['relative_l2_error']:.6g}" for row in collection.quant_rows if row["dataset"] == "cora"), "")
    intro = [
        "# zkGAT 三项补充实验正式结果",
        "",
        f"报告生成时间（UTC）：`{timestamp}`。验收状态：**完整**。",
        "",
        f"- 实验 1：5/5 个完整数据集，完整多层多头前向，量化误差由原始 logits 独立重算。",
        f"- 实验 2：15/15 个真实证明单元，全部通过独立 Verify。",
        f"- 实验 3：15/15 个真实证明单元，全部通过独立 Verify。",
        f"- PPI：每个补充证明单元覆盖完整 295 图（N=56,944、规范化 E=850,576）；共 {ppi_cells} 份 PPI 证明文件。",
        "- 全部实验中的 E 均指规范化 canonical 图边数。OGBN-Arxiv 的原始缓存含 1,166,243 条非空边行、无自环；配置要求逐节点补齐 169,343 个自环，故规范化后为 N=169,343、E=1,335,586。CSV 中原始边行数与规范化图边数分列保存。",
        "- 实验 2/3 均限定于第一隐藏层第 0 头、`d=8` 的机制消融范围，不构成完整模型端到端证明或主实验结果。",
        "",
        "## 统一统计与安全口径",
        "",
        "Commit 与 Prove 分别取原生 Prove 收据的 `commitment_time_ms` 和 `prove_time_ms`；Verify 取独立 Verify 收据的 `verify_time_ms`，包括语句/证明读取、解析、解码和验证，排除 SRS 加载。时间单位换算为秒。Proof Size 直接取本次证明文件字节数，展示 MB 时按十进制 `1 MB=1,000,000 bytes`。Setup、数据加载和可复用模型承诺不计入这些计时。",
        "",
        "所有正式证明均使用已登记的 CUDA 证明后端与控制器记录的同一数据集输入、宽度、设备、SRS、证明目标和安全账本；Verify 在独立 CPU 验证路径运行。安全账本报告 254-bit 字段界、128-bit KZG/Fiat–Shamir 等计算假设项及保守组合后的 120-bit 目标。报告不将这些假设项概括为整体 128-bit 安全声明。",
        "原五份真实输入文件保持不变。由于原生序列化未保存完整的 `e_src` 分数向量，每个数据集另有一个由原始 layer-0/head-0 机制提取路径生成的规范分数侧车；侧车收据绑定原输入 bundle、metadata、witness、配置、检查点、源码清单、拓扑和全部 N 个有符号分数。Prove 从侧车读取分数，并将其与真实输入及语句中的语义摘要核对；侧车生成耗时不计入 Commit/Prove/Verify。",
        "机制边界：这些正式单元在已准备的 source 与原始 source commitments 条件下验证对应的 lookup、PSQ、KZG 打开及其关系约束。规范分数侧车的语义 SHA-256 用于绑定输入数据、侧车和运行 provenance；独立 Verify 不证明该摘要的 preimage 等于私有 score commitment 所承诺的向量。因此结果不是恶意证明者完整模型投影的 SNARK，也不是完整 GAT 端到端证明；报告只陈述原生机制实际验证的范围。",
        "",
        f"量化误差按实际模型和输出报告：{quant_note}。该结果表明 Cora 的相对 L2 偏差较大，因此不把固定点输出描述为与 FP32 精确一致。",
        "",
        "结果 CSV 的 SHA-256：",
        "",
    ]
    intro.extend(f"- `{name}`：`{digest}`" for name, digest in csv_hashes.items())
    intro.append(f"- `protocol_pin_compatibility.json`：`{compatibility_sha256}`")
    return "\n\n".join((
        "\n".join(intro),
        _quantization_section(collection),
        _lookup_section(collection),
        _neighborhood_section(collection),
        _comparison_section(collection),
        _negative_validation_section(collection),
        _protocol_pin_compatibility_section(collection, compatibility_sha256),
        _build_versions_section(collection),
        _provenance_section(collection),
    )) + "\n"


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplement-root", type=Path, default=SUPPLEMENT_ROOT)
    parser.add_argument("--results-root", type=Path, default=None)
    args = parser.parse_args()
    supplement_root = args.supplement_root.expanduser().resolve()
    results_root = (args.results_root or supplement_root / "results").expanduser().resolve()
    if supplement_root not in results_root.parents:
        parser.error("--results-root must remain below the supplementary experiment root")
    try:
        collection = collect_all(supplement_root)
        compatibility_path = results_root / "protocol_pin_compatibility.json"
        compatibility_json = json.dumps(collection.protocol_pin_compatibility, indent=2, ensure_ascii=False) + "\n"
        _write_text_atomic(compatibility_path, compatibility_json)
        compatibility_sha256 = hashlib.sha256(compatibility_path.read_bytes()).hexdigest()
        csv_hashes = write_csv_results(collection, results_root)
        report = generate_markdown(collection, csv_hashes, compatibility_sha256)
        report_path = results_root / "final_report.md"
        _write_text_atomic(report_path, report)
        report_sha256 = hashlib.sha256(report_path.read_bytes()).hexdigest()
        negative_gates = []
        for (experiment, dataset, scheme), detail in sorted(collection.formal_details.items()):
            gate = detail.get("nonformal_tamper_validation")
            if gate is not None:
                negative_gates.append({
                    "experiment": experiment, "dataset": dataset, "scheme": scheme,
                    "mutation_count": gate["mutation_count"], "all_rejected": gate["all_rejected"],
                    "summary_path": gate["summary_path"], "summary_sha256": gate["summary_sha256"],
                })
        if len(negative_gates) != 6 or not all(item["all_rejected"] for item in negative_gates):
            raise RuntimeError("final status requires all six Cora verify-only negative groups to be rejected")
        status_path = results_root / "reporting_status.json"
        status = {
            "schema": "zkgat.supplementary.reporting_status.v1", "status": "COMPLETE",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "quantization_datasets": len(collection.quant_rows), "lookup_cells": len(collection.exp2_rows),
            "neighborhood_cells": len(collection.exp3_rows), "comparison_rows": len(collection.pair_rows),
            "independent_verify_ok_cells": sum(row["verify_status"] == "VERIFY_OK" for row in collection.exp2_rows + collection.exp3_rows),
            "ppi_proof_artifacts": sum(row["dataset"] == "ppi" for row in collection.exp2_rows + collection.exp3_rows),
            "negative_validation_groups": negative_gates,
            "protocol_pin_compatibility": collection.protocol_pin_compatibility["status"],
            "proof_size_scope": "fstat(actual proof.bin); native serialized proof incl. commitments/openings; excludes statement, SRS, private input",
            "statement_size_reported_separately": True,
            "artifacts": {
                **{name: {"path": f"results/{name}", "sha256": digest} for name, digest in csv_hashes.items()},
                "final_report.md": {"path": "results/final_report.md", "sha256": report_sha256},
                "protocol_pin_compatibility.json": {
                    "path": "results/protocol_pin_compatibility.json", "sha256": compatibility_sha256,
                },
            },
        }
        _write_text_atomic(status_path, json.dumps(status, indent=2, ensure_ascii=False) + "\n")
        print(f"FINAL_REPORT_WRITTEN path={report_path} lookup_cells=15 neighborhood_cells=15 comparisons=30 PPI_proofs=6 negative_groups=6")
        return 0
    except CollectionError as error:
        status = {
            "schema": "zkgat.supplementary.reporting_status.v1", "status": "INCOMPLETE",
            "error_count": len(error.errors), "errors": error.errors,
        }
        results_root.mkdir(parents=True, exist_ok=True)
        _write_text_atomic(results_root / "reporting_status.json", json.dumps(status, indent=2, ensure_ascii=False) + "\n")
        parser.exit(1, "REPORT_INCOMPLETE: final report and refreshed result tables were not produced.\n" +
                    "\n".join(f"- {item}" for item in error.errors) + "\n")
    except Exception as error:
        parser.exit(1, f"REPORT_ERROR {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
