#!/usr/bin/env python3
"""Validate formal supplementary experiment artifacts and build their result tables.

This module is intentionally fail-closed. It never invents missing runs or reads
timings from terminal text: formal measurements come from the native Prove and
independent Verify receipts, while quantization metrics are recomputed from the
hash-bound raw logits.
"""

from __future__ import annotations

import argparse
import array
import csv
import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


SUPPLEMENT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = SUPPLEMENT_ROOT / "results"
DATASETS = ("cora", "citeseer", "pubmed", "ppi", "ogbn_arxiv")
EXP2_SCHEMES = ("direct_lookup", "multi_column_lookup", "feature_folding")
EXP3_SCHEMES = ("independent_verification", "independent_batched_kzg", "shared_neighborhood")
EXPECTED_SHAPES = {
    "cora": (2708, 7),
    "citeseer": (3327, 6),
    "pubmed": (19717, 3),
    "ppi": (56944, 121),
    "ogbn_arxiv": (169343, 40),
}
EXPECTED_RANGE_BITS = {"cora": 12, "citeseer": 12, "pubmed": 12, "ppi": 14, "ogbn_arxiv": 21}
# `edge_count` is the canonical normalized graph edge count used by both the
# quantization forward pass and the formal statement. OGBN-Arxiv's loader has
# 1,166,243 source edges; the canonical graph adds one self-loop for each of
# its 169,343 nodes before either experiment, yielding E=1,335,586.
EXPECTED_EDGES = {"cora": 13264, "citeseer": 12431, "pubmed": 108365, "ppi": 850576, "ogbn_arxiv": 1335586}
RAW_EDGE_COUNTS = {"ogbn_arxiv": 1166243}
EXPECTED_GRAPHS = {dataset: 295 if dataset == "ppi" else 1 for dataset in DATASETS}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

OLD_PROTOCOL_PIN = {
    "selected_path": "runtime/protocol_build/selected.json",
    "selected_sha256": "0af62cf61c1cb2a70cb268e273943bfbe7cfdf71f3e0a2dc9d932298c3406e17",
    "binary_path": "runtime/protocol_build/e026c7ea183ec54d09305e7e29a0d33fb496cd85745aab9aaf349d7a3f4bc909/gatzk_supplementary",
    "binary_sha256": "e026c7ea183ec54d09305e7e29a0d33fb496cd85745aab9aaf349d7a3f4bc909",
    "build_manifest_path": "runtime/protocol_build/e026c7ea183ec54d09305e7e29a0d33fb496cd85745aab9aaf349d7a3f4bc909/build_manifest.json",
    "build_manifest_sha256": "cd42ab25726502e789eca4f59cdb3cc826aa164d2ebb8bad3b25dfafea5b6e83",
    "source_manifest_path": "runtime/protocol_build/e026c7ea183ec54d09305e7e29a0d33fb496cd85745aab9aaf349d7a3f4bc909/source_manifest.json",
    "source_manifest_sha256": "8a6637101965af263325ef578cf317973a125628c9f3570688f4321eede84fe8",
    "protocol_source_tree_sha256": "ab16622ce3640f89dae67e1a92b411ac3e36c8f826cf072eab4c1a04ebf3ef5f",
}
BATCHED_KZG_FIX_PIN = {
    "selected_path": "runtime/protocol_build/selected.batched_kzg_fix.json",
    "selected_sha256": "8813a3421b9db36ed6d72e773cc9d5d708cd0c552a15d12cd57314b6e3e13f64",
    "binary_path": "runtime/protocol_build/4b670f46017d59b7b8f815147e61a5920a229a2edabf744705f857cd0025fc34/gatzk_supplementary",
    "binary_sha256": "4b670f46017d59b7b8f815147e61a5920a229a2edabf744705f857cd0025fc34",
    "build_manifest_path": "runtime/protocol_build/4b670f46017d59b7b8f815147e61a5920a229a2edabf744705f857cd0025fc34/build_manifest.json",
    "build_manifest_sha256": "58e520a0a5f4939127fa34b7d06353a970740ed4381baf4f61dc0ca81b608409",
    "source_manifest_path": "runtime/protocol_build/4b670f46017d59b7b8f815147e61a5920a229a2edabf744705f857cd0025fc34/source_manifest.json",
    "source_manifest_sha256": "db53ec7dbff8d86f63e2d80a1560b646615e72b753b477451fdbcc7b689d657e",
    "protocol_source_tree_sha256": "b248161852ec7b92e90b86d85265e06b2f655656a48987e3584ffcdf2788c8b7",
}
BATCHED_KZG_FIX_AUDIT_PATH = "logs/build/batched_kzg_fix_freeze_audit.json"
BATCHED_KZG_FIX_AUDIT_SHA256 = "535013d8c4b1c5f8e79d2ab868303e675096971cde066f751f93c5dc018425a3"
BATCHED_KZG_FIX_DIFF_PATH = "logs/build/batched_kzg_fix_exp3.diff"
BATCHED_KZG_FIX_DIFF_SHA256 = "a6c5d591fc38391116e1f016101b435b5195863e5b4ef05a4d639b90f717396e"
CORA_SCORE_PRODUCER_ARCHIVE = OLD_PROTOCOL_PIN["binary_path"]


def _approved_protocol_pin(experiment: str, scheme: str, dataset: str) -> dict[str, str]:
    if dataset not in DATASETS:
        raise RuntimeError(f"unknown dataset for protocol pin assignment: {dataset}")
    if experiment == "neighborhood" and scheme == "independent_batched_kzg":
        return BATCHED_KZG_FIX_PIN
    if experiment == "lookup" and scheme in EXP2_SCHEMES or \
            experiment == "neighborhood" and scheme in ("independent_verification", "shared_neighborhood"):
        return OLD_PROTOCOL_PIN
    raise RuntimeError(f"no approved frozen protocol pin for {experiment}/{scheme}/{dataset}")

QUANT_FIELDS = (
    "dataset", "status", "node_count", "raw_edge_count", "normalized_edge_count", "edge_count", "graph_count", "output_dim", "logit_count",
    "edge_count_provenance_path", "edge_count_provenance_sha256", "raw_edge_file_path", "raw_edge_file_sha256",
    "raw_cache_meta_path", "raw_cache_meta_sha256", "secure_config_path", "secure_config_sha256",
    "raw_self_loop_row_count", "added_self_loop_count", "self_loop_rule", "symmetrize_edges", "edge_sort_rule",
    "output_scale", "mae", "rmse", "max_absolute_error", "relative_l2_error", "reference_l2", "error_l2",
    "finite_reference_values", "finite_fixed_values", "finite_pairs", "fp32_logits_sha256",
    "fixed_logits_signed_sha256", "fixed_logits_dequantized_sha256", "checkpoint_manifest_sha256",
    "checkpoint_tensors_sha256", "model_parameters_fp32_sha256", "features_sha256", "edges_sha256",
    "input_preprocess_id", "model_arch_id", "model_param_id", "source_fingerprint", "binary_sha256",
    "context_snapshot_id", "context_snapshot_sha256", "context_manifest_path", "fp32_logits_path", "fixed_logits_signed_path",
    "fixed_logits_dequantized_path", "run_log_path", "run_log_sha256",
)

FORMAL_FIELDS = (
    "experiment", "dataset", "scheme", "status", "node_count", "raw_edge_count", "normalized_edge_count", "edge_count", "graph_count", "width",
    "layer", "head", "formal_head_width", "commit_time_s", "prove_time_s", "verify_time_s",
    "proof_size_bytes", "statement_size_bytes", "proof_sha256", "statement_sha256", "inventory_sha256", "security_budget_sha256",
    "commitment_count", "opening_group_count", "opening_claim_count", "opening_fold_degree_sum", "lookup_argument_count",
    "logical_lookup_positions", "tuple_width", "edge_feature_witnesses_per_edge", "edge_feature_witness_count",
    "edge_score_witnesses_per_edge", "edge_score_witness_count", "source_commitment_count",
    "auxiliary_polynomial_count", "auxiliary_commitment_count", "sum_argument_count",
    "logical_sum_equation_count", "physical_prefix_state_count",
    "logical_accumulation_states", "original_source_polynomials", "derived_aggregate_polynomials",
    "psq_auxiliary_polynomials", "route_auxiliary_polynomials", "mixing_polynomials", "srs_id",
    "srs_manifest_sha256", "srs_preflight_path", "srs_preflight_sha256",
    "srs_max_range_bits",
    "real_input_bundle_sha256", "real_input_metadata_sha256", "real_input_witness_sha256",
    "source_relation_sha256", "source_score_sha256", "pair_input_commitment_sha256",
    "canonical_score_source_semantic_sha256",
    "canonical_score_source_path", "canonical_score_source_sha256",
    "canonical_score_source_receipt_path", "canonical_score_source_receipt_sha256",
    "canonical_score_source_producer_path", "canonical_score_source_producer_sha256",
    "canonical_score_source_producer_recorded_path",
    "checkpoint_bundle_sha256", "source_manifest_sha256",
    "canonical_score_source_log_path", "canonical_score_source_log_sha256",
    "security_target_bits", "field_bound_bits", "total_128bit_assumption_terms", "backend", "device",
    "actual_cuda", "binary_path", "binary_sha256", "source_fingerprint", "orchestrator_source_fingerprint",
    "protocol_build_manifest_path", "protocol_build_manifest_sha256", "protocol_source_manifest_path",
    "protocol_source_manifest_sha256", "protocol_selected_build_path", "protocol_selected_build_sha256",
    "protocol_source_fingerprint", "native_core_source_tree_sha256",
    "native_core_library_path", "native_core_library_sha256", "native_core_provenance_header_path",
    "native_core_provenance_header_sha256", "native_core_source_manifest_path",
    "native_core_source_manifest_sha256", "native_core_embedded_source_tree_hash",
    "native_core_manifest_file_count", "native_core_captured_overlap_count",
    "protocol_build_flags", "compiler_id", "compiler_version",
    "cuda_version", "build_type", "link_flags", "source_hash_before_build", "source_hash_after_build",
    "source_stable", "context_snapshot_id", "context_snapshot_sha256", "context_manifest_path",
    "seed_sha256", "selected_attempt_id", "attempt_count", "failed_attempt_count", "resume_scope",
    "prepare_receipt_path", "prepare_log_path", "prepare_receipt_sha256", "prepared_bundle_path",
    "prepared_metadata_path", "prepared_metadata_sha256",
    "edge_count_provenance_path", "edge_count_provenance_sha256",
    "proof_path", "statement_path", "prove_receipt_path", "verify_receipt_path", "prove_log_path",
    "verify_log_path", "verify_exit_code", "verify_status", "verify_marker",
)

PAIR_FIELDS = (
    "dataset", "experiment", "baseline_scheme", "candidate_scheme", "baseline_commit_time_s",
    "candidate_commit_time_s", "commit_change_pct", "baseline_prove_time_s", "candidate_prove_time_s",
    "prove_speedup", "prove_change_pct", "baseline_verify_time_s", "candidate_verify_time_s",
    "verify_change_pct", "baseline_proof_size_bytes", "candidate_proof_size_bytes", "proof_size_change_pct",
    "resource_name", "baseline_resource_count", "candidate_resource_count", "resource_reduction_pct",
    "baseline_commitment_count", "candidate_commitment_count", "commitment_change_pct",
)


class CollectionError(RuntimeError):
    def __init__(self, errors: Iterable[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


@dataclass
class Collection:
    quant_rows: list[dict[str, Any]]
    exp2_rows: list[dict[str, Any]]
    exp3_rows: list[dict[str, Any]]
    pair_rows: list[dict[str, Any]]
    quant_details: dict[str, dict[str, Any]]
    formal_details: dict[tuple[str, str, str], dict[str, Any]]
    protocol_pin_compatibility: dict[str, Any]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_tree_digest(records: list[dict[str, Any]], algorithm: str) -> str:
    files = sorted(
        ({"path": record["path"], "sha256": record["sha256"]} for record in records),
        key=lambda record: record["path"],
    )
    payload = json.dumps(
        {"algorithm": algorithm, "files": files}, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as error:
        raise RuntimeError(f"cannot parse JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise RuntimeError(f"expected a JSON object in {path}")
    return value


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def _require_sha(value: Any, label: str) -> str:
    if not _is_sha(value):
        raise RuntimeError(f"{label} is missing or is not a lowercase SHA-256 digest")
    return value


def _contained_file(base: Path, value: Any, label: str) -> tuple[Path, str]:
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"{label} path is missing")
    rel = Path(value)
    if rel.is_absolute() or ".." in rel.parts:
        raise RuntimeError(f"{label} path must be a relative path contained in {base}")
    path = base / rel
    if path.is_symlink():
        raise RuntimeError(f"{label} must be a regular non-symlink file")
    try:
        resolved_base = base.resolve(strict=True)
        resolved = path.resolve(strict=True)
    except FileNotFoundError as error:
        raise RuntimeError(f"{label} artifact does not exist: {path}") from error
    if resolved_base not in resolved.parents or not resolved.is_file():
        raise RuntimeError(f"{label} path escapes its result directory or is not a regular file: {path}")
    return resolved, rel.as_posix()


def _assert_close(actual: float, expected: Any, label: str) -> None:
    if isinstance(expected, str) and expected.lower() in {"inf", "+inf", "infinity", "+infinity"}:
        expected_value = math.inf
    elif isinstance(expected, str) and expected.lower() in {"-inf", "-infinity"}:
        expected_value = -math.inf
    else:
        try:
            expected_value = float(expected)
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"{label} is absent or is not numeric") from error
    if math.isinf(actual) or math.isinf(expected_value):
        if actual != expected_value:
            raise RuntimeError(f"{label} disagrees with raw-output recomputation")
    elif not math.isfinite(actual) or not math.isfinite(expected_value) or not math.isclose(
        actual, expected_value, rel_tol=5e-13, abs_tol=5e-15
    ):
        raise RuntimeError(f"{label} disagrees with raw-output recomputation: {expected_value} != {actual}")


def _parse_csv_one(path: Path) -> tuple[dict[str, str], list[str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fields = reader.fieldnames or []
    if len(rows) != 1:
        raise RuntimeError(f"expected exactly one CSV row in {path}, found {len(rows)}")
    return rows[0], fields


def _raw_metric_recompute(reference_path: Path, fixed_raw_path: Path, fixed_dequantized_path: Path,
                          count: int, output_scale: int) -> dict[str, float]:
    if sys.byteorder != "little":
        raise RuntimeError("quantization raw outputs require a little-endian host for independent recomputation")
    if array.array("f").itemsize != 4 or array.array("q").itemsize != 8 or array.array("d").itemsize != 8:
        raise RuntimeError("host array types do not match the recorded float32/int64 raw output formats")

    abs_error_sums: list[float] = []
    squared_error_sums: list[float] = []
    squared_reference_sums: list[float] = []
    maximum = 0.0
    remaining = count
    chunk_values = 65536
    with reference_path.open("rb") as reference, fixed_raw_path.open("rb") as fixed, fixed_dequantized_path.open("rb") as dequantized:
        while remaining:
            take = min(remaining, chunk_values)
            reference_bytes = reference.read(take * 4)
            fixed_bytes = fixed.read(take * 8)
            dequantized_bytes = dequantized.read(take * 8)
            if len(reference_bytes) != take * 4 or len(fixed_bytes) != take * 8 or len(dequantized_bytes) != take * 8:
                raise RuntimeError("truncated raw quantization output while recomputing metrics")
            refs = array.array("f")
            refs.frombytes(reference_bytes)
            fixed_values = array.array("q")
            fixed_values.frombytes(fixed_bytes)
            fixed_float_values = array.array("d")
            fixed_float_values.frombytes(dequantized_bytes)
            chunk_abs: list[float] = []
            chunk_sq: list[float] = []
            chunk_ref_sq: list[float] = []
            for ref, fixed_value, fixed_float in zip(refs, fixed_values, fixed_float_values, strict=True):
                if not math.isfinite(ref) or not math.isfinite(fixed_float):
                    raise RuntimeError("raw FP32 or fixed-point output contains a non-finite value")
                expected_fixed = float(fixed_value) / output_scale
                if fixed_float != expected_fixed:
                    raise RuntimeError("dequantized raw logits do not match signed fixed logits divided by S_out")
                error = float(ref) - fixed_float
                absolute = abs(error)
                maximum = max(maximum, absolute)
                chunk_abs.append(absolute)
                chunk_sq.append(error * error)
                chunk_ref_sq.append(float(ref) * float(ref))
            abs_error_sums.append(math.fsum(chunk_abs))
            squared_error_sums.append(math.fsum(chunk_sq))
            squared_reference_sums.append(math.fsum(chunk_ref_sq))
            remaining -= take
    if remaining != 0:
        raise RuntimeError("raw quantization outputs do not cover the complete logit shape")
    sum_abs = math.fsum(abs_error_sums)
    error_l2 = math.sqrt(math.fsum(squared_error_sums))
    reference_l2 = math.sqrt(math.fsum(squared_reference_sums))
    if reference_l2 == 0.0:
        relative = 0.0 if error_l2 == 0.0 else math.inf
    else:
        relative = error_l2 / reference_l2
    return {
        "mae": sum_abs / count,
        "rmse": math.sqrt(math.fsum(squared_error_sums) / count),
        "max_absolute_error": maximum,
        "relative_l2_error": relative,
        "reference_l2": reference_l2,
        "error_l2": error_l2,
    }


def _validate_graph_ptrs(manifest: dict[str, Any], dataset: str) -> None:
    graphs = EXPECTED_GRAPHS[dataset]
    node_ptr = manifest.get("graph_node_ptr")
    edge_ptr = manifest.get("graph_edge_ptr")
    if not isinstance(node_ptr, list) or not isinstance(edge_ptr, list) or len(node_ptr) != graphs + 1 or len(edge_ptr) != graphs + 1:
        raise RuntimeError(f"{dataset}: graph pointer arrays do not cover exactly {graphs} graph(s)")
    rows = int(manifest.get("rows", 0))
    edges = int(manifest.get("edge_count", 0))
    for name, pointers, end in (("node", node_ptr, rows), ("edge", edge_ptr, edges)):
        if any(not isinstance(value, int) for value in pointers) or pointers[0] != 0 or pointers[-1] != end:
            raise RuntimeError(f"{dataset}: invalid {name} graph boundary vector")
        if any(right <= left for left, right in zip(pointers, pointers[1:])):
            raise RuntimeError(f"{dataset}: {name} graph boundaries must be strictly increasing")


def _validate_row_match(row: dict[str, str], manifest: dict[str, Any], metrics: dict[str, float], dataset: str) -> None:
    if row.get("dataset") != dataset or row.get("status") != "SUCCESS":
        raise RuntimeError(f"{dataset}: per-dataset quantization CSV row has invalid identity/status")
    exact = {
        "node_count": manifest.get("rows"), "edge_count": manifest.get("edge_count"),
        "graph_count": manifest.get("graph_count"), "output_dim": manifest.get("output_dim"),
        "logit_count": manifest.get("logit_count"), "output_scale": manifest.get("output_scale"),
        "finite_reference_values": manifest.get("finite_reference_values"),
        "finite_fixed_values": manifest.get("finite_fixed_values"), "finite_pairs": manifest.get("finite_pairs"),
        "fp32_logits_sha256": manifest["raw_outputs"]["fp32_logits"]["sha256"],
        "fixed_logits_sha256": manifest["raw_outputs"]["fixed_logits_dequantized"]["sha256"],
        "checkpoint_manifest_sha256": manifest.get("checkpoint_manifest_sha256"),
        "checkpoint_tensors_sha256": manifest.get("checkpoint_tensors_sha256"),
        "model_parameters_fp32_sha256": manifest.get("model_parameters_fp32_sha256"),
        "features_sha256": manifest.get("canonical_fp32_features_sha256"),
        "edges_sha256": manifest.get("canonical_edges_sha256"),
    }
    for key, expected in exact.items():
        if str(row.get(key, "")) != str(expected):
            raise RuntimeError(f"{dataset}: stored quantization CSV field {key} does not match its manifest")
    for key, value in metrics.items():
        _assert_close(value, row.get(key), f"{dataset} stored CSV {key}")


def _validate_edge_count_provenance(dataset: str, manifest: dict[str, Any], results_root: Path,
                                   manifest_path: Path, context_manifest_path: Path,
                                   context_snapshot_id: str) -> dict[str, Any]:
    empty = {
        "raw_edge_count": "", "normalized_edge_count": manifest.get("edge_count"),
        "edge_count_provenance_path": "", "edge_count_provenance_sha256": "",
        "raw_edge_file_path": "", "raw_edge_file_sha256": "",
        "raw_cache_meta_path": "", "raw_cache_meta_sha256": "",
        "secure_config_path": "", "secure_config_sha256": "",
        "raw_self_loop_row_count": "", "added_self_loop_count": "",
        "self_loop_rule": "", "symmetrize_edges": "", "edge_sort_rule": "",
    }
    if dataset != "ogbn_arxiv":
        return empty

    count_path, count_relative = _contained_file(
        results_root, (Path("quantization") / dataset / "count_provenance.json").as_posix(),
        f"{dataset} edge-count provenance"
    )
    count_doc = _read_json(count_path)
    if count_doc.get("schema") != "zkgat.supplementary.edge_count_provenance.v1" or \
            count_doc.get("dataset") != dataset:
        raise RuntimeError("OGBN edge-count provenance schema or dataset identity is invalid")

    supplement_root = results_root.parent.resolve(strict=True)
    project_root = supplement_root.parents[1].resolve(strict=True)
    expected_raw_path = (project_root / "data/cache/ogbn_arxiv/edges.txt").resolve(strict=True)
    expected_meta_path = (project_root / "data/cache/ogbn_arxiv/meta.cfg").resolve(strict=True)
    expected_config_path = (project_root / "configs/ogbn_arxiv_secure.cfg").resolve(strict=True)

    def verify_source_file(field: str, digest_field: str, expected_path: Path) -> tuple[Path, str]:
        value = count_doc.get(field)
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise RuntimeError(f"OGBN {field} must be an absolute source path")
        path = Path(value)
        if path.is_symlink():
            raise RuntimeError(f"OGBN {field} must not be a symlink")
        try:
            resolved = path.resolve(strict=True)
        except FileNotFoundError as error:
            raise RuntimeError(f"OGBN source file is missing: {path}") from error
        if resolved != expected_path or not resolved.is_file():
            raise RuntimeError(f"OGBN {field} does not identify the expected read-only source file")
        recorded = _require_sha(count_doc.get(digest_field), f"OGBN {digest_field}")
        actual = sha256_file(resolved)
        if actual != recorded:
            raise RuntimeError(f"OGBN {field} SHA-256 differs from edge-count provenance")
        return resolved, actual

    raw_path, raw_sha = verify_source_file("raw_edge_file", "raw_edge_file_sha256", expected_raw_path)
    meta_path, meta_sha = verify_source_file("raw_cache_meta_path", "raw_cache_meta_sha256", expected_meta_path)
    config_path, config_sha = verify_source_file("secure_config_path", "secure_config_sha256", expected_config_path)

    native_manifest_value = count_doc.get("quantization_run_manifest_path")
    if not isinstance(native_manifest_value, str) or not Path(native_manifest_value).is_absolute() or \
            Path(native_manifest_value).resolve(strict=True) != manifest_path.resolve(strict=True):
        raise RuntimeError("OGBN edge-count provenance does not point to the accepted quantization run manifest")
    if count_doc.get("quantization_run_manifest_sha256") != sha256_file(manifest_path):
        raise RuntimeError("OGBN edge-count provenance does not bind the accepted quantization manifest")

    expected_raw = RAW_EDGE_COUNTS[dataset]
    expected_normalized = EXPECTED_EDGES[dataset]
    rows = int(manifest["rows"])
    if count_doc.get("raw_edge_count") != expected_raw or count_doc.get("raw_edge_row_count") != expected_raw:
        raise RuntimeError("OGBN raw edge-count provenance does not match the canonical source row count")
    if count_doc.get("normalized_edge_count") != expected_normalized or \
            manifest.get("edge_count") != expected_normalized:
        raise RuntimeError("OGBN normalized edge count does not match the canonical full graph")
    if count_doc.get("raw_self_loop_row_count") != 0 or \
            count_doc.get("added_self_loop_count") != expected_normalized - expected_raw or \
            expected_normalized - expected_raw != rows:
        raise RuntimeError("OGBN edge-count provenance does not account for exactly one added self-loop per node")
    if count_doc.get("self_loop_rule") != "per_node" or count_doc.get("symmetrize_edges") != "false" or \
            count_doc.get("edge_sort_rule") != "edge_gid_then_dst_stable":
        raise RuntimeError("OGBN edge-count provenance does not match the configured canonical normalization")
    if (count_doc.get("rows"), count_doc.get("graph_count"), count_doc.get("context_snapshot_id")) != \
            (rows, EXPECTED_GRAPHS[dataset], context_snapshot_id):
        raise RuntimeError("OGBN edge-count provenance does not bind the complete quantization context")
    normalized_edges_sha = _require_sha(count_doc.get("normalized_edges_sha256"), "OGBN normalized edge digest")
    if normalized_edges_sha != _require_sha(manifest.get("canonical_edges_sha256"), "OGBN quantization edge digest"):
        raise RuntimeError("OGBN edge-count provenance does not bind the normalized edges used by the forward run")

    context_config_path = context_manifest_path.parent / "configs/ogbn_arxiv_secure.cfg"
    if context_config_path.is_symlink() or not context_config_path.is_file() or \
            sha256_file(context_config_path) != config_sha:
        raise RuntimeError("OGBN secure configuration differs from the immutable execution-context snapshot")
    context_doc = _read_json(context_manifest_path)
    context_configs = context_doc.get("copied_source_inventory", {}).get("configs", [])
    config_record = next((item for item in context_configs
                          if isinstance(item, dict) and item.get("path") == "ogbn_arxiv_secure.cfg"), None)
    if not isinstance(config_record, dict) or config_record.get("sha256") != config_sha:
        raise RuntimeError("OGBN secure configuration is absent from or differs from the frozen context inventory")
    config_entries: dict[str, str] = {}
    for line in config_path.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip()
        if cleaned and not cleaned.startswith("#") and "=" in cleaned:
            key, value = cleaned.split("=", 1)
            config_entries[key.strip()] = value.strip()
    if config_entries.get("self_loop_rule") != "per_node" or \
            config_entries.get("symmetrize_edges") != "false" or \
            config_entries.get("edge_sort_rule") != "edge_gid_then_dst_stable":
        raise RuntimeError("OGBN secure configuration no longer specifies the bound canonical edge normalization")

    counted_rows = 0
    raw_self_loop_rows = 0
    with raw_path.open("rb") as stream:
        for line_number, line in enumerate(stream, start=1):
            columns = line.split()
            if not columns:
                continue
            if len(columns) < 2:
                raise RuntimeError(f"OGBN raw edge file has a malformed row at line {line_number}")
            try:
                source = int(columns[0])
                target = int(columns[1])
            except ValueError as error:
                raise RuntimeError(f"OGBN raw edge file has a noninteger endpoint at line {line_number}") from error
            if not (0 <= source < rows and 0 <= target < rows):
                raise RuntimeError(f"OGBN raw edge endpoint is outside the complete node range at line {line_number}")
            counted_rows += 1
            raw_self_loop_rows += int(source == target)
    if counted_rows != expected_raw or raw_self_loop_rows != 0:
        raise RuntimeError("independent OGBN raw edge scan disagrees with the edge-count provenance")

    return {
        "raw_edge_count": expected_raw,
        "normalized_edge_count": expected_normalized,
        "edge_count_provenance_path": count_relative,
        "edge_count_provenance_sha256": sha256_file(count_path),
        "raw_edge_file_path": raw_path.as_posix(), "raw_edge_file_sha256": raw_sha,
        "raw_cache_meta_path": meta_path.as_posix(), "raw_cache_meta_sha256": meta_sha,
        "secure_config_path": config_path.as_posix(), "secure_config_sha256": config_sha,
        "raw_self_loop_row_count": raw_self_loop_rows,
        "added_self_loop_count": expected_normalized - expected_raw,
        "self_loop_rule": "per_node", "symmetrize_edges": "false",
        "edge_sort_rule": "edge_gid_then_dst_stable",
    }


def _collect_quant_dataset(dataset: str, results_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    output_dir = results_root / "quantization" / dataset
    manifest_path = output_dir / "run_manifest.json"
    state_path = output_dir / "runner_state.json"
    source_row_path = output_dir / "quantization_error_row.csv"
    if not manifest_path.is_file() or not state_path.is_file() or not source_row_path.is_file():
        raise RuntimeError(f"{dataset}: manifest, runner state, and per-dataset CSV row are all required")
    manifest = _read_json(manifest_path)
    state = _read_json(state_path)
    if manifest.get("schema") != "zkgat.supplementary.quantization.v1" or manifest.get("status") != "SUCCESS":
        raise RuntimeError(f"{dataset}: quantization run manifest is not a successful supported run")
    if state.get("status") != "SUCCEEDED" or state.get("run_manifest_sha256") != sha256_file(manifest_path):
        raise RuntimeError(f"{dataset}: quantization runner state does not bind the successful manifest")
    if manifest.get("dataset") != dataset or manifest.get("graph_count") != EXPECTED_GRAPHS[dataset]:
        raise RuntimeError(f"{dataset}: dataset identity or complete graph count is incorrect")
    expected_nodes, expected_width = EXPECTED_SHAPES[dataset]
    if manifest.get("rows") != expected_nodes or manifest.get("output_dim") != expected_width:
        raise RuntimeError(f"{dataset}: output shape is not the expected full dataset shape")
    if manifest.get("edge_count") != EXPECTED_EDGES[dataset]:
        raise RuntimeError(f"{dataset}: edge count does not match the complete canonical graph")
    _validate_graph_ptrs(manifest, dataset)

    context = manifest.get("context_provenance")
    execution = manifest.get("execution_provenance")
    if not isinstance(context, dict) or not isinstance(execution, dict):
        raise RuntimeError(f"{dataset}: frozen context and execution provenance are required")
    if context.get("auto_prepare_dataset") is not False or not context.get("resource_write_policy"):
        raise RuntimeError(f"{dataset}: context does not certify read-only dataset/model inputs")
    if execution.get("binary_sha256") is None or execution.get("experiment_source_fingerprint") is None:
        raise RuntimeError(f"{dataset}: quantization run lacks binary/source provenance")
    if execution.get("exit_code") != 0:
        raise RuntimeError(f"{dataset}: quantization execution did not exit successfully")
    binary_sha = _require_sha(execution.get("binary_sha256"), f"{dataset} quantization binary")
    source_fingerprint = _require_sha(execution.get("experiment_source_fingerprint"), f"{dataset} quantization source")
    context_sha = _require_sha(context.get("context_manifest_sha256"), f"{dataset} frozen context")
    context_manifest = Path(str(context.get("context_manifest_path", "")))
    if not context_manifest.is_absolute():
        context_manifest = results_root.parent / context_manifest
    if context_manifest.is_symlink():
        raise RuntimeError(f"{dataset}: frozen context manifest must not be a symlink")
    try:
        context_manifest = context_manifest.resolve(strict=True)
        context_relative = context_manifest.relative_to(results_root.parent.resolve(strict=True)).as_posix()
    except (FileNotFoundError, ValueError) as error:
        raise RuntimeError(f"{dataset}: frozen context manifest is missing or outside the supplementary root") from error
    if not context_manifest.is_file() or sha256_file(context_manifest) != context_sha:
        raise RuntimeError(f"{dataset}: frozen context snapshot manifest is missing or changed")
    if context.get("snapshot_id") != context_manifest.parent.name:
        raise RuntimeError(f"{dataset}: frozen context id does not match its snapshot directory")
    edge_provenance = _validate_edge_count_provenance(
        dataset, manifest, results_root, manifest_path, context_manifest, str(context["snapshot_id"])
    )
    log_path = results_root.parent / "logs" / "quantization" / f"{dataset}.log"
    if not log_path.is_file():
        raise RuntimeError(f"{dataset}: formal quantization log is missing")
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    if f"QUANTIZATION_RESULT_OK dataset={dataset}" not in log_text or "EXIT_CODE 0" not in log_text:
        raise RuntimeError(f"{dataset}: quantization log does not record a successful complete forward run")

    raw = manifest.get("raw_outputs")
    expected_raw_names = {"fp32_logits", "fixed_logits_signed", "fixed_logits_dequantized"}
    if not isinstance(raw, dict) or set(raw) != expected_raw_names:
        raise RuntimeError(f"{dataset}: manifest does not enumerate all three full raw logit arrays")
    count = expected_nodes * expected_width
    bytes_per_type = {"float32": 4, "int64": 8, "float64": 8}
    raw_paths: dict[str, tuple[Path, str]] = {}
    expected_specs = {
        "fp32_logits": ("float32", "fp32_logits.f32le"),
        "fixed_logits_signed": ("int64", "fixed_logits_signed_i64le.bin"),
        "fixed_logits_dequantized": ("float64", "fixed_logits_dequantized_f64le.bin"),
    }
    for name, (dtype, expected_name) in expected_specs.items():
        item = raw[name]
        if not isinstance(item, dict) or item.get("dtype") != dtype or item.get("shape") != [expected_nodes, expected_width]:
            raise RuntimeError(f"{dataset}: raw output {name} has an unexpected dtype or shape")
        if item.get("path") != expected_name:
            raise RuntimeError(f"{dataset}: raw output {name} path is unexpected")
        path, rel = _contained_file(output_dir, item.get("path"), f"{dataset} {name}")
        digest = _require_sha(item.get("sha256"), f"{dataset} {name} SHA-256")
        if sha256_file(path) != digest:
            raise RuntimeError(f"{dataset}: raw output hash mismatch for {name}")
        if path.stat().st_size != count * bytes_per_type[dtype]:
            raise RuntimeError(f"{dataset}: raw output {name} byte size does not cover all logits")
        raw_paths[name] = (path, rel)

    if manifest.get("logit_count") != count or manifest.get("finite_reference_values") != count or \
            manifest.get("finite_fixed_values") != count or manifest.get("finite_pairs") != count:
        raise RuntimeError(f"{dataset}: finite-pair count does not cover every output logit")
    output_scale = manifest.get("output_scale")
    if not isinstance(output_scale, int) or output_scale != 16:
        raise RuntimeError(f"{dataset}: output scale must match the canonical S_out=16")
    metrics = _raw_metric_recompute(raw_paths["fp32_logits"][0], raw_paths["fixed_logits_signed"][0],
                                    raw_paths["fixed_logits_dequantized"][0], count, output_scale)
    for key, value in metrics.items():
        _assert_close(value, manifest.get(key), f"{dataset} manifest {key}")

    source_row, source_fields = _parse_csv_one(source_row_path)
    if not source_fields or not set(("dataset", "status", "mae", "rmse", "relative_l2_error")).issubset(source_fields):
        raise RuntimeError(f"{dataset}: source CSV row schema is incomplete")
    _validate_row_match(source_row, manifest, metrics, dataset)
    output_hashes = {name: item["sha256"] for name, item in raw.items()}
    if state.get("output_hashes") != output_hashes:
        raise RuntimeError(f"{dataset}: runner state does not bind the current raw outputs")
    if state.get("result_csv_sha256") != sha256_file(source_row_path) or \
            manifest.get("result_csv_sha256") != sha256_file(source_row_path):
        raise RuntimeError(f"{dataset}: per-dataset CSV is not bound by the success manifest/state")

    checkpoint_manifest_sha = _require_sha(manifest.get("checkpoint_manifest_sha256"), f"{dataset} checkpoint manifest")
    checkpoint_tensors_sha = _require_sha(manifest.get("checkpoint_tensors_sha256"), f"{dataset} checkpoint tensors")
    model_sha = _require_sha(manifest.get("model_parameters_fp32_sha256"), f"{dataset} FP32 model")
    features_sha = _require_sha(manifest.get("canonical_fp32_features_sha256"), f"{dataset} features")
    edges_sha = _require_sha(manifest.get("canonical_edges_sha256"), f"{dataset} edges")
    row = {
        "dataset": dataset, "status": "SUCCESS", "node_count": expected_nodes,
        **edge_provenance, "edge_count": manifest["edge_count"],
        "graph_count": EXPECTED_GRAPHS[dataset],
        "output_dim": expected_width, "logit_count": count, "output_scale": output_scale,
        **metrics,
        "finite_reference_values": count, "finite_fixed_values": count, "finite_pairs": count,
        "fp32_logits_sha256": raw["fp32_logits"]["sha256"],
        "fixed_logits_signed_sha256": raw["fixed_logits_signed"]["sha256"],
        "fixed_logits_dequantized_sha256": raw["fixed_logits_dequantized"]["sha256"],
        "checkpoint_manifest_sha256": checkpoint_manifest_sha, "checkpoint_tensors_sha256": checkpoint_tensors_sha,
        "model_parameters_fp32_sha256": model_sha, "features_sha256": features_sha, "edges_sha256": edges_sha,
        "input_preprocess_id": manifest.get("input_preprocess_id"), "model_arch_id": manifest.get("model_arch_id"),
        "model_param_id": manifest.get("model_param_id"),
        "source_fingerprint": source_fingerprint,
        "binary_sha256": binary_sha,
        "context_snapshot_id": context["snapshot_id"],
        "context_snapshot_sha256": context_sha,
        "context_manifest_path": context_relative,
        "fp32_logits_path": (Path("quantization") / dataset / raw_paths["fp32_logits"][1]).as_posix(),
        "fixed_logits_signed_path": (Path("quantization") / dataset / raw_paths["fixed_logits_signed"][1]).as_posix(),
        "fixed_logits_dequantized_path": (Path("quantization") / dataset / raw_paths["fixed_logits_dequantized"][1]).as_posix(),
        "run_log_path": (Path("..") / "logs" / "quantization" / f"{dataset}.log").as_posix(),
        "run_log_sha256": sha256_file(log_path),
    }
    if not row["input_preprocess_id"] or not row["model_arch_id"] or not row["model_param_id"]:
        raise RuntimeError(f"{dataset}: manifest omits architecture, parameter, or preprocessing identity")
    detail = {
        "manifest": manifest, "manifest_path": (Path("quantization") / dataset / "run_manifest.json").as_posix(),
        "row_path": (Path("quantization") / dataset / "quantization_error_row.csv").as_posix(),
        "state_path": (Path("quantization") / dataset / "runner_state.json").as_posix(),
        "context_manifest_path": row["context_manifest_path"],
        "raw_outputs": {name: (Path("quantization") / dataset / rel).as_posix() for name, (_, rel) in raw_paths.items()},
        "metrics_recomputed_from_raw": True,
    }
    return row, detail


def collect_quantization(results_root: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    details: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for dataset in DATASETS:
        try:
            row, detail = _collect_quant_dataset(dataset, results_root)
            rows.append(row)
            details[dataset] = detail
        except Exception as error:
            errors.append(f"quantization/{dataset}: {error}")
    return rows, details, errors


def validate_quantization_subset(results_root: Path, datasets: tuple[str, ...] = ("cora", "citeseer", "pubmed", "ppi")) -> list[dict[str, Any]]:
    """Independently validate an explicitly completed quantization subset.

    This diagnostic mode never writes the five-dataset result CSV or claims the
    full experiment complete. It exists so already completed full-forward runs
    can be audited while later datasets are still running.
    """
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for dataset in datasets:
        try:
            row, _detail = _collect_quant_dataset(dataset, results_root)
            rows.append(row)
        except Exception as error:
            errors.append(f"quantization/{dataset}: {error}")
    if errors:
        raise CollectionError(errors)
    return rows


def publish_quantization_csv(results_root: Path) -> str:
    """Publish only the independently validated, complete five-dataset table.

    This path allows the forward-only experiment to be delivered while formal
    proofs are running. It does not write any proof table or final report.
    """
    rows, _details, errors = collect_quantization(results_root)
    if len(rows) != len(DATASETS):
        errors.append(f"quantization: expected five complete datasets, found {len(rows)}")
    if errors:
        raise CollectionError(errors)
    path = results_root / "quantization_error.csv"
    _write_csv(path, rows, QUANT_FIELDS)
    return sha256_file(path)


def _manifest_artifact(cell_root: Path, manifest: dict[str, Any], role: str, path_key: str,
                       hash_keys: tuple[str, ...]) -> tuple[Path, str, str]:
    artifacts = manifest.get("artifacts", {})
    item = artifacts.get(role, {}) if isinstance(artifacts, dict) else {}
    rel_value = manifest.get(path_key)
    if rel_value is None and isinstance(item, dict):
        rel_value = item.get("path")
    path, relative = _contained_file(cell_root, rel_value, role)
    recorded = next((manifest[key] for key in hash_keys if key in manifest), None)
    if recorded is None and isinstance(item, dict):
        recorded = item.get("sha256")
    expected_digest = _require_sha(recorded, f"{role} recorded SHA-256")
    actual_digest = sha256_file(path)
    if expected_digest != actual_digest:
        raise RuntimeError(f"{role} SHA-256 does not match cell manifest")
    return path, relative, actual_digest


def _manifest_log(cell_root: Path, logs_root: Path, manifest: dict[str, Any], role: str,
                  path_key: str, hash_key: str) -> tuple[Path, str, str]:
    artifacts = manifest.get("artifacts", {})
    item = artifacts.get(role, {}) if isinstance(artifacts, dict) else {}
    value = manifest.get(path_key)
    if value is None and isinstance(item, dict):
        value = item.get("path")
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"{role} path is missing")
    rel = Path(value)
    if rel.is_absolute():
        raise RuntimeError(f"{role} path must be relative and remain under the supplementary logs directory")
    candidates = []
    if rel.parts and rel.parts[0] == "logs":
        candidates.append(logs_root.parent / rel)
    candidates.extend((cell_root / rel, logs_root / rel))
    chosen: Path | None = None
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
            base = logs_root.resolve(strict=True)
        except FileNotFoundError:
            continue
        if base in resolved.parents and resolved.is_file():
            chosen = resolved
            break
    if chosen is None:
        raise RuntimeError(f"{role} log is missing or escapes {logs_root}")
    recorded = manifest.get(hash_key)
    if recorded is None and isinstance(item, dict):
        recorded = item.get("sha256")
    expected = _require_sha(recorded, f"{role} log recorded SHA-256")
    actual = sha256_file(chosen)
    if expected != actual:
        raise RuntimeError(f"{role} log SHA-256 does not match cell manifest")
    relative = chosen.relative_to(logs_root.parent.resolve()).as_posix()
    return chosen, relative, actual


def _supplementary_file(supplement_root: Path, value: Any, label: str) -> tuple[Path, str]:
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"{label} path is missing")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError(f"{label} path must be relative to the supplementary experiment root")
    candidate = supplement_root / relative
    if candidate.is_symlink():
        raise RuntimeError(f"{label} path must not be a symlink")
    try:
        resolved_root = supplement_root.resolve(strict=True)
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as error:
        raise RuntimeError(f"{label} artifact is missing: {candidate}") from error
    if resolved_root not in resolved.parents or not resolved.is_file():
        raise RuntimeError(f"{label} is not a regular file below the supplementary root")
    return resolved, relative.as_posix()


def _load_protocol_build_provenance(supplement_root: Path, cell_manifest: dict[str, Any]) -> dict[str, Any]:
    build_manifest_path, build_manifest_relative = _supplementary_file(
        supplement_root, cell_manifest.get("protocol_build_manifest_path"), "protocol build manifest"
    )
    build_manifest_sha = _require_sha(
        cell_manifest.get("protocol_build_manifest_sha256"), "protocol build manifest digest"
    )
    if sha256_file(build_manifest_path) != build_manifest_sha:
        raise RuntimeError("protocol build manifest hash differs from the cell manifest")
    build = _read_json(build_manifest_path)
    if build.get("schema") != "zkgat_supplementary_protocol_build_v1":
        raise RuntimeError("protocol build manifest schema is unsupported")
    if build.get("build_manifest_path") != build_manifest_relative:
        raise RuntimeError("protocol build manifest does not identify its own pinned path")
    binary_path, binary_relative = _supplementary_file(supplement_root, build.get("binary_path"), "pinned protocol binary")
    binary_sha = _require_sha(build.get("binary_sha256"), "pinned protocol binary digest")
    if sha256_file(binary_path) != binary_sha or cell_manifest.get("binary_sha256") != binary_sha:
        raise RuntimeError("cell binary does not match the exact pinned binary in the protocol build manifest")
    cell_binary_path = cell_manifest.get("binary_path")
    if not isinstance(cell_binary_path, str) or Path(cell_binary_path).as_posix() != binary_relative:
        raise RuntimeError("cell binary path does not match the pinned path in the protocol build manifest")
    if cell_manifest.get("protocol_binary_path") != binary_relative:
        raise RuntimeError("cell protocol_binary_path does not match the pinned binary path")

    source_manifest_path, source_manifest_relative = _supplementary_file(
        supplement_root, build.get("source_manifest_path"), "protocol source manifest"
    )
    source_manifest_sha = _require_sha(build.get("source_manifest_sha256"), "protocol source manifest digest")
    if sha256_file(source_manifest_path) != source_manifest_sha:
        raise RuntimeError("protocol source manifest hash differs from the frozen build manifest")
    source_manifest = _read_json(source_manifest_path)
    if source_manifest.get("schema") != "zkgat_supplementary_source_manifest_v1" or \
            source_manifest.get("algorithm") != "sha256:canonical-json(sorted-path-sha256-records)" or \
            source_manifest.get("compiled_input_tree_algorithm") != "sha256:canonical-json(sorted-path-sha256-records)" or \
            source_manifest.get("protocol_tree_algorithm") != \
            "sha256:canonical-json(sorted-path-sha256-records where scope=protocol_adapter)":
        raise RuntimeError("protocol source manifest schema or documented canonical tree-hash algorithm is unsupported")
    source_files = source_manifest.get("files")
    if not isinstance(source_files, list) or source_manifest.get("file_count") != len(source_files) or not source_files:
        raise RuntimeError("protocol source manifest does not enumerate its complete compiler-input inventory")
    canonical_files: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for item in source_files:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str) or not item["path"]:
            raise RuntimeError("protocol source manifest contains an invalid compiler-input record")
        if not isinstance(item.get("role"), str) or not item["role"] or \
                not isinstance(item.get("size_bytes"), int) or item["size_bytes"] < 0 or \
                not isinstance(item.get("copy_path"), str) or not item["copy_path"] or \
                not isinstance(item.get("scope"), str) or not item["scope"]:
            raise RuntimeError("protocol source manifest omits an input role, scope, size, or frozen copy path")
        if item["path"] in seen_paths:
            raise RuntimeError("protocol source manifest contains duplicate source paths")
        seen_paths.add(item["path"])
        file_sha = _require_sha(item.get("sha256"), "protocol source file")
        copied_input, _ = _supplementary_file(supplement_root, item["copy_path"], "frozen compiler input")
        if copied_input.stat().st_size != item["size_bytes"] or sha256_file(copied_input) != file_sha:
            raise RuntimeError(f"frozen compiler input bytes differ from the source manifest: {item['path']}")
        canonical_files.append({"path": item["path"], "sha256": file_sha, "scope": item["scope"]})
    protocol_inputs = [item for item in canonical_files if item["scope"] == "protocol_adapter"]
    if source_manifest.get("protocol_source_file_count") != len(protocol_inputs):
        raise RuntimeError("protocol source manifest protocol-input count does not match its declared adapter scope")
    computed_compiled_input_tree_sha = _canonical_tree_digest(
        canonical_files, "zkgat_supplementary_compiled_input_tree_v1"
    )
    computed_protocol_tree_sha = _canonical_tree_digest(
        protocol_inputs, "zkgat_supplementary_protocol_tree_v1"
    )

    for key in ("protocol_source_tree_sha256", "native_core_source_tree_sha256", "native_core_library_sha256"):
        _require_sha(build.get(key), f"protocol build {key}")
    if build.get("source_stable") is not True:
        raise RuntimeError("protocol sources changed during the frozen binary build")
    source_before = _require_sha(build.get("source_hash_before_build"), "protocol source hash before build")
    source_after = _require_sha(build.get("source_hash_after_build"), "protocol source hash after build")
    if source_before != source_after or source_after != computed_compiled_input_tree_sha:
        raise RuntimeError("frozen compiled-input source hashes are not stable or do not match the complete input inventory")
    if computed_protocol_tree_sha != build["protocol_source_tree_sha256"]:
        raise RuntimeError("recomputed protocol source manifest tree hash differs from the frozen build manifest")
    if source_manifest.get("compiled_input_tree_sha256") != computed_compiled_input_tree_sha or \
            source_manifest.get("protocol_source_tree_sha256") != computed_protocol_tree_sha:
        raise RuntimeError("recomputed compiled-input or protocol-adapter hash differs from its source manifest")
    if build.get("source_hash_algorithm") != "sha256:canonical-json(sorted-path-sha256-records)":
        raise RuntimeError("protocol build manifest source-hash algorithm is unsupported")
    if build.get("binary_path") != cell_binary_path or build.get("binary_sha256") != cell_manifest.get("binary_sha256"):
        raise RuntimeError("cell binary identity differs from the frozen protocol build manifest")
    for key, expected in (
        ("protocol_source_manifest_path", source_manifest_relative),
        ("protocol_source_manifest_sha256", source_manifest_sha),
        ("protocol_source_tree_sha256", build["protocol_source_tree_sha256"]),
        ("native_core_source_tree_sha256", build["native_core_source_tree_sha256"]),
    ):
        if cell_manifest.get(key) != expected:
            raise RuntimeError(f"cell manifest {key} does not match the frozen protocol build")
    selected_path = cell_manifest.get("protocol_selected_build_path")
    selected_sha = _require_sha(cell_manifest.get("protocol_selected_build_sha256"), "selected build pointer digest")
    expected_pin = _approved_protocol_pin(
        str(cell_manifest.get("experiment")), str(cell_manifest.get("scheme")), str(cell_manifest.get("dataset"))
    )
    if selected_path != expected_pin["selected_path"] or selected_sha != expected_pin["selected_sha256"]:
        raise RuntimeError("cell does not use the explicitly approved selected-build pointer for its experiment/scheme")
    for field, expected in (
        ("binary_path", expected_pin["binary_path"]),
        ("binary_sha256", expected_pin["binary_sha256"]),
        ("build_manifest_path", expected_pin["build_manifest_path"]),
        ("build_manifest_sha256", expected_pin["build_manifest_sha256"]),
        ("source_manifest_path", expected_pin["source_manifest_path"]),
        ("source_manifest_sha256", expected_pin["source_manifest_sha256"]),
        ("protocol_source_tree_sha256", expected_pin["protocol_source_tree_sha256"]),
    ):
        actual = {
            "binary_path": binary_relative,
            "binary_sha256": binary_sha,
            "build_manifest_path": build_manifest_relative,
            "build_manifest_sha256": build_manifest_sha,
            "source_manifest_path": source_manifest_relative,
            "source_manifest_sha256": source_manifest_sha,
            "protocol_source_tree_sha256": computed_protocol_tree_sha,
        }[field]
        if actual != expected:
            raise RuntimeError(f"cell pinned {field} is outside the approved old/fixed build pair")
    selected_file, selected_relative = _supplementary_file(supplement_root, selected_path, "selected-build pointer")
    if sha256_file(selected_file) != selected_sha:
        raise RuntimeError("selected-build pointer hash differs from the cell manifest")
    selected = _read_json(selected_file)
    selected_identity = {
        "schema": "zkgat_supplementary_selected_build_v1",
        "binary_path": binary_relative,
        "binary_sha256": binary_sha,
        "build_manifest_path": build_manifest_relative,
        "build_manifest_sha256": build_manifest_sha,
    }


    if any(selected.get(key) != expected for key, expected in selected_identity.items()):
        raise RuntimeError("selected-build pointer does not bind the cell's exact frozen binary and build manifest")
    if selected_relative != selected_path:
        raise RuntimeError("selected-build pointer path is not canonical")

    core_library_path, core_library_relative = _supplementary_file(
        supplement_root, build.get("native_core_library_path"), "native core library"
    )
    if sha256_file(core_library_path) != build["native_core_library_sha256"]:
        raise RuntimeError("native core library hash differs from the frozen protocol build manifest")
    if cell_manifest.get("native_core_library_path") != core_library_relative or \
            cell_manifest.get("native_core_library_sha256") != build["native_core_library_sha256"]:
        raise RuntimeError("cell native-core library provenance differs from the frozen protocol build")
    core_header_path, core_header_relative = _supplementary_file(
        supplement_root, build.get("native_core_provenance_header_path"), "native core provenance header"
    )
    core_header_sha = _require_sha(
        build.get("native_core_provenance_header_sha256"), "native core provenance header digest"
    )
    if sha256_file(core_header_path) != core_header_sha:
        raise RuntimeError("native core provenance header hash differs from the frozen build manifest")
    core_header_text = core_header_path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r'kSourceTreeHash\[\]\s*=\s*"([0-9a-f]{64})"', core_header_text)
    embedded_core_source_sha = match.group(1) if match else None
    embedded_recorded_sha = _require_sha(
        build.get("native_core_embedded_source_tree_hash"), "native core embedded source tree hash"
    )
    if embedded_core_source_sha != embedded_recorded_sha or embedded_recorded_sha != build["native_core_source_tree_sha256"]:
        raise RuntimeError("native core provenance header does not embed the recorded core source tree hash")

    core_source_manifest_path, core_source_manifest_relative = _supplementary_file(
        supplement_root, build.get("native_core_source_manifest_path"), "native core source manifest"
    )
    core_source_manifest_sha = _require_sha(
        build.get("native_core_source_manifest_sha256"), "native core source manifest digest"
    )
    if sha256_file(core_source_manifest_path) != core_source_manifest_sha:
        raise RuntimeError("native core source manifest hash differs from the frozen build manifest")
    core_source_manifest = _read_json(core_source_manifest_path)
    if core_source_manifest.get("format") != "zkgat_source_manifest" or \
            core_source_manifest.get("algorithm") != "sha256:length-prefixed-path-content" or \
            not isinstance(core_source_manifest.get("files"), list) or \
            core_source_manifest.get("file_count") != len(core_source_manifest["files"]):
        raise RuntimeError("native core source manifest schema or source-inventory declaration is invalid")
    if build.get("native_core_manifest_file_count") != len(core_source_manifest["files"]) or \
            build.get("native_core_manifest_inventory_id") != core_source_manifest.get("inventory_id"):
        raise RuntimeError("native core source manifest inventory does not match frozen build metadata")
    core_source_tree = core_source_manifest.get("source_tree_hash", core_source_manifest.get("source_tree_sha256"))
    if core_source_tree != build["native_core_source_tree_sha256"]:
        raise RuntimeError("native core source manifest does not match the recorded core source tree hash")
    frozen_inputs_by_absolute: dict[str, dict[str, Any]] = {}
    for item in source_files:
        # Adapter translation units intentionally have a separate frozen tree
        # and need not match the older native-core source inventory.
        if item["scope"] != "native_core_input":
            continue
        try:
            original = (supplement_root / item["path"]).resolve(strict=False)
        except (OSError, RuntimeError):
            continue
        frozen_inputs_by_absolute[original.as_posix()] = item
    seen_core_paths: set[str] = set()
    core_overlap_checked = 0
    for item in core_source_manifest["files"]:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str) or not item["path"] or \
                not isinstance(item.get("size"), int) or item["size"] < 0:
            raise RuntimeError("native core source manifest contains an invalid source record")
        if item["path"] in seen_core_paths:
            raise RuntimeError("native core source manifest contains duplicate source paths")
        seen_core_paths.add(item["path"])
        _require_sha(item.get("sha256"), "native core source file")
        project_file = (supplement_root.parents[1] / item["path"]).resolve(strict=False)
        frozen = frozen_inputs_by_absolute.get(project_file.as_posix())
        if frozen is not None:
            core_overlap_checked += 1
            if frozen["sha256"] != item["sha256"] or frozen["size_bytes"] != item["size"]:
                raise RuntimeError(f"frozen compiled input conflicts with native core source manifest: {item['path']}")

    for key in ("compiler_id", "compiler_version", "cuda_version", "build_type"):
        if not isinstance(build.get(key), str) or not build[key]:
            raise RuntimeError(f"protocol build manifest omits {key}")
    for key in ("compile_flags", "link_flags"):
        if not build.get(key):
            raise RuntimeError(f"protocol build manifest omits {key}")
    compile_flags = build["compile_flags"] if isinstance(build["compile_flags"], str) else json.dumps(
        build["compile_flags"], sort_keys=True, separators=(",", ":")
    )
    link_flags = build["link_flags"] if isinstance(build["link_flags"], str) else json.dumps(
        build["link_flags"], sort_keys=True, separators=(",", ":")
    )
    return {
        "binary_path": binary_relative,
        "binary_sha256": binary_sha,
        "build_manifest_path": build_manifest_relative,
        "build_manifest_sha256": build_manifest_sha,
        "selected_build_path": selected_path,
        "selected_build_sha256": selected_sha,
        "source_manifest_path": source_manifest_relative,
        "source_manifest_sha256": source_manifest_sha,
        "source_manifest": source_manifest,
        "core_source_tree_sha256": build["native_core_source_tree_sha256"],
        "native_core_provenance_header_path": core_header_relative,
        "native_core_provenance_header_sha256": core_header_sha,
        "native_core_source_manifest_path": core_source_manifest_relative,
        "native_core_source_manifest_sha256": core_source_manifest_sha,
        "native_core_embedded_source_tree_hash": embedded_recorded_sha,
        "native_core_manifest_file_count": len(core_source_manifest["files"]),
        "native_core_captured_overlap_count": core_overlap_checked,
        "protocol_source_fingerprint": build["protocol_source_tree_sha256"],
        "native_core_source_tree_sha256": build["native_core_source_tree_sha256"],
        "native_core_library_path": core_library_relative,
        "native_core_library_sha256": build["native_core_library_sha256"],
        "compile_flags": compile_flags,
        "link_flags": link_flags,
        "compiler_id": build["compiler_id"],
        "compiler_version": build["compiler_version"],
        "cuda_version": build["cuda_version"],
        "build_type": build["build_type"],
        "source_hash_before_build": source_before,
        "source_hash_after_build": source_after,
        "source_stable": build["source_stable"],
    }


def _validate_srs_preflight(dataset: str, results_root: Path, cell_manifest: dict[str, Any],
                            attempt_state: dict[str, Any], prepared: dict[str, Any], prove: dict[str, Any],
                            verify: dict[str, Any], native: dict[str, Any]) -> tuple[str, str, int]:
    supplement_root = results_root.parent.resolve(strict=True)
    expected_relative = (Path("results") / "inputs" / dataset / "srs_preflight.json").as_posix()
    relative = cell_manifest.get("srs_preflight_path")
    digest = _require_sha(cell_manifest.get("srs_preflight_sha256"), f"{dataset} SRS preflight digest")
    if relative != expected_relative or attempt_state.get("srs_preflight_path") != relative or \
            attempt_state.get("srs_preflight_sha256") != digest:
        raise RuntimeError(f"{dataset}: cell and attempt do not bind the canonical dataset SRS preflight receipt")
    preflight_path, _ = _supplementary_file(supplement_root, relative, f"{dataset} SRS preflight receipt")
    if sha256_file(preflight_path) != digest:
        raise RuntimeError(f"{dataset}: SRS preflight receipt hash differs from cell/attempt provenance")
    preflight = _read_json(preflight_path)
    if preflight.get("schema") != "zkgat.supplementary.srs_preflight.v1" or \
            preflight.get("status") != "SUCCESS" or preflight.get("dataset") != dataset:
        raise RuntimeError(f"{dataset}: SRS preflight schema, status, or dataset identity is invalid")

    metadata = prepared["metadata"]
    actual = metadata.get("actual", {})
    expected_nodes, expected_width = EXPECTED_SHAPES[dataset]
    expected_edges, expected_graphs = EXPECTED_EDGES[dataset], EXPECTED_GRAPHS[dataset]
    scope = preflight.get("scope")
    if not isinstance(scope, dict) or (scope.get("N"), scope.get("E"), scope.get("G")) != \
            (expected_nodes, expected_edges, expected_graphs) or scope.get("classes") != expected_width or \
            (actual.get("N"), actual.get("E"), actual.get("G")) != \
            (expected_nodes, expected_edges, expected_graphs):
        raise RuntimeError(f"{dataset}: SRS preflight scope does not match the complete prepared graph and output shape")
    input_dim = scope.get("input_dim")
    if not isinstance(input_dim, int) or input_dim <= 0:
        raise RuntimeError(f"{dataset}: SRS preflight scope omits a positive input feature dimension")

    required = preflight.get("required_envelope")
    available = preflight.get("available_envelope")
    if not isinstance(required, dict) or not isinstance(available, dict) or not required:
        raise RuntimeError(f"{dataset}: SRS preflight omits its required/available instance envelopes")
    config_path = results_root / "inputs" / dataset / "prepare_real.cfg"
    if not config_path.is_file() or config_path.is_symlink():
        raise RuntimeError(f"{dataset}: hash-bound prepared config is missing or unsafe")
    config_sha = sha256_file(config_path)
    if metadata.get("config_sha256") != config_sha:
        raise RuntimeError(f"{dataset}: prepared config does not match its metadata-bound digest")
    range_bits_values = []
    for line in config_path.read_text(encoding="utf-8").splitlines():
        uncommented = line.split("#", 1)[0].strip()
        match = re.fullmatch(r"range_bits\s*=\s*(\d+)", uncommented)
        if match:
            range_bits_values.append(int(match.group(1)))
    if len(range_bits_values) != 1 or range_bits_values[0] != EXPECTED_RANGE_BITS[dataset]:
        raise RuntimeError(f"{dataset}: prepared config range_bits is missing, duplicated, or outside its reviewed value")
    range_bits = range_bits_values[0]
    required_scope = {
        "max_layers": 3, "max_hidden_heads_per_layer": 8, "max_hidden_head_dim": 8,
        "max_input_dim": input_dim, "max_output_heads": 2, "max_classes": expected_width,
        "max_graphs": expected_graphs, "max_nodes": expected_nodes, "max_edges": expected_edges,
        "max_total_nodes": expected_nodes, "max_concat_dim": 64, "max_range_bits": range_bits,
    }
    for key, expected in required_scope.items():
        if required.get(key) != expected:
            raise RuntimeError(f"{dataset}: SRS required envelope {key}={required.get(key)!r}, expected {expected}")
    for key, required_value in required.items():
        available_value = available.get(key)
        if not isinstance(required_value, (int, float)) or not isinstance(available_value, (int, float)) or \
                available_value < required_value:
            raise RuntimeError(f"{dataset}: SRS available envelope does not cover required {key}")
    if available.get("security_target_bits") != 120:
        raise RuntimeError(f"{dataset}: SRS capacity record does not bind the 120-bit security target")

    srs_path_value = preflight.get("srs_path")
    manifest_path_value = preflight.get("srs_manifest_path")
    if not isinstance(srs_path_value, str) or not Path(srs_path_value).is_absolute() or \
            not isinstance(manifest_path_value, str) or not Path(manifest_path_value).is_absolute():
        raise RuntimeError(f"{dataset}: SRS preflight paths must identify absolute canonical resources")
    srs_path = Path(srs_path_value)
    manifest_path = Path(manifest_path_value)
    if srs_path.is_symlink() or manifest_path.is_symlink():
        raise RuntimeError(f"{dataset}: canonical SRS path or manifest must not be a symlink")
    try:
        srs_path = srs_path.resolve(strict=True)
        manifest_path = manifest_path.resolve(strict=True)
    except FileNotFoundError as error:
        raise RuntimeError(f"{dataset}: canonical SRS directory or manifest is missing") from error
    if manifest_path.parent != srs_path or manifest_path.name != "srs_manifest.json" or not manifest_path.is_file():
        raise RuntimeError(f"{dataset}: SRS preflight must reference the canonical srs_manifest.json")
    srs_manifest_sha = _require_sha(preflight.get("srs_manifest_sha256"), f"{dataset} SRS manifest digest")
    if sha256_file(manifest_path) != srs_manifest_sha:
        raise RuntimeError(f"{dataset}: current canonical SRS manifest hash differs from preflight")
    if any(record.get("srs_manifest_sha256") != srs_manifest_sha for record in (cell_manifest, attempt_state, prove, verify)):
        raise RuntimeError(f"{dataset}: cell, attempt, Prove, and Verify do not bind the preflighted SRS manifest")
    metadata_srs = metadata.get("srs_expectation", {})
    if any(record.get("srs_id") != preflight.get("srs_id") for record in (cell_manifest, attempt_state, prove, verify, native)) or \
            preflight.get("srs_id") != metadata_srs.get("srs_id"):
        raise RuntimeError(f"{dataset}: SRS preflight identity differs from prepared input or proof records")

    srs_manifest = _read_json(manifest_path)
    if srs_manifest.get("srs_id") != preflight.get("srs_id") or \
            srs_manifest.get("srs_type") != preflight.get("srs_type") or \
            srs_manifest.get("manifest_hash") != preflight.get("srs_manifest_declared_prefix_sha256") or \
            srs_manifest.get("domain_sizes") != preflight.get("srs_manifest_domain_sizes") or \
            srs_manifest.get("degree_bound") != preflight.get("srs_degree_bound") or \
            srs_manifest.get("max_instance_envelope") != available:
        raise RuntimeError(f"{dataset}: preflight SRS identity, domains, degree bound, or capacity differs from the actual manifest")
    if srs_manifest.get("domain_sizes", {}).get("N", 0) < expected_nodes or \
            srs_manifest.get("domain_sizes", {}).get("edge", 0) < expected_edges or \
            srs_manifest.get("domain_sizes", {}).get("FH", 0) < 1 << 20:
        raise RuntimeError(f"{dataset}: canonical SRS domains do not cover graph and Fiat-Shamir requirements")
    coefficient_count = preflight.get("srs_required_coefficient_count")
    if not isinstance(coefficient_count, int) or coefficient_count <= 0 or \
            coefficient_count != metadata_srs.get("required_coefficient_count") or \
            srs_manifest.get("degree_bound", 0) < coefficient_count:
        raise RuntimeError(f"{dataset}: SRS degree bound does not cover the prepared proof coefficient requirement")
    if (srs_manifest.get("domain_sizes", {}).get("N") != metadata_srs.get("n_domain") or
            srs_manifest.get("domain_sizes", {}).get("edge") != metadata_srs.get("e_domain")):
        raise RuntimeError(f"{dataset}: prepared input SRS domain expectations differ from the canonical manifest")

    roles = ("pk_coef", "vk", "protocol_compiler_artifact", "srs_audit_report", "pk_lagrange:N", "pk_lagrange:edge")
    resources = preflight.get("resources")
    if not isinstance(resources, list) or len(resources) != len(roles) or \
            {item.get("role") for item in resources if isinstance(item, dict)} != set(roles):
        raise RuntimeError(f"{dataset}: SRS preflight does not enumerate all six required assets")
    manifest_resources = {
        "pk_coef": (srs_manifest.get("pk_coef_path"), srs_manifest.get("pk_coef_hash")),
        "vk": (srs_manifest.get("vk_path"), srs_manifest.get("vk_hash")),
        "protocol_compiler_artifact": (srs_manifest.get("protocol_compiler_artifact_path"), srs_manifest.get("protocol_compiler_artifact_hash")),
        "srs_audit_report": (srs_manifest.get("srs_audit_report_path"), srs_manifest.get("srs_audit_report_hash")),
        "pk_lagrange:N": (srs_manifest.get("pk_lagrange_paths", {}).get("N"), srs_manifest.get("pk_lagrange_hashes", {}).get("N")),
        "pk_lagrange:edge": (srs_manifest.get("pk_lagrange_paths", {}).get("edge"), srs_manifest.get("pk_lagrange_hashes", {}).get("edge")),
    }
    for item in resources:
        role = item["role"]
        relative_asset, expected_asset_sha = manifest_resources[role]
        if not isinstance(relative_asset, str) or not isinstance(expected_asset_sha, str) or \
                item.get("expected_sha256") != expected_asset_sha or item.get("actual_sha256") != expected_asset_sha:
            raise RuntimeError(f"{dataset}: preflight asset hash does not match the canonical SRS manifest for {role}")
        asset_path = Path(str(item.get("path", "")))
        if not asset_path.is_absolute() or asset_path.is_symlink():
            raise RuntimeError(f"{dataset}: preflight asset path is not a safe absolute path for {role}")
        try:
            resolved_asset = asset_path.resolve(strict=True)
            resolved_asset.relative_to(srs_path)
        except (FileNotFoundError, ValueError) as error:
            raise RuntimeError(f"{dataset}: preflight asset escapes or is missing from the canonical SRS for {role}") from error
        if resolved_asset != (srs_path / relative_asset).resolve(strict=True) or not resolved_asset.is_file() or \
                not isinstance(item.get("size_bytes"), int) or resolved_asset.stat().st_size != item["size_bytes"]:
            raise RuntimeError(f"{dataset}: preflight asset path or size differs from the SRS manifest for {role}")
    return (Path("inputs") / dataset / "srs_preflight.json").as_posix(), digest, range_bits


def _validate_canonical_score_source(dataset: str, results_root: Path, cell_manifest: dict[str, Any],
                                     attempt_state: dict[str, Any], prepared: dict[str, Any],
                                     prove: dict[str, Any], verify: dict[str, Any], envelope: dict[str, Any],
                                     build_info: dict[str, Any]) -> tuple[str, str, str, str, str, str, str, str, str, str]:
    """Bind the omitted source-score vectors to their immutable adapter receipt.

    The sidecar supplements the original five-file real-input bundle; it does
    not replace or mutate that bundle. Its semantic digest is independently
    bound by the Prove receipt and public statement.
    """
    supplement_root = results_root.parent.resolve(strict=True)
    base = Path("results") / "inputs" / dataset
    expected_path = (base / "canonical_score_source.bin").as_posix()
    expected_receipt_path = (base / "canonical_score_source.json").as_posix()
    expected_log_path = (Path("logs") / "score_source" / f"{dataset}_prepare.log").as_posix()
    path_keys = (
        ("canonical_score_source_path", expected_path),
        ("canonical_score_source_receipt_path", expected_receipt_path),
        ("canonical_score_source_log_path", expected_log_path),
    )
    hash_keys = (
        "canonical_score_source_sha256", "canonical_score_source_receipt_sha256",
        "canonical_score_source_log_sha256",
    )
    for key, expected in path_keys:
        if cell_manifest.get(key) != expected or attempt_state.get(key) != expected:
            raise RuntimeError(f"{dataset}: cell and selected attempt do not bind the canonical {key}")
    for key in hash_keys:
        digest = _require_sha(cell_manifest.get(key), f"{dataset} {key}")
        if attempt_state.get(key) != digest:
            raise RuntimeError(f"{dataset}: selected attempt does not bind {key}")
    semantic_binding = _require_sha(cell_manifest.get("canonical_score_source_semantic_sha256"),
                                    f"{dataset} canonical score-source semantic digest")
    if attempt_state.get("canonical_score_source_semantic_sha256") != semantic_binding:
        raise RuntimeError(f"{dataset}: selected attempt does not bind the canonical score-source semantic digest")

    score_path, _ = _supplementary_file(supplement_root, expected_path, f"{dataset} canonical score source")
    receipt_path, _ = _supplementary_file(supplement_root, expected_receipt_path,
                                          f"{dataset} canonical score-source receipt")
    score_log_path, _ = _supplementary_file(supplement_root, expected_log_path,
                                            f"{dataset} canonical score-source preparation log")
    score_sha = sha256_file(score_path)
    receipt_sha = sha256_file(receipt_path)
    score_log_sha = sha256_file(score_log_path)
    if score_sha != cell_manifest[hash_keys[0]] or receipt_sha != cell_manifest[hash_keys[1]]:
        raise RuntimeError(f"{dataset}: canonical score-source files differ from cell/attempt hashes")
    if score_log_sha != cell_manifest[hash_keys[2]]:
        raise RuntimeError(f"{dataset}: canonical score-source preparation log differs from cell/attempt hash")
    score_log_lines = score_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not any(line.strip() == "SCORE_SOURCE_OK" or line.strip() == "EXIT_CODE 0" for line in score_log_lines) or \
            any(line.strip().startswith("EXIT_CODE ") and line.strip() != "EXIT_CODE 0" for line in score_log_lines):
        raise RuntimeError(f"{dataset}: canonical score-source preparation log lacks a success marker/zero exit")
    receipt = _read_json(receipt_path)
    if receipt.get("schema") != "zkgat_supplementary_canonical_score_source_v1" or \
            receipt.get("status") != "prepared" or receipt.get("dataset") != dataset:
        raise RuntimeError(f"{dataset}: canonical score-source receipt schema/status/dataset is invalid")
    if receipt.get("canonical_score_source_path") != expected_path or \
            receipt.get("canonical_score_source_sha256") != score_sha or \
            receipt.get("canonical_score_source_size_bytes") != score_path.stat().st_size or score_path.stat().st_size <= 0:
        raise RuntimeError(f"{dataset}: score-source receipt does not bind the actual sidecar file")

    metadata = prepared["metadata"]
    actual = metadata.get("actual", {})
    nodes, output_width = EXPECTED_SHAPES[dataset]
    expected_values = {
        "input_bundle_sha256": prepared["bundle_sha256"],
        "input_metadata_sha256": prepared["metadata_sha256"],
        "input_witness_sha256": prepared["witness_sha256"],
        "config_sha256": metadata.get("config_sha256"),
        "checkpoint_bundle_sha256": metadata.get("checkpoint_bundle", {}).get("sha256"),
        "source_manifest_sha256": prepared["source_manifest_sha256"],
        "nodes": nodes,
        "edges": EXPECTED_EDGES[dataset],
        "graphs": EXPECTED_GRAPHS[dataset],
        "width": metadata.get("formal_head_width"),
    }
    if metadata.get("formal_head_width") != 8 or output_width <= 0:
        raise RuntimeError(f"{dataset}: prepared metadata does not identify the canonical d=8 source-score scope")
    for key, expected in expected_values.items():
        if expected is None or receipt.get(key) != expected:
            raise RuntimeError(f"{dataset}: score-source receipt {key} differs from the prepared input")
    if receipt.get("node_ptr") != metadata.get("node_ptr") or receipt.get("edge_ptr") != metadata.get("edge_ptr"):
        raise RuntimeError(f"{dataset}: score-source receipt graph pointers differ from the prepared input")
    for key in ("pointer_topology_sha256", "h_prime_sha256", "source_score_sha256", "score_array_sha256"):
        _require_sha(receipt.get(key), f"{dataset} score-source {key}")
    if receipt.get("score_array_count") != nodes:
        raise RuntimeError(f"{dataset}: score-source sidecar does not contain all N source-score values")
    semantic_sha = receipt["source_score_sha256"]
    if semantic_sha != semantic_binding or semantic_sha != prove.get("source_score_sha256") or \
            semantic_sha != verify.get("source_score_sha256") or semantic_sha != envelope.get("source_score_sha256"):
        raise RuntimeError(f"{dataset}: score-source semantic digest differs from Prove/statement-envelope binding")

    payload = score_path.read_bytes()
    offset = 0

    def take(count: int, label: str) -> bytes:
        nonlocal offset
        if count < 0 or offset + count > len(payload):
            raise RuntimeError(f"{dataset}: canonical score-source binary is truncated at {label}")
        result = payload[offset:offset + count]
        offset += count
        return result

    def read_u32(label: str) -> int:
        return int.from_bytes(take(4, label), "little", signed=False)

    def read_u64(label: str) -> int:
        return int.from_bytes(take(8, label), "little", signed=False)

    def read_string(label: str, maximum: int = 4096) -> str:
        length = read_u32(label + " length")
        if length > maximum:
            raise RuntimeError(f"{dataset}: canonical score-source {label} exceeds its codec bound")
        try:
            return take(length, label).decode("utf-8")
        except UnicodeDecodeError as error:
            raise RuntimeError(f"{dataset}: canonical score-source {label} is not UTF-8") from error

    if take(8, "magic") != b"GZKSCOR1" or read_u32("version") != 1:
        raise RuntimeError(f"{dataset}: canonical score-source magic or version is unsupported")
    sidecar_values = {
        "dataset": read_string("dataset"),
        "input_preprocess_id": read_string("input preprocess ID"),
        "model_arch_id": read_string("model architecture ID"),
        "model_param_id": read_string("model parameter ID"),
        "quant_cfg_id": read_string("quantization config ID"),
        "static_table_id": read_string("static table ID"),
        "config_sha256": read_string("config digest", 64),
        "checkpoint_bundle_sha256": read_string("checkpoint digest", 64),
        "source_manifest_sha256": read_string("source manifest digest", 64),
        "input_bundle_sha256": read_string("bundle digest", 64),
        "input_metadata_sha256": read_string("metadata digest", 64),
        "input_witness_sha256": read_string("witness digest", 64),
        "pointer_topology_sha256": read_string("topology digest", 64),
        "h_prime_sha256": read_string("H-prime digest", 64),
        "source_score_sha256": read_string("semantic score digest", 64),
        "score_array_sha256": read_string("score-array digest", 64),
        "producer_id": read_string("producer identity"),
        "producer_binary_sha256": read_string("producer binary digest", 64),
        "nodes": read_u64("node count"),
        "edges": read_u64("edge count"),
        "graphs": read_u64("graph count"),
        "width": read_u64("width"),
    }
    node_ptr_count = read_u64("node pointer count")
    if node_ptr_count != EXPECTED_GRAPHS[dataset] + 1:
        raise RuntimeError(f"{dataset}: canonical score-source binary has an invalid node-pointer count")
    node_ptr = [read_u64(f"node_ptr[{index}]") for index in range(node_ptr_count)]
    edge_ptr_count = read_u64("edge pointer count")
    if edge_ptr_count != EXPECTED_GRAPHS[dataset] + 1:
        raise RuntimeError(f"{dataset}: canonical score-source binary has an invalid edge-pointer count")
    edge_ptr = [read_u64(f"edge_ptr[{index}]") for index in range(edge_ptr_count)]
    if node_ptr != metadata.get("node_ptr") or edge_ptr != metadata.get("edge_ptr") or \
            node_ptr != receipt.get("node_ptr") or edge_ptr != receipt.get("edge_ptr"):
        raise RuntimeError(f"{dataset}: canonical score-source binary graph pointers differ from prepared input/receipt")
    score_count = read_u64("score array count")
    if score_count != nodes or score_count != receipt.get("score_array_count"):
        raise RuntimeError(f"{dataset}: canonical score-source binary does not contain exactly N score values")
    scores = [read_u64(f"score[{index}]") for index in range(score_count)]
    if offset != len(payload):
        raise RuntimeError(f"{dataset}: canonical score-source binary has trailing bytes")
    score_hash_payload = bytearray()
    domain = b"zkgat-supplementary-score-source-values-v1"
    score_hash_payload.extend(len(domain).to_bytes(4, "little"))
    score_hash_payload.extend(domain)
    score_hash_payload.extend(score_count.to_bytes(8, "little"))
    for value in scores:
        score_hash_payload.extend(value.to_bytes(8, "little"))
    recomputed_score_array_sha = hashlib.sha256(score_hash_payload).hexdigest()
    if recomputed_score_array_sha != receipt["score_array_sha256"]:
        raise RuntimeError(f"{dataset}: recomputed signed-score-array digest differs from receipt")
    metadata_identity = {
        "input_preprocess_id": metadata.get("input_preprocess_id"),
        "model_arch_id": metadata.get("model_arch_id"),
        "model_param_id": metadata.get("model_param_id"),
        "quant_cfg_id": metadata.get("quant_cfg_id"),
        "static_table_id": metadata.get("static_table_id"),
    }
    for key, expected in metadata_identity.items():
        if not isinstance(expected, str) or sidecar_values[key] != expected:
            raise RuntimeError(f"{dataset}: canonical score-source binary {key} differs from prepared metadata")
    receipt_bound = {
        "dataset": dataset,
        "config_sha256": receipt.get("config_sha256"),
        "checkpoint_bundle_sha256": receipt.get("checkpoint_bundle_sha256"),
        "source_manifest_sha256": receipt.get("source_manifest_sha256"),
        "input_bundle_sha256": receipt.get("input_bundle_sha256"),
        "input_metadata_sha256": receipt.get("input_metadata_sha256"),
        "input_witness_sha256": receipt.get("input_witness_sha256"),
        "pointer_topology_sha256": receipt.get("pointer_topology_sha256"),
        "h_prime_sha256": receipt.get("h_prime_sha256"),
        "source_score_sha256": receipt.get("source_score_sha256"),
        "score_array_sha256": receipt.get("score_array_sha256"),
        "producer_id": receipt.get("producer_id"),
        "producer_binary_sha256": receipt.get("producer_binary_sha256"),
        "nodes": receipt.get("nodes"), "edges": receipt.get("edges"),
        "graphs": receipt.get("graphs"), "width": receipt.get("width"),
    }
    differing = sorted(key for key, value in receipt_bound.items() if sidecar_values.get(key) != value)
    if differing:
        raise RuntimeError(f"{dataset}: score-source receipt disagrees with sidecar contents: {', '.join(differing)}")

    producer_id = receipt.get("producer_id")
    producer_path = receipt.get("producer_binary_path")
    producer_sha = _require_sha(receipt.get("producer_binary_sha256"), f"{dataset} score-source producer binary")
    expected_producer_id = "gatzk::protocol::extract_layer0_head0_mechanism_witness:layer0_head0"
    if producer_id != expected_producer_id:
        raise RuntimeError(f"{dataset}: score-source producer identity is unsupported")
    for label, record in (("cell", cell_manifest), ("selected attempt", attempt_state)):
        recorded_path = record.get("canonical_score_source_producer_path")
        recorded_sha = record.get("canonical_score_source_producer_sha256")
        if recorded_path is not None and recorded_path != producer_path:
            raise RuntimeError(f"{dataset}: {label} producer path differs from the canonical score-source receipt")
        if recorded_sha is not None and recorded_sha != producer_sha:
            raise RuntimeError(f"{dataset}: {label} producer digest differs from the canonical score-source receipt")
    recorded_producer_path = producer_path
    historical_cora_mutable_path = dataset == "cora" and producer_path == "build/bin/gatzk_supplementary" and \
        producer_sha == OLD_PROTOCOL_PIN["binary_sha256"]
    historical_archived_old_pin = producer_sha == OLD_PROTOCOL_PIN["binary_sha256"] and (
        producer_path == CORA_SCORE_PRODUCER_ARCHIVE or historical_cora_mutable_path
    )
    if producer_sha == build_info.get("binary_sha256") and not (
            historical_cora_mutable_path):
        producer_artifact, producer_relative = _supplementary_file(
            supplement_root, producer_path, f"{dataset} score-source producer executable"
        )
        if sha256_file(producer_artifact) != producer_sha:
            raise RuntimeError(f"{dataset}: actual score-source producer executable differs from its recorded SHA-256")
    elif historical_archived_old_pin:
        # Some score sidecars were prepared with the original immutable binary;
        # Cora's receipt alone names the mutable build/bin path that was later
        # overwritten. Validate the archived old executable and its immutable
        # build record while preserving each receipt's original producer path.
        producer_artifact, producer_relative = _supplementary_file(
            supplement_root, CORA_SCORE_PRODUCER_ARCHIVE, f"{dataset} archived score-source producer"
        )
        if sha256_file(producer_artifact) != producer_sha:
            raise RuntimeError(f"{dataset}: archived score-source producer differs from the historical receipt digest")
        old_build_path, old_build_relative = _supplementary_file(
            supplement_root, OLD_PROTOCOL_PIN["build_manifest_path"], f"{dataset} archived old build manifest"
        )
        if sha256_file(old_build_path) != OLD_PROTOCOL_PIN["build_manifest_sha256"]:
            raise RuntimeError(f"{dataset}: archived old build manifest hash is invalid")
        old_build = _read_json(old_build_path)
        if old_build.get("schema") != "zkgat_supplementary_protocol_build_v1" or \
                old_build.get("build_manifest_path") != old_build_relative or \
                old_build.get("binary_path") != CORA_SCORE_PRODUCER_ARCHIVE or \
                old_build.get("binary_sha256") != producer_sha or \
                old_build.get("protocol_source_tree_sha256") != OLD_PROTOCOL_PIN["protocol_source_tree_sha256"]:
            raise RuntimeError(f"{dataset}: archived old build manifest does not bind the historical producer")
        old_source_path, old_source_relative = _supplementary_file(
            supplement_root, old_build.get("source_manifest_path"), f"{dataset} archived old source manifest"
        )
        old_source_sha = _require_sha(old_build.get("source_manifest_sha256"), f"{dataset} archived old source manifest")
        if sha256_file(old_source_path) != old_source_sha:
            raise RuntimeError(f"{dataset}: archived old source manifest hash is invalid")
        old_source = _read_json(old_source_path)
        if old_source.get("schema") != "zkgat_supplementary_source_manifest_v1" or \
                old_source.get("protocol_source_tree_sha256") != OLD_PROTOCOL_PIN["protocol_source_tree_sha256"] or \
                old_source.get("protocol_source_file_count") != sum(
                    1 for item in old_source.get("files", [])
                    if isinstance(item, dict) and item.get("scope") == "protocol_adapter"
                ):
            raise RuntimeError(f"{dataset}: archived old source manifest does not bind its protocol source tree")
        old_selected_path, _ = _supplementary_file(
            supplement_root, OLD_PROTOCOL_PIN["selected_path"], f"{dataset} archived old selected-build pointer"
        )
        if sha256_file(old_selected_path) != OLD_PROTOCOL_PIN["selected_sha256"]:
            raise RuntimeError(f"{dataset}: archived old selected-build pointer hash is invalid")
        old_selected = _read_json(old_selected_path)
        if old_selected.get("binary_path") != CORA_SCORE_PRODUCER_ARCHIVE or \
                old_selected.get("binary_sha256") != producer_sha or \
                old_selected.get("build_manifest_path") != old_build_relative or \
                old_selected.get("build_manifest_sha256") != OLD_PROTOCOL_PIN["build_manifest_sha256"]:
            raise RuntimeError(f"{dataset}: archived old selected-build pointer does not bind the score producer")
        producer_relative = CORA_SCORE_PRODUCER_ARCHIVE
    else:
        raise RuntimeError(f"{dataset}: score-source producer does not match an explicitly approved frozen binary")
    if sidecar_values["producer_binary_sha256"] != producer_sha:
        raise RuntimeError(f"{dataset}: score-source binary embeds a different producer build digest")
    generation_ms = receipt.get("generation_time_ms")
    if not isinstance(generation_ms, (int, float)) or not math.isfinite(float(generation_ms)) or generation_ms < 0:
        raise RuntimeError(f"{dataset}: score-source receipt has an invalid generation duration")
    return (expected_path.removeprefix("results/"), score_sha,
            expected_receipt_path.removeprefix("results/"), receipt_sha, semantic_sha,
            producer_relative, producer_sha, recorded_producer_path, expected_log_path, score_log_sha)


def _validate_nonformal_tamper_gate(
    dataset: str, experiment: str, scheme: str, supplement_root: Path,
    cell_manifest: dict[str, Any], proof_sha: str, statement_sha: str,
    verify_receipt_sha: str, build_info: dict[str, Any], srs_id: str,
    srs_manifest_sha: str,
) -> dict[str, Any] | None:
    """Validate only a negative-validation gate explicitly declared by a cell."""
    manifest_value = cell_manifest.get("nonformal_tamper_validation_manifest_path")
    manifest_digest_value = cell_manifest.get("nonformal_tamper_validation_manifest_sha256")
    if manifest_value is None and manifest_digest_value is None:
        return None
    if not isinstance(manifest_value, str) or not manifest_value or manifest_digest_value is None:
        raise RuntimeError("cell declares an incomplete nonformal negative-validation manifest")
    manifest_path, manifest_relative = _supplementary_file(
        supplement_root, manifest_value, "nonformal negative-validation manifest"
    )
    manifest_sha = _require_sha(manifest_digest_value, "nonformal negative-validation manifest digest")
    if sha256_file(manifest_path) != manifest_sha:
        raise RuntimeError("cell-declared nonformal negative-validation manifest hash mismatch")
    negative = _read_json(manifest_path)
    if negative.get("schema") != "zkgat.supplementary.nonformal_tamper_cell.v1" or \
            negative.get("classification") != "NONFORMAL_VERIFY_ONLY_MUTATIONS" or \
            negative.get("status") != "SUCCESS" or \
            (negative.get("dataset"), negative.get("experiment"), negative.get("scheme")) != \
            (dataset, experiment, scheme):
        raise RuntimeError("nonformal negative-validation manifest identity/status is invalid")
    if negative.get("binary_path") != build_info["binary_path"] or \
            negative.get("binary_sha256") != build_info["binary_sha256"] or \
            negative.get("protocol_build_manifest_path") != build_info["build_manifest_path"] or \
            negative.get("protocol_build_manifest_sha256") != build_info["build_manifest_sha256"]:
        raise RuntimeError("negative-validation manifest is not bound to the cell's frozen protocol build")
    if negative.get("srs_id") != srs_id or negative.get("srs_manifest_sha256") != srs_manifest_sha:
        raise RuntimeError("negative-validation manifest is not bound to the cell's SRS")
    expected_bases = {
        "proof_sha256": proof_sha,
        "statement_sha256": statement_sha,
        "verify_receipt_sha256": verify_receipt_sha,
    }
    if negative.get("base_hashes") != expected_bases:
        raise RuntimeError("negative-validation manifest does not bind the selected proof, statement, and Verify receipt")

    summary_path, summary_relative = _supplementary_file(
        supplement_root, negative.get("summary_path"), "nonformal negative-validation summary"
    )
    summary_sha = _require_sha(negative.get("summary_sha256"), "negative-validation summary digest")
    if sha256_file(summary_path) != summary_sha:
        raise RuntimeError("nonformal negative-validation summary hash mismatch")
    summary = _read_json(summary_path)
    if summary.get("format") != "zkgat_supplementary_nonformal_tamper_validation_v1" or \
            summary.get("classification") != "NONFORMAL_VERIFY_ONLY_MUTATIONS" or \
            (summary.get("dataset"), summary.get("experiment"), summary.get("scheme")) != \
            (dataset, experiment, scheme) or \
            summary.get("base_proof_sha256") != proof_sha or \
            summary.get("base_statement_sha256") != statement_sha:
        raise RuntimeError("negative-validation summary identity or base proof binding is invalid")
    verify_receipt_value = summary.get("base_independent_verify_receipt")
    if not isinstance(verify_receipt_value, str) or not Path(verify_receipt_value).is_absolute():
        raise RuntimeError("negative-validation summary omits its selected independent Verify receipt")
    selected_verify_receipt = supplement_root / "results" / "formal" / experiment / dataset / scheme / \
        "attempts" / cell_manifest["selected_attempt"] / "verify_receipt.json"
    try:
        if Path(verify_receipt_value).resolve(strict=True) != selected_verify_receipt.resolve(strict=True):
            raise RuntimeError("negative-validation summary points to a different Verify receipt")
    except FileNotFoundError as error:
        raise RuntimeError("negative-validation summary Verify receipt path is missing") from error

    declared_mutations = negative.get("mutations")
    results = summary.get("results")
    if not isinstance(declared_mutations, list) or not declared_mutations or \
            not all(isinstance(name, str) and name for name in declared_mutations) or \
            len(declared_mutations) != len(set(declared_mutations)) or not isinstance(results, list):
        raise RuntimeError("negative-validation mutation inventory is invalid")
    result_mutations = [item.get("mutation") for item in results if isinstance(item, dict)]
    if len(results) != len(declared_mutations) or len(result_mutations) != len(results) or \
            len(result_mutations) != len(set(result_mutations)) or set(result_mutations) != set(declared_mutations) or \
            any(item.get("status") != "rejected" for item in results):
        raise RuntimeError("not every declared negative-validation mutation was independently rejected")

    log_path, log_relative = _supplementary_file(
        supplement_root, negative.get("test_log_path"), "nonformal negative-validation log"
    )
    log_sha = _require_sha(negative.get("test_log_sha256"), "negative-validation log digest")
    if sha256_file(log_path) != log_sha:
        raise RuntimeError("nonformal negative-validation log hash mismatch")
    log_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    expected_marker = f"NONFORMAL_TAMPER_VALIDATION_OK mutations={len(results)} scheme={scheme}"
    if expected_marker not in log_lines or "EXIT_CODE 0" not in log_lines:
        raise RuntimeError("negative-validation log does not record all mutations and a zero process exit")
    return {
        "manifest_path": manifest_relative, "manifest_sha256": manifest_sha,
        "summary_path": summary_relative, "summary_sha256": summary_sha,
        "log_path": log_relative, "log_sha256": log_sha,
        "mutation_count": len(results), "all_rejected": True,
        "mutations": [(item["mutation"], item["status"]) for item in results],
    }


def _load_prepared_input(dataset: str, results_root: Path) -> dict[str, Any]:
    directory = results_root / "inputs" / dataset
    bundle_path = directory / "real_input.bin"
    metadata_path = directory / "metadata.json"
    receipt_path = directory / "prepare_receipt.json"
    if any(not path.is_file() or path.is_symlink() for path in (bundle_path, metadata_path, receipt_path)):
        raise RuntimeError(f"{dataset}: prepared real-input bundle, metadata, and receipt are required regular files")
    metadata = _read_json(metadata_path)
    receipt = _read_json(receipt_path)
    quant_manifest_path = results_root / "quantization" / dataset / "run_manifest.json"
    quant_manifest = _read_json(quant_manifest_path)
    if receipt.get("schema") != "zkgat.supplementary.prepare_receipt.v1" or receipt.get("status") != "SUCCESS" or receipt.get("dataset") != dataset:
        raise RuntimeError(f"{dataset}: prepared input receipt schema/status/identity mismatch")
    if metadata.get("schema") != "zkgat_real_mechanism_input_v1" or metadata.get("dataset") != dataset:
        raise RuntimeError(f"{dataset}: real-input metadata schema/identity mismatch")
    expected_nodes, expected_width = EXPECTED_SHAPES[dataset]
    expected_edges = EXPECTED_EDGES[dataset]
    expected_graphs = EXPECTED_GRAPHS[dataset]
    actual = metadata.get("actual", {})
    if (actual.get("N"), actual.get("E"), actual.get("G")) != (expected_nodes, expected_edges, expected_graphs):
        raise RuntimeError(f"{dataset}: prepared input geometry is not the complete canonical graph")
    for key, path, digest_key in (("bundle", bundle_path, "bundle_sha256"), ("metadata", metadata_path, "metadata_sha256")):
        digest = sha256_file(path)
        if receipt.get(digest_key) != digest:
            raise RuntimeError(f"{dataset}: prepare receipt does not bind the actual {key} file")
    if metadata.get("bundle", {}).get("sha256") != receipt.get("bundle_sha256"):
        raise RuntimeError(f"{dataset}: real-input metadata does not bind the prepared bundle")
    if receipt.get("actual") != actual:
        raise RuntimeError(f"{dataset}: prepare receipt geometry differs from real-input metadata")
    if receipt.get("quantization_manifest_sha256") != sha256_file(quant_manifest_path):
        raise RuntimeError(f"{dataset}: prepared input is not bound to the accepted quantization run")
    expected_quant_hashes = {name: item["sha256"] for name, item in quant_manifest["raw_outputs"].items()}
    if receipt.get("quantization_raw_output_hashes") != expected_quant_hashes:
        raise RuntimeError(f"{dataset}: prepared input receipt binds different raw quantization outputs")
    component_ids = [item.get("canonical_id") for item in metadata.get("selected_components", []) if isinstance(item, dict)]
    expected_component_ids = list(range(295)) if dataset == "ppi" else [0]
    if component_ids != expected_component_ids:
        raise RuntimeError(f"{dataset}: selected components do not cover the full required graph scope")
    node_ptr = metadata.get("node_ptr")
    edge_ptr = metadata.get("edge_ptr")
    if not isinstance(node_ptr, list) or not isinstance(edge_ptr, list) or len(node_ptr) != expected_graphs + 1 or len(edge_ptr) != expected_graphs + 1:
        raise RuntimeError(f"{dataset}: prepared graph boundaries are missing or incomplete")
    if node_ptr[0] != 0 or node_ptr[-1] != expected_nodes or edge_ptr[0] != 0 or edge_ptr[-1] != expected_edges or \
            any(right <= left for left, right in zip(node_ptr, node_ptr[1:])) or \
            any(right <= left for left, right in zip(edge_ptr, edge_ptr[1:])):
        raise RuntimeError(f"{dataset}: prepared graph boundaries do not partition all nodes and edges")
    log_path_value = receipt.get("prepare_log_path")
    log_sha = receipt.get("prepare_log_sha256")
    log_path: Path | None = None
    if isinstance(log_path_value, str) and log_path_value:
        rel = Path(log_path_value)
        if rel.is_absolute() or ".." in rel.parts:
            raise RuntimeError(f"{dataset}: prepare log path escapes the supplementary root")
        candidate = results_root.parent / rel
        if candidate.is_file() and results_root.parent.resolve() in candidate.resolve().parents:
            log_path = candidate.resolve()
    if log_path is None or not _is_sha(log_sha) or sha256_file(log_path) != log_sha:
        raise RuntimeError(f"{dataset}: preparation log is missing or differs from its receipt")
    context_provenance = quant_manifest.get("context_provenance")
    if not isinstance(context_provenance, dict):
        raise RuntimeError(f"{dataset}: quantization run omits frozen context provenance")
    context_value = context_provenance.get("context_manifest_path")
    if not isinstance(context_value, str) or not context_value:
        raise RuntimeError(f"{dataset}: quantization context manifest path is missing")
    context_path = Path(context_value)
    if not context_path.is_absolute():
        context_path = results_root.parent / context_path
    try:
        context_path = context_path.resolve(strict=True)
        supplement_root = results_root.parent.resolve(strict=True)
        context_relative = context_path.relative_to(supplement_root).as_posix()
    except (FileNotFoundError, ValueError) as error:
        raise RuntimeError(f"{dataset}: frozen context manifest is missing or outside the supplementary root") from error
    context_sha = _require_sha(context_provenance.get("context_manifest_sha256"), f"{dataset} context manifest")
    if not context_path.is_file() or context_path.is_symlink() or sha256_file(context_path) != context_sha:
        raise RuntimeError(f"{dataset}: frozen context manifest hash is invalid")
    if context_provenance.get("snapshot_id") != context_path.parent.name:
        raise RuntimeError(f"{dataset}: context snapshot ID does not match its frozen directory")
    edge_provenance = _validate_edge_count_provenance(
        dataset, quant_manifest, results_root, quant_manifest_path, context_path,
        str(context_provenance["snapshot_id"]),
    )
    if results_root.resolve() in log_path.parents:
        prepare_log_report_relative = log_path.relative_to(results_root.resolve()).as_posix()
    else:
        prepare_log_report_relative = (Path("..") / log_path.relative_to(results_root.parent.resolve())).as_posix()
    return {
        "directory": directory, "bundle_path": bundle_path, "metadata_path": metadata_path,
        "receipt_path": receipt_path, "metadata": metadata, "receipt": receipt,
        "bundle_sha256": receipt["bundle_sha256"], "metadata_sha256": receipt["metadata_sha256"],
        "witness_sha256": _require_sha(metadata.get("witness_sha256"), f"{dataset} input witness"),
        "source_manifest_sha256": _require_sha(metadata.get("source_manifest_sha256"), f"{dataset} input source manifest"),
        "prepare_log_path": log_path,
        "prepare_log_relative": log_path.relative_to(results_root.parent.resolve()).as_posix(),
        "prepare_log_report_relative": prepare_log_report_relative,
        "prepare_receipt_sha256": sha256_file(receipt_path),
        "prepare_receipt_relative": (Path("inputs") / dataset / "prepare_receipt.json").as_posix(),
        "bundle_relative": (Path("inputs") / dataset / "real_input.bin").as_posix(),
        "metadata_relative": (Path("inputs") / dataset / "metadata.json").as_posix(),
        "context_manifest_relative": context_relative,
        "context_manifest_sha256": context_sha,
        "context_snapshot_id": context_provenance["snapshot_id"],
        "edge_count_provenance": edge_provenance,
    }


def _attempt_summary(cell_root: Path, manifest: dict[str, Any], selected_proof_path: Path,
                     selected_state_path: Path, selected_state_sha: str) -> tuple[str, int, int, str, list[dict[str, Any]]]:
    selected_id = str(manifest.get("selected_attempt") or manifest.get("selected_attempt_id") or selected_proof_path.parent.name)
    state_list: list[tuple[str, dict[str, Any]]] = []
    state_paths: dict[str, Path] = {}
    attempts_root = cell_root / "attempts"
    if attempts_root.is_dir():
        for attempt_dir in sorted(attempts_root.glob("attempt_*")):
            state_path = attempt_dir / "attempt_state.json"
            if not state_path.is_file():
                raise RuntimeError(f"attempt history is incomplete: {state_path} is missing")
            try:
                state_list.append((state_path.parent.name, _read_json(state_path)))
                state_paths[state_path.parent.name] = state_path.resolve()
            except Exception as error:
                raise RuntimeError(f"cannot validate attempt state {state_path}: {error}") from error
    if not state_list:
        state_path_value = manifest.get("attempt_state_path")
        if state_path_value:
            state_path, _ = _contained_file(cell_root, state_path_value, "attempt state")
            state_list.append((state_path.parent.name, _read_json(state_path)))
    if not state_list:
        # A controller manifest may carry the complete history inline.
        history = manifest.get("attempt_history")
        if not isinstance(history, list) or not history:
            raise RuntimeError("attempt history/state is missing; retry and resume provenance cannot be audited")
        state_list = [(str(item.get("attempt_id", index + 1)), item) for index, item in enumerate(history) if isinstance(item, dict)]
    failed = 0
    failed_records: list[dict[str, Any]] = []
    supplement_root = cell_root.parents[4].resolve()

    def attempt_log(state: dict[str, Any], path_key: str, sha_key: str) -> tuple[str, str]:
        value = state.get(path_key)
        if not isinstance(value, str) or not value:
            return "", ""
        relative = Path(value)
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"attempt history {path_key} escapes the supplementary root")
        candidate = supplement_root / relative
        if candidate.is_symlink():
            raise RuntimeError(f"attempt history {path_key} must not be a symlink")
        try:
            resolved = candidate.resolve(strict=True)
        except FileNotFoundError:
            return relative.as_posix(), ""
        if supplement_root not in resolved.parents or not resolved.is_file():
            raise RuntimeError(f"attempt history {path_key} is not a regular file below the supplementary root")
        actual_sha = sha256_file(resolved)
        recorded_sha = state.get(sha_key)
        if recorded_sha is not None and recorded_sha != actual_sha:
            raise RuntimeError(f"attempt history {path_key} digest does not match its saved log")
        return relative.as_posix(), actual_sha

    for attempt_id, state in state_list:
        status = str(state.get("status", "")).upper()
        if status in {"FAILED", "INTERRUPTED", "PROVE_FAILED", "VERIFY_FAILED", "REJECTED"} or \
                "FAILED" in status or "INTERRUPTED" in status or "REJECTED" in status:
            failed += 1
            prove_log_path, prove_log_sha = attempt_log(state, "prove_log_path", "prove_log_sha256")
            verify_log_path, verify_log_sha = attempt_log(state, "verify_log_path", "verify_log_sha256")
            state_path = state_paths.get(attempt_id)
            state_relative = state_path.relative_to(cell_root.resolve()).as_posix() if state_path else ""
            failed_records.append({
                "attempt_id": attempt_id,
                "status": status,
                "failure_reason": state.get("failure_reason", state.get("error", "")),
                "prove_exit_code": state.get("prove_exit_code"),
                "verify_exit_code": state.get("verify_exit_code"),
                "attempt_state_path": state_relative,
                "attempt_state_sha256": sha256_file(state_paths[attempt_id]) if state_paths.get(attempt_id) else "",
                "prove_log_path": prove_log_path,
                "prove_log_sha256": prove_log_sha,
                "verify_log_path": verify_log_path,
                "verify_log_sha256": verify_log_sha,
            })
    count = len(state_list)
    if manifest.get("attempt_count") is not None and int(manifest["attempt_count"]) != count:
        raise RuntimeError("cell manifest attempt_count disagrees with attempt_state.json history")
    if manifest.get("failed_attempt_count") is not None and int(manifest["failed_attempt_count"]) != failed:
        raise RuntimeError("cell manifest failed_attempt_count disagrees with attempt_state.json history")
    if count < 1:
        raise RuntimeError("attempt history is empty")
    proof_attempt = selected_proof_path.parent.name
    if selected_id != proof_attempt:
        raise RuntimeError(f"selected attempt {selected_id!r} does not match artifact directory {proof_attempt!r}")
    if selected_state_path.resolve() != state_paths.get(selected_id) or sha256_file(selected_state_path) != selected_state_sha:
        raise RuntimeError("cell manifest selected attempt-state path/hash does not match the chosen proof attempt")
    history = manifest.get("attempt_history")
    if not isinstance(history, list) or len(history) != count:
        raise RuntimeError("cell manifest does not include the complete attempt history")
    for item in history:
        if not isinstance(item, dict) or not isinstance(item.get("attempt_path"), str):
            raise RuntimeError("cell manifest contains an invalid attempt-history entry")
        attempt_dir = cell_root / item["attempt_path"]
        try:
            resolved_attempt = attempt_dir.resolve(strict=True)
            resolved_cell = cell_root.resolve(strict=True)
        except FileNotFoundError as error:
            raise RuntimeError("attempt-history directory is missing") from error
        if resolved_cell not in resolved_attempt.parents:
            raise RuntimeError("attempt-history path escapes its cell directory")
        state_path = resolved_attempt / "attempt_state.json"
        if not state_path.is_file() or item.get("attempt_state_sha256") != sha256_file(state_path):
            raise RuntimeError("attempt-history state hash does not match the saved attempt record")
        state = _read_json(state_path)
        if item.get("status") != state.get("status") or item.get("attempt") != state.get("attempt"):
            raise RuntimeError("attempt-history status or ID does not match attempt_state.json")
        if item.get("failure_reason") != state.get("failure_reason") or \
                item.get("prove_exit_code") != state.get("prove_exit_code") or \
                item.get("verify_exit_code") != state.get("verify_exit_code") or \
                item.get("seed_sha256") != state.get("seed_sha256") or \
                item.get("prove_log_path") != state.get("prove_log_path") or \
                item.get("prove_log_sha256") != state.get("prove_log_sha256") or \
                item.get("verify_log_path") != state.get("verify_log_path") or \
                item.get("verify_log_sha256") != state.get("verify_log_sha256"):
            raise RuntimeError("attempt-history failure/exit details do not match attempt_state.json")
    if selected_id not in {item[0] for item in state_list} and not all(str(item.get("attempt_id", "")) != selected_id for _, item in state_list):
        raise RuntimeError("selected attempt id is inconsistent with attempt history")
    selected_state = next((item for attempt_id, item in state_list if attempt_id == selected_id or
                           str(item.get("attempt_id", "")) == selected_id), None)
    if selected_state is None or str(selected_state.get("status", "")).upper() not in {"SUCCESS", "SUCCEEDED", "VERIFY_OK", "COMPLETE", "COMPLETED"}:
        raise RuntimeError("selected proof attempt is not recorded as independently verified and complete")
    resume_scope = str(manifest.get("resume_scope", ""))
    if not resume_scope:
        if count == 1:
            resume_scope = "single_attempt"
        else:
            resume_scope = "attempts=" + ",".join(attempt_id for attempt_id, _ in state_list)
    return selected_id, count, failed, resume_scope, failed_records


def _load_formal_cell(experiment: str, dataset: str, scheme: str, results_root: Path,
                      logs_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    cell_rel = Path("formal") / experiment / dataset / scheme
    cell_root = results_root / cell_rel
    manifest_path = cell_root / "cell_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"cell manifest is missing: {manifest_path}")
    manifest = _read_json(manifest_path)
    if manifest.get("schema") != "zkgat.supplementary.formal_cell.v1":
        raise RuntimeError("cell manifest schema is unsupported")
    if manifest.get("experiment") != experiment or manifest.get("dataset") != dataset or manifest.get("scheme") != scheme:
        raise RuntimeError("cell manifest experiment/dataset/scheme identity mismatch")
    if manifest.get("status") not in {"SUCCESS", "SUCCEEDED"}:
        raise RuntimeError(f"cell status is not successful: {manifest.get('status')!r}")
    if int(manifest.get("graph_count", 0)) != EXPECTED_GRAPHS[dataset]:
        raise RuntimeError(f"expected a complete {EXPECTED_GRAPHS[dataset]}-graph statement")
    expected_nodes, expected_width = EXPECTED_SHAPES[dataset]
    if (manifest.get("node_count"), manifest.get("edge_count"), manifest.get("width")) != \
            (expected_nodes, EXPECTED_EDGES[dataset], 8):
        raise RuntimeError("cell manifest does not cover the complete canonical node/edge graph at width d=8")

    proof_path, proof_rel, proof_sha = _manifest_artifact(
        cell_root, manifest, "proof", "proof_path", ("proof_sha256",)
    )
    statement_path, statement_rel, statement_sha = _manifest_artifact(
        cell_root, manifest, "statement", "statement_path", ("statement_sha256",)
    )
    prove_path, prove_rel, prove_file_sha = _manifest_artifact(
        cell_root, manifest, "prove_receipt", "prove_receipt_path", ("prove_receipt_sha256", "prove_receipt_file_sha256")
    )
    verify_path, verify_rel, verify_file_sha = _manifest_artifact(
        cell_root, manifest, "verify_receipt", "verify_receipt_path", ("verify_receipt_sha256", "verify_receipt_file_sha256")
    )
    attempt_state_path, attempt_state_rel, attempt_state_sha = _manifest_artifact(
        cell_root, manifest, "attempt_state", "attempt_state_path", ("attempt_state_sha256",)
    )
    prove_log, prove_log_rel, _ = _manifest_log(
        cell_root, logs_root, manifest, "prove_log", "prove_log_path", "prove_log_sha256"
    )
    verify_log, verify_log_rel, _ = _manifest_log(
        cell_root, logs_root, manifest, "verify_log", "verify_log_path", "verify_log_sha256"
    )
    prove = _read_json(prove_path)
    verify = _read_json(verify_path)
    envelope = _read_json(statement_path)
    attempt_state = _read_json(attempt_state_path)
    prepared = _load_prepared_input(dataset, results_root)
    build_info = _load_protocol_build_provenance(results_root.parent.resolve(), manifest)
    if proof_path.stat().st_size <= 0:
        raise RuntimeError("proof artifact is empty")
    prove_log_lines = prove_log.read_text(encoding="utf-8", errors="replace").splitlines()
    verify_log_lines = verify_log.read_text(encoding="utf-8", errors="replace").splitlines()
    if not any(line.strip() == "EXIT_CODE 0" for line in prove_log_lines):
        raise RuntimeError("Prove log does not record an actual successful process exit")
    if verify_log.stat().st_size == 0 or not any(
        line.strip() == "VERIFY_OK" for line in verify_log.read_text(encoding="utf-8", errors="replace").splitlines()
    ):
        raise RuntimeError("independent Verify log does not contain the success marker VERIFY_OK")
    if not any(line.strip() == "EXIT_CODE 0" for line in verify_log_lines):
        raise RuntimeError("independent Verify log does not record an actual zero process exit")
    if manifest.get("verify_status") != "VERIFY_OK" or manifest.get("verify_marker") != "VERIFY_OK" or \
            manifest.get("verify_exit_code") != 0 or manifest.get("prove_exit_code") != 0:
        raise RuntimeError("controller did not record successful Prove and VERIFY_OK with exit code zero")
    if prove.get("format") != "zkgat_supplementary_prove_receipt_v1" or prove.get("status") != "proof_generated" or \
            verify.get("format") != "zkgat_supplementary_verify_receipt_v1":
        raise RuntimeError("native prove or independent Verify receipt format is unsupported")
    if envelope.get("format") != "zkgat_supplementary_statement_envelope_v1":
        raise RuntimeError("statement envelope format is unsupported")

    native = envelope.get("native_statement")
    inventory = envelope.get("inventory")
    security = envelope.get("security_budget")
    if not isinstance(native, dict) or not isinstance(inventory, dict) or not isinstance(security, dict):
        raise RuntimeError("statement envelope omits native statement, inventory, or security ledger")
    # The native v8 statement stores dimensions under ``workload`` and SRS
    # identity under ``srs``.  Normalize those fields locally for the
    # cross-artifact checks below; do not mutate or rewrite the signed input.
    workload = native.get("workload")
    native_srs = native.get("srs")
    if not isinstance(workload, dict) or not isinstance(native_srs, dict):
        raise RuntimeError("native public statement omits its workload or SRS record")
    native = dict(native)
    native.update({
        "nodes": workload.get("nodes"),
        "edges": workload.get("edges"),
        "graphs": workload.get("graphs"),
        "width": workload.get("width"),
        "srs_id": native_srs.get("id"),
        "srs_manifest_sha256": native_srs.get("manifest_sha256"),
    })
    srs_preflight_path, srs_preflight_sha, srs_max_range_bits = _validate_srs_preflight(
        dataset, results_root, manifest, attempt_state, prepared, prove, verify, native
    )
    score_source_path, score_source_sha, score_source_receipt_path, score_source_receipt_sha, score_source_semantic_sha, \
        score_source_producer_path, score_source_producer_sha, score_source_producer_recorded_path, \
        score_source_log_path, score_source_log_sha = \
        _validate_canonical_score_source(
            dataset, results_root, manifest, attempt_state, prepared, prove, verify, envelope, build_info
        )
    scheme_id = envelope.get("scheme_id")
    if manifest.get("scheme_id") != scheme_id:
        raise RuntimeError("cell manifest scheme_id does not match the native statement envelope")
    digest_pairs = (
        ("experiment", experiment), ("scheme", scheme), ("scheme_id", scheme_id),
    )
    for key, expected in digest_pairs:
        for source, record in (("statement", envelope), ("Prove", prove), ("Verify", verify)):
            if record.get(key) != expected:
                raise RuntimeError(f"{source} receipt/envelope {key} identity mismatch")
    for source, record in (("Prove", prove), ("Verify", verify)):
        if record.get("dataset") != dataset:
            raise RuntimeError(f"{source} receipt dataset identity mismatch")
    if native.get("dataset") != dataset:
        raise RuntimeError("native statement is bound to a different dataset")

    for key, expected in (("proof_sha256", proof_sha), ("statement_sha256", statement_sha)):
        if prove.get(key) != expected or verify.get(key) != expected:
            raise RuntimeError(f"native Prove/Verify receipt {key} does not match the artifact")
    if int(prove.get("proof_size_bytes", -1)) != proof_path.stat().st_size or \
            int(verify.get("proof_size_bytes", -1)) != proof_path.stat().st_size:
        raise RuntimeError("receipt proof size does not match the actual proof artifact")
    for key in ("inventory_sha256", "security_budget_sha256"):
        value = _require_sha(envelope.get(key), f"statement envelope {key}")
        if prove.get(key) != value or verify.get(key) != value:
            raise RuntimeError(f"Prove and Verify receipts do not bind statement {key}")
    if prove.get("real_input") is not True or prove.get("backend") != "cuda" or prove.get("actual_cuda") is not True:
        raise RuntimeError("formal cell did not certify a real CUDA proof run")
    if prove.get("layer") != 0 or prove.get("head") != 0 or prove.get("formal_head_width") != 8 or prove.get("width") != 8:
        raise RuntimeError("formal cell does not cover first hidden layer, head 0, width d=8")
    if manifest.get("backend") != "cuda" or manifest.get("device") is None:
        raise RuntimeError("cell manifest omits the formal CUDA device")

    for field, expected in (
        ("real_input_bundle_sha256", prepared["bundle_sha256"]),
        ("real_input_metadata_sha256", prepared["metadata_sha256"]),
    ):
        if manifest.get(field) != expected or prove.get(field) != expected or verify.get(field) != expected:
            raise RuntimeError(f"cell/Prove/Verify provenance does not match prepared input {field}")
    native_real_input = native.get("real_input")
    if not isinstance(native_real_input, dict):
        raise RuntimeError("native public statement omits its prepared-input provenance")
    for field, expected in (
        ("source_manifest_sha256", prepared["source_manifest_sha256"]),
        ("bundle_sha256", prepared["bundle_sha256"]),
        ("metadata_sha256", prepared["metadata_sha256"]),
    ):
        if native_real_input.get(field) != expected:
            raise RuntimeError(f"native statement does not bind prepared input {field}")
    # Verify receipts intentionally contain bundle and metadata identities but
    # do not repeat the source-manifest digest; the Prove receipt and native
    # public statement bind that digest instead.
    if manifest.get("source_manifest_sha256") != prepared["source_manifest_sha256"] or \
            prove.get("source_manifest_sha256") != prepared["source_manifest_sha256"]:
        raise RuntimeError("cell/Prove provenance does not match prepared input source_manifest_sha256")
    for field in ("source_relation_sha256", "source_score_sha256", "pair_input_commitment_sha256"):
        value = _require_sha(prove.get(field), f"Prove receipt {field}")
        if manifest.get(field) != value or verify.get(field) != value:
            raise RuntimeError(f"cell/Prove/Verify provenance does not match {field}")
    if prove.get("real_input_witness_sha256") != prepared["witness_sha256"] or \
            attempt_state.get("seed_sha256") != manifest.get("witness_seed_sha256"):
        raise RuntimeError("Prove receipt or selected attempt does not bind the prepared witness/seed")
    for field, expected in (
        ("real_input_path", prepared["bundle_path"]),
        ("real_input_metadata_path", prepared["metadata_path"]),
    ):
        actual_path = Path(str(manifest.get(field, "")))
        try:
            same_path = actual_path.resolve(strict=True) == expected.resolve(strict=True)
        except FileNotFoundError:
            same_path = False
        if not same_path:
            raise RuntimeError(f"cell manifest {field} does not point to the prepared read-only input")
    if manifest.get("context_snapshot_id") != prepared["context_snapshot_id"]:
        raise RuntimeError("formal cell context snapshot differs from the quantization context")
    context_sha = prepared["context_manifest_sha256"]
    if manifest.get("context_manifest_sha256") != context_sha or attempt_state.get("context_manifest_sha256") != context_sha:
        raise RuntimeError("formal cell source-context hash differs from the quantization context")
    attempt_number = attempt_state.get("attempt")
    selected_attempt_name = f"attempt_{int(attempt_number):04d}" if isinstance(attempt_number, int) else ""
    if attempt_state.get("status") != "SUCCESS" or selected_attempt_name != manifest.get("selected_attempt") or \
            attempt_state.get("prove_exit_code") != 0 or attempt_state.get("verify_exit_code") != 0 or \
            attempt_state.get("verify_marker") != "VERIFY_OK":
        raise RuntimeError("selected attempt state does not certify the successful selected attempt")
    if attempt_state.get("binary_sha256") != manifest.get("binary_sha256") or \
            attempt_state.get("source_fingerprint") != manifest.get("orchestrator_source_fingerprint") or \
            attempt_state.get("seed_sha256") != manifest.get("witness_seed_sha256") or \
            attempt_state.get("real_input_bundle_sha256") != prepared["bundle_sha256"] or \
            attempt_state.get("real_input_metadata_sha256") != prepared["metadata_sha256"] or \
            attempt_state.get("srs_manifest_sha256") != manifest.get("srs_manifest_sha256") or \
            attempt_state.get("backend") != manifest.get("backend") or attempt_state.get("device") != manifest.get("device") or \
            attempt_state.get("context_snapshot_id") != manifest.get("context_snapshot_id") or \
            attempt_state.get("protocol_build_manifest_path") != manifest.get("protocol_build_manifest_path") or \
            attempt_state.get("protocol_build_manifest_sha256") != manifest.get("protocol_build_manifest_sha256") or \
            attempt_state.get("protocol_selected_build_path") != manifest.get("protocol_selected_build_path") or \
            attempt_state.get("protocol_selected_build_sha256") != manifest.get("protocol_selected_build_sha256") or \
            attempt_state.get("protocol_source_manifest_path") != manifest.get("protocol_source_manifest_path") or \
            attempt_state.get("protocol_source_manifest_sha256") != manifest.get("protocol_source_manifest_sha256") or \
            attempt_state.get("canonical_score_source_path") != manifest.get("canonical_score_source_path") or \
            attempt_state.get("canonical_score_source_sha256") != manifest.get("canonical_score_source_sha256") or \
            attempt_state.get("canonical_score_source_receipt_path") != manifest.get("canonical_score_source_receipt_path") or \
            attempt_state.get("canonical_score_source_receipt_sha256") != manifest.get("canonical_score_source_receipt_sha256") or \
            attempt_state.get("canonical_score_source_semantic_sha256") != manifest.get("canonical_score_source_semantic_sha256") or \
            attempt_state.get("canonical_score_source_producer_path") not in (None, manifest.get("canonical_score_source_producer_path")) or \
            attempt_state.get("canonical_score_source_producer_sha256") not in (None, manifest.get("canonical_score_source_producer_sha256")) or \
            attempt_state.get("canonical_score_source_log_path") != manifest.get("canonical_score_source_log_path") or \
            attempt_state.get("canonical_score_source_log_sha256") != manifest.get("canonical_score_source_log_sha256"):
        raise RuntimeError("selected attempt state conflicts with cell binary/source/seed/input/SRS provenance")
    selected_hash_pairs = (
        ("proof_sha256", proof_sha), ("statement_sha256", statement_sha),
        ("prove_receipt_sha256", prove_file_sha), ("verify_receipt_sha256", verify_file_sha),
        ("prove_log_sha256", sha256_file(prove_log)), ("verify_log_sha256", sha256_file(verify_log)),
    )
    if any(attempt_state.get(state_key) != expected for state_key, expected in selected_hash_pairs):
        raise RuntimeError("selected attempt state does not bind every selected artifact and log digest")

    dimension_keys = {"nodes": "node_count", "edges": "edge_count", "graphs": "graph_count", "width": "width"}
    for receipt_name, record in (("Prove", prove), ("Verify", verify), ("native statement", native)):
        for source_key, manifest_key in dimension_keys.items():
            if record.get(source_key) != manifest.get(manifest_key):
                raise RuntimeError(f"{receipt_name} receipt {source_key} does not match cell manifest")
    if native.get("graphs") != EXPECTED_GRAPHS[dataset]:
        raise RuntimeError("native public statement does not cover the required full graph count")
    if dataset == "ppi" and (native.get("nodes") != 56944 or native.get("edges") != 850576):
        raise RuntimeError("PPI proof does not cover the complete 295-graph N=56944,E=850576 input")
    if native.get("width") != 8:
        raise RuntimeError("native public statement width is not eight")

    for key in ("real_input_bundle_sha256", "real_input_metadata_sha256", "source_relation_sha256",
                "source_score_sha256", "pair_input_commitment_sha256", "srs_manifest_sha256"):
        value = _require_sha(prove.get(key), f"Prove receipt {key}")
        if verify.get(key) != value:
            raise RuntimeError(f"independent Verify receipt does not bind {key}")
        if key in native and native.get(key) != value:
            raise RuntimeError(f"native public statement does not bind {key}")
    for key in ("srs_id",):
        if not prove.get(key) or verify.get(key) != prove.get(key):
            raise RuntimeError(f"Prove and Verify receipts disagree on {key}")
    if prove.get("srs_id") != native.get("srs_id") or prove.get("srs_manifest_sha256") != native.get("srs_manifest_sha256"):
        raise RuntimeError("native statement SRS identity differs from the run receipts")
    if manifest.get("srs_id") != prove.get("srs_id") or manifest.get("srs_manifest_sha256") != prove.get("srs_manifest_sha256"):
        raise RuntimeError("cell manifest SRS identity differs from the run receipts")

    if security.get("target_bits") != 120 or security.get("field_bound_bits") != 254 or \
            security.get("meets_target") is not True or security.get("bound_kind") != "conservative_exact":
        raise RuntimeError("scheme security ledger does not certify the exact 120-bit target")
    if int(security.get("fiat_shamir_query_budget_max", 0)) != 1 << 20:
        raise RuntimeError("security ledger does not use the required 2^20 Fiat-Shamir query budget")
    total_assumption_terms = int(security.get("total_128bit_assumption_terms", 0))
    if total_assumption_terms <= 0:
        raise RuntimeError("security ledger omits its assumed 128-bit computational terms")

    commit_ms = float(prove.get("commitment_time_ms", -1))
    prove_ms = float(prove.get("prove_time_ms", -1))
    verify_ms = float(verify.get("verify_time_ms", -1))
    if any(not math.isfinite(value) or value < 0 for value in (commit_ms, prove_ms, verify_ms)):
        raise RuntimeError("formal Prove/Verify receipt contains an invalid timing")
    if any(value <= 0 for value in (commit_ms, prove_ms, verify_ms)):
        raise RuntimeError("formal Prove/Verify measurements must be positive to support complete comparison ratios")
    if verify.get("accepted") is not True:
        raise RuntimeError("native independent Verify receipt did not accept the proof")
    manifest_measurements = {
        "proof_size_bytes": proof_path.stat().st_size,
        "commit_time_s": commit_ms / 1000.0,
        "prove_time_s": prove_ms / 1000.0,
        "verify_time_s": verify_ms / 1000.0,
    }
    for key, expected in manifest_measurements.items():
        recorded = manifest.get(key)
        if isinstance(expected, int):
            if recorded != expected:
                raise RuntimeError(f"cell manifest {key} does not match the native artifact/receipt")
        elif not isinstance(recorded, (int, float)) or not math.isclose(float(recorded), expected, rel_tol=0, abs_tol=1e-15):
            raise RuntimeError(f"cell manifest {key} does not match the native receipt")
    commitment_labels = inventory.get("commitments")
    opening_groups = inventory.get("opening_groups")
    if not isinstance(commitment_labels, list) or not all(isinstance(label, str) and label for label in commitment_labels) or \
            len(commitment_labels) != len(set(commitment_labels)):
        raise RuntimeError("statement inventory commitment labels are missing, invalid, or duplicated")
    if not isinstance(opening_groups, list) or not opening_groups:
        raise RuntimeError("statement inventory opening groups are missing")
    opening_labels: set[str] = set()
    actual_fold_sum = 0
    for group in opening_groups:
        if not isinstance(group, dict) or not isinstance(group.get("label"), str) or \
                not isinstance(group.get("fold_degree"), int) or group["fold_degree"] < 0 or \
                not isinstance(group.get("members"), list) or not group["members"]:
            raise RuntimeError("statement inventory contains an invalid opening group")
        if group["label"] in opening_labels or not all(member in commitment_labels for member in group["members"]):
            raise RuntimeError("statement inventory has duplicate opening labels or references unknown commitments")
        if len(group["members"]) != group["fold_degree"] + 1:
            raise RuntimeError("opening group member count does not match its fold degree")
        opening_labels.add(group["label"])
        actual_fold_sum += group["fold_degree"]
    if int(prove.get("commitment_count", -1)) != len(commitment_labels) or \
            int(verify.get("commitment_count", -1)) != len(commitment_labels):
        raise RuntimeError("receipt commitment count does not match the envelope inventory")
    if manifest.get("commitment_count") != len(commitment_labels):
        raise RuntimeError("cell manifest commitment count does not match envelope inventory")
    if int(prove.get("opening_group_count", -1)) != len(opening_groups) or \
            int(verify.get("opening_group_count", -1)) != len(opening_groups):
        raise RuntimeError("receipt opening count does not match the envelope inventory")
    if int(security.get("opening_group_count", -1)) != len(opening_groups):
        raise RuntimeError("security ledger opening count does not match the envelope inventory")
    if manifest.get("opening_group_count") != len(opening_groups):
        raise RuntimeError("cell manifest opening count does not match envelope inventory")
    commitment_count = len(commitment_labels)
    opening_count = len(opening_groups)
    fold_sum = int(inventory.get("fold_degree_sum", -1))
    if fold_sum != actual_fold_sum:
        raise RuntimeError("inventory fold-degree total does not equal the sum of its opening groups")
    if int(prove.get("opening_fold_degree_sum", -1)) != fold_sum or \
            int(verify.get("opening_fold_degree_sum", -1)) != fold_sum or \
            int(security.get("opening_fold_numerator", -1)) != fold_sum:
        raise RuntimeError("receipt/security opening fold total differs from the inventory")

    row: dict[str, Any] = {
        "experiment": experiment, "dataset": dataset, "scheme": scheme, "status": "VERIFY_OK",
        "node_count": int(native["nodes"]),
        "raw_edge_count": prepared["edge_count_provenance"]["raw_edge_count"],
        "normalized_edge_count": int(native["edges"]), "edge_count": int(native["edges"]),
        "graph_count": int(native["graphs"]), "width": int(native["width"]),
        "layer": 0, "head": 0, "formal_head_width": 8,
        "commit_time_s": commit_ms / 1000.0, "prove_time_s": prove_ms / 1000.0,
        "verify_time_s": verify_ms / 1000.0, "proof_size_bytes": proof_path.stat().st_size,
        "statement_size_bytes": statement_path.stat().st_size,
        "proof_sha256": proof_sha, "statement_sha256": statement_sha,
        "inventory_sha256": envelope["inventory_sha256"], "security_budget_sha256": envelope["security_budget_sha256"],
        "commitment_count": commitment_count, "opening_group_count": opening_count,
        "opening_claim_count": sum(len(group["members"]) for group in opening_groups),
        "opening_fold_degree_sum": fold_sum, "lookup_argument_count": "", "logical_lookup_positions": "",
        "tuple_width": "", "edge_feature_witnesses_per_edge": "", "edge_feature_witness_count": "",
        "edge_score_witnesses_per_edge": "", "edge_score_witness_count": "", "source_commitment_count": "",
        "auxiliary_polynomial_count": "", "auxiliary_commitment_count": "", "sum_argument_count": "",
        "logical_sum_equation_count": "", "physical_prefix_state_count": "",
        "logical_accumulation_states": "", "original_source_polynomials": "", "derived_aggregate_polynomials": "",
        "psq_auxiliary_polynomials": "", "route_auxiliary_polynomials": "", "mixing_polynomials": "",
        "srs_id": prove["srs_id"], "srs_manifest_sha256": prove["srs_manifest_sha256"],
        "srs_preflight_path": srs_preflight_path, "srs_preflight_sha256": srs_preflight_sha,
        "srs_max_range_bits": srs_max_range_bits,
        "canonical_score_source_path": score_source_path, "canonical_score_source_sha256": score_source_sha,
        "canonical_score_source_receipt_path": score_source_receipt_path,
        "canonical_score_source_receipt_sha256": score_source_receipt_sha,
        "canonical_score_source_semantic_sha256": score_source_semantic_sha,
        "canonical_score_source_producer_path": score_source_producer_path,
        "canonical_score_source_producer_sha256": score_source_producer_sha,
        "canonical_score_source_producer_recorded_path": score_source_producer_recorded_path,
        "canonical_score_source_log_path": score_source_log_path,
        "canonical_score_source_log_sha256": score_source_log_sha,
        "real_input_bundle_sha256": prove["real_input_bundle_sha256"],
        "real_input_metadata_sha256": prove["real_input_metadata_sha256"],
        "real_input_witness_sha256": prove["real_input_witness_sha256"],
        "source_relation_sha256": prove["source_relation_sha256"], "source_score_sha256": prove["source_score_sha256"],
        "pair_input_commitment_sha256": prove["pair_input_commitment_sha256"],
        "checkpoint_bundle_sha256": _require_sha(prove.get("checkpoint_bundle_sha256"), "checkpoint bundle"),
        "source_manifest_sha256": _require_sha(prove.get("source_manifest_sha256"), "source manifest"),
        "security_target_bits": security["target_bits"], "field_bound_bits": security["field_bound_bits"],
        "total_128bit_assumption_terms": total_assumption_terms, "backend": prove["backend"],
        "device": int(manifest["device"]), "actual_cuda": prove["actual_cuda"],
        "binary_path": build_info["binary_path"],
        "binary_sha256": build_info["binary_sha256"],
        "source_fingerprint": build_info["protocol_source_fingerprint"],
        "orchestrator_source_fingerprint": _require_sha(manifest.get("orchestrator_source_fingerprint"), "orchestrator source fingerprint"),
        "protocol_build_manifest_path": build_info["build_manifest_path"],
        "protocol_build_manifest_sha256": build_info["build_manifest_sha256"],
        "protocol_source_manifest_path": build_info["source_manifest_path"],
        "protocol_source_manifest_sha256": build_info["source_manifest_sha256"],
        "protocol_selected_build_path": build_info["selected_build_path"],
        "protocol_selected_build_sha256": build_info["selected_build_sha256"],
        "protocol_source_fingerprint": build_info["protocol_source_fingerprint"],
        "native_core_source_tree_sha256": build_info["native_core_source_tree_sha256"],
        "native_core_library_path": build_info["native_core_library_path"],
        "native_core_library_sha256": build_info["native_core_library_sha256"],
        "native_core_provenance_header_path": build_info["native_core_provenance_header_path"],
        "native_core_provenance_header_sha256": build_info["native_core_provenance_header_sha256"],
        "native_core_source_manifest_path": build_info["native_core_source_manifest_path"],
        "native_core_source_manifest_sha256": build_info["native_core_source_manifest_sha256"],
        "native_core_embedded_source_tree_hash": build_info["native_core_embedded_source_tree_hash"],
        "native_core_manifest_file_count": build_info["native_core_manifest_file_count"],
        "native_core_captured_overlap_count": build_info["native_core_captured_overlap_count"],
        "protocol_build_flags": build_info["compile_flags"],
        "compiler_id": build_info["compiler_id"], "compiler_version": build_info["compiler_version"],
        "cuda_version": build_info["cuda_version"], "build_type": build_info["build_type"],
        "link_flags": build_info["link_flags"],
        "source_hash_before_build": build_info["source_hash_before_build"],
        "source_hash_after_build": build_info["source_hash_after_build"],
        "source_stable": build_info["source_stable"],
        "context_snapshot_id": prepared["context_snapshot_id"],
        "context_snapshot_sha256": context_sha,
        "context_manifest_path": prepared["context_manifest_relative"],
        "seed_sha256": _require_sha(manifest.get("witness_seed_sha256"), "witness seed"),
        "selected_attempt_id": "", "attempt_count": 0, "failed_attempt_count": 0, "resume_scope": "",
        "prepare_receipt_path": prepared["prepare_receipt_relative"],
        "prepare_log_path": prepared["prepare_log_report_relative"],
        "prepare_receipt_sha256": prepared["prepare_receipt_sha256"],
        "prepared_bundle_path": prepared["bundle_relative"],
        "prepared_metadata_path": prepared["metadata_relative"],
        "prepared_metadata_sha256": prepared["metadata_sha256"],
        "edge_count_provenance_path": prepared["edge_count_provenance"]["edge_count_provenance_path"],
        "edge_count_provenance_sha256": prepared["edge_count_provenance"]["edge_count_provenance_sha256"],
        "proof_path": (cell_rel / proof_rel).as_posix(), "statement_path": (cell_rel / statement_rel).as_posix(),
        "prove_receipt_path": (cell_rel / prove_rel).as_posix(), "verify_receipt_path": (cell_rel / verify_rel).as_posix(),
        "prove_log_path": prove_log_rel,
        "verify_log_path": verify_log_rel,
        "verify_exit_code": manifest["verify_exit_code"], "verify_status": manifest["verify_status"],
        "verify_marker": manifest["verify_marker"],
    }

    if experiment == "lookup":
        route_count = int(security.get("route_count", 0))
        tuple_width = int(security.get("tuple_width", 0))
        source_labels = [label for label in commitment_labels if label.startswith(("ff/H_node/", "ff/H_edge/"))]
        folded_labels = [label for label in commitment_labels if label in {"ff/H_star_node", "ff/H_star_edge"}]
        route_labels = [label for label in commitment_labels if label.startswith("ff/route/")]
        if len(source_labels) + len(folded_labels) + len(route_labels) != len(commitment_labels):
            raise RuntimeError("lookup inventory contains commitment labels outside the source/fold/route categories")
        source_count = len(source_labels)
        auxiliary_count = len(folded_labels) + len(route_labels)
        route_stems: set[str] = set()
        for label in route_labels:
            parts = label.split("/")
            if parts[:3] != ["ff", "route", "supplementary"]:
                raise RuntimeError("lookup inventory contains a route outside the supplementary scheme namespace")
            stem_parts = parts[:5] if parts[3] == "direct" else parts[:4]
            route_stems.add("/".join(stem_parts))
        if len(route_stems) != route_count:
            raise RuntimeError("lookup security route count differs from commitment-label route inventory")
        if int(security.get("source_commitments", -1)) != source_count or \
                int(security.get("auxiliary_commitments", -1)) != auxiliary_count:
            raise RuntimeError("lookup security source/auxiliary counts differ from actual commitment labels")
        feature_per_edge = int(security.get("edge_feature_witnesses_per_edge", 0))
        score_per_edge = int(security.get("edge_score_witnesses_per_edge", 0))
        expected_profiles = {
            "direct_lookup": {(9, 2, 18, 144, 8, 162, 54)},
            "multi_column_lookup": {(1, 10, 18, 16, 8, 34, 6)},
            # v1 is retained for reading accepted historical artifacts. v2
            # commits all 18 source columns and derives both folded sides
            # linearly after xi; its actual proof inventory is 36/6.
            "feature_folding": {
                (1, 3, 10, 18, 1, 28, 6),
                (1, 3, 18, 18, 8, 36, 6),
            },
        }[scheme]
        observed = (route_count, tuple_width, source_count, auxiliary_count, feature_per_edge, commitment_count, opening_count)
        if observed not in expected_profiles or score_per_edge != 1:
            raise RuntimeError(f"lookup inventory does not match the reviewed {scheme} profile: {observed}")
        if int(prove.get("route_count", route_count)) != route_count:
            raise RuntimeError("Prove receipt route count disagrees with security ledger")
        row.update({
            "lookup_argument_count": route_count,
            "logical_lookup_positions": route_count * (row["node_count"] + row["edge_count"]),
            "tuple_width": tuple_width,
            "edge_feature_witnesses_per_edge": feature_per_edge,
            "edge_feature_witness_count": feature_per_edge * row["edge_count"],
            "edge_score_witnesses_per_edge": score_per_edge,
            "edge_score_witness_count": score_per_edge * row["edge_count"],
            "source_commitment_count": source_count,
            "auxiliary_polynomial_count": auxiliary_count,
            "auxiliary_commitment_count": auxiliary_count,
        })
    else:
        profiles = {
            "independent_verification": (64, 18, 44, 2, 2, 18, 2, 12, 32, 0),
            "independent_batched_kzg": (64, 17, 45, 2, 2, 18, 2, 12, 32, 0),
            "shared_neighborhood": (44, 9, 22, 2, 1, 18, 2, 6, 16, 2),
        }
        (expected_commitments, expected_openings, expected_fold, logical_sum_equations,
         physical_prefix_states, source_poly, aggregate_poly, psq_poly, route_poly, mix_poly) = profiles[scheme]
        if (commitment_count, opening_count, fold_sum) != (expected_commitments, expected_openings, expected_fold):
            raise RuntimeError(f"neighborhood inventory does not match the reviewed {scheme} profile")
        source_labels = [label for label in commitment_labels if label in {"sn/U_edge", "sn/Sum_node"} or
                         label.startswith(("sn/V_edge/", "sn/Hagg_node/"))]
        aggregate_labels = [label for label in commitment_labels if label in {"sn/V_star_edge", "sn/Hagg_star_node"}]
        psq_labels = [label for label in commitment_labels if label.startswith(("sn/psq/", "sn/target_edge/"))]
        route_labels = [label for label in commitment_labels if label.startswith("sn/route/")]
        mixing_labels = [label for label in commitment_labels if label in {"sn/w_edge", "sn/T_node"}]
        category_total = len(source_labels) + len(aggregate_labels) + len(psq_labels) + len(route_labels) + len(mixing_labels)
        if category_total != len(commitment_labels):
            raise RuntimeError("neighborhood inventory contains commitment labels outside the documented categories")
        actual_source_poly, actual_aggregate_poly = len(source_labels), len(aggregate_labels)
        actual_psq_poly, actual_route_poly, actual_mix_poly = len(psq_labels), len(route_labels), len(mixing_labels)
        if (actual_source_poly, actual_aggregate_poly, actual_psq_poly, actual_route_poly, actual_mix_poly) != \
                (source_poly, aggregate_poly, psq_poly, route_poly, mix_poly):
            raise RuntimeError("neighborhood commitment-label categories differ from the reviewed scheme profile")
        actual_sum_arguments = len({"sn/Sum_node", "sn/Hagg_star_node"}.intersection(commitment_labels))
        actual_prefix_states = len([label for label in commitment_labels
                                    if re.fullmatch(r"sn/psq/[^/]+/state", label)])
        if actual_sum_arguments != logical_sum_equations or actual_prefix_states != physical_prefix_states:
            raise RuntimeError(
                "neighborhood logical sum equations/physical PSQ prefix states do not match committed targets "
                f"({actual_sum_arguments}/{actual_prefix_states})"
            )
        if (source_poly, aggregate_poly, psq_poly, route_poly, mix_poly) != (18, 2, {"independent_verification": 12, "independent_batched_kzg": 12, "shared_neighborhood": 6}[scheme], {"independent_verification": 32, "independent_batched_kzg": 32, "shared_neighborhood": 16}[scheme], {"independent_verification": 0, "independent_batched_kzg": 0, "shared_neighborhood": 2}[scheme]):
            raise RuntimeError("neighborhood polynomial profile changed from the declared experiment definition")
        row.update({
            "sum_argument_count": actual_sum_arguments,
            "logical_sum_equation_count": logical_sum_equations,
            "physical_prefix_state_count": physical_prefix_states,
            "logical_accumulation_states": physical_prefix_states * row["edge_count"],
            "source_commitment_count": actual_source_poly,
            "original_source_polynomials": source_poly,
            "derived_aggregate_polynomials": aggregate_poly,
            "psq_auxiliary_polynomials": psq_poly,
            "route_auxiliary_polynomials": route_poly,
            "mixing_polynomials": mix_poly,
            "auxiliary_polynomial_count": aggregate_poly + psq_poly + route_poly + mix_poly,
            "auxiliary_commitment_count": aggregate_poly + psq_poly + route_poly + mix_poly,
        })
    if (row["commitment_count"] != row["source_commitment_count"] + row["auxiliary_commitment_count"]
            if experiment == "lookup" else row["commitment_count"] != row["original_source_polynomials"] + row["auxiliary_polynomial_count"]):
        raise RuntimeError("reported polynomial/commitment categories do not sum to inventory count")

    selected_id, attempt_count, failed_count, resume_scope, failed_records = _attempt_summary(
        cell_root, manifest, proof_path, attempt_state_path, attempt_state_sha
    )
    row.update({"selected_attempt_id": selected_id, "attempt_count": attempt_count,
                "failed_attempt_count": failed_count, "resume_scope": resume_scope})
    tamper_gate = _validate_nonformal_tamper_gate(
        dataset, experiment, scheme, results_root.parent.resolve(strict=True), manifest,
        proof_sha, statement_sha, verify_file_sha, build_info,
        str(prove["srs_id"]), str(prove["srs_manifest_sha256"]),
    )
    detail = {
        "cell_manifest": manifest,
        "manifest_path": (cell_rel / "cell_manifest.json").as_posix(),
        "proof_path": (cell_rel / proof_rel).as_posix(),
        "statement_path": (cell_rel / statement_rel).as_posix(),
        "prove_receipt_path": (cell_rel / prove_rel).as_posix(),
        "verify_receipt_path": (cell_rel / verify_rel).as_posix(),
        "prove_log_path": prove_log_rel,
        "verify_log_path": verify_log_rel,
        "prove_receipt_sha256": prove_file_sha, "verify_receipt_sha256": verify_file_sha,
        "verify_time_includes_parsing": True,
        "security_ledger": security,
        "failed_attempts": failed_records,
        "nonformal_tamper_validation": tamper_gate,
    }
    return row, detail


def collect_formal(results_root: Path, logs_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]],
                                                                  dict[tuple[str, str, str], dict[str, Any]], list[str]]:
    exp2_rows: list[dict[str, Any]] = []
    exp3_rows: list[dict[str, Any]] = []
    details: dict[tuple[str, str, str], dict[str, Any]] = {}
    errors: list[str] = []
    expected_cells = [("lookup", dataset, scheme) for dataset in DATASETS for scheme in EXP2_SCHEMES]
    expected_cells.extend(("neighborhood", dataset, scheme) for dataset in DATASETS for scheme in EXP3_SCHEMES)
    for experiment, dataset, scheme in expected_cells:
        try:
            row, detail = _load_formal_cell(experiment, dataset, scheme, results_root, logs_root)
            (exp2_rows if experiment == "lookup" else exp3_rows).append(row)
            details[(experiment, dataset, scheme)] = detail
        except Exception as error:
            errors.append(f"formal/{experiment}/{dataset}/{scheme}: {error}")

    if not errors and len(exp2_rows) == 15 and len(exp3_rows) == 15:
        for dataset in DATASETS:
            for rows in (exp2_rows, exp3_rows):
                scoped = [row for row in rows if row["dataset"] == dataset]
                if len(scoped) != 3:
                    errors.append(f"{dataset}: expected all three scheme receipts")
                    continue
                fields = ("node_count", "raw_edge_count", "normalized_edge_count", "edge_count", "graph_count", "width", "srs_id", "srs_manifest_sha256",
                          "srs_preflight_path", "srs_preflight_sha256", "srs_max_range_bits",
                          "canonical_score_source_path", "canonical_score_source_sha256",
                          "canonical_score_source_receipt_path", "canonical_score_source_receipt_sha256",
                          "canonical_score_source_semantic_sha256", "canonical_score_source_producer_path",
                          "canonical_score_source_producer_sha256", "canonical_score_source_producer_recorded_path",
                          "canonical_score_source_log_path",
                          "canonical_score_source_log_sha256",
                          "context_snapshot_id", "context_snapshot_sha256", "context_manifest_path",
                          "real_input_bundle_sha256", "real_input_metadata_sha256", "source_relation_sha256", "source_score_sha256",
                          "pair_input_commitment_sha256", "checkpoint_bundle_sha256", "source_manifest_sha256",
                          "backend", "device", "actual_cuda",
                          "native_core_source_tree_sha256", "native_core_library_sha256", "protocol_build_flags",
                          "native_core_provenance_header_sha256", "native_core_source_manifest_sha256",
                          "native_core_embedded_source_tree_hash", "native_core_manifest_file_count",
                          "native_core_captured_overlap_count", "security_target_bits", "field_bound_bits",
                          "link_flags", "compiler_id", "compiler_version", "cuda_version", "build_type",
                          "source_stable")
                for key in fields:
                    if len({str(row[key]) for row in scoped}) != 1:
                        versions = ", ".join(f"{row['scheme']}={row[key]}" for row in scoped)
                        errors.append(f"{dataset}/{scoped[0]['experiment']}: three schemes do not share {key}: {versions}")
                if rows is exp2_rows and len({row["experiment"] for row in scoped}) != 1:
                    errors.append(f"{dataset}: lookup scheme receipt experiment identity mismatch")
            exp2_dataset = [row for row in exp2_rows if row["dataset"] == dataset]
            exp3_dataset = [row for row in exp3_rows if row["dataset"] == dataset]
            if exp2_dataset and exp3_dataset and (exp2_dataset[0]["node_count"], exp2_dataset[0]["edge_count"], exp2_dataset[0]["graph_count"]) != \
                    (exp3_dataset[0]["node_count"], exp3_dataset[0]["edge_count"], exp3_dataset[0]["graph_count"]):
                errors.append(f"{dataset}: Exp2 and Exp3 do not cover the same full graph geometry")
        for experiment, schemes, rows in (
            ("lookup", EXP2_SCHEMES, exp2_rows),
            ("neighborhood", EXP3_SCHEMES, exp3_rows),
        ):
            for scheme in schemes:
                scoped = [row for row in rows if row["experiment"] == experiment and row["scheme"] == scheme]
                if len(scoped) != len(DATASETS):
                    errors.append(f"{experiment}/{scheme}: expected one verified cell for each of five datasets")
                    continue
                pin = _approved_protocol_pin(experiment, scheme, scoped[0]["dataset"])
                expected_fields = {
                    "binary_path": pin["binary_path"],
                    "binary_sha256": pin["binary_sha256"],
                    "protocol_build_manifest_path": pin["build_manifest_path"],
                    "protocol_build_manifest_sha256": pin["build_manifest_sha256"],
                    "protocol_source_manifest_path": pin["source_manifest_path"],
                    "protocol_source_manifest_sha256": pin["source_manifest_sha256"],
                    "protocol_selected_build_path": pin["selected_path"],
                    "protocol_selected_build_sha256": pin["selected_sha256"],
                    "source_fingerprint": pin["protocol_source_tree_sha256"],
                    "protocol_source_fingerprint": pin["protocol_source_tree_sha256"],
                }
                for field, expected in expected_fields.items():
                    observed = {str(row[field]) for row in scoped}
                    if observed != {expected}:
                        errors.append(
                            f"{experiment}/{scheme}: five dataset cells do not use the single approved "
                            f"{field}={expected}: {sorted(observed)}"
                        )
    if not errors and sum(1 for row in exp2_rows + exp3_rows if row["dataset"] == "ppi") != 6:
        errors.append("PPI must have exactly six proof artifacts, one per scheme in each formal experiment")
    if not errors and len(exp2_rows) == 15 and len(exp3_rows) == 15:
        expected_negative_gates = {
            ("lookup", "cora", scheme) for scheme in EXP2_SCHEMES
        } | {
            ("neighborhood", "cora", scheme) for scheme in EXP3_SCHEMES
        }
        declared_negative_gates = {
            key for key, detail in details.items() if detail.get("nonformal_tamper_validation") is not None
        }
        if declared_negative_gates != expected_negative_gates:
            missing = sorted(expected_negative_gates - declared_negative_gates)
            unexpected = sorted(declared_negative_gates - expected_negative_gates)
            errors.append(f"Cora negative-validation coverage differs from the six required scheme gates; missing={missing}, unexpected={unexpected}")
    return exp2_rows, exp3_rows, details, errors


def _pct_change(baseline: float, candidate: float) -> float:
    if baseline <= 0:
        raise RuntimeError("percentage change baseline must be positive")
    return 100.0 * (candidate / baseline - 1.0)


def _resource_pair(row: dict[str, Any], experiment: str) -> tuple[str, int]:
    if experiment == "lookup":
        return "edge_feature_witness_count", int(row["edge_feature_witness_count"])
    return "logical_accumulation_states", int(row["logical_accumulation_states"])


def build_pairs(exp2_rows: list[dict[str, Any]], exp3_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    comparisons = {
        "lookup": (("direct_lookup", "multi_column_lookup"), ("direct_lookup", "feature_folding"),
                   ("multi_column_lookup", "feature_folding")),
        "neighborhood": (("independent_verification", "independent_batched_kzg"),
                         ("independent_verification", "shared_neighborhood"),
                         ("independent_batched_kzg", "shared_neighborhood")),
    }
    source = {"lookup": exp2_rows, "neighborhood": exp3_rows}
    for experiment, pair_list in comparisons.items():
        for dataset in DATASETS:
            indexed = {row["scheme"]: row for row in source[experiment] if row["dataset"] == dataset}
            for baseline_scheme, candidate_scheme in pair_list:
                baseline = indexed[baseline_scheme]
                candidate = indexed[candidate_scheme]
                resource_name, baseline_resource = _resource_pair(baseline, experiment)
                candidate_resource_name, candidate_resource = _resource_pair(candidate, experiment)
                if resource_name != candidate_resource_name:
                    raise RuntimeError("resource reduction metric changes within an experiment")
                pairs.append({
                    "dataset": dataset, "experiment": experiment,
                    "baseline_scheme": baseline_scheme, "candidate_scheme": candidate_scheme,
                    "baseline_commit_time_s": baseline["commit_time_s"],
                    "candidate_commit_time_s": candidate["commit_time_s"],
                    "commit_change_pct": _pct_change(baseline["commit_time_s"], candidate["commit_time_s"]),
                    "baseline_prove_time_s": baseline["prove_time_s"],
                    "candidate_prove_time_s": candidate["prove_time_s"],
                    "prove_speedup": baseline["prove_time_s"] / candidate["prove_time_s"] if candidate["prove_time_s"] > 0 else None,
                    "prove_change_pct": _pct_change(baseline["prove_time_s"], candidate["prove_time_s"]),
                    "baseline_verify_time_s": baseline["verify_time_s"],
                    "candidate_verify_time_s": candidate["verify_time_s"],
                    "verify_change_pct": _pct_change(baseline["verify_time_s"], candidate["verify_time_s"]),
                    "baseline_proof_size_bytes": baseline["proof_size_bytes"],
                    "candidate_proof_size_bytes": candidate["proof_size_bytes"],
                    "proof_size_change_pct": _pct_change(baseline["proof_size_bytes"], candidate["proof_size_bytes"]),
                    "resource_name": resource_name, "baseline_resource_count": baseline_resource,
                    "candidate_resource_count": candidate_resource,
                    "resource_reduction_pct": 100.0 * (1.0 - candidate_resource / baseline_resource) if baseline_resource else None,
                    "baseline_commitment_count": baseline["commitment_count"],
                    "candidate_commitment_count": candidate["commitment_count"],
                    "commitment_change_pct": _pct_change(baseline["commitment_count"], candidate["commitment_count"]),
                })
    if len(pairs) != 30:
        raise RuntimeError(f"expected exactly 30 nontrivial scheme comparisons, generated {len(pairs)}")
    return pairs


def _validate_protocol_pin_compatibility(
    supplement_root: Path, exp2_rows: list[dict[str, Any]], exp3_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate and summarize the sole approved batched-KZG build transition."""
    rows = exp2_rows + exp3_rows
    old_cells = [row for row in rows if row["binary_sha256"] == OLD_PROTOCOL_PIN["binary_sha256"]]
    fixed_cells = [row for row in rows if row["binary_sha256"] == BATCHED_KZG_FIX_PIN["binary_sha256"]]
    expected_fixed = {
        ("neighborhood", dataset, "independent_batched_kzg") for dataset in DATASETS
    }
    observed_fixed = {(row["experiment"], row["dataset"], row["scheme"]) for row in fixed_cells}
    if len(old_cells) != 25 or observed_fixed != expected_fixed or len(fixed_cells) != 5 or len(rows) != 30:
        raise RuntimeError("formal cells do not match the exact 25-old/5-approved-batched-fix pin assignment")
    if any(row["binary_sha256"] not in (OLD_PROTOCOL_PIN["binary_sha256"], BATCHED_KZG_FIX_PIN["binary_sha256"])
           for row in rows):
        raise RuntimeError("a formal cell uses a binary outside the explicitly approved two-pin pair")

    audit_path, audit_relative = _supplementary_file(
        supplement_root, BATCHED_KZG_FIX_AUDIT_PATH, "batched-KZG frozen-build audit"
    )
    diff_path, diff_relative = _supplementary_file(
        supplement_root, BATCHED_KZG_FIX_DIFF_PATH, "batched-KZG source diff"
    )
    audit_sha = sha256_file(audit_path)
    diff_sha = sha256_file(diff_path)
    if audit_sha != BATCHED_KZG_FIX_AUDIT_SHA256 or diff_sha != BATCHED_KZG_FIX_DIFF_SHA256:
        raise RuntimeError("batched-KZG compatibility audit or source diff hash differs from its approved digest")
    audit = _read_json(audit_path)
    if audit.get("schema") != "zkgat_supplementary_batched_kzg_fix_freeze_audit_v1" or \
            audit.get("source_stable") is not True:
        raise RuntimeError("batched-KZG compatibility audit schema or source-stability result is invalid")

    def read_pin(pin: dict[str, str], label: str) -> tuple[dict[str, Any], dict[str, Any]]:
        build_path, _ = _supplementary_file(supplement_root, pin["build_manifest_path"], f"{label} build manifest")
        source_path, _ = _supplementary_file(supplement_root, pin["source_manifest_path"], f"{label} source manifest")
        if sha256_file(build_path) != pin["build_manifest_sha256"] or \
                sha256_file(source_path) != pin["source_manifest_sha256"]:
            raise RuntimeError(f"{label} immutable build/source manifest digest is invalid")
        build = _read_json(build_path)
        source = _read_json(source_path)
        if build.get("schema") != "zkgat_supplementary_protocol_build_v1" or \
                source.get("schema") != "zkgat_supplementary_source_manifest_v1":
            raise RuntimeError(f"{label} immutable build/source manifest schema is invalid")
        if build.get("binary_path") != pin["binary_path"] or build.get("binary_sha256") != pin["binary_sha256"] or \
                build.get("build_manifest_path") != pin["build_manifest_path"] or \
                build.get("source_manifest_path") != pin["source_manifest_path"] or \
                build.get("source_manifest_sha256") != pin["source_manifest_sha256"] or \
                build.get("protocol_source_tree_sha256") != pin["protocol_source_tree_sha256"]:
            raise RuntimeError(f"{label} build manifest differs from its explicitly approved pin")
        return build, source

    old_build, old_source = read_pin(OLD_PROTOCOL_PIN, "original")
    fixed_build, fixed_source = read_pin(BATCHED_KZG_FIX_PIN, "batched-KZG fix")
    if audit.get("global_selected_binary_sha256") != OLD_PROTOCOL_PIN["binary_sha256"] or \
            audit.get("batched_binary_sha256") != BATCHED_KZG_FIX_PIN["binary_sha256"] or \
            audit.get("build_manifest_sha256") != BATCHED_KZG_FIX_PIN["build_manifest_sha256"] or \
            audit.get("global_selected_path") != OLD_PROTOCOL_PIN["selected_path"] or \
            audit.get("global_selected_sha256_before_and_after") != OLD_PROTOCOL_PIN["selected_sha256"] or \
            audit.get("batched_selected_path") != BATCHED_KZG_FIX_PIN["selected_path"] or \
            audit.get("batched_selected_sha256") != BATCHED_KZG_FIX_PIN["selected_sha256"] or \
            audit.get("exp3_diff_path") != BATCHED_KZG_FIX_DIFF_PATH or \
            audit.get("exp3_diff_sha256") != BATCHED_KZG_FIX_DIFF_SHA256:
        raise RuntimeError("batched-KZG audit does not bind the approved old and named selected-build pointers")
    if audit.get("protocol_source_tree_sha256_old") != OLD_PROTOCOL_PIN["protocol_source_tree_sha256"] or \
            audit.get("protocol_source_tree_sha256_new") != BATCHED_KZG_FIX_PIN["protocol_source_tree_sha256"] or \
            audit.get("compiled_input_tree_sha256_old") != old_build.get("source_hash_after_build") or \
            audit.get("compiled_input_tree_sha256_new") != fixed_build.get("source_hash_after_build"):
        raise RuntimeError("batched-KZG audit compiled-input/protocol fingerprints differ from the pinned manifests")

    old_records = old_source.get("files")
    fixed_records = fixed_source.get("files")
    if not isinstance(old_records, list) or not isinstance(fixed_records, list) or \
            old_source.get("file_count") != len(old_records) or fixed_source.get("file_count") != len(fixed_records):
        raise RuntimeError("old/new source manifests do not enumerate their compiler-input inventory")
    old_by_path = {item.get("path"): item for item in old_records if isinstance(item, dict)}
    fixed_by_path = {item.get("path"): item for item in fixed_records if isinstance(item, dict)}
    if len(old_by_path) != len(old_records) or len(fixed_by_path) != len(fixed_records) or \
            set(old_by_path) != set(fixed_by_path):
        raise RuntimeError("old/new compiled-input source inventories do not have the same exact path set")
    changed_paths = []
    for source_path in sorted(old_by_path):
        old_item, fixed_item = old_by_path[source_path], fixed_by_path[source_path]
        comparable_old = (old_item.get("role"), old_item.get("scope"), old_item.get("size_bytes"), old_item.get("sha256"))
        comparable_new = (fixed_item.get("role"), fixed_item.get("scope"), fixed_item.get("size_bytes"), fixed_item.get("sha256"))
        if comparable_old != comparable_new:
            changed_paths.append(source_path)
    if changed_paths != ["protocol/exp3.cpp"]:
        raise RuntimeError(f"approved source transition changed unexpected compiled inputs: {changed_paths}")
    old_exp3, new_exp3 = old_by_path["protocol/exp3.cpp"], fixed_by_path["protocol/exp3.cpp"]
    expected_input_diff = {
        "path": "protocol/exp3.cpp",
        "old_sha256": old_exp3.get("sha256"), "new_sha256": new_exp3.get("sha256"),
        "old_size": old_exp3.get("size_bytes"), "new_size": new_exp3.get("size_bytes"),
    }
    if expected_input_diff != {
        key: audit.get("compiled_input_diff", [{}])[0].get(key) for key in expected_input_diff
    } or len(audit.get("compiled_input_diff", [])) != 1:
        raise RuntimeError("frozen-build audit does not record the exact sole exp3.cpp compiled-input change")
    diff_text = diff_path.read_text(encoding="utf-8")
    if diff_text.count("@@ ") != 1 or "prove_route(context, channel, multiplicity);" not in diff_text or \
            "commit_psq(context, channel, starts, ends);" not in diff_text or "challenge_excluding" not in diff_text:
        raise RuntimeError("batched-KZG source diff does not show the bounded per-channel commit-order change")

    config_hashes = audit.get("build_config_hashes")
    if not isinstance(config_hashes, dict) or not config_hashes:
        raise RuntimeError("batched-KZG build audit omits captured build configuration hashes")
    if any(not isinstance(value, dict) or value.get("old_sha256") != value.get("new_sha256")
           for value in config_hashes.values()):
        raise RuntimeError("batched-KZG fix changed a captured build configuration file")
    unchanged_build_fields = (
        "compile_flags", "link_flags", "native_core_source_tree_sha256", "native_core_library_sha256",
        "native_core_provenance_header_sha256", "native_core_source_manifest_sha256",
        "native_core_embedded_source_tree_hash", "compiler_id", "compiler_version", "cuda_version", "build_type",
    )
    for field in unchanged_build_fields:
        if old_build.get(field) != fixed_build.get(field):
            raise RuntimeError(f"batched-KZG fix unexpectedly changed build/core field {field}")
    if old_build.get("source_stable") is not True or fixed_build.get("source_stable") is not True:
        raise RuntimeError("one of the pinned protocol builds was not stable during compilation")
    if old_build.get("native_core_library_sha256") != audit.get("native_core_library_sha256") or \
            old_build.get("native_core_source_tree_sha256") != audit.get("native_core_source_tree_sha256"):
        raise RuntimeError("batched-KZG audit native-core identity differs from the old/new pinned manifests")

    return {
        "schema": "zkgat.supplementary.protocol_pin_compatibility.v1",
        "status": "VALIDATED",
        "formal_cell_assignment": {
            "old_pin_cells": len(old_cells), "batched_kzg_fix_cells": len(fixed_cells),
            "new_pin_scope": "neighborhood/independent_batched_kzg across all five datasets",
            "old_pin_scope": "all other 25 formal cells",
        },
        "old_pin": {key: OLD_PROTOCOL_PIN[key] for key in (
            "selected_path", "selected_sha256", "binary_path", "binary_sha256",
            "build_manifest_path", "build_manifest_sha256", "source_manifest_path",
            "source_manifest_sha256", "protocol_source_tree_sha256",
        )},
        "batched_kzg_fix_pin": {key: BATCHED_KZG_FIX_PIN[key] for key in (
            "selected_path", "selected_sha256", "binary_path", "binary_sha256",
            "build_manifest_path", "build_manifest_sha256", "source_manifest_path",
            "source_manifest_sha256", "protocol_source_tree_sha256",
        )},
        "source_change": {
            "path": "protocol/exp3.cpp", "function": "prove_independent_batched",
            "old_sha256": old_exp3["sha256"], "new_sha256": new_exp3["sha256"],
            "old_size_bytes": old_exp3["size_bytes"], "new_size_bytes": new_exp3["size_bytes"],
            "changed_compiled_inputs": len(changed_paths),
            "unchanged_compiled_inputs": len(old_records) - len(changed_paths),
            "behavior": "commit PSQ then route per channel; sample common zeta after all channel PSQ commitments",
        },
        "unchanged_build_identity": {
            field: fixed_build[field] for field in unchanged_build_fields
        },
        "evidence": {
            "audit_path": audit_relative, "audit_sha256": audit_sha,
            "diff_path": diff_relative, "diff_sha256": diff_sha,
        },
    }


def collect_all(supplement_root: Path = SUPPLEMENT_ROOT) -> Collection:
    supplement_root = supplement_root.resolve()
    results_root = supplement_root / "results"
    logs_root = supplement_root / "logs"
    quant_rows, quant_details, quant_errors = collect_quantization(results_root)
    exp2_rows, exp3_rows, formal_details, formal_errors = collect_formal(results_root, logs_root)
    errors = quant_errors + formal_errors
    if len(quant_rows) != 5:
        errors.append(f"quantization: expected five complete datasets, found {len(quant_rows)}")
    if len(exp2_rows) != 15:
        errors.append(f"lookup: expected 15 independently verified cells, found {len(exp2_rows)}")
    if len(exp3_rows) != 15:
        errors.append(f"neighborhood: expected 15 independently verified cells, found {len(exp3_rows)}")
    if errors:
        raise CollectionError(errors)
    try:
        pin_compatibility = _validate_protocol_pin_compatibility(supplement_root, exp2_rows, exp3_rows)
    except Exception as error:
        raise CollectionError([f"protocol pin compatibility: {error}"]) from error
    pairs = build_pairs(exp2_rows, exp3_rows)
    return Collection(quant_rows, exp2_rows, exp3_rows, pairs, quant_details, formal_details, pin_compatibility)


def _csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
            writer.writeheader()
            for row in rows:
                missing = set(fields) - set(row)
                extra = set(row) - set(fields)
                if missing or extra:
                    raise RuntimeError(f"CSV schema mismatch for {path.name}: missing={sorted(missing)} extra={sorted(extra)}")
                writer.writerow({key: _csv_value(row[key]) for key in fields})
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_csv_results(collection: Collection, results_root: Path = DEFAULT_RESULTS_ROOT) -> dict[str, str]:
    targets = {
        "quantization_error.csv": (collection.quant_rows, QUANT_FIELDS),
        "multicolumn_lookup.csv": (collection.exp2_rows, FORMAL_FIELDS),
        "neighborhood_comparison.csv": (collection.exp3_rows, FORMAL_FIELDS),
        "comparison_summary.csv": (collection.pair_rows, PAIR_FIELDS),
    }
    # Serialize all tables first so schema/serialization errors cannot leave a
    # misleading subset of refreshed outputs.
    staged: list[tuple[Path, Path]] = []
    try:
        for name, (rows, fields) in targets.items():
            path = results_root / name
            temporary = path.with_name(path.name + ".partial")
            path.parent.mkdir(parents=True, exist_ok=True)
            with temporary.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
                writer.writeheader()
                for row in rows:
                    missing = set(fields) - set(row)
                    extra = set(row) - set(fields)
                    if missing or extra:
                        raise RuntimeError(f"CSV schema mismatch for {name}: missing={sorted(missing)} extra={sorted(extra)}")
                    writer.writerow({key: _csv_value(row[key]) for key in fields})
                stream.flush()
                os.fsync(stream.fileno())
            staged.append((temporary, path))
        for temporary, path in staged:
            os.replace(temporary, path)
    finally:
        for temporary, _ in staged:
            if temporary.exists():
                temporary.unlink()
    return {name: hashlib.sha256((results_root / name).read_bytes()).hexdigest() for name in targets}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplement-root", type=Path, default=SUPPLEMENT_ROOT)
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument(
        "--validate-quantization-subset",
        action="store_true",
        help="independently validate the configured completed raw quantization subset without publishing final tables",
    )
    parser.add_argument(
        "--publish-quantization-results",
        action="store_true",
        help="independently validate all five complete quantization runs and publish only quantization_error.csv",
    )
    args = parser.parse_args()
    if args.validate_quantization_subset and args.publish_quantization_results:
        parser.error("--validate-quantization-subset and --publish-quantization-results are mutually exclusive")
    supplement_root = args.supplement_root.expanduser().resolve()
    results_root = (args.results_root or supplement_root / "results").expanduser().resolve()
    if supplement_root not in results_root.parents:
        parser.error("--results-root must remain below the supplementary experiment root")
    if args.validate_quantization_subset:
        try:
            rows = validate_quantization_subset(results_root)
            for row in rows:
                print(
                    "QUANTIZATION_SUBSET_OK "
                    f"dataset={row['dataset']} nodes={row['node_count']} edges={row['edge_count']} "
                    f"graphs={row['graph_count']} logits={row['logit_count']} "
                    f"mae={row['mae']:.17g} rmse={row['rmse']:.17g} "
                    f"relative_l2={row['relative_l2_error']:.17g} "
                    f"fp32_sha256={row['fp32_logits_sha256']} fixed_sha256={row['fixed_logits_dequantized_sha256']}"
                )
            print(f"QUANTIZATION_SUBSET_VALIDATION_SUCCESS datasets={len(rows)} full_result_tables=NOT_PUBLISHED")
            return 0
        except CollectionError as error:
            parser.exit(1, "QUANTIZATION_SUBSET_VALIDATION_FAILED\n" + "\n".join(f"- {item}" for item in error.errors) + "\n")
    if args.publish_quantization_results:
        try:
            digest = publish_quantization_csv(results_root)
            print(f"QUANTIZATION_CSV_WRITTEN path={results_root / 'quantization_error.csv'} datasets=5 sha256={digest}")
            return 0
        except CollectionError as error:
            parser.exit(1, "QUANTIZATION_CSV_NOT_PUBLISHED\n" + "\n".join(f"- {item}" for item in error.errors) + "\n")
    try:
        collection = collect_all(supplement_root)
        hashes = write_csv_results(collection, results_root)
        for name, digest in hashes.items():
            print(f"RESULT_CSV_WRITTEN name={name} sha256={digest}")
        print("COLLECTION_SUCCESS datasets=5 lookup_cells=15 neighborhood_cells=15 comparisons=30")
        return 0
    except CollectionError as error:
        status = {
            "schema": "zkgat.supplementary.reporting_status.v1", "status": "INCOMPLETE",
            "error_count": len(error.errors), "errors": error.errors,
        }
        results_root.mkdir(parents=True, exist_ok=True)
        status_path = results_root / "reporting_status.json"
        temporary = status_path.with_name(status_path.name + ".partial")
        temporary.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(temporary, status_path)
        parser.exit(1, "COLLECTION_INCOMPLETE: formal result tables were not updated; see " + str(status_path) + "\n" +
                    "\n".join(f"- {item}" for item in error.errors) + "\n")
    except Exception as error:
        parser.exit(1, f"COLLECTION_ERROR {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
