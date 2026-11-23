#!/usr/bin/env python3
"""Build uniquely named, raw-precision final-audit tables and Markdown artifacts.

This collector is deliberately separate from generate_report.py: it never calls
the legacy writer or replaces any published CSV, Markdown report, manifest, log,
proof, or receipt. Final publication is fail-closed until the corrected lookup
proofs and their independent positive/negative verification records are present.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

DATASETS = ("cora", "citeseer", "pubmed", "ppi", "ogbn_arxiv")
LOOKUP_SCHEMES = ("direct_lookup", "multi_column_lookup", "feature_folding")
LOOKUP_GENERIC_MUTATIONS = frozenset({
    "kzg_witness_byte", "opening_scalar", "scheme_header",
    "source_score_evaluation", "source_score_hash",
})
LOOKUP_FF_MUTATIONS = frozenset({
    "ff_edge_source_commitment_valid_point_swap", "ff_edge_source_evaluation",
    "ff_derived_edge_fold_commitment_valid_point_swap",
})
NEIGHBORHOOD_SCHEMES = (
    "independent_verification", "independent_batched_kzg", "shared_neighborhood",
)
PAIRINGS = {
    "lookup": (("direct_lookup", "multi_column_lookup"),
               ("direct_lookup", "feature_folding"),
               ("multi_column_lookup", "feature_folding")),
    "neighborhood": (("independent_verification", "independent_batched_kzg"),
                     ("independent_verification", "shared_neighborhood"),
                     ("independent_batched_kzg", "shared_neighborhood")),
}

PAIR_FIELDS = (
    "dataset", "experiment", "baseline_scheme", "candidate_scheme",
    "baseline_commit_time_s", "candidate_commit_time_s", "commit_speedup", "commit_change_pct",
    "baseline_prove_time_s", "candidate_prove_time_s", "prove_speedup", "prove_change_pct",
    "baseline_verify_time_s", "candidate_verify_time_s", "verify_speedup", "verify_change_pct",
    "baseline_commit_plus_prove_time_s", "candidate_commit_plus_prove_time_s",
    "commit_plus_prove_speedup", "commit_plus_prove_change_pct",
    "baseline_proof_size_bytes", "candidate_proof_size_bytes", "proof_size_speedup", "proof_size_change_pct",
    "resource_name", "baseline_resource_count", "candidate_resource_count", "resource_reduction_pct",
    "baseline_commitment_count", "candidate_commitment_count", "commitment_change_pct",
)

REVISION_PROVENANCE_FIELDS = (
    "audit_fresh_positive_status", "audit_fresh_positive_receipt_path",
    "audit_fresh_positive_receipt_sha256", "audit_fresh_positive_log_path",
    "audit_fresh_positive_log_sha256", "audit_fresh_negative_pass_count",
    "audit_fresh_negative_case_count", "audit_fresh_negative_all_rejected",
    "audit_fresh_negative_mutations_json", "audit_fresh_negative_artifacts_json",
    "audit_fresh_batch_binary_sha256", "audit_fresh_batch_manifests_json",
    "audit_fresh_timing_used_for_performance",
)

ORIGINAL_FIELDS = (
    "record_type", "dataset", "experiment", "scheme", "legacy_status", "legacy_soundness_eligibility",
    "legacy_proof_sha256", "legacy_binary_sha256", "final_status", "final_proof_sha256",
    "final_binary_sha256", "legacy_commit_time_s", "final_commit_time_s", "commit_delta_s",
    "commit_change_pct", "legacy_prove_time_s", "final_prove_time_s", "prove_delta_s",
    "prove_change_pct", "legacy_verify_time_s", "final_verify_time_s", "verify_delta_s",
    "verify_change_pct", "legacy_proof_size_bytes", "final_proof_size_bytes", "proof_size_delta_bytes",
    "proof_size_change_pct", "legacy_mae", "final_mae", "mae_delta", "legacy_rmse", "final_rmse",
    "rmse_delta", "legacy_max_absolute_error", "final_max_absolute_error", "max_absolute_error_delta",
    "legacy_relative_l2_error", "final_relative_l2_error", "relative_l2_error_delta", "comparison_note",
)


class AuditError(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AuditError(message)


def read_json(path: Path) -> dict[str, Any]:
    require(path.is_file(), f"required JSON evidence is missing: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise AuditError(f"invalid JSON evidence {path}: {error}") from error
    require(isinstance(value, dict), f"JSON root must be an object: {path}")
    return value


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    require(path.is_file(), f"required CSV evidence is missing: {path}")
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None, f"CSV has no header: {path}")
        fields = list(reader.fieldnames)
        require(len(fields) == len(set(fields)), f"CSV has duplicate column names: {path}")
        rows = list(reader)
    require(rows, f"CSV has no data rows: {path}")
    return fields, rows


def resolve_artifact(supp_root: Path, value: str) -> Path:
    candidate = Path(value)
    return candidate.resolve(strict=True) if candidate.is_absolute() else (supp_root / candidate).resolve(strict=True)


def value_float(row: dict[str, str], key: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, ValueError, TypeError) as error:
        raise AuditError(f"missing/non-numeric {key} in row {row.get('dataset')}/{row.get('scheme')}") from error
    require(math.isfinite(value), f"non-finite {key} in row {row.get('dataset')}/{row.get('scheme')}")
    return value


def value_int(row: dict[str, str], key: str) -> int:
    try:
        return int(row[key])
    except (KeyError, ValueError, TypeError) as error:
        raise AuditError(f"missing/non-integer {key} in row {row.get('dataset')}/{row.get('scheme')}") from error


def raw_number(value: float) -> str:
    return repr(float(value))


def pct_change(baseline: float, candidate: float) -> float:
    require(baseline > 0.0, "percentage-change baseline must be positive")
    return 100.0 * (candidate / baseline - 1.0)


def verify_historical_snapshot(supp_root: Path, snapshot_path: Path) -> tuple[int, int, str]:
    snapshot = read_json(snapshot_path)
    hashes = snapshot.get("file_sha256")
    old_dirs = snapshot.get("directory_listing_under_supplementary_experiments")
    require(isinstance(hashes, dict) and len(hashes) == int(snapshot.get("file_count", -1)),
            "historical SHA snapshot schema/count is inconsistent")
    changed: list[str] = []
    for relative, expected in hashes.items():
        path = supp_root / relative
        if not path.is_file() or sha256_file(path) != expected:
            changed.append(relative)
    current_dirs = {"."}
    for path in supp_root.rglob("*"):
        if path.is_dir() and not path.is_symlink():
            current_dirs.add(path.relative_to(supp_root).as_posix())
    old_dir_set = set(old_dirs or [])
    added_dirs = sorted(current_dirs - old_dir_set)
    removed_dirs = sorted(old_dir_set - current_dirs)
    require(not changed, "historical files changed since protected snapshot: " + ", ".join(changed[:20]))
    require(not added_dirs and not removed_dirs,
            f"supplementary directory set differs from snapshot (added={added_dirs[:10]}, removed={removed_dirs[:10]})")
    return len(hashes), len(current_dirs), sha256_file(snapshot_path)


def validate_quantization(rows: list[dict[str, str]], stats: list[dict[str, str]],
                          data: dict[str, Any], ppi_rows: list[dict[str, str]]) -> None:
    require(len(rows) == 5 and {row["dataset"] for row in rows} == set(DATASETS),
            "quantization final table must contain exactly the five complete datasets")
    require(len(stats) == 15, "quantization stats must contain exactly 5 datasets x 3 arrays")
    require(data.get("all_five_fresh_fp32_arrays_bytewise_equal_historical") is True and
            data.get("all_five_fresh_fp32_reference_runs_succeeded") is True and
            data.get("all_five_node_ptr_edge_ptr_counts_match_native_manifest") is True and
            data.get("all_five_processed_edge_hashes_match_native_run_manifest") is True,
            "data integrity JSON does not certify all five raw/context comparisons")
    encoding = data.get("fixed_output_encoding_validation", {})
    require(encoding.get("all_dequant_exact_i64_div_16") is True and
            encoding.get("all_qat_logits_exact_equal") is True and
            len(encoding.get("datasets", [])) == 5,
            "fixed encoding/QAT validation is incomplete")
    require(len(ppi_rows) == 295, "PPI component table must contain exactly 295 derived connected components")
    by_dataset = {row["dataset"]: row for row in rows}
    for dataset in DATASETS:
        row = by_dataset[dataset]
        require(row.get("status") == "SUCCESS" and
                row.get("fresh_fp32_bytewise_equal_historical") == "True" and
                row.get("same_model_checkpoint_parameters_features_edges_as_fixed_run") == "True" and
                row.get("fixed_dequant_equals_signed_i64_over_scale") == "True" and
                row.get("qat_logits_exactly_equal_fixed_dequant") == "True",
                f"quantization/provenance validation failed for {dataset}")
    ppi = by_dataset["ppi"]
    require((int(ppi["nodes"]), int(ppi["edges"]), int(ppi["graphs"])) == (56944, 850576, 295),
            "PPI quantization row does not bind the full 295-component graph union")
    ppi_summary = data.get("dataset_summary", {}).get("ppi", {})
    require(ppi_summary.get("raw_cache_edge_rows") == 818716 and
            ppi_summary.get("duplicate_directed_edge_rows") == 0 and
            ppi_summary.get("raw_self_loop_rows") == 25084 and
            ppi_summary.get("added_missing_self_loops") == 31860 and
            ppi_summary.get("processed_edge_count") == 850576,
            "PPI raw/dedup/self-loop accounting is inconsistent")


def validate_formal_rows(rows: list[dict[str, str]], experiment: str,
                         expected_schemes: tuple[str, ...], supp_root: Path,
                         corrected_lookup: bool = False) -> dict[tuple[str, str], dict[str, str]]:
    require(len(rows) == 15, f"{experiment} table must contain 15 complete formal cells")
    indexed: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        key = (row.get("dataset", ""), row.get("scheme", ""))
        require(key[0] in DATASETS and key[1] in expected_schemes and key not in indexed,
                f"duplicate or unexpected formal cell in {experiment}: {key}")
        require(row.get("experiment") == experiment and row.get("verify_status") == "VERIFY_OK" and
                row.get("status") in {"VERIFY_OK", "SUCCESS", "PASS"},
                f"formal row is not independently verified: {experiment}/{key[0]}/{key[1]}")
        for metric in ("commit_time_s", "prove_time_s", "verify_time_s"):
            require(value_float(row, metric) > 0.0, f"non-positive {metric} in {experiment}/{key}")
        proof = resolve_artifact(supp_root, row["proof_path"])
        statement = resolve_artifact(supp_root, row["statement_path"])
        require(sha256_file(proof) == row.get("proof_sha256"), f"proof SHA differs from CSV: {proof}")
        require(sha256_file(statement) == row.get("statement_sha256"), f"statement SHA differs from CSV: {statement}")
        require(proof.stat().st_size == value_int(row, "proof_size_bytes"), f"proof size differs from CSV: {proof}")
        resolved_paths: dict[str, Path] = {}
        for key_name in ("prove_receipt_path", "verify_receipt_path", "prove_log_path", "verify_log_path",
                         "protocol_build_manifest_path", "protocol_source_manifest_path", "protocol_selected_build_path",
                         "context_manifest_path"):
            if row.get(key_name):
                artifact = resolve_artifact(supp_root, row[key_name])
                require(artifact.is_file(), f"formal evidence path is not a file: {artifact}")
                resolved_paths[key_name] = artifact
        for path_key, hash_key in (
            ("proof_path", "proof_sha256"), ("statement_path", "statement_sha256"),
            ("protocol_build_manifest_path", "protocol_build_manifest_sha256"),
            ("protocol_source_manifest_path", "protocol_source_manifest_sha256"),
            ("protocol_selected_build_path", "protocol_selected_build_sha256"),
            ("context_manifest_path", "context_snapshot_sha256"),
        ):
            if row.get(path_key) and row.get(hash_key):
                artifact = resolved_paths.get(path_key) or resolve_artifact(supp_root, row[path_key])
                require(sha256_file(artifact) == row[hash_key],
                        f"formal provenance hash differs from referenced file: {experiment}/{key}/{path_key}")
        prove_receipt = read_json(resolved_paths["prove_receipt_path"])
        verify_receipt = read_json(resolved_paths["verify_receipt_path"])
        require(prove_receipt.get("format") == "zkgat_supplementary_prove_receipt_v1" and
                verify_receipt.get("format") == "zkgat_supplementary_verify_receipt_v1",
                f"formal receipts have unexpected native schemas: {experiment}/{key}")
        for receipt_name, receipt in (("Prove", prove_receipt), ("Verify", verify_receipt)):
            require(receipt.get("proof_sha256") == row.get("proof_sha256") and
                    receipt.get("statement_sha256") == row.get("statement_sha256") and
                    receipt.get("inventory_sha256") == row.get("inventory_sha256") and
                    receipt.get("security_budget_sha256") == row.get("security_budget_sha256"),
                    f"{receipt_name} receipt does not bind the published artifact/profile: {experiment}/{key}")
        require(int(verify_receipt.get("verify_time_ms", -1)) > 0,
                f"formal Verify receipt has no positive internal timing: {experiment}/{key}")
        if row.get("verify_time_s"):
            require(math.isclose(value_float(row, "verify_time_s"),
                                 float(verify_receipt["verify_time_ms"]) / 1000.0,
                                 rel_tol=1e-10, abs_tol=1e-10),
                    f"published Verify time is not sourced from its formal Verify receipt: {experiment}/{key}")
        verify_log = resolved_paths.get("verify_log_path")
        if verify_log:
            verify_log_text = verify_log.read_text(encoding="utf-8", errors="replace")
            require("VERIFY_OK" in verify_log_text and "EXIT_CODE 0" in verify_log_text,
                    f"formal Verify log lacks successful CLI markers: {experiment}/{key}")
        if corrected_lookup:
            mode = row.get("verify_execution_mode", "").strip().lower()
            require(mode in {"single_cli_verify", "cli_verify"},
                    f"formal lookup Verify is not identified as an individual CLI verify: {experiment}/{key}")
            if verify_log:
                require("verify-batch" not in verify_log_text.lower() and
                        any(token in verify_log_text.lower() for token in (" verify ", "'verify'", '"verify"')),
                        f"formal lookup Verify log does not evidence a single verify command: {experiment}/{key}")
        if row.get("protocol_build_manifest_path"):
            build_manifest = read_json(resolve_artifact(supp_root, row["protocol_build_manifest_path"]))
            if row.get("binary_path") and row.get("binary_sha256"):
                binary = resolve_artifact(supp_root, row["binary_path"])
                require(sha256_file(binary) == row["binary_sha256"], f"actual binary SHA differs from formal CSV: {binary}")
            require(build_manifest.get("binary_sha256") == row.get("binary_sha256"),
                    f"build manifest/binary hash mismatch for {experiment}/{key}")
        indexed[key] = row
    require(set(indexed) == {(dataset, scheme) for dataset in DATASETS for scheme in expected_schemes},
            f"{experiment} cell matrix is incomplete")
    if corrected_lookup:
        binary_hashes = {row.get("binary_sha256") for row in rows}
        require(len(binary_hashes) == 1, "corrected matched lookup rows do not share one exact binary")
        for dataset in DATASETS:
            fold = indexed[(dataset, "feature_folding")]
            require(value_int(fold, "source_commitment_count") == 18 and
                    value_int(fold, "commitment_count") == 36 and
                    value_int(fold, "edge_feature_witnesses_per_edge") == 8 and
                    value_int(fold, "width_fold_numerator") == 14,
                    f"corrected Feature Folding commitment/feature inventory is not present for {dataset}")
            statement = read_json(resolve_artifact(supp_root, fold["statement_path"]))
            inventory = statement.get("inventory")
            security = statement.get("security_budget")
            require(isinstance(inventory, dict) and isinstance(security, dict),
                    f"Feature Folding statement omits inventory/security profile: {dataset}")
            commitments = inventory.get("commitments")
            require(isinstance(commitments, list) and len(commitments) == 36 and
                    len(set(commitments)) == 36,
                    f"Feature Folding statement inventory does not contain 36 unique commitments: {dataset}")
            commitment_labels = {str(label) for label in commitments}
            expected_sources = {f"ff/H_{kind}/{i}" for kind in ("node", "edge") for i in range(9)}
            require(expected_sources.issubset(commitment_labels) and
                    {"ff/H_star_node", "ff/H_star_edge"}.issubset(commitment_labels),
                    f"Feature Folding inventory lacks pre-challenge raw-edge/node sources or derived folds: {dataset}")
            require(int(security.get("source_commitments", -1)) == 18 and
                    int(security.get("auxiliary_commitments", -1)) == 18 and
                    int(security.get("edge_feature_witnesses_per_edge", -1)) == 8 and
                    int(security.get("width_fold_numerator", -1)) == 14,
                    f"Feature Folding statement security budget does not certify the exact width-fold profile: {dataset}")
            require(int(inventory.get("fold_degree_sum", -1)) == value_int(fold, "opening_fold_degree_sum") and
                    int(security.get("opening_fold_numerator", -1)) == int(inventory["fold_degree_sum"]),
                    f"Feature Folding opening-fold total is inconsistent with the statement ledger: {dataset}")
            require(statement.get("security_budget_sha256") == fold.get("security_budget_sha256") and
                    statement.get("inventory_sha256") == fold.get("inventory_sha256"),
                    f"Feature Folding statement profile hashes differ from the final CSV: {dataset}")
        for dataset in DATASETS:
            scoped = [indexed[(dataset, scheme)] for scheme in expected_schemes]
            for field in ("real_input_bundle_sha256", "real_input_metadata_sha256", "source_relation_sha256",
                          "srs_id", "srs_manifest_sha256", "backend", "device", "context_snapshot_id",
                          "node_count", "normalized_edge_count", "graph_count"):
                require(len({row.get(field) for row in scoped}) == 1,
                        f"matched lookup schemes disagree on {dataset}/{field}")
    return indexed


def validate_audit_csv(rows: list[dict[str, str]], experiment: str,
                       formal: dict[tuple[str, str], dict[str, str]],
                       audit_json: dict[str, Any], expected_negative_min: int) -> tuple[dict[tuple[str, str], dict[str, Any]], int, int]:
    require(audit_json.get("status") == "PASS" and int(audit_json.get("failure_count", -1)) == 0,
            f"{experiment} independent verification audit is not PASS")
    positives: dict[tuple[str, str], dict[str, Any]] = {}
    negatives: dict[tuple[str, str], list[dict[str, str]]] = {}
    seen_case_keys: set[tuple[str, str, str]] = set()
    for row in rows:
        require(row.get("experiment") == experiment and row.get("status") == "PASS",
                f"non-PASS or wrong-experiment case in {experiment} audit CSV")
        dataset, scheme = row.get("dataset", ""), row.get("scheme", "")
        require((dataset, scheme) in formal, f"audit row does not map to a final formal cell: {dataset}/{scheme}")
        kind = row.get("kind", "")
        is_negative = kind.startswith("negative") or row.get("expected_result", "").lower().find("reject") >= 0
        if is_negative:
            mutation = row.get("mutation", "")
            require(bool(mutation), f"negative case has no mutation label: {dataset}/{scheme}")
            unique = (dataset, scheme, mutation)
            require(unique not in seen_case_keys, f"duplicate negative mutation case: {unique}")
            seen_case_keys.add(unique)
            require(row.get("case_function_result", "").upper() in {"EXCEPTION", "REJECTED"} and
                    row.get("case_return_code") in {"2", "REJECTED", "EXCEPTION"},
                    f"negative mutation was not rejected by the verifier: {unique}")
            if row.get("batch_process_exit_code"):
                require(row["batch_process_exit_code"] == "0",
                        f"batch process did not exit cleanly for expected rejection: {unique}")
            if "receipt_accepted" in row:
                require(row["receipt_accepted"].lower() == "false", f"negative receipt accepted mutated input: {unique}")
            negatives.setdefault((dataset, scheme), []).append(row)
        else:
            require((dataset, scheme) not in positives, f"duplicate positive Verify row: {dataset}/{scheme}")
            require(row.get("case_function_result", "").upper() in {"RETURNED", "NORMAL", "ACCEPTED"} and
                    row.get("case_return_code") in {"0", "ACCEPTED"},
                    f"positive Verify function did not return normally: {dataset}/{scheme}")
            if "receipt_accepted" in row:
                require(row["receipt_accepted"].lower() == "true", f"positive receipt did not accept: {dataset}/{scheme}")
            expected_proof = formal[(dataset, scheme)]["proof_sha256"]
            require(row.get("proof_sha256") == expected_proof,
                    f"fresh positive verification does not bind the final proof bytes: {dataset}/{scheme}")
            if row.get("receipt_proof_hash_matches_input"):
                require(row["receipt_proof_hash_matches_input"].lower() == "true",
                        f"positive receipt proof hash differs from input: {dataset}/{scheme}")
            if row.get("receipt_statement_hash_matches_input"):
                require(row["receipt_statement_hash_matches_input"].lower() == "true",
                        f"positive receipt statement hash differs from input: {dataset}/{scheme}")
            positives[(dataset, scheme)] = row
        if row.get("batch_process_exit_code"):
            require(row["batch_process_exit_code"] == "0",
                    f"batch process exit code is nonzero: {dataset}/{scheme}/{row.get('mutation', kind)}")
        else:
            require(False, f"audit row omits the outer batch process exit code: {dataset}/{scheme}/{row.get('mutation', kind)}")
        if is_negative:
            expected_proof = formal[(dataset, scheme)]["proof_sha256"]
            require(row.get("proof_sha256") == expected_proof,
                    f"negative audit row does not identify the original final proof: {dataset}/{scheme}/{row.get('mutation')}")
        for path_key, hash_key in (("proof_path", "proof_sha256"), ("statement_path", "statement_sha256"),
                                   ("receipt_path", "receipt_sha256"), ("log_path", "log_sha256"),
                                   ("mutant_proof_path", "mutant_proof_sha256"),
                                   ("mutant_statement_path", "mutant_statement_sha256"),
                                   ("mutated_proof_path", "mutated_proof_sha256"),
                                   ("mutated_statement_path", "mutated_statement_sha256"),
                                   ("batch_manifest_path", "batch_manifest_sha256"),
                                   ("batch_binary_path", "batch_binary_sha256")):
            if row.get(path_key) and row.get(hash_key):
                artifact = resolve_artifact(Path(__file__).resolve().parents[1], row[path_key])
                require(sha256_file(artifact) == row[hash_key], f"fresh Verify {path_key} hash mismatch: {artifact}")
    require(set(positives) == set(formal), f"{experiment} positive Verify coverage is incomplete")
    negative_count = sum(len(items) for items in negatives.values())
    require(negative_count >= expected_negative_min,
            f"{experiment} negative verification count {negative_count} is below required {expected_negative_min}")
    if experiment == "neighborhood":
        require(negative_count == 45, f"neighborhood audit expected 45 negative cases, found {negative_count}")
    if experiment == "lookup":
        require(negative_count >= 90, f"corrected lookup audit requires all 75 generic plus 15 Feature Folding mutation rejections, found {negative_count}")
        for dataset in DATASETS:
            for scheme in LOOKUP_SCHEMES:
                mutations = {item.get("mutation", "") for item in negatives.get((dataset, scheme), [])}
                require(LOOKUP_GENERIC_MUTATIONS.issubset(mutations),
                        f"lookup audit is missing one or more of the five generic mutations: {dataset}/{scheme}")
            ff_mutations = {item.get("mutation", "") for item in negatives.get((dataset, "feature_folding"), [])}
            require(LOOKUP_FF_MUTATIONS.issubset(ff_mutations),
                    f"Feature Folding audit is missing one or more exact raw-edge/derived-fold target mutations: {dataset}")
    return positives, len(positives), negative_count


def attach_audit(rows: list[dict[str, str]], audit_rows: list[dict[str, str]],
                 audit_json: dict[str, Any], experiment: str) -> tuple[list[str], list[dict[str, str]]]:
    by_cell: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in audit_rows:
        by_cell.setdefault((row["dataset"], row["scheme"]), []).append(row)
    added = list(REVISION_PROVENANCE_FIELDS)
    output: list[dict[str, str]] = []
    for source in rows:
        row = dict(source)
        cell = by_cell[(row["dataset"], row["scheme"])]
        positive = next((item for item in cell if not (item.get("kind", "").startswith("negative") or
                          "reject" in item.get("expected_result", "").lower())), None)
        negative = [item for item in cell if item is not positive]
        require(positive is not None, f"missing positive Verify row: {experiment}/{row['dataset']}/{row['scheme']}")
        row["audit_fresh_positive_status"] = positive.get("status", "")
        row["audit_fresh_positive_receipt_path"] = positive.get("receipt_path", "")
        row["audit_fresh_positive_receipt_sha256"] = positive.get("receipt_sha256", "")
        row["audit_fresh_positive_log_path"] = positive.get("log_path", "")
        row["audit_fresh_positive_log_sha256"] = positive.get("log_sha256", "")
        row["audit_fresh_negative_pass_count"] = str(len(negative))
        row["audit_fresh_negative_case_count"] = str(len(negative))
        row["audit_fresh_negative_all_rejected"] = str(all(item.get("case_function_result", "").upper() in {"EXCEPTION", "REJECTED"}
                                                             for item in negative)).lower()
        row["audit_fresh_negative_mutations_json"] = json.dumps([item.get("mutation", "") for item in negative], ensure_ascii=False, separators=(",", ":"))
        row["audit_fresh_negative_artifacts_json"] = json.dumps([
            {k: item.get(k, "") for k in ("proof_path", "proof_sha256", "statement_path", "statement_sha256", "receipt_path", "receipt_sha256", "log_path")}
            for item in negative
        ], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        row["audit_fresh_batch_binary_sha256"] = positive.get("batch_binary_sha256", positive.get("binary_sha256", ""))
        row["audit_fresh_batch_manifests_json"] = json.dumps(sorted({item.get("batch_manifest_path", "") for item in cell if item.get("batch_manifest_path")}), ensure_ascii=False, separators=(",", ":"))
        row["audit_fresh_timing_used_for_performance"] = "false"
        output.append(row)
    fields = list(rows[0]) + [field for field in added if field not in rows[0]]
    require(all(set(row) == set(fields) for row in output), f"{experiment} provenance schema assembly mismatch")
    return fields, output


def build_pairs(lookup: list[dict[str, str]], neighborhood: list[dict[str, str]]) -> list[dict[str, str]]:
    formal = {"lookup": lookup, "neighborhood": neighborhood}
    result: list[dict[str, str]] = []
    for experiment, pairs in PAIRINGS.items():
        for dataset in DATASETS:
            indexed = {row["scheme"]: row for row in formal[experiment] if row["dataset"] == dataset}
            for baseline_scheme, candidate_scheme in pairs:
                base, candidate = indexed[baseline_scheme], indexed[candidate_scheme]
                for metric in ("commit_time_s", "prove_time_s", "verify_time_s"):
                    require(value_float(base, metric) > 0 and value_float(candidate, metric) > 0,
                            f"non-positive {metric} for {dataset}/{experiment}")
                base_proof = value_int(base, "proof_size_bytes")
                candidate_proof = value_int(candidate, "proof_size_bytes")
                require(base_proof > 0 and candidate_proof > 0, "proof size must be positive")
                if experiment == "lookup":
                    resource_name = "edge_feature_witness_count"
                else:
                    resource_name = "logical_accumulation_states"
                base_resource = value_int(base, resource_name)
                candidate_resource = value_int(candidate, resource_name)
                require(base_resource > 0 and candidate_resource > 0, f"invalid resource count: {dataset}/{experiment}")
                base_commit = value_float(base, "commit_time_s")
                candidate_commit = value_float(candidate, "commit_time_s")
                base_prove = value_float(base, "prove_time_s")
                candidate_prove = value_float(candidate, "prove_time_s")
                base_verify = value_float(base, "verify_time_s")
                candidate_verify = value_float(candidate, "verify_time_s")
                base_sum, candidate_sum = base_commit + base_prove, candidate_commit + candidate_prove
                result.append({
                    "dataset": dataset, "experiment": experiment,
                    "baseline_scheme": baseline_scheme, "candidate_scheme": candidate_scheme,
                    "baseline_commit_time_s": base["commit_time_s"], "candidate_commit_time_s": candidate["commit_time_s"],
                    "commit_speedup": raw_number(base_commit / candidate_commit),
                    "commit_change_pct": raw_number(pct_change(base_commit, candidate_commit)),
                    "baseline_prove_time_s": base["prove_time_s"], "candidate_prove_time_s": candidate["prove_time_s"],
                    "prove_speedup": raw_number(base_prove / candidate_prove),
                    "prove_change_pct": raw_number(pct_change(base_prove, candidate_prove)),
                    "baseline_verify_time_s": base["verify_time_s"], "candidate_verify_time_s": candidate["verify_time_s"],
                    "verify_speedup": raw_number(base_verify / candidate_verify),
                    "verify_change_pct": raw_number(pct_change(base_verify, candidate_verify)),
                    "baseline_commit_plus_prove_time_s": raw_number(base_sum),
                    "candidate_commit_plus_prove_time_s": raw_number(candidate_sum),
                    "commit_plus_prove_speedup": raw_number(base_sum / candidate_sum),
                    "commit_plus_prove_change_pct": raw_number(pct_change(base_sum, candidate_sum)),
                    "baseline_proof_size_bytes": str(base_proof), "candidate_proof_size_bytes": str(candidate_proof),
                    "proof_size_speedup": raw_number(base_proof / candidate_proof),
                    "proof_size_change_pct": raw_number(pct_change(base_proof, candidate_proof)),
                    "resource_name": resource_name, "baseline_resource_count": str(base_resource),
                    "candidate_resource_count": str(candidate_resource),
                    "resource_reduction_pct": raw_number(100.0 * (1.0 - candidate_resource / base_resource)),
                    "baseline_commitment_count": str(value_int(base, "commitment_count")),
                    "candidate_commitment_count": str(value_int(candidate, "commitment_count")),
                    "commitment_change_pct": raw_number(pct_change(float(base["commitment_count"]), float(candidate["commitment_count"]))),
                })
    require(len(result) == 30, f"expected 30 final pair rows, found {len(result)}")
    return result


def original_vs_final(old_quant: list[dict[str, str]], new_quant: list[dict[str, str]],
                      old_lookup: list[dict[str, str]], new_lookup: list[dict[str, str]],
                      old_neighborhood: list[dict[str, str]], new_neighborhood: list[dict[str, str]]) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    old_q = {row["dataset"]: row for row in old_quant}
    new_q = {row["dataset"]: row for row in new_quant}
    for dataset in DATASETS:
        old, new = old_q[dataset], new_q[dataset]
        row = {key: "" for key in ORIGINAL_FIELDS}
        row.update({"record_type": "quantization", "dataset": dataset, "experiment": "quantization",
                    "scheme": "fixed_point_output", "legacy_status": old.get("status", ""),
                    "final_status": new.get("status", ""),
                    "legacy_soundness_eligibility": "not_applicable",
                    "legacy_binary_sha256": "", "final_binary_sha256": ""})
        for old_key, new_key, prefix in (
            ("mae", "native_fixed_vs_fresh_fp32_mae", "mae"),
            ("rmse", "native_fixed_vs_fresh_fp32_rmse", "rmse"),
            ("max_absolute_error", "native_fixed_vs_fresh_fp32_max_absolute_error", "max_absolute_error"),
            ("relative_l2_error", "native_fixed_vs_fresh_fp32_relative_l2_error", "relative_l2_error"),
        ):
            old_v, new_v = float(old[old_key]), float(new[new_key])
            row[f"legacy_{prefix}"] = old[old_key]
            row[f"final_{prefix}"] = new[new_key]
            row[f"{prefix}_delta"] = raw_number(new_v - old_v)
        row["comparison_note"] = "fresh FP32 logits bitwise equal historical; correctly decoded native fixed array reused; no quantization regression"
        output.append(row)

    def append_formal(old_rows: list[dict[str, str]], new_rows: list[dict[str, str]], exp: str) -> None:
        old_idx = {(r["dataset"], r["scheme"]): r for r in old_rows}
        new_idx = {(r["dataset"], r["scheme"]): r for r in new_rows}
        for key in sorted(new_idx, key=lambda k: (DATASETS.index(k[0]), k[1])):
            old, new = old_idx[key], new_idx[key]
            scheme = key[1]
            eligible = "excluded: legacy Feature Folding omitted eight raw-edge pre-xi source commitments" if exp == "lookup" and scheme == "feature_folding" else "historical correctness/performance record"
            row = {field: "" for field in ORIGINAL_FIELDS}
            row.update({"record_type": "formal", "dataset": key[0], "experiment": exp, "scheme": scheme,
                        "legacy_status": old.get("verify_status", old.get("status", "")),
                        "legacy_soundness_eligibility": eligible,
                        "legacy_proof_sha256": old.get("proof_sha256", ""),
                        "legacy_binary_sha256": old.get("binary_sha256", ""),
                        "final_status": new.get("verify_status", new.get("status", "")),
                        "final_proof_sha256": new.get("proof_sha256", ""),
                        "final_binary_sha256": new.get("binary_sha256", "")})
            for metric in ("commit_time_s", "prove_time_s", "verify_time_s"):
                old_v, new_v = float(old[metric]), float(new[metric])
                row[f"legacy_{metric}"] = old[metric]
                row[f"final_{metric}"] = new[metric]
                row[metric.replace("_time_s", "_delta_s")] = raw_number(new_v - old_v)
                row[metric.replace("_time_s", "_change_pct")] = raw_number(pct_change(old_v, new_v))
            old_size, new_size = int(old["proof_size_bytes"]), int(new["proof_size_bytes"])
            row["legacy_proof_size_bytes"], row["final_proof_size_bytes"] = str(old_size), str(new_size)
            row["proof_size_delta_bytes"] = str(new_size - old_size)
            row["proof_size_change_pct"] = raw_number(pct_change(float(old_size), float(new_size)))
            if exp == "neighborhood":
                row["comparison_note"] = "formal performance retained from selected historical proof; new 15 positive/45 negative fresh Verify audit is correctness-only"
            elif scheme == "feature_folding":
                row["comparison_note"] = "legacy proof was successfully verified under its weaker statement but is excluded; corrected full-source commitment scheme rerun"
            else:
                row["comparison_note"] = "all 15 lookup cells were matched and rerun under the corrected Feature Folding source revision"
            output.append(row)
    append_formal(old_lookup, new_lookup, "lookup")
    append_formal(old_neighborhood, new_neighborhood, "neighborhood")
    require(len(output) == 35, f"original-vs-final table expected 35 rows, found {len(output)}")
    return output


def md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(map(md_cell, headers)) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(md_cell(v) for v in row) + " |" for row in rows)
    return "\n".join(lines)


def raw_csv_section(name: str, data: bytes) -> str:
    text = data.decode("utf-8")
    if not text.endswith("\n"):
        text += "\n"
    return f"### {name}\n\n```csv\n{text}```"


def make_comparison_markdown(rows: list[dict[str, str]]) -> str:
    labels = {
        "direct_lookup": "Direct Lookup", "multi_column_lookup": "Multi-column Lookup",
        "feature_folding": "Feature Folding", "independent_verification": "Independent Verification",
        "independent_batched_kzg": "Independent Batched KZG", "shared_neighborhood": "Shared Neighborhood",
    }
    table_rows = []
    for row in rows:
        table_rows.append([
            row["dataset"], row["experiment"], f"{labels[row['baseline_scheme']]} → {labels[row['candidate_scheme']]}",
            row["baseline_commit_time_s"], row["candidate_commit_time_s"], row["commit_speedup"], row["commit_change_pct"],
            row["baseline_prove_time_s"], row["candidate_prove_time_s"], row["prove_speedup"], row["prove_change_pct"],
            row["baseline_verify_time_s"], row["candidate_verify_time_s"], row["verify_speedup"], row["verify_change_pct"],
            row["baseline_proof_size_bytes"], row["candidate_proof_size_bytes"], row["proof_size_speedup"], row["proof_size_change_pct"],
            row["baseline_resource_count"], row["candidate_resource_count"], row["resource_reduction_pct"],
        ])
    return md_table(["数据集", "实验", "基线 → 候选", "Commit 基线(s)", "Commit 候选(s)", "Commit 加速比", "Commit 变化(%)",
                     "Prove 基线(s)", "Prove 候选(s)", "Prove 加速比", "Prove 变化(%)", "Verify 基线(s)", "Verify 候选(s)",
                     "Verify 加速比", "Verify 变化(%)", "Proof Size 基线(bytes)", "Proof Size 候选(bytes)",
                     "Proof Size 比率", "Proof Size 变化(%)", "资源基线", "资源候选", "资源减少(%)"], table_rows)


def create_report(args: argparse.Namespace) -> dict[str, Any]:
    supp_root = args.supp_root.resolve(strict=True)
    results = supp_root / "results"
    require(results.is_dir() and (supp_root / "logs").is_dir(), "existing results/logs directories are required")
    lookup_path = Path(args.lookup_csv).resolve(strict=True)
    require(lookup_path.parent == results, "corrected lookup CSV must be a flat file in existing results/")
    tag = args.tag
    output_paths = {
        "lookup": results / f"lookup_final_{tag}.csv",
        "neighborhood": results / f"neighborhood_final_{tag}.csv",
        "comparison": results / f"comparison_final_{tag}.csv",
        "original_vs_final": results / f"original_vs_final_{tag}.csv",
        "report": results / f"final_check_{tag}.md",
        "raw": results / f"raw_data_final_{tag}.md",
        "manifest": results / f"final_audit_manifest_{tag}.json",
    }
    for path in output_paths.values():
        require(not path.exists() and not path.is_symlink(), f"refusing to overwrite existing output: {path}")

    qtag = args.quant_tag
    vtag = args.verify_tag
    input_paths = {
        "old_quantization": results / "quantization_error.csv",
        "old_lookup": results / "multicolumn_lookup.csv",
        "old_neighborhood": results / "neighborhood_comparison.csv",
        "old_comparison": results / "comparison_summary.csv",
        "quant_final": results / f"quantization_final_{qtag}.csv",
        "quant_stats": results / f"quantization_stats_{qtag}.csv",
        "quant_diff": results / f"quantization_diff_{qtag}.csv",
        "quant_manifest": results / f"quantization_final_manifest_{qtag}.json",
        "data_integrity_csv": results / f"data_integrity_{qtag}.csv",
        "data_integrity_json": results / f"data_integrity_{qtag}.json",
        "ppi_components": results / f"ppi_graph_counts_{qtag}.csv",
        "neighborhood_verify_csv": results / f"verification_neighborhood_batch_{vtag}.csv",
        "neighborhood_verify_json": results / f"verification_neighborhood_batch_{vtag}.json",
        "lookup_verify_csv": Path(args.lookup_verification_csv).resolve(strict=True),
        "lookup_verify_json": Path(args.lookup_verification_json).resolve(strict=True),
        "lookup_controller_stop_record": supp_root / "results/audit/lookup_fflineage_v2_controller_stop_20261110T062800Z.json",
        "historical_snapshot": results / f"historical_sha_{vtag}.json",
    }
    for name, path in input_paths.items():
        require(path.is_file(), f"required input missing ({name}): {path}")
        require(path.resolve().is_relative_to(supp_root), f"input evidence escapes supplementary directory: {path}")

    old_quant_fields, old_quant = read_csv(input_paths["old_quantization"])
    old_lookup_fields, old_lookup = read_csv(input_paths["old_lookup"])
    old_neighborhood_fields, old_neighborhood = read_csv(input_paths["old_neighborhood"])
    old_pair_fields, old_pairs = read_csv(input_paths["old_comparison"])
    q_fields, quant = read_csv(input_paths["quant_final"])
    stats_fields, stats = read_csv(input_paths["quant_stats"])
    diff_fields, quant_diff = read_csv(input_paths["quant_diff"])
    data_fields, data_rows = read_csv(input_paths["data_integrity_csv"])
    ppi_fields, ppi_rows = read_csv(input_paths["ppi_components"])
    lookup_fields, lookup = read_csv(lookup_path)
    neighborhood_fields, neighborhood = read_csv(input_paths["old_neighborhood"])
    nv_fields, neighborhood_audit = read_csv(input_paths["neighborhood_verify_csv"])
    lv_fields, lookup_audit = read_csv(input_paths["lookup_verify_csv"])
    quant_manifest = read_json(input_paths["quant_manifest"])
    data_json = read_json(input_paths["data_integrity_json"])
    neighborhood_json = read_json(input_paths["neighborhood_verify_json"])
    lookup_json = read_json(input_paths["lookup_verify_json"])

    _, dir_count, snapshot_sha = verify_historical_snapshot(supp_root, input_paths["historical_snapshot"])
    validate_quantization(quant, stats, data_json, ppi_rows)
    old_lookup_by_cell = validate_formal_rows(old_lookup, "lookup", LOOKUP_SCHEMES, supp_root)
    old_neighborhood_by_cell = validate_formal_rows(old_neighborhood, "neighborhood", NEIGHBORHOOD_SCHEMES, supp_root)
    lookup_by_cell = validate_formal_rows(lookup, "lookup", LOOKUP_SCHEMES, supp_root, corrected_lookup=True)
    require(len(old_lookup_fields) == 129 and len(old_neighborhood_fields) == 129,
            "legacy formal CSV schema changed; preserve and report its 129 source columns")
    require(set(old_lookup_fields).issubset(set(lookup_fields)),
            "corrected lookup CSV dropped one or more original 129 formal columns")
    lookup_positive, lookup_positive_count, lookup_negative_count = validate_audit_csv(
        lookup_audit, "lookup", lookup_by_cell, lookup_json, expected_negative_min=90)
    neighborhood_positive, neighborhood_positive_count, neighborhood_negative_count = validate_audit_csv(
        neighborhood_audit, "neighborhood", old_neighborhood_by_cell, neighborhood_json, expected_negative_min=45)
    require(lookup_positive_count == 15 and neighborhood_positive_count == 15,
            "positive Verify counts do not cover all thirty final configurations")
    require(lookup_negative_count + neighborhood_negative_count >= 130,
            "final negative Verify total must include the five-dataset FF source/fold mutations")

    lookup_final_fields, lookup_final_rows = attach_audit(lookup, lookup_audit, lookup_json, "lookup")
    neighborhood_final_fields, neighborhood_final_rows = attach_audit(
        neighborhood, neighborhood_audit, neighborhood_json, "neighborhood")
    pair_rows = build_pairs(lookup, neighborhood)
    original_rows = original_vs_final(old_quant, quant, old_lookup, lookup, old_neighborhood, neighborhood)

    output_csv_content: dict[str, tuple[list[str], list[dict[str, str]]]] = {
        "lookup": (lookup_final_fields, lookup_final_rows),
        "neighborhood": (neighborhood_final_fields, neighborhood_final_rows),
        "comparison": (list(PAIR_FIELDS), pair_rows),
        "original_vs_final": (list(ORIGINAL_FIELDS), original_rows),
    }
    csv_bytes: dict[str, bytes] = {}
    for name, (fields, rows) in output_csv_content.items():
        from io import StringIO
        buffer = StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="raise", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            require(set(row) == set(fields), f"output CSV schema mismatch for {name}")
            writer.writerow(row)
        csv_bytes[name] = buffer.getvalue().encode("utf-8")

    data_summary = data_json["dataset_summary"]
    edge_rows = []
    for dataset in DATASETS:
        d = data_summary[dataset]
        edge_rows.append([
            dataset, d["num_nodes"], d.get("raw_cache_edge_rows", ""), d.get("unique_directed_edges", ""),
            d.get("duplicate_directed_edge_rows", ""), d.get("raw_self_loop_rows", ""),
            d.get("unique_existing_self_loops", ""), d.get("added_missing_self_loops", ""),
            d.get("processed_edge_count", ""), d.get("graph_count", ""),
            d.get("canonical_edges_sha256_independent", ""),
        ])
    stats_rows = [[r[c] for c in ("dataset", "array", "dtype", "byte_order", "shape", "element_count", "byte_count",
                                     "zero_count", "nonzero_count", "zero_fraction", "minimum", "maximum",
                                     "mean_float64", "std_population_float64", "l2_float64", "sha256")]
                  for r in stats]
    quant_rows = [[r[c] for c in ("dataset", "native_fixed_vs_fresh_fp32_mae", "native_fixed_vs_fresh_fp32_rmse",
                                    "native_fixed_vs_fresh_fp32_max_absolute_error", "native_fixed_vs_fresh_fp32_relative_l2_error",
                                    "native_fixed_vs_fresh_fp32_reference_l2", "native_fixed_vs_fresh_fp32_error_l2",
                                    "native_fixed_vs_output_only_mismatch_count", "native_fixed_vs_output_only_max_abs_units",
                                    "fresh_fp32_sha256", "historical_fp32_sha256")]
                   for r in quant]
    lookup_rows = [[r[c] for c in ("dataset", "scheme", "commit_time_s", "prove_time_s", "verify_time_s", "proof_size_bytes",
                                     "commitment_count", "source_commitment_count", "auxiliary_commitment_count",
                                     "edge_feature_witnesses_per_edge", "edge_feature_witness_count", "proof_sha256", "binary_sha256")]
                   for r in lookup]
    neighborhood_rows = [[r[c] for c in ("dataset", "scheme", "commit_time_s", "prove_time_s", "verify_time_s", "proof_size_bytes",
                                          "commitment_count", "source_commitment_count", "auxiliary_commitment_count",
                                          "logical_sum_equation_count", "physical_prefix_state_count", "logical_accumulation_states",
                                          "proof_sha256", "binary_sha256")]
                         for r in neighborhood]

    ppi_splits: dict[str, dict[str, int]] = {}
    for row in ppi_rows:
        split = row.get("split_flag", "unknown").split(":", 1)[0]
        split_row = ppi_splits.setdefault(split, {"components": 0, "nodes": 0})
        split_row["components"] += 1
        split_row["nodes"] += int(row["node_count"])
    require(ppi_splits.get("train") == {"components": 235, "nodes": 44906} and
            ppi_splits.get("valid") == {"components": 30, "nodes": 6514} and
            ppi_splits.get("test") == {"components": 30, "nodes": 5524},
            f"PPI derived-component split summary changed: {ppi_splits}")

    report_sections = [
        "# 三个补充实验全面检查与最终结果",
        "",
        f"审计标签：`{tag}`。正式结果只有在五数据集量化复算、修复后 15 个 lookup 配置、15 个 neighborhood 配置及独立验证数据全部通过后生成。",
        "",
        "## 检查范围与证据",
        "",
        f"量化：5/5 个完整数据集；原始/缓存/配置/检查点/模型/图文件共 {data_json['data_file_count']} 项哈希证据；15 份数组统计；PPI {len(ppi_rows)} 个派生连通分量。Fresh FP32 五份数组逐字节等于历史 FP32；固定点输出数组复用已保存的 signed-int64 与反量化数组，并由独立计算验证 `fixed_i64 / 16` 和 QAT saved logits 的逐元素相等。",
        f"正式证明配置：lookup {len(lookup)} 项使用同一修复后 source revision；neighborhood {len(neighborhood)} 项沿用历史正式性能记录。最终 30 个不同 proof 均有其正式单次 Verify receipt；额外 fresh batch correctness audit 对 30 个 dataset/scheme proof 做正例重放（lookup {lookup_positive_count}、neighborhood {neighborhood_positive_count}）并对 {lookup_negative_count + neighborhood_negative_count} 个变异输入进行拒绝检查（lookup {lookup_negative_count}、neighborhood {neighborhood_negative_count}）。批量重放的 CLI/wall-clock 只用于正确性审计，不代替正式 Verify 性能。",
        "",
        "本报告把只读源码/清单审计、独立 Verify 和密码学安全证明区分开来。源码阅读核对了关系、承诺库存、随机挑战、目标分组、前缀状态和计时边界；它不是完整数学 soundness 证明。独立 Verify 证明给定 proof/statement/SRS 在实现中的关系验证通过，不扩大到完整模型推理。",
        "",
        "## 发现与修复",
        "",
        "**Feature Folding 发现实质性 soundness 漏洞。** 旧实现没有为 8 条 raw-edge 特征向量建立 `pre-ξ` 源承诺，只保留 node-fold lineage。旧 Feature Folding proof 虽能通过当时的 Verify，但没有把全部 raw-edge 特征绑定进所声称的查表关系，因此旧 Feature Folding 收据不作为最终 sound 结果。修复为先承诺全部 18 个 raw source vector，再进行折叠；Feature Folding 现为 18 个 source commitments、36 个总 commitments、每边 8 个特征 witness。statement 的 `security_budget.width_fold_numerator=14` 是两个宽度折叠各 `8−1` 项之和；它与完整 opening inventory 的 `opening_fold_degree_sum` 是不同字段，不能混用。由于该公共实现修复且三方案须匹配测量，五数据集的 Direct Lookup、Multi-column Lookup、Feature Folding 共 15 项均以修复后同一二进制重跑；旧 FF 证明只保留作历史记录。",
        "",
        "**量化数据未发现编码或输入不一致。** 五次全图、全层、全 head fresh FP32 reference forward 使用与历史 fixed run 相同的 checkpoint tensors、FP32 parameters、features、canonical edges 和预处理；fresh logits 哈希逐字节匹配历史 FP32。固定输出采用 signed int64 little-endian、`S_out=16`，反量化为 int64/16。所有五数据集的 stored QAT logits 与 fixed dequant 精确相等。Cora 的高 Relative L2 由输出量化步长与 logits 尺度接近导致：native fixed 与 independent output-only S_out=16 的整数输出完全一致，故不是字节序、解码或反量化错误。PPI 两者有 1,128,265 / 6,890,224 个整数位置不同、最大差 2 个量化单位，说明中间定点计算影响了 PPI 输出；不得把它外推到另外四个数据集。",
        "",
        "**图边统计口径已修正为 raw → unique → self-loop completion。** 不用 raw edge rows + N 直接替代规范化 E；去重、已有自环和补齐自环分别列出。五组重新构造的 canonical edge arrays 与生产缓存及原模型输入 manifest 的 edge/node pointers、哈希一致，所以没有由数据差异引发的证明重跑。",
        "",
        "**PPI 边界采用派生连通分量。** `ppi-G.json` 没有原始 `graph_id` 字段。295 是合并 GraphSAGE 图按无向连通性得到的派生分量，并非原文件中显式提供的 295 个 graph ID：train 235 个分量/44,906 节点，valid 30 个/6,514，test 30 个/5,524。原始 818,716 edge rows 与 295-component local cache 逐 byte 重建一致；其中已有 25,084 个自环，再补 31,860 个，最终 `E=850,576`。",
        "",
        "## 五数据集数据完整性与边计数",
        "",
        "raw edge rows 是原始边记录数；unique directed edges 是移除重复有向边后的数；已有自环与本次补齐自环独立统计；processed E 是实际 canonical 图的边数。",
        "",
        md_table(["数据集", "节点", "Raw edge rows", "Unique directed edges", "重复有向行", "Raw self-loop rows", "Unique existing loops", "Added missing loops", "Processed E", "图/派生分量", "Canonical edge SHA-256"], edge_rows),
        "",
        "原始、缓存、配置、checkpoint、模型和图文件逐项 SHA-256 位于 `data_integrity_*.csv`。全量 source table 保留在 raw data Markdown。",
        "",
        "## 实验 1：原始量化误差和数组统计",
        "",
        "误差口径由 full-precision FP32 logits 与 native fixed dequantized logits 独立重算：`MAE=mean(|a-b|)`；`RMSE=sqrt(mean((a-b)^2))`；`Max Absolute Error=max(|a-b|)`；`Relative L2=||a-b||₂/||a||₂`。下表全部原始精度，不做显示舍入。",
        "",
        md_table(["数据集", "MAE", "RMSE", "Max Absolute Error", "Relative L2", "Reference L2", "Error L2", "Native / output-only mismatch count", "Max integer-unit difference", "Fresh FP32 SHA-256", "Historical FP32 SHA-256"], quant_rows),
        "",
        "数组的 dtype、字节序、维度、元素/字节数、零/非零数量、比例、最小/最大、float64 均值、总体标准差、L2 和 SHA-256：",
        "",
        md_table(["数据集", "数组", "dtype", "字节序", "shape", "元素数", "字节数", "零", "非零", "零比例", "最小值", "最大值", "均值", "总体标准差", "L2", "SHA-256"], stats_rows),
        "",
        "## 实验 2：Feature Folding 修复后的 15 项 matched formal 结果",
        "",
        "方案均为完整数据集上的 layer 0/head 0、`d=8` 机制证明。Direct、Multi-column 和修复后的 Feature Folding 使用同一组 input bundle、metadata、SRS、backend/device 与 source revision；完整 proof/statement/receipt/hash 及修复 provenance 在 CSV。",
        "",
        md_table(["数据集", "方案", "Commit (s)", "Prove (s)", "Verify (s)", "Proof bytes", "KZG commitments", "Source commitments", "Aux commitments", "Feature witnesses/edge", "Edge feature witness count", "Proof SHA-256", "Binary SHA-256"], lookup_rows),
        "",
        "## 实验 3：Neighborhood 三方案结果与独立验证",
        "",
        "Neighborhood 的正式性能数据沿用既有 selected proof/receipt；本轮 15 个 fresh positive Verify 和 45 个 negative mutations 是正确性验证，不替代历史 Verify time。两项原始求和关系和两套逻辑目标仍保留；Independent 两个物理前缀，Shared Neighborhood 用一个物理共享前缀为两个逻辑目标提供贡献，不描述为两条物理 prefix。Independent Batched KZG 仅对 KZG opening 做同点评估批处理，不把两条求和关系合并。",
        "",
        md_table(["数据集", "方案", "Commit (s)", "Prove (s)", "Verify (s)", "Proof bytes", "KZG commitments", "Source commitments", "Aux commitments", "Logical sums", "Physical prefix", "Accumulation states", "Proof SHA-256", "Binary SHA-256"], neighborhood_rows),
        "",
        "## 全部 30 组性能对照",
        "",
        "加速比为 `baseline / candidate`；变化比例为 `100 × (candidate / baseline − 1)`；资源减少为 `100 × (1 − candidate / baseline)`。正的耗时/大小变化代表候选增加，正的资源减少率代表候选资源更少。比较覆盖 Commit、Prove、Verify、Commit+Prove、Proof Size、Feature witness count / accumulation-state count、KZG commitment count。所有 CSV 值保留原始精度。",
        "",
        make_comparison_markdown(pair_rows),
        "",
        "## 原始结果与最终结果差异",
        "",
        "量化指标的 fresh FP32 与历史文件逐字节相同，native fixed raw/dequant 复用且解码正确，五组指标与历史相同；这不表示重新计算了 fixed trace。Lookup 全 15 个配置重新测量，因此表内逐项列出旧/新耗时、大小和变化；旧 Feature Folding 因 raw-edge source commitments 缺失被标记为不可作为 sound 基线。Neighborhood 正式 Prove/Commit/Verify/size 未重新测量，沿用旧正式性能值；fresh independent Verify 是附加正确性证据，不写成新的性能测量。",
        "",
        md_table(list(ORIGINAL_FIELDS), [[r.get(k, "") for k in ORIGINAL_FIELDS] for r in original_rows]),
        "",
        "## 证明验证和声音性范围",
        "",
        f"修复后正式证明有 30 个配置：15 个 lookup 新 proof、15 个 neighborhood 正式 proof；每项有独立正例 Verify。负例共 {lookup_negative_count + neighborhood_negative_count} 项，其中 lookup {lookup_negative_count}、neighborhood {neighborhood_negative_count}；所有负例均按预期拒绝。每个正例绑定最终 proof 和 statement 的实际文件 hash。历史 verification-audit 中止的旧 Feature Folding 结果不计为最终正例。详细记录见 `verification_*_batch_*.csv/json` 及逐 case logs。",
        "",
        "源码静态检查与逐项库存校验是实现审查证据，不是完整数学安全证明。关系范围限定于已经准备并承诺的数据数组、公开 metadata 和 lookup/PSQ/KZG opening 机制；source SHA-256 是来源/provenance 绑定，不是对 SHA preimage 的知识证明，不能推出私有 score commitment 一定承诺对应 GAT logits。因此本结果不是完整 GAT 推理 SNARK，也不覆盖所有层、head 和完整模型。",
        "",
        "## 计时范围、失败历史和文件保护",
        "",
        "正式 runner 在 `proof_start` 之前准备 source、statement 和 SRS；这些共同准备成本不计入 Commit/Prove。Commit receipt 统计实际 KZG commitments 与 derived MSM；Prove 为 proof phase 总时长减去 Commit，包含 proof serialization。正式 Verify receipt 包括 statement/proof parse 与 verification，但扣除 SRS load；Proof Size 是实际 `proof.bin` 文件字节数，不包括 statement、SRS 或私有输入。Fresh batch Verify 的进程墙钟包括启动/加载，按正确性审计保存，不替换该性能口径。",
        "",
        "审计历史应区分 native 失败、launcher 后处理错误、未执行和取消。早期 flat launcher 将前 9 个 native Prove 的成功产物误标 `PROVE_FAILED`：Prove 子进程均 exit 0，但 launcher 从 statement 顶层读取实际位于 `native_statement.dataset` 的身份字段。第 10 个 PPI Direct 子进程也自然 exit 0并写入 proof/receipt/statement，launcher 在其完成后、更新状态前被暂停；精确 stop record 同时保留该进程退出码和文件 SHA。上述 10 份产物由恢复流程复用，不重新 Prove。修复后 15 项另行运行单独 CLI Verify 并保存正式 receipt/log，CSV 的正式 Verify 时间只取这些单次 Verify receipt。最初的 duplicate-SRS preflight/exit 130、初始错误 build entrypoint、早期 CMake reference target 目录后清理、旧 lookup batch 审计在 cell7 后停止，以及 OGBN Feature Folding 尚未完成时在 receipt 生成前取消的事件均保留原日志/记录；它们不作为最终成功或 native 证明失败。正式 Prove/Verify 尝试历史及恢复状态由 manifest/log 追溯。历史 snapshot 中的 468 个原有结果/日志文件逐一哈希匹配，supplementary 目录集合保持不变；这不表示整个审计过程从未创建过后来清理的 build 子目录。",
        "",
        "## 结果文件与哈希",
        "",
        "本报告由同目录 `reporting/build_final_audit.py` 读取明确指定的最终 lookup CSV、五数据集量化/数据完整性 CSV/JSON、旧 neighborhood formal CSV 和本轮独立 Verify CSV/JSON 生成。全部最终 CSV、报告和原始数据 Markdown 的 SHA-256 位于与结果同名的 `final_audit_manifest_*.json`；该 JSON 同时列出正式 proof、statement、receipt、log、fresh Verify receipt/log 和 source evidence 的路径/hash。",
        "",
        "输入 SHA-256 清单：",
        "",
        md_table(["证据", "相对路径", "SHA-256"], [[k, str(p.relative_to(supp_root)), sha256_file(p)] for k, p in sorted(input_paths.items())]),
        "",
        f"历史文件保护快照 `{input_paths['historical_snapshot'].relative_to(supp_root)}` SHA-256 `{snapshot_sha}`；核验 {len(read_json(input_paths['historical_snapshot'])['file_sha256'])} 个旧文件均未变，目录数 {dir_count}。",
    ]
    report_text = "\n".join(report_sections) + "\n"

    raw_names = [
        "old_quantization", "old_lookup", "old_neighborhood", "old_comparison", "quant_final", "quant_stats",
        "quant_diff", "data_integrity_csv", "ppi_components", "lookup_verify_csv", "neighborhood_verify_csv",
    ]
    raw_sections = ["# 原始数据表", ""]
    for name in raw_names:
        path = input_paths[name]
        raw_sections += [raw_csv_section(path.name, path.read_bytes()), ""]
    raw_sections += [raw_csv_section(lookup_path.name, lookup_path.read_bytes()), ""]
    for name, (_, _) in output_csv_content.items():
        raw_sections += [raw_csv_section(output_paths[name].name, csv_bytes[name]), ""]
    raw_text = "\n".join(raw_sections).rstrip() + "\n"

    evidence: dict[str, dict[str, Any]] = {}
    def add_evidence(path: Path, role: str) -> None:
        key = path.relative_to(supp_root).as_posix() if path.is_relative_to(supp_root) else str(path)
        evidence[key] = {"role": role, "sha256": sha256_file(path), "size_bytes": path.stat().st_size}

    for name, path in input_paths.items():
        add_evidence(path, f"input:{name}")
    add_evidence(lookup_path, "input:corrected_lookup_csv")
    for name, data in csv_bytes.items():
        evidence[output_paths[name].relative_to(supp_root).as_posix()] = {
            "role": f"output:{name}", "sha256": sha256_bytes(data), "size_bytes": len(data),
        }
    for row in lookup_final_rows + neighborhood_final_rows:
        for path_key in ("proof_path", "statement_path", "prove_receipt_path", "verify_receipt_path", "prove_log_path", "verify_log_path"):
            if row.get(path_key):
                p = resolve_artifact(supp_root, row[path_key])
                add_evidence(p, f"formal:{row['experiment']}/{row['dataset']}/{row['scheme']}:{path_key}")
    for rows_audit in (lookup_audit, neighborhood_audit):
        for row in rows_audit:
            for path_key in ("proof_path", "statement_path", "receipt_path", "log_path"):
                value = row.get(path_key)
                if value:
                    p = Path(value)
                    if p.is_file():
                        add_evidence(p.resolve(), f"fresh_verify:{row.get('experiment')}/{row.get('dataset')}/{row.get('scheme')}:{path_key}")
    manifest = {
        "schema": "zkgat.supplementary.final_audit_manifest.v1",
        "tag": tag,
        "quantization_tag": qtag,
        "verification_tag": vtag,
        "corrected_lookup_input": lookup_path.relative_to(supp_root).as_posix(),
        "corrected_lookup_sha256": sha256_file(lookup_path),
        "historical_snapshot_sha256": snapshot_sha,
        "historical_unchanged_file_count": len(read_json(input_paths["historical_snapshot"])["file_sha256"]),
        "supplementary_directory_count_unchanged": dir_count,
        "formal_cell_counts": {"lookup": len(lookup), "neighborhood": len(neighborhood)},
        "fresh_verification_counts": {
            "positive": lookup_positive_count + neighborhood_positive_count,
            "lookup_positive": lookup_positive_count,
            "neighborhood_positive": neighborhood_positive_count,
            "negative": lookup_negative_count + neighborhood_negative_count,
            "lookup_negative": lookup_negative_count,
            "neighborhood_negative": neighborhood_negative_count,
            "failures": 0,
        },
        "evidence": evidence,
        "outputs": {
            **{output_paths[name].relative_to(supp_root).as_posix(): {
                "sha256": sha256_bytes(csv_bytes[name]), "size_bytes": len(csv_bytes[name])}
               for name in csv_bytes},
            output_paths["report"].relative_to(supp_root).as_posix(): {
                "sha256": sha256_bytes(report_text.encode("utf-8")), "size_bytes": len(report_text.encode("utf-8"))},
            output_paths["raw"].relative_to(supp_root).as_posix(): {
                "sha256": sha256_bytes(raw_text.encode("utf-8")), "size_bytes": len(raw_text.encode("utf-8"))},
        },
    }
    manifest_text = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    output_contents = {
        output_paths[name]: data for name, data in csv_bytes.items()
    }
    output_contents[output_paths["report"]] = report_text.encode("utf-8")
    output_contents[output_paths["raw"]] = raw_text.encode("utf-8")
    output_contents[output_paths["manifest"]] = manifest_text.encode("utf-8")
    # Exclusive creation prevents accidental replacement even if a concurrent
    # process creates one of these names after the initial preflight.
    written: list[Path] = []
    try:
        for path, content in output_contents.items():
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            written.append(path)
            with os.fdopen(fd, "wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
    except Exception:
        # Never overwrite or delete any pre-existing file. Remove only files
        # created by this invocation so a partial publication cannot look final.
        for path in reversed(written):
            path.unlink(missing_ok=True)
        raise
    return {"output_paths": {key: str(value) for key, value in output_paths.items()},
            "output_hashes": manifest["outputs"], "verification_counts": manifest["fresh_verification_counts"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supp-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--tag", default="20261110T045748Z")
    parser.add_argument("--quant-tag", default="quant_audit_20261110T050111Z")
    parser.add_argument("--verify-tag", default="20261110T045748Z")
    parser.add_argument("--lookup-csv", required=True, help="corrected 15-cell CSV produced from new manifests/receipts")
    parser.add_argument("--lookup-verification-csv", required=True)
    parser.add_argument("--lookup-verification-json", required=True)
    args = parser.parse_args()
    result = create_report(args)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AuditError as error:
        raise SystemExit(f"FINAL_AUDIT_NOT_PUBLISHED: {error}")
