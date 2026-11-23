#!/usr/bin/env python3
"""Recover the reviewed lookup v2 run without repeating successful Proves.

All files are flat artifacts in the pre-existing supplementary results/logs
directories. Historical cell manifests and the initial failed postprocessor
state are read-only. Stage one validates and reuses the ten existing native
Proves, then runs the five unstarted Proves once. Stage two performs one
standalone CLI Verify per cell and writes the final CSV from native receipts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import run_lookup_v2_flat as base


RUN_ID = "fflineage_v2_resume1_20261110T064500Z"
STATE_PATH = base.AUDIT / f"lookup_{RUN_ID}_controller_state.json"
CONTROLLER_LOG = base.DETACHED_LOGS / f"lookup_{RUN_ID}_controller.log"
OLD_STATE_PATH = base.CONTROLLER_STATE
STOP_EVIDENCE_PATH = base.AUDIT / "lookup_fflineage_v2_controller_stop_20261110T062800Z.json"
FINAL_CSV_PATH = base.FINAL_CSV
OLD_RUN_ID = base.RUN_ID


def write_log_line(stream, text: str) -> None:
    stream.write(text.rstrip("\n") + "\n")
    stream.flush()


def paths_for(dataset: str, scheme: str, index: int) -> dict[str, Path]:
    new = base.output_paths(dataset, scheme, RUN_ID)
    if index <= 10:
        old = base.output_paths(dataset, scheme, OLD_RUN_ID)
        old["verify_receipt"] = new["verify_receipt"]
        old["verify_log"] = new["verify_log"]
        return old
    return new


def load_old_cases(items: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[tuple[str, str], dict[str, Any]]]:
    old_state = base.read_json(OLD_STATE_PATH)
    stop_evidence = base.read_json(STOP_EVIDENCE_PATH)
    if old_state.get("run_id") != OLD_RUN_ID or old_state.get("experiment") != "lookup":
        raise RuntimeError("old controller state does not identify the reviewed initial lookup run")
    if old_state.get("status") != "RUNNING" or len(old_state.get("cases", [])) != 10:
        raise RuntimeError("old controller state is not the preserved 10/15 interrupted state")
    if stop_evidence.get("child_pid") != 1523668 or stop_evidence.get("proc_stat_field52_exit_code") != 0:
        raise RuntimeError("PPI/direct native child exit-zero evidence is missing or mismatched")
    if stop_evidence.get("controller_gone_after_signal") is not True:
        raise RuntimeError("old controller termination evidence is incomplete")
    old_by_key = {(case.get("dataset"), case.get("scheme")): case for case in old_state["cases"]}
    expected = {(item["dataset"], item["scheme"]) for item in items[:10]}
    if set(old_by_key) != expected:
        raise RuntimeError("preserved native Prove set is not exactly the first ten matrix cells")

    recovered: dict[tuple[str, str], dict[str, Any]] = {}
    for index, item in enumerate(items[:10], start=1):
        key = (item["dataset"], item["scheme"])
        old = old_by_key[key]
        paths = base.output_paths(*key, OLD_RUN_ID)
        if old.get("index") != index or old.get("command") != base.prove_command(item, paths, old.get("seed_sha256", "")):
            raise RuntimeError(f"{key}: preserved native Prove command differs from the exact matrix cell")
        if index < 10:
            if old.get("prove_exit_code") != 0:
                raise RuntimeError(f"{key}: recorded native Prove exit status is not zero")
            if old.get("status") != "PROVE_FAILED" or old.get("failure_reason") != \
                    "Prove receipt or statement identity does not match the requested cell":
                raise RuntimeError(f"{key}: historical postprocessing failure is not the known identity-validator bug")
            if old.get("prove_log_sha256") != base.sha256_file(paths["prove_log"]):
                raise RuntimeError(f"{key}: preserved Prove log hash differs from the old controller state")
        else:
            if key != ("ppi", "direct_lookup") or old.get("status") != "PROVE_RUNNING":
                raise RuntimeError("the tenth retained Prove is not the completed PPI/direct child")
            if stop_evidence.get("proc_stat_field52_exit_code") != 0:
                raise RuntimeError("PPI/direct native Prove process exit status is not confirmed zero")
            proof = stop_evidence.get("native_artifacts", {}).get(str(paths["proof"].relative_to(base.SUPPLEMENT)), {})
            statement = stop_evidence.get("native_artifacts", {}).get(str(paths["statement"].relative_to(base.SUPPLEMENT)), {})
            receipt = stop_evidence.get("native_artifacts", {}).get(str(paths["prove_receipt"].relative_to(base.SUPPLEMENT)), {})
            if proof.get("sha256") != base.sha256_file(paths["proof"]) or \
                    statement.get("sha256") != base.sha256_file(paths["statement"]) or \
                    receipt.get("sha256") != base.sha256_file(paths["prove_receipt"]):
                raise RuntimeError("PPI/direct native output hashes differ from the preserved exit-zero evidence")
        if not paths["prove_log"].is_file():
            raise RuntimeError(f"{key}: native Prove log is missing")
        log_text = paths["prove_log"].read_text(encoding="utf-8", errors="replace")
        if f"BINARY_SHA256 {base.EXPECTED_BINARY_SHA256}" not in log_text or \
                f"COMMAND {json.dumps(old['command'])}" not in log_text:
            raise RuntimeError(f"{key}: native Prove log does not bind the reviewed binary and exact command")
        if base.sha256_file(paths["seed"]) != old.get("seed_sha256"):
            raise RuntimeError(f"{key}: retained witness seed hash differs from the controller state")
        metrics = base.validate_prove_result(item, paths)
        if metrics["prove_receipt"].get("dataset") != item["dataset"] or \
                metrics["prove_receipt"].get("scheme") != item["scheme"]:
            raise RuntimeError(f"{key}: receipt identity differs from the requested cell")
        recovered[key] = {
            "index": index, "dataset": item["dataset"], "scheme": item["scheme"],
            "status": "PROVE_SUCCEEDED_REUSED", "native_prove_exit_code": 0,
            "prove_origin_run_id": OLD_RUN_ID, "reused_after_postprocessing_identity_bug": True,
            "original_controller_status": old.get("status"),
            "original_controller_failure_reason": old.get("failure_reason", ""),
            "original_controller_case_state": old,
            "outputs": {name: str(path.relative_to(base.SUPPLEMENT)) for name, path in paths.items()},
            "metrics": metrics,
        }
    return {"old_state": old_state, "stop_evidence": stop_evidence}, recovered


def new_state(items: list[dict[str, Any]], build_info: dict[str, Any], old_info: dict[str, Any],
              recovered: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    cases = [recovered[(item["dataset"], item["scheme"])] for item in items[:10]]
    return {
        "schema": "zkgat.supplementary.lookup_flat_resume.v1", "run_id": RUN_ID,
        "status": "PROVE_RUNNING", "experiment": "lookup", "datasets": list(base.DATASETS),
        "schemes": list(base.SCHEMES), "binary_path": str(base.BINARY.relative_to(base.SUPPLEMENT)),
        "binary_sha256": base.EXPECTED_BINARY_SHA256,
        "build_manifest_path": str(base.BUILD_MANIFEST.relative_to(base.SUPPLEMENT)),
        "build_manifest_sha256": build_info["build_manifest_sha256"],
        "source_manifest_path": str(base.SOURCE_MANIFEST.relative_to(base.SUPPLEMENT)),
        "source_manifest_sha256": build_info["source_manifest_sha256"],
        "old_controller_state_path": str(OLD_STATE_PATH.relative_to(base.SUPPLEMENT)),
        "old_controller_state_sha256": base.sha256_file(OLD_STATE_PATH),
        "old_controller_state_status": old_info["old_state"].get("status"),
        "controller_stop_evidence_path": str(STOP_EVIDENCE_PATH.relative_to(base.SUPPLEMENT)),
        "controller_stop_evidence_sha256": base.sha256_file(STOP_EVIDENCE_PATH),
        "started_at_utc": base.utc_now(), "controller_pid": os.getpid(),
        "controller_log_path": str(CONTROLLER_LOG.relative_to(base.SUPPLEMENT)),
        "formal_verify_mode": "one standalone native CLI verify per dataset/scheme; verify-batch excluded",
        "historical_manifests_read_only": True, "old_native_proves_reused_count": 10,
        "new_native_proves_to_run_count": 5, "cases": cases,
    }


def run_prove_stage() -> int:
    if STATE_PATH.exists() or FINAL_CSV_PATH.exists():
        raise RuntimeError("resume run or final CSV already exists; refusing to overwrite any output")
    build_info = base.build_provenance()
    base_fields, templates = base.base_rows()
    items = [base.cell_inputs(dataset, scheme) for dataset in base.DATASETS for scheme in base.SCHEMES]
    old_info, recovered = load_old_cases(items)
    if len(templates) != 15 or len(recovered) != 10:
        raise RuntimeError("resume precondition does not contain fifteen templates and ten authenticated retained Proves")
    outputs = {(item["dataset"], item["scheme"]): paths_for(item["dataset"], item["scheme"], i)
               for i, item in enumerate(items, start=1)}
    for item in items[10:]:
        paths = outputs[(item["dataset"], item["scheme"])]
        collisions = [str(path) for path in paths.values() if path.exists() or path.is_symlink()]
        if collisions:
            raise RuntimeError("refusing to overwrite unstarted-cell outputs: " + ", ".join(collisions))
    state = new_state(items, build_info, old_info, recovered)
    base.atomic_json(STATE_PATH, state)
    if not CONTROLLER_LOG.exists():
        with CONTROLLER_LOG.open("x", encoding="utf-8") as log:
            write_log_line(log, f"RESUME_START {base.utc_now()} run_id={RUN_ID} pid={os.getpid()}")
    with CONTROLLER_LOG.open("a", encoding="utf-8", buffering=1) as log:
        write_log_line(log, f"OLD_PROVES_REUSED 10 state_sha256={state['old_controller_state_sha256']}")
        write_log_line(log, f"BINARY {base.BINARY} sha256={base.EXPECTED_BINARY_SHA256}")
        for index, item in enumerate(items[10:], start=11):
            dataset, scheme = item["dataset"], item["scheme"]
            paths = outputs[(dataset, scheme)]
            case: dict[str, Any] = {
                "index": index, "dataset": dataset, "scheme": scheme, "status": "PREPARED",
                "prove_origin_run_id": RUN_ID, "reused_after_postprocessing_identity_bug": False,
                "input_bundle_sha256": item["historical_manifest"]["real_input_bundle_sha256"],
                "input_file_sha256": item["real_input_sha256"], "metadata_sha256": item["metadata_sha256"],
                "score_source_sha256": item["score_source_sha256"], "srs_manifest_sha256": item["srs_manifest_sha256"],
                "outputs": {name: str(path.relative_to(base.SUPPLEMENT)) for name, path in paths.items()},
                "system_before": base.snapshot_system(),
            }
            case["system_before_sha256"] = base.sha256_json(case["system_before"])
            seed_hash = base.create_seed(paths["seed"])
            case["seed_sha256"] = seed_hash
            command = base.prove_command(item, paths, seed_hash)
            case["command"] = command
            case["status"] = "PROVE_RUNNING"
            case["prove_started_at_utc"] = base.utc_now()
            state["current_case"] = {"index": index, "dataset": dataset, "scheme": scheme, "stage": "PROVE_RUNNING"}
            state["cases"].append(case)
            base.atomic_json(STATE_PATH, state)
            write_log_line(log, f"CASE_START {base.utc_now()} {index}/15 {dataset}/{scheme} pid={os.getpid()}")
            print(f"RESUME_PROVE_START {index}/15 dataset={dataset} scheme={scheme} pid={os.getpid()}", flush=True)
            code, elapsed = base.run_prove(command, paths["prove_log"])
            case["native_prove_exit_code"] = code
            case["prove_controller_wall_seconds"] = elapsed
            case["prove_completed_at_utc"] = base.utc_now()
            case["system_after"] = base.snapshot_system()
            case["system_after_sha256"] = base.sha256_json(case["system_after"])
            try:
                if code != 0:
                    raise RuntimeError(f"native Prove process exited with {code}")
                case["metrics"] = base.validate_prove_result(item, paths)
                case["status"] = "PROVE_SUCCEEDED"
            except Exception as error:
                case["status"] = "PROVE_FAILED"
                case["failure_reason"] = str(error)
            case["prove_log_sha256"] = base.sha256_file(paths["prove_log"])
            write_log_line(log, f"CASE_RESULT {base.utc_now()} {index}/15 {dataset}/{scheme} status={case['status']} wall={elapsed:.3f}s")
            state["current_case"] = {"index": index, "dataset": dataset, "scheme": scheme, "stage": "PROVE_RESULT_RECORDED"}
            base.atomic_json(STATE_PATH, state)
            print(f"RESUME_PROVE_RESULT {index}/15 dataset={dataset} scheme={scheme} status={case['status']} wall={elapsed:.3f}s", flush=True)
        failed = [case for case in state["cases"] if case["status"] not in ("PROVE_SUCCEEDED", "PROVE_SUCCEEDED_REUSED")]
        state["status"] = "PROVE_FAILED" if failed else "PROVE_COMPLETE_VERIFY_PENDING"
        state["finished_prove_at_utc"] = base.utc_now()
        state["failed_cases"] = [{"dataset": c["dataset"], "scheme": c["scheme"], "reason": c.get("failure_reason")} for c in failed]
        state.pop("current_case", None)
        base.atomic_json(STATE_PATH, state)
        write_log_line(log, f"PROVE_PHASE_FINISH {base.utc_now()} status={state['status']} failed={len(failed)}/15")
    return 0 if not failed else 1


def validate_verify(item: dict[str, Any], paths: dict[str, Path], metrics: dict[str, Any]) -> dict[str, Any]:
    if not paths["verify_receipt"].is_file() or paths["verify_receipt"].is_symlink() or paths["verify_receipt"].stat().st_size == 0:
        raise RuntimeError("standalone Verify exited successfully without a regular nonempty receipt")
    receipt = base.read_json(paths["verify_receipt"])
    p = metrics["prove_receipt"]
    expected = {
        "format": "zkgat_supplementary_verify_receipt_v1", "experiment": "lookup",
        "dataset": item["dataset"], "scheme": item["scheme"], "accepted": True,
        "proof_sha256": metrics["proof_sha256"], "statement_sha256": metrics["statement_sha256"],
        "inventory_sha256": p["inventory_sha256"], "security_budget_sha256": p["security_budget_sha256"],
        "commitment_count": p["commitment_count"], "opening_group_count": p["opening_group_count"],
        "opening_fold_degree_sum": p["opening_fold_degree_sum"],
        "source_relation_sha256": p["source_relation_sha256"], "source_score_sha256": p["source_score_sha256"],
        "pair_input_commitment_sha256": p["pair_input_commitment_sha256"],
        "nodes": item["node_count"], "edges": item["edge_count"], "graphs": item["graph_count"], "width": 8,
        "srs_manifest_sha256": item["srs_manifest_sha256"],
        "real_input_bundle_sha256": item["historical_manifest"]["real_input_bundle_sha256"],
        "real_input_metadata_sha256": item["metadata_sha256"],
    }
    for field, value in expected.items():
        if receipt.get(field) != value:
            raise RuntimeError(f"standalone Verify receipt {field} mismatch: {receipt.get(field)!r} != {value!r}")
    if receipt.get("scheme_id") != p.get("scheme_id"):
        raise RuntimeError("standalone Verify receipt scheme id differs from the Prove receipt")
    if not isinstance(receipt.get("verify_time_ms"), (int, float)) or not math.isfinite(float(receipt["verify_time_ms"])) or receipt["verify_time_ms"] < 0:
        raise RuntimeError("standalone Verify receipt has an invalid verify_time_ms")
    if receipt.get("proof_size_bytes") != metrics["proof_size_bytes"]:
        raise RuntimeError("standalone Verify receipt reports a different proof size")
    return receipt


def verify_command(paths: dict[str, Path], item: dict[str, Any]) -> list[str]:
    return [str(base.BINARY), "verify", "--proof", str(paths["proof"]), "--statement", str(paths["statement"]),
            "--srs", str(item["srs"]), "--receipt-out", str(paths["verify_receipt"])]


def run_native_verify(command: list[str], log_path: Path) -> tuple[int, float, str, str]:
    start = time.monotonic()
    started_utc = base.utc_now()
    with log_path.open("x", encoding="utf-8", buffering=1) as log:
        write_log_line(log, f"STARTED_AT_UTC {started_utc}")
        write_log_line(log, f"COMMAND {json.dumps(command)}")
        write_log_line(log, f"BINARY_SHA256 {base.EXPECTED_BINARY_SHA256}")
        write_log_line(log, "VERIFY_EXECUTION_MODE single_cli_verify")
        proc = subprocess.Popen(command, cwd=base.SUPPLEMENT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1,
                                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
        code = proc.wait()
        elapsed = time.monotonic() - start
        write_log_line(log, f"EXIT_CODE {code}")
        write_log_line(log, f"ELAPSED_WALL_SECONDS {elapsed:.9f}")
        write_log_line(log, f"FINISHED_AT_UTC {base.utc_now()}")
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return code, elapsed, started_utc, text


def csv_row(item: dict[str, Any], paths: dict[str, Path], metrics: dict[str, Any], verify: dict[str, Any],
            build_info: dict[str, Any], state: dict[str, Any], case: dict[str, Any],
            fields: list[str], template: dict[str, str]) -> dict[str, Any]:
    proof_run = case["prove_origin_run_id"]
    p = metrics["prove_receipt"]
    verify_log_text = paths["verify_log"].read_text(encoding="utf-8", errors="replace")
    command = case["verify_command"]
    system_start = case.get("verify_system_before", {})
    system_end = case.get("verify_system_after", {})
    row = dict(template)
    row.update({
        "experiment": "lookup", "dataset": item["dataset"], "scheme": item["scheme"], "status": "VERIFY_OK",
        "node_count": p["nodes"], "normalized_edge_count": p["edges"], "edge_count": p["edges"],
        "graph_count": p["graphs"], "width": p["width"], "layer": p["layer"], "head": p["head"],
        "formal_head_width": p["formal_head_width"], "commit_time_s": float(p["commitment_time_ms"]) / 1000.0,
        "prove_time_s": float(p["prove_time_ms"]) / 1000.0,
        "verify_time_s": float(verify["verify_time_ms"]) / 1000.0,
        "proof_size_bytes": metrics["proof_size_bytes"], "statement_size_bytes": metrics["statement_size_bytes"],
        "proof_sha256": metrics["proof_sha256"], "statement_sha256": metrics["statement_sha256"],
        "inventory_sha256": p["inventory_sha256"], "security_budget_sha256": p["security_budget_sha256"],
        "commitment_count": len(metrics["commitment_labels"]), "opening_group_count": len(metrics["opening_groups"]),
        "opening_claim_count": sum(len(g["members"]) for g in metrics["opening_groups"]),
        "opening_fold_degree_sum": int(p["opening_fold_degree_sum"]),
        "source_relation_sha256": p["source_relation_sha256"], "source_score_sha256": p["source_score_sha256"],
        "pair_input_commitment_sha256": p["pair_input_commitment_sha256"], "srs_id": p["srs_id"],
        "srs_manifest_sha256": p["srs_manifest_sha256"],
        "real_input_bundle_sha256": p["real_input_bundle_sha256"],
        "real_input_metadata_sha256": p["real_input_metadata_sha256"],
        "real_input_witness_sha256": p["real_input_witness_sha256"],
        "checkpoint_bundle_sha256": p["checkpoint_bundle_sha256"], "source_manifest_sha256": p["source_manifest_sha256"],
        "backend": p["backend"], "device": 0, "actual_cuda": p["actual_cuda"],
        "binary_path": str(base.BINARY.relative_to(base.SUPPLEMENT)), "binary_sha256": base.EXPECTED_BINARY_SHA256,
        "protocol_build_manifest_path": str(base.BUILD_MANIFEST.relative_to(base.SUPPLEMENT)),
        "protocol_build_manifest_sha256": build_info["build_manifest_sha256"],
        "protocol_source_manifest_path": str(base.SOURCE_MANIFEST.relative_to(base.SUPPLEMENT)),
        "protocol_source_manifest_sha256": build_info["source_manifest_sha256"],
        "protocol_selected_build_path": str(base.BUILD_SELECTION.relative_to(base.SUPPLEMENT)),
        "protocol_selected_build_sha256": build_info["selection_sha256"],
        "source_fingerprint": build_info["build"].get("protocol_source_tree_sha256", ""),
        "protocol_source_fingerprint": build_info["build"].get("protocol_source_tree_sha256", ""),
        "orchestrator_source_fingerprint": "",
        "native_core_source_tree_sha256": build_info["build"].get("native_core_source_tree_sha256", ""),
        "native_core_library_path": build_info["build"].get("native_core_library_path", ""),
        "native_core_library_sha256": build_info["build"].get("native_core_library_sha256", ""),
        "native_core_source_manifest_path": build_info["build"].get("native_core_source_manifest_path") or "",
        "native_core_source_manifest_sha256": build_info["build"].get("native_core_source_manifest_sha256", ""),
        "native_core_provenance_header_path": "",
        "native_core_provenance_header_sha256": "",
        "native_core_embedded_source_tree_hash": "",
        "native_core_manifest_file_count": "", "native_core_captured_overlap_count": "",
        "protocol_build_flags": json.dumps(build_info["build"].get("compile_flags", {}), sort_keys=True),
        "compiler_id": "GNU", "compiler_version": build_info["build"].get("compiler_banner", ""),
        "cuda_version": build_info["build"].get("cuda_banner", ""), "link_flags": build_info["build"].get("link_flags", ""),
        "build_type": "",
        "source_hash_before_build": "", "source_hash_after_build": "", "source_stable": "",
        "context_snapshot_id": "", "context_snapshot_sha256": "", "context_manifest_path": "",
        "seed_sha256": base.sha256_file(paths["seed"]), "selected_attempt_id": RUN_ID,
        "attempt_count": 1, "failed_attempt_count": 0,
        "resume_scope": "one native Prove per cell; ten authenticated outputs reused after postprocessor-only identity fix",
        "proof_path": str(paths["proof"].relative_to(base.RESULTS)),
        "statement_path": str(paths["statement"].relative_to(base.RESULTS)),
        "prove_receipt_path": str(paths["prove_receipt"].relative_to(base.RESULTS)),
        "verify_receipt_path": str(paths["verify_receipt"].relative_to(base.RESULTS)),
        "prove_log_path": str(paths["prove_log"].relative_to(base.SUPPLEMENT)),
        "verify_log_path": str(paths["verify_log"].relative_to(base.SUPPLEMENT)),
        "verify_exit_code": 0, "verify_status": "VERIFY_OK",
        "verify_marker": "VERIFY_OK" if "VERIFY_OK" in verify_log_text else "",
    })
    security = metrics["security_budget"]
    if item["scheme"] == "direct_lookup":
        route_count, tuple_width, feature_per_edge, source_count, auxiliary = 9, 2, 8, 18, 144
    elif item["scheme"] == "multi_column_lookup":
        route_count, tuple_width, feature_per_edge, source_count, auxiliary = 1, 10, 8, 18, 16
    else:
        route_count, tuple_width, feature_per_edge, source_count, auxiliary = 1, 3, 8, 18, 18
    row.update({
        "lookup_argument_count": route_count,
        "logical_lookup_positions": route_count * (int(p["nodes"]) + int(p["edges"])),
        "tuple_width": tuple_width, "edge_feature_witnesses_per_edge": feature_per_edge,
        "edge_feature_witness_count": feature_per_edge * int(p["edges"]),
        "edge_score_witnesses_per_edge": 1, "edge_score_witness_count": int(p["edges"]),
        "source_commitment_count": source_count, "auxiliary_polynomial_count": auxiliary,
        "auxiliary_commitment_count": auxiliary,
    })
    # Carry verified input-producer metadata, but keep it explicitly separate
    # from the b797 proof/build provenance represented above.
    hist = item["historical_manifest"]
    score_record = base.read_json(item["score_receipt"])
    producer_rel = template.get("canonical_score_source_producer_path", "")
    producer_path = base.supplement_path(producer_rel, "canonical score-source input producer")
    producer_sha = score_record.get("producer_binary_sha256")
    producer_expected = base.supplement_path(
        f"runtime/protocol_build/{producer_sha}/gatzk_supplementary", "score-source producer binary by receipt hash"
    ) if isinstance(producer_sha, str) else None
    if score_record.get("dataset") != item["dataset"] or \
            score_record.get("canonical_score_source_sha256") != item["score_source_sha256"] or \
            score_record.get("input_bundle_sha256") != hist["real_input_bundle_sha256"] or \
            score_record.get("input_metadata_sha256") != item["metadata_sha256"] or \
            score_record.get("source_score_sha256") != hist["canonical_score_source_semantic_sha256"]:
        raise RuntimeError("canonical score-source receipt does not bind the current prepared input and semantic score")
    if producer_expected is None or producer_path != producer_expected or producer_path.is_symlink() or \
            base.sha256_file(producer_path) != producer_sha or \
            template.get("canonical_score_source_producer_sha256") != producer_sha or \
            template.get("canonical_score_source_producer_recorded_path") != score_record.get("producer_binary_path"):
        raise RuntimeError("historical CSV input-producer fields do not match the retained score-source receipt/binary")
    source_log_rel = hist.get("canonical_score_source_log_path", "")
    source_log_hash = hist.get("canonical_score_source_log_sha256", "")
    source_log_path = base.supplement_path(source_log_rel, "canonical score-source input log")
    if base.sha256_file(source_log_path) != source_log_hash:
        raise RuntimeError("canonical score-source input log hash differs from the historical cell manifest")
    row.update({
        "canonical_score_source_path": str(item["score_source"].relative_to(base.SUPPLEMENT)),
        "canonical_score_source_sha256": item["score_source_sha256"],
        "canonical_score_source_receipt_path": str(item["score_receipt"].relative_to(base.SUPPLEMENT)),
        "canonical_score_source_receipt_sha256": item["score_receipt_sha256"],
        "canonical_score_source_semantic_sha256": hist["canonical_score_source_semantic_sha256"],
        "canonical_score_source_log_path": hist.get("canonical_score_source_log_path", ""),
        "canonical_score_source_log_sha256": hist.get("canonical_score_source_log_sha256", ""),
        "real_input_bundle_sha256": hist["real_input_bundle_sha256"],
        "real_input_metadata_sha256": item["metadata_sha256"],
        "prepared_bundle_path": str(item["real_input"].relative_to(base.SUPPLEMENT)),
        "prepared_metadata_path": str(item["metadata"].relative_to(base.SUPPLEMENT)),
        "prepared_metadata_sha256": item["metadata_sha256"],
        "srs_preflight_path": hist.get("srs_preflight_path", ""),
        "srs_preflight_sha256": item["srs_preflight_sha256"],
        "canonical_score_source_producer_path": str(producer_path.relative_to(base.SUPPLEMENT)),
        "canonical_score_source_producer_sha256": producer_sha,
        "canonical_score_source_producer_recorded_path": score_record["producer_binary_path"],
        "formal_srs_path": str(item["srs"]),
        "srs_manifest_path": str(item["srs_manifest"]),
    })
    extra = {
        "formal_run_id": RUN_ID,
        "build_revision": build_info["build"].get("build_revision", ""),
        "build_manifest_path": str(base.BUILD_MANIFEST.relative_to(base.SUPPLEMENT)),
        "build_manifest_sha256": build_info["build_manifest_sha256"],
        "source_manifest_path": str(base.SOURCE_MANIFEST.relative_to(base.SUPPLEMENT)),
        "build_source_manifest_sha256": build_info["source_manifest_sha256"],
        "source_tree_sha256": build_info["build"].get("protocol_source_tree_sha256", ""),
        "compiled_input_tree_sha256": build_info["build"].get("compiled_input_tree_sha256", ""),
        "build_binary_path": str(base.BINARY.relative_to(base.SUPPLEMENT)),
        "build_binary_sha256": base.EXPECTED_BINARY_SHA256,
        "selected_build_path": str(base.BUILD_SELECTION.relative_to(base.SUPPLEMENT)),
        "selected_build_sha256": build_info["selection_sha256"],
        "controller_state_path": str(STATE_PATH.relative_to(base.SUPPLEMENT)),
        "controller_state_sha256": base.sha256_file(STATE_PATH),
        "prove_environment_start_sha256": case.get("system_before_sha256", ""),
        "prove_environment_end_sha256": case.get("system_after_sha256", ""),
        "prove_controller_wall_seconds": case.get("prove_controller_wall_seconds", ""),
        "verify_execution_mode": "single_cli_verify",
        "verify_command_json": json.dumps(command, separators=(",", ":")),
        "verify_command_sha256": hashlib.sha256(json.dumps(command, separators=(",", ":")).encode()).hexdigest(),
        "verify_binary_path": str(base.BINARY.relative_to(base.SUPPLEMENT)),
        "verify_binary_sha256": base.EXPECTED_BINARY_SHA256,
        "verify_receipt_sha256": base.sha256_file(paths["verify_receipt"]),
        "verify_log_sha256": base.sha256_file(paths["verify_log"]),
        "verify_process_wall_seconds": case.get("verify_process_wall_seconds", ""),
        "verify_environment_before_sha256": case.get("verify_system_before_sha256", ""),
        "verify_environment_after_sha256": case.get("verify_system_after_sha256", ""),
        "verify_batch_manifest_path": "",
        "verify_case_return": "",
        "protocol_version": "feature_folding_dual_source_lineage_v2",
        "width_fold_numerator": int(security["width_fold_numerator"]) if item["scheme"] == "feature_folding" else "",
        "historical_cell_manifest_sha256": item["historical_manifest_sha256"],
        "historical_result_not_selected": "true",
        "prove_artifact_origin_run_id": proof_run,
        "prove_reused_after_postprocessing_fix": "true" if case.get("reused_after_postprocessing_identity_bug") else "false",
        "old_controller_case_status": case.get("original_controller_status", ""),
        "old_controller_failure_reason": case.get("original_controller_failure_reason", ""),
        "native_prove_exit_code": case.get("native_prove_exit_code", 0),
        "native_prove_receipt_sha256": metrics["prove_receipt_sha256"],
        "native_prove_log_sha256": case.get("prove_log_sha256", base.sha256_file(paths["prove_log"])),
        "canonical_score_source_producer_role": "input_sidecar_producer; not the b797 formal-proof producer",
    }
    row.update(extra)
    missing = [field for field in fields if field not in row]
    if missing:
        raise RuntimeError(f"formal CSV row omitted fields: {missing}")
    return row


def run_verify_stage() -> int:
    if not STATE_PATH.is_file():
        raise RuntimeError("resume state is missing; run --resume-prove first")
    state = base.read_json(STATE_PATH)
    if state.get("run_id") != RUN_ID or state.get("status") not in ("PROVE_COMPLETE_VERIFY_PENDING", "VERIFY_RUNNING"):
        raise RuntimeError("resume state is not ready for formal standalone Verify")
    build_info = base.build_provenance()
    fields, templates = base.base_rows()
    items = [base.cell_inputs(dataset, scheme) for dataset in base.DATASETS for scheme in base.SCHEMES]
    case_by_key = {(c["dataset"], c["scheme"]): c for c in state.get("cases", [])}
    if len(case_by_key) != 15 or len(templates) != 15:
        raise RuntimeError("formal Verify requires all fifteen matrix Proves and CSV templates")
    if any(c.get("status") not in ("PROVE_SUCCEEDED", "PROVE_SUCCEEDED_REUSED") for c in case_by_key.values()):
        raise RuntimeError("formal Verify cannot start while any matrix Prove is unsuccessful")
    _, templates_by_key = base.base_rows()
    extra_fields = [
        "formal_run_id", "build_revision", "build_manifest_path", "build_manifest_sha256",
        "source_manifest_path", "build_source_manifest_sha256", "source_tree_sha256", "compiled_input_tree_sha256",
        "formal_srs_path", "srs_manifest_path",
        "build_binary_path", "build_binary_sha256", "selected_build_path", "selected_build_sha256",
        "controller_state_path", "controller_state_sha256", "prove_environment_start_sha256",
        "prove_environment_end_sha256", "prove_controller_wall_seconds", "verify_execution_mode",
        "verify_command_json", "verify_command_sha256", "verify_binary_path", "verify_binary_sha256",
        "verify_receipt_sha256", "verify_log_sha256", "verify_process_wall_seconds",
        "verify_environment_before_sha256", "verify_environment_after_sha256", "verify_batch_manifest_path",
        "verify_case_return", "protocol_version", "width_fold_numerator", "historical_cell_manifest_sha256",
        "historical_result_not_selected", "prove_artifact_origin_run_id", "prove_reused_after_postprocessing_fix",
        "old_controller_case_status", "old_controller_failure_reason", "native_prove_exit_code",
        "native_prove_receipt_sha256", "native_prove_log_sha256", "canonical_score_source_producer_role",
    ]
    csv_fields = fields + extra_fields
    if len(csv_fields) != len(set(csv_fields)):
        repeated = sorted({field for field in csv_fields if csv_fields.count(field) > 1})
        raise RuntimeError(f"formal CSV header contains duplicate names: {repeated}")
    if FINAL_CSV_PATH.exists() or FINAL_CSV_PATH.is_symlink():
        raise RuntimeError(f"refusing to overwrite final CSV: {FINAL_CSV_PATH}")
    state["status"] = "VERIFY_RUNNING"
    state["formal_verify_mode"] = "single_cli_verify_per_cell; batch correctness audit excluded from CSV timing"
    base.atomic_json(STATE_PATH, state)
    with CONTROLLER_LOG.open("a", encoding="utf-8", buffering=1) as log:
        rows = []
        for index, item in enumerate(items, start=1):
            key = (item["dataset"], item["scheme"])
            case = case_by_key[key]
            paths = paths_for(item["dataset"], item["scheme"], index)
            metrics = base.validate_prove_result(item, paths)
            if case.get("metrics", {}).get("proof_sha256") not in (None, metrics["proof_sha256"]):
                raise RuntimeError(f"{key}: saved controller proof hash differs from current proof artifact")
            existing_receipt = paths["verify_receipt"].exists()
            if case.get("verify_status") == "VERIFY_OK":
                verify = validate_verify(item, paths, metrics)
                write_log_line(log, f"VERIFY_REUSE {index}/15 {key[0]}/{key[1]} receipt_sha256={base.sha256_file(paths['verify_receipt'])}")
            elif existing_receipt:
                # A receipt may outlive a controller interruption. Only reuse
                # it when the original standalone command/log prove exit 0.
                if not paths["verify_log"].is_file():
                    raise RuntimeError(f"{key}: orphan Verify receipt exists without its formal CLI log")
                txt = paths["verify_log"].read_text(encoding="utf-8", errors="replace")
                cmd = verify_command(paths, item)
                if f"COMMAND {json.dumps(cmd)}" not in txt or "EXIT_CODE 0" not in txt or "VERIFY_OK" not in txt:
                    raise RuntimeError(f"{key}: existing Verify receipt lacks matching standalone success evidence")
                verify = validate_verify(item, paths, metrics)
                case["verify_status"] = "VERIFY_OK"
                case["verify_receipt_sha256"] = base.sha256_file(paths["verify_receipt"])
                case["verify_log_sha256"] = base.sha256_file(paths["verify_log"])
                write_log_line(log, f"VERIFY_RECOVERED {index}/15 {key[0]}/{key[1]}")
            else:
                case["verify_system_before"] = base.snapshot_system()
                case["verify_system_before_sha256"] = base.sha256_json(case["verify_system_before"])
                command = verify_command(paths, item)
                case["verify_command"] = command
                case["verify_started_at_utc"] = base.utc_now()
                state["current_case"] = {"index": index, "dataset": item["dataset"], "scheme": item["scheme"], "stage": "VERIFY_RUNNING"}
                base.atomic_json(STATE_PATH, state)
                write_log_line(log, f"VERIFY_START {base.utc_now()} {index}/15 {key[0]}/{key[1]} pid={os.getpid()}")
                print(f"FORMAL_VERIFY_START {index}/15 dataset={key[0]} scheme={key[1]} pid={os.getpid()}", flush=True)
                code, elapsed, verify_started, text = run_native_verify(command, paths["verify_log"])
                case["verify_exit_code"] = code
                case["verify_process_wall_seconds"] = elapsed
                case["verify_started_at_utc"] = verify_started
                case["verify_completed_at_utc"] = base.utc_now()
                case["verify_system_after"] = base.snapshot_system()
                case["verify_system_after_sha256"] = base.sha256_json(case["verify_system_after"])
                case["verify_log_sha256"] = base.sha256_file(paths["verify_log"])
                case["verify_command_sha256"] = hashlib.sha256(json.dumps(command, separators=(",", ":")).encode()).hexdigest()
                if code != 0:
                    case["verify_status"] = "VERIFY_FAILED"
                    case["verify_failure_reason"] = f"native standalone Verify exited with {code}"
                    state["status"] = "VERIFY_FAILED"
                    base.atomic_json(STATE_PATH, state)
                    raise RuntimeError(f"{key}: standalone native Verify failed with exit code {code}; output retained")
                verify = validate_verify(item, paths, metrics)
                if "VERIFY_OK" not in text:
                    raise RuntimeError(f"{key}: native Verify log omitted the success marker")
                case["verify_status"] = "VERIFY_OK"
                case["verify_receipt_sha256"] = base.sha256_file(paths["verify_receipt"])
                state["current_case"] = {"index": index, "dataset": item["dataset"], "scheme": item["scheme"], "stage": "VERIFY_OK"}
                base.atomic_json(STATE_PATH, state)
                write_log_line(log, f"VERIFY_RESULT {base.utc_now()} {index}/15 {key[0]}/{key[1]} status=VERIFY_OK verify_ms={verify['verify_time_ms']}")
                print(f"FORMAL_VERIFY_RESULT {index}/15 dataset={key[0]} scheme={key[1]} status=VERIFY_OK verify_ms={verify['verify_time_ms']}", flush=True)
            case["verify_command"] = case.get("verify_command") or verify_command(paths, item)
            case["verify_system_before_sha256"] = case.get("verify_system_before_sha256", "")
            case["verify_system_after_sha256"] = case.get("verify_system_after_sha256", "")
            rows.append(csv_row(item, paths, metrics, verify, build_info, state, case, csv_fields, templates_by_key[key]))
            base.atomic_json(STATE_PATH, state)
        if len(rows) != 15:
            raise RuntimeError("formal Verify matrix is incomplete")
        expected_fields = set(csv_fields)
        for row_index, row in enumerate(rows, start=1):
            if set(row) != expected_fields:
                missing = sorted(expected_fields - set(row))
                unexpected = sorted(set(row) - expected_fields)
                raise RuntimeError(f"CSV row {row_index} schema mismatch: missing={missing} unexpected={unexpected}")
        with FINAL_CSV_PATH.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=csv_fields, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        state["status"] = "FORMAL_VERIFY_COMPLETE"
        state["final_csv_path"] = str(FINAL_CSV_PATH.relative_to(base.SUPPLEMENT))
        state["final_csv_sha256"] = base.sha256_file(FINAL_CSV_PATH)
        state["finished_formal_verify_at_utc"] = base.utc_now()
        state.pop("current_case", None)
        base.atomic_json(STATE_PATH, state)
        write_log_line(log, f"FORMAL_VERIFY_MATRIX_COMPLETE {base.utc_now()} cells={len(rows)} csv_sha256={state['final_csv_sha256']}")
    return 0


def preflight() -> dict[str, Any]:
    build_info = base.build_provenance()
    fields, templates = base.base_rows()
    items = [base.cell_inputs(dataset, scheme) for dataset in base.DATASETS for scheme in base.SCHEMES]
    _, recovered = load_old_cases(items)
    new_cells = []
    for index, item in enumerate(items, start=1):
        paths = paths_for(item["dataset"], item["scheme"], index)
        if index > 10:
            new_cells.append({"dataset": item["dataset"], "scheme": item["scheme"],
                              "output_collisions": [str(p) for p in paths.values() if p.exists() or p.is_symlink()]})
    return {
        "run_id": RUN_ID, "binary_sha256": base.EXPECTED_BINARY_SHA256,
        "build_manifest_sha256": build_info["build_manifest_sha256"],
        "source_manifest_sha256": build_info["source_manifest_sha256"],
        "historical_native_proves_reused": len(recovered), "new_proves": 5,
        "formal_standalone_verify_cells": 15, "csv_template_fields": len(fields),
        "csv_output_path": str(FINAL_CSV_PATH.relative_to(base.SUPPLEMENT)), "new_cells": new_cells,
        "output_directories_created": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_mutually_exclusive_group(required=True)
    stages.add_argument("--preflight", action="store_true")
    stages.add_argument("--resume-prove", action="store_true")
    stages.add_argument("--formal-verify-and-csv", action="store_true")
    args = parser.parse_args()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if args.preflight:
        print(json.dumps(preflight(), indent=2, sort_keys=True))
        return 0
    if args.resume_prove:
        return run_prove_stage()
    return run_verify_stage()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"LOOKUP_V2_RESUME_ERROR: {error}", file=sys.stderr, flush=True)
        raise SystemExit(2)
