#!/usr/bin/env python3
"""Flat, durable runner for the reviewed Exp2 Feature-Folding v2 binary.

This runner intentionally writes every artifact into an already existing
results/logs directory. It never creates attempt directories or updates the
historical cell manifests. One Prove invocation is launched per dataset and
scheme. The recovery runner adds one standalone native Verify invocation per
cell; any later verify-batch audit is a separate correctness-only activity.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SUPPLEMENT = Path(__file__).resolve().parents[1]
PROJECT = SUPPLEMENT.parents[1]
RESULTS = SUPPLEMENT / "results"
AUDIT = RESULTS / "audit"
FORMAL = RESULTS / "formal" / "lookup"
LOGS = SUPPLEMENT / "logs" / "formal" / "lookup"
DETACHED_LOGS = SUPPLEMENT / "logs" / "detached"
DATASETS = ("cora", "citeseer", "pubmed", "ppi", "ogbn_arxiv")
SCHEMES = ("direct_lookup", "multi_column_lookup", "feature_folding")
RUN_ID = "fflineage_v2_20261110T055545Z"
EXPECTED_BINARY_SHA256 = "b7978a57abd59a40970d324a77ae880dde8e7ee2b1760ad916e7fa5a4f30d758"
BINARY = AUDIT / "gatzk_supplementary_exp2_ff_lineage_v2_20261110T055545Z.bin"
BUILD_MANIFEST = AUDIT / "protocol_exp2_ff_lineage_v2_build_manifest_20261110T055545Z.json"
SOURCE_MANIFEST = AUDIT / "protocol_exp2_ff_lineage_v2_source_manifest_20261110T055545Z.json"
BUILD_SELECTION = AUDIT / "protocol_exp2_ff_lineage_v2_selection_20261110T055545Z.json"
BASE_CSV = RESULTS / "multicolumn_lookup.csv"
FINAL_CSV = RESULTS / "lookup_final_ff_lineage_v2_20261110T055545Z.csv"
CONTROLLER_STATE = AUDIT / f"lookup_{RUN_ID}_controller_state.json"
CONTROLLER_LOG = DETACHED_LOGS / f"lookup_{RUN_ID}_controller_main.log"

EXPECTED_COUNTS = {
    "cora": (2708, 13264, 1),
    "citeseer": (3327, 12431, 1),
    "pubmed": (19717, 108365, 1),
    "ppi": (56944, 850576, 295),
    "ogbn_arxiv": (169343, 1335586, 1),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    if not path.parent.is_dir():
        raise RuntimeError(f"refusing to create missing directory: {path.parent}")
    temporary = path.with_name(path.name + f".{os.getpid()}.partial")
    encoded = json.dumps(value, indent=2, sort_keys=True) + "\n"
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def snapshot_system() -> dict[str, Any]:
    memory: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            key, value = line.split(":", 1)
            words = value.strip().split()
            if words and words[0].isdigit():
                memory[key] = int(words[0]) * (1024 if len(words) > 1 and words[1] == "kB" else 1)
    except OSError:
        pass
    top_processes: list[str] = []
    try:
        result = subprocess.run(
            ["ps", "-eo", "pid,pcpu,pmem,comm", "--sort=-pcpu"],
            text=True, capture_output=True, check=False, timeout=5,
        )
        top_processes = result.stdout.splitlines()[:9]
    except (OSError, subprocess.TimeoutExpired):
        top_processes = ["ps unavailable"]
    gpu: dict[str, Any] = {}
    nvidia = shutil.which("nvidia-smi")
    if nvidia:
        try:
            result = subprocess.run(
                [nvidia, "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu",
                 "--format=csv,noheader,nounits"],
                text=True, capture_output=True, check=False, timeout=10,
            )
            gpu = {"exit_code": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
        except (OSError, subprocess.TimeoutExpired) as error:
            gpu = {"error": str(error)}
    return {
        "captured_at_utc": utc_now(),
        "host": os.uname().nodename,
        "cpu_count": os.cpu_count(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "load_average_1_5_15": list(os.getloadavg()),
        "memory_bytes": memory,
        "top_processes": top_processes,
        "gpu": gpu,
    }


def supplement_path(value: str, label: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise RuntimeError(f"{label} is not a supplement-relative path: {value}")
    resolved = (SUPPLEMENT / path).resolve(strict=True)
    if SUPPLEMENT.resolve(strict=True) not in resolved.parents or not resolved.is_file():
        raise RuntimeError(f"{label} escapes supplement root or is not a file: {value}")
    return resolved


def cell_inputs(dataset: str, scheme: str) -> dict[str, Any]:
    cell_root = FORMAL / dataset / scheme
    if not cell_root.is_dir():
        raise RuntimeError(f"historical cell directory missing: {cell_root}")
    manifest_path = cell_root / "cell_manifest.json"
    old = read_json(manifest_path)
    if (old.get("schema"), old.get("status"), old.get("experiment"), old.get("dataset"), old.get("scheme")) != (
        "zkgat.supplementary.formal_cell.v1", "SUCCESS", "lookup", dataset, scheme
    ):
        raise RuntimeError(f"historical input locator manifest is not a successful matching lookup cell: {manifest_path}")
    real_input = Path(old["real_input_path"]).resolve(strict=True)
    metadata = Path(old["real_input_metadata_path"]).resolve(strict=True)
    score_source = supplement_path(old["canonical_score_source_path"], "canonical score source")
    score_receipt = supplement_path(old["canonical_score_source_receipt_path"], "canonical score-source receipt")
    srs = Path(old["srs_path"]).resolve(strict=True)
    srs_manifest = srs / "srs_manifest.json"
    preflight = supplement_path(old["srs_preflight_path"], "SRS preflight")
    for path, label in ((real_input, "real input"), (metadata, "real-input metadata"),
                        (score_source, "canonical score source"), (score_receipt, "score-source receipt"),
                        (srs_manifest, "SRS manifest"), (preflight, "SRS preflight")):
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"{label} is not a regular non-symlink file: {path}")
    actual_counts = (int(old["node_count"]), int(old["edge_count"]), int(old["graph_count"]))
    if actual_counts != EXPECTED_COUNTS[dataset]:
        raise RuntimeError(f"{dataset}/{scheme}: historical locator scope {actual_counts} != {EXPECTED_COUNTS[dataset]}")
    if sha256_file(metadata) != old["real_input_metadata_sha256"]:
        raise RuntimeError(f"{dataset}/{scheme}: input metadata hash changed")
    if sha256_file(score_source) != old["canonical_score_source_sha256"]:
        raise RuntimeError(f"{dataset}/{scheme}: canonical score source hash changed")
    if sha256_file(score_receipt) != old["canonical_score_source_receipt_sha256"]:
        raise RuntimeError(f"{dataset}/{scheme}: canonical score-source receipt hash changed")
    if sha256_file(srs_manifest) != old["srs_manifest_sha256"]:
        raise RuntimeError(f"{dataset}/{scheme}: SRS manifest hash changed")
    if sha256_file(preflight) != old["srs_preflight_sha256"]:
        raise RuntimeError(f"{dataset}/{scheme}: SRS preflight hash changed")
    meta_obj = read_json(metadata)
    if meta_obj.get("bundle", {}).get("sha256") != old["real_input_bundle_sha256"]:
        raise RuntimeError(f"{dataset}/{scheme}: input bundle identity changed")
    score_receipt_obj = read_json(score_receipt)
    if score_receipt_obj.get("source_score_sha256") != old["canonical_score_source_semantic_sha256"]:
        raise RuntimeError(f"{dataset}/{scheme}: canonical score-source semantic hash changed")
    return {
        "dataset": dataset, "scheme": scheme, "cell_root": cell_root,
        "historical_manifest_path": manifest_path, "historical_manifest_sha256": sha256_file(manifest_path),
        "historical_manifest": old,
        "real_input": real_input, "real_input_sha256": sha256_file(real_input),
        "metadata": metadata, "metadata_sha256": sha256_file(metadata),
        "score_source": score_source, "score_source_sha256": sha256_file(score_source),
        "score_receipt": score_receipt, "score_receipt_sha256": sha256_file(score_receipt),
        "srs": srs, "srs_manifest": srs_manifest, "srs_manifest_sha256": sha256_file(srs_manifest),
        "srs_preflight": preflight, "srs_preflight_sha256": sha256_file(preflight),
        "node_count": actual_counts[0], "edge_count": actual_counts[1], "graph_count": actual_counts[2],
    }


def build_provenance() -> dict[str, Any]:
    for directory in (AUDIT, FORMAL, LOGS, DETACHED_LOGS):
        if not directory.is_dir():
            raise RuntimeError(f"required existing directory is missing: {directory}")
    for path in (BINARY, BUILD_MANIFEST, SOURCE_MANIFEST, BASE_CSV):
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"required pinned input is not a regular file: {path}")
    if sha256_file(BINARY) != EXPECTED_BINARY_SHA256:
        raise RuntimeError(f"reviewed binary hash mismatch: {BINARY}")
    build = read_json(BUILD_MANIFEST)
    source = read_json(SOURCE_MANIFEST)
    if build.get("binary_sha256") != EXPECTED_BINARY_SHA256 or build.get("source_manifest_sha256") != sha256_file(SOURCE_MANIFEST):
        raise RuntimeError("build manifest does not bind the expected binary/source manifest")
    if source.get("protocol_source_tree_sha256") != build.get("protocol_source_tree_sha256"):
        raise RuntimeError("protocol source tree hash differs between build and source manifests")
    selection = {
        "schema": "zkgat.supplementary.protocol_build_selection.v1",
        "build_revision": build.get("build_revision"),
        "binary_path": str(BINARY.relative_to(SUPPLEMENT)),
        "binary_sha256": EXPECTED_BINARY_SHA256,
        "build_manifest_path": str(BUILD_MANIFEST.relative_to(SUPPLEMENT)),
        "build_manifest_sha256": sha256_file(BUILD_MANIFEST),
        "source_manifest_path": str(SOURCE_MANIFEST.relative_to(SUPPLEMENT)),
        "source_manifest_sha256": sha256_file(SOURCE_MANIFEST),
        "source_tree_sha256": build.get("protocol_source_tree_sha256"),
        "compiled_input_tree_sha256": build.get("compiled_input_tree_sha256"),
        "created_at_utc": "2026-11-10T05:55:45Z",
        "purpose": "Exp2 lookup v2 fresh matched formal matrix; does not update historical selected.json",
    }
    if BUILD_SELECTION.exists():
        if read_json(BUILD_SELECTION) != selection:
            raise RuntimeError(f"existing build selection record differs; refusing to overwrite: {BUILD_SELECTION}")
    else:
        atomic_json(BUILD_SELECTION, selection)
    return {"build": build, "source": source, "selection": selection,
            "build_manifest_sha256": sha256_file(BUILD_MANIFEST),
            "source_manifest_sha256": sha256_file(SOURCE_MANIFEST),
            "selection_sha256": sha256_file(BUILD_SELECTION)}


def output_paths(dataset: str, scheme: str, run_id: str) -> dict[str, Path]:
    cell_root = FORMAL / dataset / scheme
    log_root = LOGS / dataset / scheme
    if not cell_root.is_dir() or not log_root.is_dir():
        raise RuntimeError(f"flat formal output parent is missing: {cell_root} or {log_root}")
    stem = f"lookup_{dataset}_{scheme}_{run_id}"
    return {
        "proof": cell_root / f"{stem}.proof.bin",
        "statement": cell_root / f"{stem}.statement.json",
        "prove_receipt": cell_root / f"{stem}.prove_receipt.json",
        "verify_receipt": cell_root / f"{stem}.verify_receipt.json",
        "seed": cell_root / f"{stem}.witness_seed.bin",
        "prove_log": log_root / f"{stem}.prove.log",
        "verify_log": log_root / f"{stem}.verify.log",
    }


def create_seed(path: Path) -> str:
    data = secrets.token_bytes(32)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return hashlib.sha256(data).hexdigest()


def prove_command(item: dict[str, Any], paths: dict[str, Path], seed_hash: str) -> list[str]:
    del seed_hash
    return [
        str(BINARY), "prove", "--experiment", "lookup", "--scheme", item["scheme"], "--dataset", item["dataset"],
        "--real-input", str(item["real_input"]), "--real-input-metadata", str(item["metadata"]),
        "--score-source", str(item["score_source"]), "--srs", str(item["srs"]),
        "--witness-seed-file", str(paths["seed"]), "--backend", "cuda", "--device", "0",
        "--proof-out", str(paths["proof"]), "--statement-out", str(paths["statement"]),
        "--receipt-out", str(paths["prove_receipt"]),
    ]


def run_prove(command: list[str], log_path: Path) -> tuple[int, float]:
    started = time.monotonic()
    with log_path.open("x", encoding="utf-8", buffering=1) as log:
        log.write(f"STARTED_AT_UTC {utc_now()}\n")
        log.write(f"COMMAND {json.dumps(command)}\n")
        log.write(f"BINARY_SHA256 {EXPECTED_BINARY_SHA256}\n")
        process = subprocess.Popen(command, cwd=SUPPLEMENT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1,
                                   env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
        code = process.wait()
        elapsed = time.monotonic() - started
        log.write(f"EXIT_CODE {code}\nELAPSED_WALL_SECONDS {elapsed:.9f}\nFINISHED_AT_UTC {utc_now()}\n")
    return code, elapsed


def validate_prove_result(item: dict[str, Any], paths: dict[str, Path]) -> dict[str, Any]:
    for key in ("proof", "statement", "prove_receipt"):
        if not paths[key].is_file() or paths[key].is_symlink() or paths[key].stat().st_size == 0:
            raise RuntimeError(f"Prove exited successfully without a regular nonempty {key} artifact")
    prove = read_json(paths["prove_receipt"])
    envelope = read_json(paths["statement"])
    proof_hash = sha256_file(paths["proof"])
    statement_hash = sha256_file(paths["statement"])
    expected_identity = {"experiment": "lookup", "dataset": item["dataset"], "scheme": item["scheme"]}
    if any(prove.get(key) != value for key, value in expected_identity.items()):
        raise RuntimeError("Prove receipt identity does not match the requested cell")
    native_statement = envelope.get("native_statement")
    if not isinstance(native_statement, dict) or envelope.get("experiment") != "lookup" or envelope.get("scheme") != item["scheme"]:
        raise RuntimeError("public statement envelope has a malformed or mismatched lookup identity")
    workload = native_statement.get("workload")
    real_input = native_statement.get("real_input")
    if not isinstance(workload, dict) or not isinstance(real_input, dict):
        raise RuntimeError("public native statement omits workload or prepared-input identity")
    if native_statement.get("dataset") != item["dataset"] or (
        workload.get("nodes"), workload.get("edges"), workload.get("graphs"), workload.get("width")
    ) != (item["node_count"], item["edge_count"], item["graph_count"], 8):
        raise RuntimeError("public native statement dataset/shape does not match the requested full input")
    if real_input.get("bundle_sha256") != item["historical_manifest"]["real_input_bundle_sha256"] or \
            real_input.get("metadata_sha256") != item["metadata_sha256"]:
        raise RuntimeError("public native statement does not bind the expected prepared input bundle/metadata")
    if envelope.get("scheme_id") != prove.get("scheme_id"):
        raise RuntimeError("public statement and Prove receipt disagree on scheme id")
    if envelope.get("scheme_id") != f"exp2.{item['scheme']}.v1":
        raise RuntimeError("public statement scheme id does not match the requested lookup scheme")
    if prove.get("format") != "zkgat_supplementary_prove_receipt_v1" or prove.get("status") != "proof_generated":
        raise RuntimeError("native Prove receipt schema/status is invalid")
    if prove.get("proof_sha256") != proof_hash or prove.get("statement_sha256") != statement_hash:
        raise RuntimeError("Prove receipt does not bind the produced proof and statement hashes")
    if (prove.get("nodes"), prove.get("edges"), prove.get("graphs"), prove.get("width")) != (
        item["node_count"], item["edge_count"], item["graph_count"], 8
    ):
        raise RuntimeError("native Prove receipt does not cover the expected full dataset scope")
    if prove.get("real_input") is not True or prove.get("backend") != "cuda" or prove.get("actual_cuda") is not True:
        raise RuntimeError("formal Prove did not use real input with CUDA backend")
    if prove.get("real_input_bundle_sha256") != item["historical_manifest"]["real_input_bundle_sha256"]:
        raise RuntimeError("proof binds a different prepared full dataset bundle")
    if prove.get("real_input_metadata_sha256") != item["metadata_sha256"]:
        raise RuntimeError("proof binds different real-input metadata")
    if prove.get("source_score_sha256") != item["historical_manifest"]["canonical_score_source_semantic_sha256"]:
        raise RuntimeError("proof binds a different canonical score source")
    if prove.get("srs_manifest_sha256") != item["srs_manifest_sha256"]:
        raise RuntimeError("proof binds a different SRS manifest")
    inventory = envelope.get("inventory")
    security = envelope.get("security_budget")
    if not isinstance(inventory, dict) or not isinstance(security, dict):
        raise RuntimeError("public statement omits inventory or security ledger")
    commitments = inventory.get("commitments")
    groups = inventory.get("opening_groups")
    if not isinstance(commitments, list) or not isinstance(groups, list):
        raise RuntimeError("public statement inventory has malformed commitments/opening groups")
    labels = [str(label) for label in commitments]
    if len(labels) != len(set(labels)) or len(labels) != int(prove.get("commitment_count", -1)):
        raise RuntimeError("commitment labels are duplicated or do not match Prove receipt count")
    if len(groups) != int(prove.get("opening_group_count", -1)):
        raise RuntimeError("opening group inventory does not match Prove receipt count")
    if item["scheme"] == "feature_folding":
        node_sources = {f"ff/H_node/{i}" for i in range(9)}
        edge_sources = {f"ff/H_edge/{i}" for i in range(9)}
        if not node_sources.union(edge_sources).issubset(set(labels)):
            raise RuntimeError("v2 Feature Folding proof omits one or more 18 pre-challenge source commitments")
        if not {"ff/H_star_node", "ff/H_star_edge"}.issubset(set(labels)):
            raise RuntimeError("v2 Feature Folding proof omits one of the two derived fold commitments")
        if (len(node_sources) + len(edge_sources), int(security.get("edge_feature_witnesses_per_edge", -1)),
            int(security.get("source_commitments", -1)), int(security.get("auxiliary_commitments", -1)),
            len(labels), len(groups)) != (18, 8, 18, 18, 36, 6):
            raise RuntimeError("v2 Feature Folding public inventory/profile mismatch")
        if int(security.get("width_fold_numerator", -1)) != 14:
            raise RuntimeError("v2 Feature Folding statement does not carry width_fold_numerator=14")
    else:
        expected = {
            "direct_lookup": (18, 144, 162, 54),
            "multi_column_lookup": (18, 16, 34, 6),
        }[item["scheme"]]
        observed = (int(security.get("source_commitments", -1)), int(security.get("auxiliary_commitments", -1)),
                    len(labels), len(groups))
        if observed != expected:
            raise RuntimeError(f"{item['scheme']} inventory/profile changed unexpectedly: {observed}")
    for key in ("inventory_sha256", "security_budget_sha256"):
        if prove.get(key) != envelope.get(key):
            raise RuntimeError(f"Prove receipt does not bind statement {key}")
    return {
        "proof_sha256": proof_hash, "statement_sha256": statement_hash,
        "prove_receipt_sha256": sha256_file(paths["prove_receipt"]),
        "proof_size_bytes": paths["proof"].stat().st_size,
        "statement_size_bytes": paths["statement"].stat().st_size,
        "prove_receipt": prove, "inventory": inventory, "security_budget": security,
        "commitment_labels": labels, "opening_groups": groups,
    }


def base_rows() -> tuple[list[str], dict[tuple[str, str], dict[str, str]]]:
    with BASE_CSV.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(reader.fieldnames) != 129:
            raise RuntimeError("historical lookup CSV does not contain the reviewed 129-field schema")
        rows = {(row["dataset"], row["scheme"]): row for row in reader}
    if len(rows) != 15:
        raise RuntimeError("historical lookup CSV does not contain exactly 15 row templates")
    return list(reader.fieldnames), rows


def native_csv_row(item: dict[str, Any], paths: dict[str, Path], metrics: dict[str, Any],
                   verify: dict[str, Any], verify_batch_manifest: Path, build_info: dict[str, Any],
                   run_id: str, environment_start_sha: str, environment_end_sha: str,
                   wall_elapsed: float, base: dict[str, str]) -> dict[str, Any]:
    p = metrics["prove_receipt"]
    v = verify
    row: dict[str, Any] = dict(base)
    dynamic = {
        "experiment": "lookup", "dataset": item["dataset"], "scheme": item["scheme"], "status": "VERIFY_OK",
        "node_count": p["nodes"], "normalized_edge_count": p["edges"], "edge_count": p["edges"],
        "graph_count": p["graphs"], "width": p["width"], "layer": p["layer"], "head": p["head"],
        "formal_head_width": p["formal_head_width"],
        "commit_time_s": float(p["commitment_time_ms"]) / 1000.0,
        "prove_time_s": float(p["prove_time_ms"]) / 1000.0,
        "verify_time_s": float(v["verify_time_ms"]) / 1000.0,
        "proof_size_bytes": metrics["proof_size_bytes"], "statement_size_bytes": metrics["statement_size_bytes"],
        "proof_sha256": metrics["proof_sha256"], "statement_sha256": metrics["statement_sha256"],
        "inventory_sha256": p["inventory_sha256"], "security_budget_sha256": p["security_budget_sha256"],
        "commitment_count": len(metrics["commitment_labels"]), "opening_group_count": len(metrics["opening_groups"]),
        "opening_claim_count": sum(len(group["members"]) for group in metrics["opening_groups"]),
        "opening_fold_degree_sum": int(p["opening_fold_degree_sum"]),
        "source_relation_sha256": p["source_relation_sha256"], "source_score_sha256": p["source_score_sha256"],
        "pair_input_commitment_sha256": p["pair_input_commitment_sha256"],
        "srs_id": p["srs_id"], "srs_manifest_sha256": p["srs_manifest_sha256"],
        "real_input_bundle_sha256": p["real_input_bundle_sha256"],
        "real_input_metadata_sha256": p["real_input_metadata_sha256"],
        "real_input_witness_sha256": p["real_input_witness_sha256"],
        "checkpoint_bundle_sha256": p["checkpoint_bundle_sha256"], "source_manifest_sha256": p["source_manifest_sha256"],
        "backend": p["backend"], "device": 0, "actual_cuda": p["actual_cuda"],
        "binary_path": str(BINARY.relative_to(SUPPLEMENT)), "binary_sha256": EXPECTED_BINARY_SHA256,
        "protocol_build_manifest_path": str(BUILD_MANIFEST.relative_to(SUPPLEMENT)),
        "protocol_build_manifest_sha256": build_info["build_manifest_sha256"],
        "protocol_source_manifest_path": str(SOURCE_MANIFEST.relative_to(SUPPLEMENT)),
        "protocol_source_manifest_sha256": build_info["source_manifest_sha256"],
        "protocol_selected_build_path": str(BUILD_SELECTION.relative_to(SUPPLEMENT)),
        "protocol_selected_build_sha256": build_info["selection_sha256"],
        "protocol_source_fingerprint": build_info["build"].get("protocol_source_tree_sha256", ""),
        "native_core_source_tree_sha256": build_info["build"].get("native_core_source_tree_sha256", ""),
        "native_core_library_path": build_info["build"].get("native_core_library_path", ""),
        "native_core_library_sha256": build_info["build"].get("native_core_library_sha256", ""),
        "protocol_build_flags": json.dumps(build_info["build"].get("compile_flags", {}), sort_keys=True),
        "compiler_id": "GNU", "compiler_version": build_info["build"].get("compiler_banner", ""),
        "cuda_version": build_info["build"].get("cuda_banner", ""), "link_flags": build_info["build"].get("link_flags", ""),
        "source_hash_before_build": "", "source_hash_after_build": "", "source_stable": "",
        "seed_sha256": sha256_file(paths["seed"]), "selected_attempt_id": run_id,
        "attempt_count": 1, "failed_attempt_count": 0, "resume_scope": "fresh-flat-per-cell-native-Prove",
        "proof_path": str(paths["proof"].relative_to(RESULTS)),
        "statement_path": str(paths["statement"].relative_to(RESULTS)),
        "prove_receipt_path": str(paths["prove_receipt"].relative_to(RESULTS)),
        "verify_receipt_path": str(paths["verify_receipt"].relative_to(RESULTS)),
        "prove_log_path": str(paths["prove_log"].relative_to(SUPPLEMENT)),
        "verify_log_path": str(paths["verify_log"].relative_to(SUPPLEMENT)),
        "verify_exit_code": 0, "verify_status": "VERIFY_OK", "verify_marker": "VERIFY_OK",
    }
    row.update(dynamic)
    security = metrics["security_budget"]
    commitments = metrics["commitment_labels"]
    if item["scheme"] == "direct_lookup":
        route_count, tuple_width, feature_per_edge, source_count = 9, 2, 8, 18
        auxiliary = 144
    elif item["scheme"] == "multi_column_lookup":
        route_count, tuple_width, feature_per_edge, source_count = 1, 10, 8, 18
        auxiliary = 16
    else:
        route_count, tuple_width, feature_per_edge, source_count = 1, 3, 8, 18
        auxiliary = 18
    if (int(security.get("source_commitments", -1)), int(security.get("auxiliary_commitments", -1))) != (source_count, auxiliary):
        raise RuntimeError(f"security ledger counts do not match the actual {item['scheme']} profile")
    row.update({
        "lookup_argument_count": route_count,
        "logical_lookup_positions": route_count * (int(p["nodes"]) + int(p["edges"])),
        "tuple_width": tuple_width,
        "edge_feature_witnesses_per_edge": feature_per_edge,
        "edge_feature_witness_count": feature_per_edge * int(p["edges"]),
        "edge_score_witnesses_per_edge": 1,
        "edge_score_witness_count": int(p["edges"]),
        "source_commitment_count": source_count,
        "auxiliary_polynomial_count": auxiliary,
        "auxiliary_commitment_count": auxiliary,
    })
    extra = {
        "formal_run_id": run_id,
        "build_revision": build_info["build"].get("build_revision", ""),
        "build_manifest_path": str(BUILD_MANIFEST.relative_to(SUPPLEMENT)),
        "build_manifest_sha256": build_info["build_manifest_sha256"],
        "source_manifest_path": str(SOURCE_MANIFEST.relative_to(SUPPLEMENT)),
        "source_manifest_sha256": build_info["source_manifest_sha256"],
        "source_tree_sha256": build_info["build"].get("protocol_source_tree_sha256", ""),
        "compiled_input_tree_sha256": build_info["build"].get("compiled_input_tree_sha256", ""),
        "build_binary_path": str(BINARY.relative_to(SUPPLEMENT)),
        "build_binary_sha256": EXPECTED_BINARY_SHA256,
        "selected_build_path": str(BUILD_SELECTION.relative_to(SUPPLEMENT)),
        "selected_build_sha256": build_info["selection_sha256"],
        "controller_state_path": str(CONTROLLER_STATE.relative_to(SUPPLEMENT)),
        "prove_environment_start_sha256": environment_start_sha,
        "prove_environment_end_sha256": environment_end_sha,
        "prove_controller_wall_seconds": wall_elapsed,
        "verify_batch_manifest_path": str(verify_batch_manifest.relative_to(SUPPLEMENT)),
        "verify_case_return": "RETURNED",
        "protocol_version": "feature_folding_dual_source_lineage_v2",
        "historical_cell_manifest_sha256": item["historical_manifest_sha256"],
        "historical_result_not_selected": "true",
    }
    row.update(extra)
    return row


def run_formal(run_id: str) -> int:
    if run_id != RUN_ID:
        raise RuntimeError(f"this reviewed binary has a fixed unique run id {RUN_ID}")
    if CONTROLLER_STATE.exists() or FINAL_CSV.exists():
        raise RuntimeError("this formal run id has already been used; refusing to overwrite any prior output")
    build_info = build_provenance()
    fields, templates = base_rows()
    items = [cell_inputs(dataset, scheme) for dataset in DATASETS for scheme in SCHEMES]
    output_map = {(item["dataset"], item["scheme"]): output_paths(item["dataset"], item["scheme"], run_id) for item in items}
    for paths in output_map.values():
        collisions = [str(path) for path in paths.values() if path.exists() or path.is_symlink()]
        if collisions:
            raise RuntimeError("refusing to overwrite flat formal outputs: " + ", ".join(collisions))
    state: dict[str, Any] = {
        "schema": "zkgat.supplementary.lookup_flat_run.v1", "run_id": run_id,
        "status": "RUNNING", "experiment": "lookup", "datasets": list(DATASETS), "schemes": list(SCHEMES),
        "binary_path": str(BINARY.relative_to(SUPPLEMENT)), "binary_sha256": EXPECTED_BINARY_SHA256,
        "build_manifest_path": str(BUILD_MANIFEST.relative_to(SUPPLEMENT)),
        "build_manifest_sha256": build_info["build_manifest_sha256"],
        "source_manifest_path": str(SOURCE_MANIFEST.relative_to(SUPPLEMENT)),
        "source_manifest_sha256": build_info["source_manifest_sha256"],
        "started_at_utc": utc_now(), "controller_pid": os.getpid(), "controller_log_path": str(CONTROLLER_LOG.relative_to(SUPPLEMENT)),
        "historical_manifests_read_only": True, "historical_feature_folding_result_selected": False,
        "cases": [],
    }
    atomic_json(CONTROLLER_STATE, state)
    with CONTROLLER_LOG.open("a", encoding="utf-8", buffering=1) as main_log:
        main_log.write(f"RUN_START {utc_now()} run_id={run_id} pid={os.getpid()}\n")
        main_log.write(f"BINARY {BINARY} sha256={EXPECTED_BINARY_SHA256}\n")
        for index, item in enumerate(items, start=1):
            dataset, scheme = item["dataset"], item["scheme"]
            paths = output_map[(dataset, scheme)]
            case: dict[str, Any] = {
                "index": index, "dataset": dataset, "scheme": scheme, "status": "PREPARED",
                "input_bundle_sha256": item["historical_manifest"]["real_input_bundle_sha256"],
                "input_file_sha256": item["real_input_sha256"], "metadata_sha256": item["metadata_sha256"],
                "score_source_sha256": item["score_source_sha256"], "srs_manifest_sha256": item["srs_manifest_sha256"],
                "outputs": {key: str(value.relative_to(SUPPLEMENT)) for key, value in paths.items()},
                "system_before": snapshot_system(),
            }
            case["system_before_sha256"] = sha256_json(case["system_before"])
            seed_hash = create_seed(paths["seed"])
            case["seed_sha256"] = seed_hash
            command = prove_command(item, paths, seed_hash)
            case["command"] = command
            case["status"] = "PROVE_RUNNING"
            case["prove_started_at_utc"] = utc_now()
            case["controller_pid"] = os.getpid()
            state["current_case"] = {"index": index, "dataset": dataset, "scheme": scheme, "stage": "PROVE_RUNNING"}
            state["cases"].append(case)
            atomic_json(CONTROLLER_STATE, state)
            main_log.write(f"CASE_START {utc_now()} {index}/15 {dataset}/{scheme} pid={os.getpid()}\n")
            main_log.flush()
            print(f"FLAT_FORMAL_START {index}/15 dataset={dataset} scheme={scheme} pid={os.getpid()}", flush=True)
            code, elapsed = run_prove(command, paths["prove_log"])
            case["prove_exit_code"] = code
            case["prove_controller_wall_seconds"] = elapsed
            case["prove_completed_at_utc"] = utc_now()
            case["system_after"] = snapshot_system()
            case["system_after_sha256"] = sha256_json(case["system_after"])
            try:
                if code != 0:
                    raise RuntimeError(f"native Prove process exited with {code}")
                case.update(validate_prove_result(item, paths))
                case["status"] = "PROVE_SUCCEEDED"
            except Exception as error:
                case["status"] = "PROVE_FAILED"
                case["failure_reason"] = str(error)
            case["prove_log_sha256"] = sha256_file(paths["prove_log"])
            main_log.write(f"CASE_RESULT {utc_now()} {index}/15 {dataset}/{scheme} status={case['status']} wall={elapsed:.3f}s\n")
            main_log.flush()
            print(f"FLAT_FORMAL_RESULT {index}/15 dataset={dataset} scheme={scheme} status={case['status']} wall={elapsed:.3f}s", flush=True)
            atomic_json(CONTROLLER_STATE, state)
        failed = [case for case in state["cases"] if case["status"] != "PROVE_SUCCEEDED"]
        state["status"] = "PROVE_FAILED" if failed else "PROVE_COMPLETE_VERIFY_PENDING"
        state["finished_prove_at_utc"] = utc_now()
        state["failed_cases"] = [{"dataset": x["dataset"], "scheme": x["scheme"], "reason": x.get("failure_reason")} for x in failed]
        state.pop("current_case", None)
        atomic_json(CONTROLLER_STATE, state)
        main_log.write(f"PROVE_PHASE_FINISH {utc_now()} status={state['status']} failed={len(failed)}/15\n")
    if failed:
        return 1
    print(f"FLAT_FORMAL_PROVE_COMPLETE run_id={run_id} state={CONTROLLER_STATE}", flush=True)
    return 0


def preflight() -> dict[str, Any]:
    build_info = build_provenance()
    _, templates = base_rows()
    items = [cell_inputs(dataset, scheme) for dataset in DATASETS for scheme in SCHEMES]
    collisions = []
    for item in items:
        paths = output_paths(item["dataset"], item["scheme"], RUN_ID)
        collisions.extend(str(path) for path in paths.values() if path.exists() or path.is_symlink())
    if collisions:
        raise RuntimeError("formal output collision: " + ", ".join(collisions))
    return {
        "run_id": RUN_ID, "cases": len(items), "binary_sha256": EXPECTED_BINARY_SHA256,
        "build_manifest_sha256": build_info["build_manifest_sha256"], "source_manifest_sha256": build_info["source_manifest_sha256"],
        "historical_template_rows": len(templates), "output_directories_created": 0,
        "measurements": "one fresh CUDA:0 native CLI Prove process per dataset/scheme; source/SRS/input preparation precedes command timer",
        "environment_capture": ["cpu affinity", "loadavg", "meminfo", "top process list", "GPU utilization/memory"],
        "positive_independent_verification": "one verify-batch process per dataset after all Proves",
        "negative_plan": "5 general proof mutations per lookup proof plus 3 valid-point Feature Folding edge-lineage mutations per dataset",
        "final_csv_path": str(FINAL_CSV.relative_to(SUPPLEMENT)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--run-id", default=RUN_ID)
    args = parser.parse_args()
    if args.preflight == args.run:
        parser.error("select exactly one of --preflight or --run")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if args.preflight:
        print(json.dumps(preflight(), indent=2, sort_keys=True))
        return 0
    return run_formal(args.run_id)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"FLAT_FORMAL_ERROR: {error}", file=sys.stderr, flush=True)
        raise SystemExit(2)
