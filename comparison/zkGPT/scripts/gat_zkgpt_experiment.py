#!/usr/bin/env python3
"""Run strict native zkGPT GAT formal cells.

The native prover and the separate native verifier are the only components
allowed to produce/accept a proof.  This launcher adds freshness, resource,
identity and path checks around that chain; it never turns a partial artifact
or a metadata-only result into success.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from common import (
    DATASETS,
    CAPACITY_PROOF_PATH,
    PREFLIGHT_SCHEMA,
    PAPER_TIMING_SEMANTICS,
    REPORT_SCHEMA,
    ChainError,
    artifact_fields,
    assert_fresh_files,
    atomic_write_json,
    atomic_write_text,
    build_binary,
    cleanup_run_outputs,
    config_with_auth,
    formal_backend_capability,
    FORMAL_BACKENDS,
    load_json,
    paper_metrics,
    run_logged,
    run_captured,
    local_path,
    require_formal_session,
    relative_path,
    require_bool,
    require_circuit_id,
    require_fixed_digest,
    require_prover_secret,
    require_result_shape,
    require_string,
    require_timing,
    resource_identity,
    run_directory,
    validate_registration_artifact,
    verifier_binary,
)


def require_run_file(root: Path, run_path: Path, relative: Any, description: str) -> Tuple[str, Path]:
    if not isinstance(relative, str) or not relative:
        raise ChainError(f"result has no {description} path")
    path = local_path(root, relative, description)
    if path.parent != run_path:
        raise ChainError(f"{description} is outside its formal run directory: {path}")
    if not path.is_file():
        raise ChainError(f"missing {description}: {path}")
    return relative, path


def _result_identity(result: Mapping[str, Any], path: Path) -> Dict[str, Any]:
    identity: Dict[str, Any] = {}
    for key in ("statement_digest", "plan_digest", "proof_digest",
                "registration_digest", "registration_binding_digest",
                "registration_layout_digest", "com_W_point"):
        identity[key] = require_fixed_digest(result.get(key), key, path)
    identity["circuit_id"] = require_circuit_id(result.get("circuit_id"), path)
    for key in ("full_dataset_identity", "checkpoint_identity", "cache_identity"):
        identity[key] = require_string(result, key, path)
    return identity


def _resource_result_identity(result: Mapping[str, Any], resource: Mapping[str, Any], path: Path) -> None:
    expected = {
        "full_dataset_identity": resource["full_dataset_identity"],
        "checkpoint_identity": resource["checkpoint_identity"],
        "cache_identity": resource["cache_identity"],
    }
    for key, value in expected.items():
        if result.get(key) != value:
            raise ChainError(f"{path} resource identity mismatch for {key}")


def _validate_report(
    report: Mapping[str, Any],
    result: Mapping[str, Any],
    dataset: str,
    backend: str,
    resource: Mapping[str, Any],
    paths: Mapping[str, str],
    artifact_size: int,
    report_path: Path,
) -> None:
    if report.get("schema") != REPORT_SCHEMA:
        raise ChainError(f"unsupported independent verifier report schema: {report_path}")
    if report.get("status") != "VERIFY_OK" or report.get("independent") is not True or report.get("masked_full") is not True:
        raise ChainError(f"independent verifier did not return VERIFY_OK: {report_path}")
    if report.get("dataset") != dataset or report.get("backend") != backend:
        raise ChainError(f"independent verifier dataset/backend mismatch: {report_path}")
    require_bool(report, "verifier_reads_witness", False, report_path)
    require_bool(report, "verifier_reads_checkpoint", False, report_path)
    for key in ("statement_digest", "plan_digest", "proof_digest",
                "registration_digest", "registration_binding_digest",
                "registration_layout_digest", "com_W_point"):
        require_fixed_digest(report.get(key), key, report_path)
        if report[key] != result[key]:
            raise ChainError(f"independent verifier {key} mismatch: {report_path}")
    require_circuit_id(report.get("circuit_id"), report_path)
    if report["circuit_id"] != result["circuit_id"]:
        raise ChainError(f"independent verifier circuit_id mismatch: {report_path}")
    for key in ("full_dataset_identity", "checkpoint_identity", "cache_identity"):
        require_string(report, key, report_path)
        if report[key] != resource[key] or report[key] != result[key]:
            raise ChainError(f"independent verifier {key} mismatch: {report_path}")
    if report.get("artifact_path") != paths["artifact"] or report.get("verifier_context_path") != paths["context"] or report.get("public_logits_path") != paths["logits"]:
        raise ChainError(f"independent verifier input path mismatch: {report_path}")
    if report.get("artifact_size_bytes") != artifact_size:
        raise ChainError(f"independent verifier artifact identity mismatch: {report_path}")
    if report.get("proof_digest") != result["proof_digest"]:
        raise ChainError(f"independent verifier proof digest mismatch: {report_path}")


def ensure_registration(
    root: Path,
    dataset: str,
    backend: str,
    run_relative: str,
    run_path: Path,
    config: Mapping[str, str],
) -> Tuple[str, str, Dict[str, Any]]:
    """Reuse or create one identity-checked long-lived model registration."""

    registration_path = run_path / "model_registration.json"
    secret_path = run_path / "com_W.prover.secret"
    registration_exists = registration_path.exists()
    secret_exists = secret_path.exists()
    if registration_exists != secret_exists:
        raise ChainError(f"incomplete model registration pair for {dataset}/{backend}")
    if not registration_exists or load_json(registration_path).get("schema") != "zkgpt-gat-model-registration-v2":
        command = [sys.executable, str(root / "scripts" / "register_model.py"),
                   "--dataset", dataset]
        registered = run_captured(command, root)
        atomic_write_text(run_path / "runner-registration.stdout.log", registered.stdout, root)
        atomic_write_text(run_path / "runner-registration.stderr.log", registered.stderr, root)
        if registered.returncode != 0:
            raise ChainError(f"automatic model registration failed ({registered.returncode}); see {run_relative}/runner-registration.stderr.log")
    if not registration_path.is_file() or not secret_path.is_file():
        raise ChainError(f"automatic registration did not produce a complete pair: {run_path}")
    registration = validate_registration_artifact(
        root, dataset, backend, config, registration_path, secret_path
    )
    return (
        relative_path(root, registration_path, "model registration"),
        relative_path(root, secret_path, "prover secret"),
        registration,
    )


def _enrich_result(
    root: Path,
    result: Dict[str, Any],
    result_path: Path,
    registration: Mapping[str, Any],
    artifact: Path,
    run_started_ns: int,
    session_id: str,
) -> Dict[str, Any]:
    artifact_size = artifact.stat().st_size
    if artifact_size <= 0:
        raise ChainError(f"proof artifact is empty: {artifact}")
    if result.get("session_id") != session_id:
        raise ChainError("native result did not preserve the current session label")
    if result.get("paper_timing_semantics") != PAPER_TIMING_SEMANTICS:
        raise ChainError("native result uses stale paper timing semantics")
    result["run_started_unix_ns"] = run_started_ns
    if result.get("proof_size_bytes") != artifact_size:
        raise ChainError("native proof size does not match the on-disk artifact size")
    result["registration_backend"] = result.get("registration_backend", "path-bound:" + result["backend"])
    result["registration_schema"] = registration["schema"]
    result["run_dir"] = str(result_path.parent.relative_to(root))
    result["registration_path"] = result.get("registration_path", str((result_path.parent / "model_registration.json").relative_to(root)))
    result["prover_secret_path"] = result.get("prover_secret_path", str((result_path.parent / "com_W.prover.secret").relative_to(root)))
    return result


def run_cell(root: Path, dataset: str, backend: str, preflight: Mapping[str, Any],
             session_id: str) -> Dict[str, Any]:
    capability = formal_backend_capability(backend)
    if not capability["supported"] or backend not in FORMAL_BACKENDS:
        raise ChainError(capability["reason"])
    validate_preflight_binding(root, preflight, backend, dataset, session_id)
    config_path, config = config_with_auth(root, dataset)
    if config.get("privacy_policy") != "model_and_trace_hidden" or config.get("privacy_profile", "masked_full") not in ("masked_full", ""):
        raise ChainError(f"{dataset} config does not declare the strict privacy boundary")
    resource = resource_identity(root, dataset)
    run_relative, run_path = run_directory(root, dataset, session_id, config)
    cleanup_run_outputs(root, run_path)
    run_started_ns = time.time_ns()
    prover = build_binary(root, backend)
    verifier = verifier_binary(root, backend)
    config_relative = relative_path(root, config_path, "dataset config")
    registration_relative, secret_relative, registration = ensure_registration(
        root, dataset, backend, run_relative, run_path, config
    )
    process_telemetry: Dict[str, Any] = {"prover": {}, "verifier": {}}
    prover_start = time.perf_counter()
    completed_returncode = run_logged([
        str(prover), "--dataset", dataset, "--backend", backend,
        "--baseline-root", str(root), "--config", config_relative,
        "--registration", registration_relative, "--com-w-secret", secret_relative,
        "--formal-session-id", session_id,
        "--formal-run-directory", run_relative,
        "--defer-self-verify",
    ], root, run_path / "prover.stdout.log", run_path / "prover.stderr.log",
       f"{dataset}/prover", process_telemetry["prover"])
    prover_wall_ms = (time.perf_counter() - prover_start) * 1000.0
    result_path = run_path / "result.json"
    if completed_returncode != 0:
        raise ChainError(f"native prover failed with {completed_returncode}; see {run_relative}/prover.stderr.log")
    result = require_result_shape(load_json(result_path, "native result"), result_path)
    if (result.get("dataset") != dataset or result.get("backend") != backend or
            result.get("status") != "PROOF_GENERATED_PENDING_VERIFY" or
            result.get("verification_status") != "PROOF_GENERATED_PENDING_VERIFY"):
        raise ChainError(f"native result is not a matching pending-verification cell: {result_path}")
    if result.get("session_id") != session_id:
        raise ChainError(f"native result session label mismatch: {result_path}")
    require_bool(result, "proof_generated", True, result_path)
    require_bool(result, "verifier_called", False, result_path)
    require_bool(result, "verifier_ok", False, result_path)
    require_bool(result, "verifier_reads_witness", False, result_path)
    require_bool(result, "cpu_fallback", False, result_path)
    require_bool(result, "streamed_integer_logits_match", True, result_path)
    identity = _result_identity(result, result_path)
    _resource_result_identity(result, resource, result_path)
    timing = require_timing(result, result_path)
    artifact = artifact_fields(root, result, run_path)
    artifact_size = artifact.stat().st_size
    if artifact_size <= 0:
        raise ChainError(f"proof artifact is empty: {artifact}")
    context_rel, context_path = require_run_file(root, run_path, result.get("verifier_context_path"), "verifier context")
    logits_rel, logits_path = require_run_file(root, run_path, result.get("public_logits_path"), "public logits")
    statement_rel, statement_path = require_run_file(root, run_path, result.get("statement_path"), "public statement")
    assert_fresh_files((result_path, context_path, logits_path, statement_path, artifact), run_started_ns)
    report_rel = f"{run_relative}/verifier_report.json"
    report_path = run_path / "verifier_report.json"
    if report_path.exists() or report_path.is_symlink():
        if not report_path.is_file() or report_path.is_symlink():
            raise ChainError(f"stale verifier report is not a regular file: {report_path}")
        report_path.unlink()
    verifier_start = time.perf_counter()
    verified_returncode = run_logged([str(verifier), "--baseline-root", str(root), "--verifier-context", context_rel, "--public-logits", logits_rel, "--artifact", relative_path(root, artifact, "proof artifact"), "--report", report_rel, "--expected-registration-digest", registration["registration_digest"]], root, run_path / "verifier.stdout.log", run_path / "verifier.stderr.log", f"{dataset}/{backend}/verifier", process_telemetry["verifier"])
    verifier_wall_ms = (time.perf_counter() - verifier_start) * 1000.0
    if verified_returncode != 0:
        raise ChainError(f"independent verifier rejected the cell ({verified_returncode}); see {report_rel}")
    report = load_json(report_path, "independent verifier report")
    if not isinstance(report, dict):
        raise ChainError(f"independent verifier report is not an object: {report_path}")
    paths = {"artifact": relative_path(root, artifact, "proof artifact"),
             "context": context_rel, "logits": logits_rel, "statement": statement_rel}
    _validate_report(report, result, dataset, backend, resource, paths,
                     artifact_size, report_path)
    assert_fresh_files((report_path, run_path / "prover.stdout.log",
                        run_path / "prover.stderr.log", run_path / "verifier.stdout.log",
                        run_path / "verifier.stderr.log"), run_started_ns)
    result["status"] = "VERIFY_OK"
    result["verification_status"] = "VERIFY_OK"
    result["verifier_called"] = True
    result["verifier_ok"] = True
    result["native_request_metrics"] = {
        "inference_proof_request_ms": result["timing_ms"]["inference_proof_request"],
        "verification_request_with_io_ms": report["verification_request_with_io_ms"],
        "core_proof_bytes": artifact_size,
        "public_logits_bytes": logits_path.stat().st_size,
        "proof_and_public_logits_bytes": artifact_size + logits_path.stat().st_size,
    }
    result = _enrich_result(root, result, result_path, registration,
                            artifact, run_started_ns, session_id)
    atomic_write_json(result_path, result, root)
    metrics = paper_metrics(result, report, report_path)
    print(f"VERIFY_OK dataset={dataset} backend={backend} result={run_relative}/result.json")
    return {
        "dataset": dataset, "backend": backend, "status": "VERIFY_OK",
        "proof_generated": True, "independent_verifier": True,
        "proof_digest": identity["proof_digest"],
        "statement_digest": identity["statement_digest"],
        "proof_path": paths["artifact"], "proof_size_bytes": artifact_size,
        "result_path": relative_path(root, result_path, "native result"),
        "verifier_report_path": report_rel,
        "paper_metrics": metrics, "timing_ms": timing,
        "prover_wall_ms": prover_wall_ms, "verifier_wall_ms": verifier_wall_ms,
        "process_telemetry": process_telemetry,
    }


def validate_preflight_binding(root: Path, preflight: Mapping[str, Any],
                               backend: str, dataset: str, session_id: str) -> None:
    status = preflight.get("status")
    if preflight.get("schema") != PREFLIGHT_SCHEMA or status not in ("READY", "PARTIAL"):
        raise ChainError("formal preflight is not eligible; no proving was started")
    if (preflight.get("shared_preconditions_ready") is not True or
            preflight.get("blockers") != []):
        raise ChainError("formal preflight resource/backend preconditions are not ready")
    if preflight.get("session_id") != session_id:
        raise ChainError("formal preflight belongs to another formal session")
    entry = preflight.get("backends", {}).get(backend)
    if not isinstance(entry, dict) or entry.get("ready") is not True:
        raise ChainError(f"formal preflight has no ready {backend} backend")
    capacities = preflight.get("capacity", {})
    if dataset not in DATASETS or not isinstance(capacities, dict) or set(capacities) != set(DATASETS):
        raise ChainError("formal preflight capacity matrix is incomplete")
    item = capacities.get(dataset)
    if (not isinstance(item, dict) or item.get("status") != "READY" or
            item.get("proof_path") != CAPACITY_PROOF_PATH or item.get("full_relation_bound") is not True):
        raise ChainError(f"formal preflight capacity is not READY for {dataset}; no proving was started")


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(list(argv))
    print("Direct zkGPT cell execution is private to scripts/run_formal.py; "
          "use that local formal entrypoint.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
