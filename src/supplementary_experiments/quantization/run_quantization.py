#!/usr/bin/env python3
"""Run the five full-dataset FP32 versus fixed-point GAT comparisons serially."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from context_root import create_context_root


DATASETS = ("cora", "citeseer", "pubmed", "ppi", "ogbn_arxiv")
SUPPLEMENT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SUPPLEMENT_ROOT.parents[1]
DEFAULT_OUTPUT_ROOT = SUPPLEMENT_ROOT / "results" / "quantization"
DEFAULT_LOG_ROOT = SUPPLEMENT_ROOT / "logs" / "quantization"
DEFAULT_BINARY = SUPPLEMENT_ROOT / "build" / "bin" / "gatzk_supplementary_quantization"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_fingerprint() -> str:
    digest = hashlib.sha256()
    source_paths = (
        Path(__file__),
        Path(__file__).with_name("context_root.py"),
        Path(__file__).with_name("quantization.hpp"),
        Path(__file__).with_name("quantization.cpp"),
    )
    for path in source_paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_success_manifest(dataset: str, output_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path = output_dir / "run_manifest.json"
    row_path = output_dir / "quantization_error_row.csv"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "zkgat.supplementary.quantization.v1" or manifest.get("status") != "SUCCESS":
        raise RuntimeError(f"{dataset}: result manifest is incomplete or has an unsupported schema")
    if manifest.get("dataset") != dataset:
        raise RuntimeError(f"{dataset}: result manifest contains a different dataset id")
    expected_graphs = 295 if dataset == "ppi" else 1
    if manifest.get("graph_count") != expected_graphs:
        raise RuntimeError(f"{dataset}: expected graph_count={expected_graphs}, got {manifest.get('graph_count')}")
    provenance = manifest.get("context_provenance")
    execution = manifest.get("execution_provenance")
    if not isinstance(provenance, dict) or not isinstance(execution, dict):
        raise RuntimeError(f"{dataset}: successful manifest lacks frozen-context or execution provenance")
    if provenance.get("original_project_root") != str(PROJECT_ROOT.resolve()):
        raise RuntimeError(f"{dataset}: result manifest is bound to a different original project root")
    if provenance.get("auto_prepare_dataset") is not False:
        raise RuntimeError(f"{dataset}: result manifest does not certify read-only dataset loading")
    if provenance.get("resource_write_policy") is None:
        raise RuntimeError(f"{dataset}: result manifest omits resource write policy")
    raw = manifest.get("raw_outputs")
    if not isinstance(raw, dict) or set(raw) != {"fp32_logits", "fixed_logits_signed", "fixed_logits_dequantized"}:
        raise RuntimeError(f"{dataset}: raw output manifest is incomplete")
    for name, description in raw.items():
        relative_path = Path(str(description.get("path", "")))
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise RuntimeError(f"{dataset}: raw output path escapes its result directory")
        file_path = output_dir / relative_path
        if not file_path.is_file() or sha256_file(file_path) != description.get("sha256"):
            raise RuntimeError(f"{dataset}: raw output hash mismatch for {name}")
    with row_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1 or rows[0].get("status") != "SUCCESS" or rows[0].get("dataset") != dataset:
        raise RuntimeError(f"{dataset}: per-dataset CSV row is absent or invalid")
    if manifest.get("result_csv_sha256") != sha256_file(row_path):
        raise RuntimeError(f"{dataset}: result CSV hash does not match the success manifest")
    return manifest, rows


def run_dataset(dataset: str, binary: Path, output_root: Path, log_root: Path, resume: bool) -> None:
    config_path = PROJECT_ROOT / "configs" / f"{dataset}_secure.cfg"
    if not config_path.is_file():
        raise RuntimeError(f"missing formal dataset config: {config_path}")
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise RuntimeError(f"supplementary quantization executable is not available: {binary}")

    output_dir = output_root / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "runner_state.json"
    log_path = log_root / f"{dataset}.log"
    config_hash = sha256_file(config_path)
    source_hash = source_fingerprint()
    current_binary_hash = sha256_file(binary)

    manifest_path = output_dir / "run_manifest.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    has_success_record = state.get("status") == "SUCCEEDED" or manifest_path.is_file()
    if resume and has_success_record:
        manifest, _ = load_success_manifest(dataset, output_dir)
        if state.get("status") == "SUCCEEDED" and state.get("run_manifest_sha256") != sha256_file(manifest_path):
            raise RuntimeError(f"{dataset}: result manifest changed after its success receipt")
        if state.get("status") == "SUCCEEDED" and state.get("output_hashes") != {
            name: item["sha256"] for name, item in manifest["raw_outputs"].items()
        }:
            raise RuntimeError(f"{dataset}: result outputs changed after its success receipt")
        if state.get("status") == "SUCCEEDED" and state.get("result_csv_sha256") != sha256_file(output_dir / "quantization_error_row.csv"):
            raise RuntimeError(f"{dataset}: result CSV changed after its success receipt")
        print(f"QUANTIZATION_RESUME_SKIP dataset={dataset} rows={manifest['rows']} graphs={manifest['graph_count']}", flush=True)
        if state.get("status") != "SUCCEEDED":
            atomic_json(
                state_path,
                {
                    "status": "SUCCEEDED",
                    "recovered_from_complete_manifest": True,
                    "source_fingerprint": manifest["execution_provenance"]["experiment_source_fingerprint"],
                    "config_sha256": manifest["execution_provenance"]["original_dataset_config_sha256"],
                    "binary_sha256_at_run": manifest["execution_provenance"]["binary_sha256"],
                    "run_manifest_sha256": sha256_file(manifest_path),
                    "output_hashes": {name: item["sha256"] for name, item in manifest["raw_outputs"].items()},
                    "result_csv_sha256": sha256_file(output_dir / "quantization_error_row.csv"),
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
        return

    if not resume and has_success_record:
        raise RuntimeError(f"{dataset}: successful result exists; this runner does not rerun successful configurations")

    log_root.mkdir(parents=True, exist_ok=True)
    runtime_root = SUPPLEMENT_ROOT / "runtime"
    temporary_root = runtime_root / "tmp"
    cuda_cache_root = runtime_root / "cuda-cache"
    xdg_cache_root = runtime_root / "xdg-cache"
    for directory in (temporary_root, cuda_cache_root, xdg_cache_root):
        directory.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    started_monotonic = time.monotonic()

    def append_log(message: str) -> None:
        with log_path.open("a", encoding="utf-8", buffering=1) as log:
            log.write(message.rstrip("\n") + "\n")
            log.flush()

    def emit_progress(message: str) -> None:
        print(message, flush=True)
        append_log(message)

    append_log(f"\n[{started_at}] ATTEMPT_BEGIN dataset={dataset} binary_sha256={current_binary_hash}")
    atomic_json(
        state_path,
        {
            "status": "PREPARING_CONTEXT",
            "dataset": dataset,
            "source_fingerprint": source_hash,
            "config_sha256": config_hash,
            "binary_sha256_at_run": current_binary_hash,
            "started_at_utc": started_at,
            "log_path": str(log_path.relative_to(SUPPLEMENT_ROOT)),
        },
    )
    print(f"QUANTIZATION_START dataset={dataset} log={log_path}", flush=True)
    try:
        context = create_context_root(PROJECT_ROOT, SUPPLEMENT_ROOT, dataset, progress=emit_progress)
    except Exception as error:
        append_log(f"CONTEXT_PREPARATION_ERROR {error}")
        atomic_json(
            state_path,
            {
                "status": "FAILED",
                "dataset": dataset,
                "stage": "context_preparation",
                "source_fingerprint": source_hash,
                "config_sha256": config_hash,
                "binary_sha256_at_run": current_binary_hash,
                "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                "log_path": str(log_path.relative_to(SUPPLEMENT_ROOT)),
                "error": str(error),
            },
        )
        raise RuntimeError(f"{dataset}: frozen context preparation failed; see {log_path}: {error}") from error

    config_path = context["config_path"]
    context_provenance = context["provenance"]
    command = [
        str(binary),
        "--dataset",
        dataset,
        "--config",
        str(config_path),
        "--output-dir",
        str(output_dir),
    ]
    environment = os.environ.copy()
    environment.update(
        {
            "TMPDIR": str(temporary_root),
            "TMP": str(temporary_root),
            "TEMP": str(temporary_root),
            "CUDA_CACHE_PATH": str(cuda_cache_root),
            "XDG_CACHE_HOME": str(xdg_cache_root),
            "GATZK_SUPPLEMENTARY_ORIGINAL_PROJECT_ROOT": str(PROJECT_ROOT.resolve()),
            "GATZK_SUPPLEMENTARY_ROOT": str(SUPPLEMENT_ROOT.resolve()),
            "GATZK_SUPPLEMENTARY_CONTEXT_ID": str(context_provenance["snapshot_id"]),
            "GATZK_SUPPLEMENTARY_CONTEXT_MANIFEST": str(context["manifest_path"]),
        }
    )
    atomic_json(
        state_path,
        {
            "status": "RUNNING",
            "dataset": dataset,
            "command": command,
            "source_fingerprint": source_hash,
            "config_sha256": config_hash,
            "binary_sha256_at_run": current_binary_hash,
            "context_provenance": context_provenance,
            "started_at_utc": started_at,
            "log_path": str(log_path.relative_to(SUPPLEMENT_ROOT)),
        },
    )
    append_log(f"CONTEXT_SNAPSHOT_READY path={context['context_root']} manifest_sha256={context['manifest_sha256']}")
    append_log(f"COMMAND {json.dumps(command)}")
    append_log(f"ENV_TMPDIR {temporary_root}")
    append_log(f"ENV_CUDA_CACHE_PATH {cuda_cache_root}")
    append_log(f"ENV_XDG_CACHE_HOME {xdg_cache_root}")
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        process = subprocess.Popen(
            command,
            cwd=SUPPLEMENT_ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(f"[{dataset}] {line}")
            sys.stdout.flush()
            log.write(line)
            log.flush()
        exit_code = process.wait()
        log.write(f"EXIT_CODE {exit_code}\n")
        log.flush()
    if exit_code != 0:
        atomic_json(
            state_path,
            {
                "status": "FAILED",
                "dataset": dataset,
                "exit_code": exit_code,
                "source_fingerprint": source_hash,
                "config_sha256": config_hash,
                "binary_sha256_at_run": current_binary_hash,
                "context_provenance": context_provenance,
                "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                "log_path": str(log_path.relative_to(SUPPLEMENT_ROOT)),
            },
        )
        raise RuntimeError(f"{dataset}: quantization executable failed with exit code {exit_code}; see {log_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["context_provenance"] = context_provenance
    manifest["execution_provenance"] = {
        "binary_path": str(binary),
        "binary_sha256": current_binary_hash,
        "experiment_source_fingerprint": source_hash,
        "original_dataset_config": str(PROJECT_ROOT / "configs" / f"{dataset}_secure.cfg"),
        "original_dataset_config_sha256": config_hash,
        "command": command,
        "started_at_utc": started_at,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started_monotonic,
        "exit_code": exit_code,
    }
    manifest["result_csv_sha256"] = sha256_file(output_dir / "quantization_error_row.csv")
    atomic_json(manifest_path, manifest)
    manifest, _ = load_success_manifest(dataset, output_dir)
    atomic_json(
        state_path,
        {
            "status": "SUCCEEDED",
            "dataset": dataset,
            "source_fingerprint": source_hash,
            "config_sha256": config_hash,
            "binary_sha256_at_run": current_binary_hash,
            "run_manifest_sha256": sha256_file(manifest_path),
            "output_hashes": {name: item["sha256"] for name, item in manifest["raw_outputs"].items()},
            "result_csv_sha256": sha256_file(output_dir / "quantization_error_row.csv"),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "log_path": str(log_path.relative_to(SUPPLEMENT_ROOT)),
        },
    )
    print(f"QUANTIZATION_SUCCESS dataset={dataset} rows={manifest['rows']} graphs={manifest['graph_count']}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY, help="supplement-local quantization executable")
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--log-root", type=Path, default=DEFAULT_LOG_ROOT)
    parser.add_argument("--no-resume", action="store_true", help="fail if any successful output already exists")
    arguments = parser.parse_args()
    binary = arguments.binary.expanduser().resolve()
    output_root = arguments.output_root.expanduser().resolve()
    log_root = arguments.log_root.expanduser().resolve()
    if output_root != DEFAULT_OUTPUT_ROOT.resolve() and SUPPLEMENT_ROOT.resolve() not in output_root.parents:
        parser.error("--output-root must remain below src/supplementary_experiments")
    if SUPPLEMENT_ROOT.resolve() not in log_root.parents:
        parser.error("--log-root must remain below src/supplementary_experiments")
    selected = DATASETS if arguments.dataset == "all" else (arguments.dataset,)
    try:
        for dataset in selected:
            run_dataset(dataset, binary, output_root, log_root, resume=not arguments.no_resume)
        print("QUANTIZATION_BATCH_SUCCESS datasets=" + ",".join(selected), flush=True)
        return 0
    except Exception as error:  # preserve earlier successful datasets and surface the exact failed cell
        print(f"QUANTIZATION_BATCH_ERROR {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
