#!/usr/bin/env python3
"""Serial controller for all five supplementary experiments datasets and proofs."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from context_root import atomic_json
from run_quantization import DATASETS, PROJECT_ROOT, SUPPLEMENT_ROOT, load_success_manifest, sha256_file


SCHEMA = "zkgat.supplementary.run_all.v1"
CELL_SCHEMA = "zkgat.supplementary.formal_cell.v1"
PREPARE_SCHEMA = "zkgat.supplementary.prepare_receipt.v1"
QUANT_RUNNER = SUPPLEMENT_ROOT / "quantization" / "run_quantization.py"
PROOF_BINARY = SUPPLEMENT_ROOT / "build" / "bin" / "gatzk_supplementary"
MECHANISM_BINARY = SUPPLEMENT_ROOT / "build" / "bin" / "gatzk_mechanism"
INPUT_ROOT = SUPPLEMENT_ROOT / "results" / "inputs"
FORMAL_ROOT = SUPPLEMENT_ROOT / "results" / "formal"
LOG_ROOT = SUPPLEMENT_ROOT / "logs" / "formal"
RUNTIME_ROOT = SUPPLEMENT_ROOT / "runtime"
PROTOCOL_BUILD_ROOT = RUNTIME_ROOT / "protocol_build"
DEFAULT_PROTOCOL_SELECTION = PROTOCOL_BUILD_ROOT / "selected.json"
BATCHED_KZG_FIX_SELECTION = PROTOCOL_BUILD_ROOT / "selected.batched_kzg_fix.json"
PINNED_PROTOCOL_BUILDS = {
    DEFAULT_PROTOCOL_SELECTION: {
        "selection_sha256": "0af62cf61c1cb2a70cb268e273943bfbe7cfdf71f3e0a2dc9d932298c3406e17",
        "binary_sha256": "e026c7ea183ec54d09305e7e29a0d33fb496cd85745aab9aaf349d7a3f4bc909",
    },
    BATCHED_KZG_FIX_SELECTION: {
        "selection_sha256": "8813a3421b9db36ed6d72e773cc9d5d708cd0c552a15d12cd57314b6e3e13f64",
        "binary_sha256": "4b670f46017d59b7b8f815147e61a5920a229a2edabf744705f857cd0025fc34",
    },
}
STATUS_PATH = FORMAL_ROOT / "run_status.json"
LOCK_PATH = RUNTIME_ROOT / "run_all.lock"
TAMPER_TEST_SCRIPT = SUPPLEMENT_ROOT / "tests" / "tamper_verify.py"

EXPERIMENT_SCHEMES = {
    "lookup": ("direct_lookup", "multi_column_lookup", "feature_folding"),
    "neighborhood": ("independent_verification", "independent_batched_kzg", "shared_neighborhood"),
}
EXPECTED_PPI_COMPONENTS = tuple(range(295))
EXPECTED_DATASET_COUNTS = {
    "cora": (2708, 13264, 1),
    "citeseer": (3327, 12431, 1),
    "pubmed": (19717, 108365, 1),
    "ppi": (56944, 850576, 295),
    "ogbn_arxiv": (169343, 1335586, 1),
}
EXPECTED_RAW_EDGE_COUNTS = {"ogbn_arxiv": 1166243}
_QUANT_MANIFEST_CACHE: dict[str, tuple[dict[str, Any], dict[str, str]]] = {}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def orchestrator_fingerprint() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        Path(__file__).with_name("run_quantization.py"),
        Path(__file__).with_name("context_root.py"),
        TAMPER_TEST_SCRIPT,
    ):
        digest.update(path.name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def append_line(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", buffering=1) as stream:
        stream.write(line.rstrip("\n") + "\n")
        stream.flush()


def stream_command(command: list[str], log_path: Path, environment: dict[str, str], label: str) -> tuple[int, bool]:
    append_line(log_path, f"\n[{utc_now()}] COMMAND {json.dumps(command)}")
    marker_seen = False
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
            sys.stdout.write(f"[{label}] {line}")
            sys.stdout.flush()
            log.write(line)
            log.flush()
            if line.strip() == "VERIFY_OK":
                marker_seen = True
        exit_code = process.wait()
        log.write(f"EXIT_CODE {exit_code}\n")
        log.flush()
    return exit_code, marker_seen


def make_environment() -> dict[str, str]:
    environment = os.environ.copy()
    paths = {
        "TMPDIR": RUNTIME_ROOT / "tmp",
        "TMP": RUNTIME_ROOT / "tmp",
        "TEMP": RUNTIME_ROOT / "tmp",
        "CUDA_CACHE_PATH": RUNTIME_ROOT / "cuda-cache",
        "XDG_CACHE_HOME": RUNTIME_ROOT / "xdg-cache",
    }
    for name, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        environment[name] = str(path)
    return environment


def safe_relative_file(root: Path, relative: str, label: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise RuntimeError(f"{label} path is not cell-local: {relative}")
    candidate = root / path
    resolved = candidate.resolve(strict=True)
    try:
        resolved.relative_to(root.resolve(strict=True))
    except ValueError as error:
        raise RuntimeError(f"{label} path escapes its cell directory: {relative}") from error
    if candidate.is_symlink() or not candidate.is_file():
        raise RuntimeError(f"{label} must be a regular non-symlink file: {candidate}")
    return candidate


def relative_to_cell(cell_root: Path, path: Path) -> str:
    return path.relative_to(cell_root).as_posix()


def relative_to_supplement(path: Path) -> str:
    return path.relative_to(SUPPLEMENT_ROOT).as_posix()


def safe_relative_log(relative: str, label: str) -> Path:
    if not relative.startswith("logs/formal/"):
        raise RuntimeError(f"{label} path is not under supplementary logs/formal: {relative}")
    return safe_relative_file(SUPPLEMENT_ROOT, relative, label)


def safe_relative_score_source_log(relative: str, label: str) -> Path:
    if not relative.startswith("logs/score_source/"):
        raise RuntimeError(f"{label} path is not under supplementary score-source preparation logs: {relative}")
    return safe_relative_file(SUPPLEMENT_ROOT, relative, label)


def safe_relative_negative_log(relative: str, label: str) -> Path:
    if not relative.startswith("logs/negative_validation/"):
        raise RuntimeError(f"{label} path is not under supplementary logs/negative_validation: {relative}")
    return safe_relative_file(SUPPLEMENT_ROOT, relative, label)


def resolve_supplement_path(value: str, label: str) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = SUPPLEMENT_ROOT / candidate
    resolved = candidate.resolve(strict=True)
    try:
        resolved.relative_to(SUPPLEMENT_ROOT.resolve(strict=True))
    except ValueError as error:
        raise RuntimeError(f"{label} escapes the supplementary experiment root: {value}") from error
    if not resolved.is_file():
        raise RuntimeError(f"{label} is not a regular file: {resolved}")
    return resolved


def protocol_selection_path(experiment: str, scheme: str) -> Path:
    if experiment == "neighborhood" and scheme == "independent_batched_kzg":
        return BATCHED_KZG_FIX_SELECTION
    return DEFAULT_PROTOCOL_SELECTION


def load_pinned_protocol_build(
    requested_binary: Path | None,
    selection_path: Path = DEFAULT_PROTOCOL_SELECTION,
) -> dict[str, Any]:
    protocol_root = PROTOCOL_BUILD_ROOT
    selection_path = selection_path.expanduser()
    if selection_path not in (DEFAULT_PROTOCOL_SELECTION, BATCHED_KZG_FIX_SELECTION):
        raise RuntimeError("protocol build selection path is not in the explicit scheme allowlist")
    selected_path = selection_path
    if not selected_path.is_file() or selected_path.is_symlink():
        raise RuntimeError(f"frozen protocol build selection is unavailable: {selected_path}")
    pinned_record = PINNED_PROTOCOL_BUILDS[selected_path]
    if sha256_file(selected_path) != pinned_record["selection_sha256"]:
        raise RuntimeError(f"frozen protocol selection changed from its coordinator-approved bytes: {selected_path}")
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    if selected.get("schema") != "zkgat_supplementary_selected_build_v1":
        raise RuntimeError("selected protocol build pointer schema is unsupported")
    binary = resolve_supplement_path(str(selected.get("binary_path", "")), "selected protocol binary")
    build_manifest_path = resolve_supplement_path(str(selected.get("build_manifest_path", "")), "protocol build manifest")
    selected_binary_hash = selected.get("binary_sha256")
    selected_manifest_hash = selected.get("build_manifest_sha256")
    if selected_binary_hash != pinned_record["binary_sha256"]:
        raise RuntimeError(f"frozen protocol selection has an unapproved binary hash: {selected_path}")
    if not isinstance(selected_binary_hash, str) or sha256_file(binary) != selected_binary_hash:
        raise RuntimeError("selected protocol binary hash does not match selected.json")
    if not isinstance(selected_manifest_hash, str) or sha256_file(build_manifest_path) != selected_manifest_hash:
        raise RuntimeError("protocol build manifest hash does not match selected.json")
    try:
        binary.relative_to(protocol_root.resolve(strict=True))
        build_manifest_path.relative_to(protocol_root.resolve(strict=True))
    except ValueError as error:
        raise RuntimeError("selected protocol binary and build manifest must stay under runtime/protocol_build") from error
    manifest = json.loads(build_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "zkgat_supplementary_protocol_build_v1":
        raise RuntimeError("protocol build manifest schema is unsupported")
    manifest_binary = resolve_supplement_path(str(manifest.get("binary_path", "")), "manifest protocol binary")
    if manifest_binary != binary or manifest.get("binary_sha256") != selected_binary_hash:
        raise RuntimeError("selected protocol pointer and build manifest disagree on the binary")
    source_manifest_path = resolve_supplement_path(str(manifest.get("source_manifest_path", "")), "protocol source manifest")
    if sha256_file(source_manifest_path) != manifest.get("source_manifest_sha256"):
        raise RuntimeError("protocol source manifest hash does not match the build manifest")
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("schema") != "zkgat_supplementary_source_manifest_v1":
        raise RuntimeError("protocol source manifest schema is unsupported")
    core_library_path = resolve_supplement_path(str(manifest.get("native_core_library_path", "")), "native core library")
    if sha256_file(core_library_path) != manifest.get("native_core_library_sha256"):
        raise RuntimeError("native core library hash does not match the build manifest")
    if manifest.get("source_stable") is not True or manifest.get("source_hash_before_build") != manifest.get("source_hash_after_build"):
        raise RuntimeError("protocol build did not use a stable source tree")
    for key in ("protocol_source_tree_sha256", "native_core_source_tree_sha256", "source_hash_before_build", "source_hash_after_build"):
        value = manifest.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise RuntimeError(f"protocol build manifest has an invalid {key}")
    for key in ("compiler_id", "compiler_version", "cuda_version", "build_type", "compile_flags", "link_flags"):
        if key not in manifest:
            raise RuntimeError(f"protocol build manifest is missing required {key}")
    if requested_binary is not None and requested_binary.expanduser().resolve(strict=True) != binary:
        raise RuntimeError("requested proof binary differs from the coordinator-selected frozen build")
    return {
        "binary": binary,
        "binary_sha256": selected_binary_hash,
        "selected_path": selected_path.resolve(strict=True),
        "selected_sha256": sha256_file(selected_path),
        "manifest_path": build_manifest_path,
        "manifest_sha256": selected_manifest_hash,
        "manifest": manifest,
        "source_manifest_path": source_manifest_path,
        "source_manifest_sha256": manifest["source_manifest_sha256"],
        "native_core_library_path": core_library_path,
        "native_core_library_sha256": manifest["native_core_library_sha256"],
    }


def expected_components(dataset: str) -> tuple[int, ...]:
    return EXPECTED_PPI_COMPONENTS if dataset == "ppi" else (0,)


def derive_prepare_config(dataset: str, directory: Path, original_config: Path) -> tuple[Path, str, str]:
    original_bytes = original_config.read_bytes()
    pattern = re.compile(rb"(?im)^([ \t]*auto_prepare_dataset[ \t]*=[ \t]*)(true|false)([ \t]*(?:\#[^\r\n]*)?)(\r?)$")
    matches = list(pattern.finditer(original_bytes))
    if len(matches) != 1:
        raise RuntimeError(f"{dataset}: expected exactly one auto_prepare_dataset setting in {original_config}")
    match = matches[0]
    derived_bytes = original_bytes[:match.start()] + match.group(1) + b"false" + match.group(3) + match.group(4) + original_bytes[match.end():]
    derived_path = directory / "prepare_real.cfg"
    if derived_path.exists():
        if derived_path.read_bytes() != derived_bytes:
            raise RuntimeError(f"{dataset}: existing supplementary prepare config differs from the approved one-field adapter")
    else:
        atomic_bytes(derived_path, derived_bytes)
    return derived_path, sha256_file(original_config), sha256_bytes(derived_bytes)


def quant_manifest(dataset: str) -> tuple[dict[str, Any], dict[str, str]]:
    cached = _QUANT_MANIFEST_CACHE.get(dataset)
    if cached is not None:
        return cached
    output_dir = SUPPLEMENT_ROOT / "results" / "quantization" / dataset
    manifest, rows = load_success_manifest(dataset, output_dir)
    if len(rows) != 1:
        raise RuntimeError(f"{dataset}: quantization output must contain exactly one result row")
    expected_nodes, expected_edges, expected_graphs = EXPECTED_DATASET_COUNTS[dataset]
    if (manifest.get("rows"), manifest.get("edge_count"), manifest.get("graph_count")) != (
        expected_nodes,
        expected_edges,
        expected_graphs,
    ):
        raise RuntimeError(f"{dataset}: quantization does not cover the full canonical dataset")
    if dataset == "ppi":
        node_ptr = manifest.get("graph_node_ptr")
        edge_ptr = manifest.get("graph_edge_ptr")
        if not isinstance(node_ptr, list) or not isinstance(edge_ptr, list):
            raise RuntimeError("PPI quantization result lacks full graph-boundary arrays")
        if len(node_ptr) != 296 or len(edge_ptr) != 296 or node_ptr[0] != 0 or node_ptr[-1] != expected_nodes or edge_ptr[0] != 0 or edge_ptr[-1] != expected_edges:
            raise RuntimeError("PPI quantization graph boundaries do not cover all 295 graphs")
        if any(a >= b for a, b in zip(node_ptr, node_ptr[1:])) or any(a > b for a, b in zip(edge_ptr, edge_ptr[1:])):
            raise RuntimeError("PPI quantization graph boundary arrays are not monotone")
    if dataset == "ogbn_arxiv":
        edge_provenance_path = output_dir / "count_provenance.json"
        native_run_manifest_path = output_dir / "run_manifest.json"
        edge_file = PROJECT_ROOT / "data" / "cache" / "ogbn_arxiv" / "edges.txt"
        raw_edge_hash = sha256_file(edge_file)
        raw_edge_count = 0
        raw_self_loop_count = 0
        with edge_file.open("rb") as stream:
            for line in stream:
                columns = line.split()
                if not columns:
                    continue
                if len(columns) < 2:
                    raise RuntimeError(f"OGBN raw edge file contains a malformed row: {edge_file}")
                raw_edge_count += 1
                if columns[0] == columns[1]:
                    raw_self_loop_count += 1
        if raw_edge_count != EXPECTED_RAW_EDGE_COUNTS[dataset] or raw_self_loop_count != 0:
            raise RuntimeError("OGBN raw cache edge count/self-loop provenance does not match the canonical full-data source")
        config_path = PROJECT_ROOT / "configs" / "ogbn_arxiv_secure.cfg"
        config_entries: dict[str, str] = {}
        for line in config_path.read_text(encoding="utf-8").splitlines():
            cleaned = line.strip()
            if cleaned and not cleaned.startswith("#") and "=" in cleaned:
                key, value = cleaned.split("=", 1)
                config_entries[key.strip()] = value.strip()
        if config_entries.get("self_loop_rule") != "per_node" or config_entries.get("symmetrize_edges") != "false":
            raise RuntimeError("OGBN secure config no longer specifies canonical per-node loops without symmetrization")
        normalized_edge_count = int(manifest["edge_count"])
        if normalized_edge_count != EXPECTED_DATASET_COUNTS[dataset][1] or normalized_edge_count - raw_edge_count != int(manifest["rows"]):
            raise RuntimeError("OGBN normalized edge count is inconsistent with raw edges plus one self-loop per node")
        edge_provenance = {
            "schema": "zkgat.supplementary.edge_count_provenance.v1",
            "dataset": dataset,
            "quantization_run_manifest_path": str(native_run_manifest_path),
            "quantization_run_manifest_sha256": sha256_file(native_run_manifest_path),
            "raw_edge_count": raw_edge_count,
            "raw_edge_row_count": raw_edge_count,
            "raw_self_loop_row_count": raw_self_loop_count,
            "raw_edge_file": str(edge_file),
            "raw_edge_file_sha256": raw_edge_hash,
            "raw_cache_meta_path": str(edge_file.parent / "meta.cfg"),
            "raw_cache_meta_sha256": sha256_file(edge_file.parent / "meta.cfg"),
            "secure_config_path": str(config_path),
            "secure_config_sha256": sha256_file(config_path),
            "normalized_edge_count": normalized_edge_count,
            "added_self_loop_count": normalized_edge_count - raw_edge_count,
            "self_loop_rule": config_entries["self_loop_rule"],
            "symmetrize_edges": config_entries["symmetrize_edges"],
            "edge_sort_rule": config_entries.get("edge_sort_rule"),
            "rows": int(manifest["rows"]),
            "graph_count": int(manifest["graph_count"]),
            "normalized_edges_sha256": manifest["canonical_edges_sha256"],
            "context_snapshot_id": manifest["context_provenance"]["snapshot_id"],
            "generated_at_utc": utc_now(),
        }
        if edge_provenance_path.is_file():
            existing_edge_provenance = json.loads(edge_provenance_path.read_text(encoding="utf-8"))
            stable_fields = {key: value for key, value in edge_provenance.items() if key != "generated_at_utc"}
            existing_stable_fields = {key: value for key, value in existing_edge_provenance.items() if key != "generated_at_utc"}
            if stable_fields != existing_stable_fields:
                raise RuntimeError("existing OGBN edge-count provenance differs from the canonical raw/normalized graph")
            edge_provenance = existing_edge_provenance
        else:
            atomic_json(edge_provenance_path, edge_provenance)
    result = manifest, {name: item["sha256"] for name, item in manifest["raw_outputs"].items()}
    _QUANT_MANIFEST_CACHE[dataset] = result
    return result


def parse_key_values(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def validate_srs_preflight(prepared: dict[str, dict[str, Any]]) -> None:
    """Validate every canonical SRS and the exact key material used before any proof starts."""
    for dataset in DATASETS:
        item = prepared[dataset]
        metadata = item["metadata"]
        config_path = item["directory"] / "prepare_real.cfg"
        config = parse_key_values(config_path)
        configured_srs = Path(config["srs_path"])
        if not configured_srs.is_absolute():
            configured_srs = PROJECT_ROOT / configured_srs
        srs_path = configured_srs.resolve(strict=True)
        if srs_path.is_symlink() or not srs_path.is_dir():
            raise RuntimeError(f"{dataset}: canonical SRS directory is missing or unsafe: {srs_path}")
        srs_manifest_path = srs_path / "srs_manifest.json"
        if not srs_manifest_path.is_file() or srs_manifest_path.is_symlink():
            raise RuntimeError(f"{dataset}: canonical SRS manifest is missing or unsafe: {srs_manifest_path}")
        manifest_bytes = srs_manifest_path.read_bytes()
        try:
            srs_manifest = json.loads(manifest_bytes)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError(f"{dataset}: canonical SRS manifest is not valid JSON") from error
        declared_manifest_hash = srs_manifest.get("manifest_hash")
        manifest_hash_key = manifest_bytes.find(b'"manifest_hash"')
        if (
            not isinstance(declared_manifest_hash, str)
            or manifest_hash_key < 2
            or manifest_bytes[manifest_hash_key - 2 : manifest_hash_key] != b"  "
            or sha256_bytes(manifest_bytes[: manifest_hash_key - 2]) != declared_manifest_hash
        ):
            raise RuntimeError(f"{dataset}: SRS manifest's canonical self-hash is invalid")
        srs_manifest_sha256 = sha256_bytes(manifest_bytes)

        expectation = metadata.get("srs_expectation")
        actual = metadata.get("actual")
        if not isinstance(expectation, dict) or not isinstance(actual, dict):
            raise RuntimeError(f"{dataset}: prepared real-input metadata lacks SRS scope expectations")
        srs_id = config.get("srs_id")
        if (
            srs_manifest.get("srs_id") != srs_id
            or expectation.get("srs_id") != srs_id
            or srs_manifest.get("srs_type") != config.get("srs_type")
            or srs_manifest.get("srs_type") != "trusted_srs"
        ):
            raise RuntimeError(f"{dataset}: config, prepared input, and SRS manifest identities disagree")

        n_domain = int(expectation["n_domain"])
        e_domain = int(expectation["e_domain"])
        required_coefficient_count = int(expectation["required_coefficient_count"])
        if required_coefficient_count != 2 * e_domain + 14:
            raise RuntimeError(f"{dataset}: prepared SRS coefficient requirement is inconsistent with the native degree formula")
        domain_sizes = srs_manifest.get("domain_sizes")
        if not isinstance(domain_sizes, dict) or int(domain_sizes.get("N", -1)) != n_domain or int(domain_sizes.get("edge", -1)) != e_domain:
            raise RuntimeError(f"{dataset}: SRS N/edge domains do not exactly match the registered real-input domains")
        if int(srs_manifest.get("degree_bound", -1)) < required_coefficient_count:
            raise RuntimeError(f"{dataset}: SRS degree bound does not cover the supplementary proof envelope")

        cache_meta_path = PROJECT_ROOT / "data" / "cache" / dataset / "meta.cfg"
        cache_meta = parse_key_values(cache_meta_path)
        feature_dim = int(cache_meta["num_features"])
        output_dim = int(config["num_classes"])
        if int(cache_meta["num_classes"]) != output_dim:
            raise RuntimeError(f"{dataset}: secure config class count differs from canonical cached dataset metadata")
        hidden_profile = [tuple(map(int, pair)) for pair in re.findall(r"(\d+)\s*x\s*(\d+)", config.get("hidden_profile", ""))]
        if not hidden_profile:
            raise RuntimeError(f"{dataset}: secure config has no parseable hidden head profile")
        hidden_heads = max(heads for heads, _ in hidden_profile)
        hidden_head_dim = max(dim for _, dim in hidden_profile)
        concat_dim = max(heads * dim for heads, dim in hidden_profile)
        limits = srs_manifest.get("max_instance_envelope")
        if not isinstance(limits, dict):
            raise RuntimeError(f"{dataset}: SRS manifest lacks its maximum instance envelope")
        required_limits = {
            "max_layers": int(config["L"]),
            "max_hidden_heads_per_layer": hidden_heads,
            "max_hidden_head_dim": hidden_head_dim,
            "max_input_dim": feature_dim,
            "max_output_heads": int(config["K_out"]),
            "max_classes": output_dim,
            "max_graphs": int(actual["G"]),
            "max_nodes": int(actual["N"]),
            "max_edges": int(actual["E"]),
            "max_total_nodes": int(actual["N"]),
            "max_concat_dim": concat_dim,
            "max_range_bits": int(config["range_bits"]),
        }
        for field, required in required_limits.items():
            if int(limits.get(field, -1)) < required:
                raise RuntimeError(f"{dataset}: SRS envelope {field}={limits.get(field)} does not cover required {required}")
        if int(srs_manifest.get("kzg_assumption_degree_bound", -1)) < required_coefficient_count:
            raise RuntimeError(f"{dataset}: SRS KZG assumption degree bound does not cover the supplementary proof envelope")

        lagrange_paths = srs_manifest.get("pk_lagrange_paths")
        lagrange_hashes = srs_manifest.get("pk_lagrange_hashes")
        if not isinstance(lagrange_paths, dict) or not isinstance(lagrange_hashes, dict):
            raise RuntimeError(f"{dataset}: SRS manifest lacks Lagrange key resource paths/hashes")
        resource_specs = (
            ("pk_coef", srs_manifest.get("pk_coef_path"), srs_manifest.get("pk_coef_hash")),
            ("vk", srs_manifest.get("vk_path"), srs_manifest.get("vk_hash")),
            ("protocol_compiler_artifact", srs_manifest.get("protocol_compiler_artifact_path"), srs_manifest.get("protocol_compiler_artifact_hash")),
            ("srs_audit_report", srs_manifest.get("srs_audit_report_path"), srs_manifest.get("srs_audit_report_hash")),
            ("pk_lagrange:N", lagrange_paths.get("N"), lagrange_hashes.get("N")),
            ("pk_lagrange:edge", lagrange_paths.get("edge"), lagrange_hashes.get("edge")),
        )
        resources: list[dict[str, Any]] = []
        for role, relative_path, expected_hash in resource_specs:
            if not isinstance(relative_path, str) or not relative_path or not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
                raise RuntimeError(f"{dataset}: SRS manifest has invalid resource fields for {role}")
            resource_path = (srs_path / relative_path).resolve(strict=True)
            try:
                resource_path.relative_to(srs_path)
            except ValueError as error:
                raise RuntimeError(f"{dataset}: SRS resource escapes the canonical directory: {role}") from error
            if resource_path.is_symlink() or not resource_path.is_file():
                raise RuntimeError(f"{dataset}: SRS resource is missing or unsafe: {resource_path}")
            actual_hash = sha256_file(resource_path)
            if actual_hash != expected_hash:
                raise RuntimeError(f"{dataset}: SRS resource hash differs from manifest for {role}")
            resources.append({
                "role": role,
                "path": str(resource_path),
                "size_bytes": resource_path.stat().st_size,
                "expected_sha256": expected_hash,
                "actual_sha256": actual_hash,
            })

        record = {
            "schema": "zkgat.supplementary.srs_preflight.v1",
            "status": "SUCCESS",
            "dataset": dataset,
            "config_path": str(config_path.resolve(strict=True)),
            "config_sha256": sha256_file(config_path),
            "cache_meta_path": str(cache_meta_path.resolve(strict=True)),
            "cache_meta_sha256": sha256_file(cache_meta_path),
            "srs_path": str(srs_path),
            "srs_id": srs_id,
            "srs_type": srs_manifest["srs_type"],
            "srs_manifest_path": str(srs_manifest_path.resolve(strict=True)),
            "srs_manifest_sha256": srs_manifest_sha256,
            "srs_manifest_declared_prefix_sha256": declared_manifest_hash,
            "srs_manifest_domain_sizes": domain_sizes,
            "srs_degree_bound": int(srs_manifest["degree_bound"]),
            "srs_required_coefficient_count": required_coefficient_count,
            "scope": {"N": int(actual["N"]), "E": int(actual["E"]), "G": int(actual["G"]), "input_dim": feature_dim, "classes": output_dim},
            "required_envelope": required_limits,
            "available_envelope": limits,
            "resources": resources,
            "validated_at_utc": utc_now(),
        }
        receipt_path = item["directory"] / "srs_preflight.json"
        if receipt_path.exists():
            existing = json.loads(receipt_path.read_text(encoding="utf-8"))
            stable_record = {key: value for key, value in record.items() if key != "validated_at_utc"}
            stable_existing = {key: value for key, value in existing.items() if key != "validated_at_utc"}
            if stable_record != stable_existing:
                raise RuntimeError(f"{dataset}: existing SRS preflight receipt differs from current canonical resource hashes/capacity")
            record = existing
        else:
            atomic_json(receipt_path, record)
        item["srs_preflight"] = record
        item["srs_preflight_path"] = receipt_path
        item["srs_preflight_sha256"] = sha256_file(receipt_path)
        print(
            f"SRS_PREFLIGHT_SUCCESS dataset={dataset} srs_id={srs_id} manifest_sha256={srs_manifest_sha256} "
            f"domains={n_domain}/{e_domain} required_coefficient_count={required_coefficient_count} resources={len(resources)}",
            flush=True,
        )


def validate_score_source(dataset: str, item: dict[str, Any], binary: Path) -> dict[str, Any]:
    directory = item["directory"]
    output_path = directory / "canonical_score_source.bin"
    receipt_path = directory / "canonical_score_source.json"
    if output_path.is_symlink() or not output_path.is_file() or receipt_path.is_symlink() or not receipt_path.is_file():
        raise RuntimeError(f"{dataset}: canonical score-source sidecar or receipt is missing/unsafe")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    metadata = item["metadata"]
    prepare_receipt = item["receipt"]
    actual = metadata["actual"]
    expected_bindings = {
        "schema": "zkgat_supplementary_canonical_score_source_v1",
        "status": "prepared",
        "dataset": dataset,
        "canonical_score_source_path": relative_to_supplement(output_path),
        "canonical_score_source_sha256": sha256_file(output_path),
        "canonical_score_source_size_bytes": output_path.stat().st_size,
        "input_bundle_sha256": prepare_receipt["bundle_sha256"],
        "input_metadata_sha256": prepare_receipt["metadata_sha256"],
        "input_witness_sha256": metadata["witness_sha256"],
        "config_sha256": metadata["config_sha256"],
        "checkpoint_bundle_sha256": metadata["checkpoint_bundle"]["sha256"],
        "source_manifest_sha256": metadata["source_manifest_sha256"],
        "nodes": int(actual["N"]),
        "edges": int(actual["E"]),
        "graphs": int(actual["G"]),
        "width": int(metadata["formal_head_width"]),
        "score_array_count": int(actual["N"]),
    }
    for field, expected in expected_bindings.items():
        if receipt.get(field) != expected:
            raise RuntimeError(f"{dataset}: canonical score-source receipt has mismatched {field}")
    for field in ("pointer_topology_sha256", "h_prime_sha256", "source_score_sha256", "score_array_sha256"):
        if not isinstance(receipt.get(field), str) or not re.fullmatch(r"[0-9a-f]{64}", receipt[field]):
            raise RuntimeError(f"{dataset}: canonical score-source receipt has an invalid {field}")
    producer_binary = resolve_supplement_path(receipt.get("producer_binary_path", ""), "score-source producer binary")
    producer_sha256 = receipt.get("producer_binary_sha256")
    build_binary = (SUPPLEMENT_ROOT / "build" / "bin" / "gatzk_supplementary").resolve(strict=True)
    expected_producer_sha256 = sha256_file(binary)
    if not isinstance(producer_sha256, str) or producer_sha256 != expected_producer_sha256:
        raise RuntimeError(f"{dataset}: canonical score-source producer does not match the original frozen protocol binary")
    if producer_binary == build_binary:
        if dataset != "cora":
            raise RuntimeError(f"{dataset}: only the retained Cora score-source receipt may name the historical mutable build/bin path")
        if sha256_file(binary) != producer_sha256:
            raise RuntimeError("Cora score-source producer hash is not present in the original frozen protocol build")
    else:
        try:
            producer_binary.relative_to((RUNTIME_ROOT / "protocol_build").resolve(strict=True))
        except ValueError as error:
            raise RuntimeError(f"{dataset}: score-source producer is outside the immutable protocol build root") from error
        if sha256_file(producer_binary) != producer_sha256:
            raise RuntimeError(f"{dataset}: canonical score-source producer binary hash is invalid")
    item["canonical_score_source"] = receipt
    item["canonical_score_source_path"] = output_path
    item["canonical_score_source_sha256"] = expected_bindings["canonical_score_source_sha256"]
    item["canonical_score_source_receipt_path"] = receipt_path
    item["canonical_score_source_receipt_sha256"] = sha256_file(receipt_path)
    return receipt


def prepare_score_sources(
    prepared: dict[str, dict[str, Any]], binary: Path, environment: dict[str, str]
) -> None:
    for dataset in DATASETS:
        item = prepared[dataset]
        output_path = item["directory"] / "canonical_score_source.bin"
        receipt_path = item["directory"] / "canonical_score_source.json"
        log_path = SUPPLEMENT_ROOT / "logs" / "score_source" / f"{dataset}_prepare.log"
        if output_path.exists() or receipt_path.exists():
            validate_score_source(dataset, item, binary)
            if not log_path.is_file() or log_path.is_symlink():
                raise RuntimeError(f"{dataset}: canonical score-source preparation log is missing or unsafe: {log_path}")
            if "SCORE_SOURCE_OK" not in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
                raise RuntimeError(f"{dataset}: canonical score-source preparation log lacks the producer's success marker")
            item["canonical_score_source_log_path"] = log_path
            item["canonical_score_source_log_sha256"] = sha256_file(log_path)
            print(
                f"SCORE_SOURCE_RESUME_SKIP dataset={dataset} sha256={item['canonical_score_source_sha256']}",
                flush=True,
            )
            continue
        command = [
            str(binary),
            "prepare-score-source",
            "--dataset",
            dataset,
            "--config",
            str(item["directory"] / "prepare_real.cfg"),
            "--real-input",
            str(item["directory"] / "real_input.bin"),
            "--real-input-metadata",
            str(item["directory"] / "metadata.json"),
            "--output",
            str(output_path),
            "--receipt-out",
            str(receipt_path),
        ]
        print(f"SCORE_SOURCE_PREPARE_START dataset={dataset} log={log_path}", flush=True)
        exit_code, _ = stream_command(command, log_path, environment, f"score-source:{dataset}")
        if exit_code != 0:
            raise RuntimeError(f"{dataset}: canonical score-source preparation exited {exit_code}; see {log_path}")
        if "SCORE_SOURCE_OK" not in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            raise RuntimeError(f"{dataset}: canonical score-source producer omitted its success marker; see {log_path}")
        receipt = validate_score_source(dataset, item, binary)
        item["canonical_score_source_log_path"] = log_path
        item["canonical_score_source_log_sha256"] = sha256_file(log_path)
        print(
            f"SCORE_SOURCE_PREPARE_SUCCESS dataset={dataset} sha256={item['canonical_score_source_sha256']} "
            f"semantic_sha256={receipt['source_score_sha256']}",
            flush=True,
        )


def validate_prepared(dataset: str, directory: Path, quant: dict[str, Any], config_hash: str) -> dict[str, Any]:
    receipt_path = directory / "prepare_receipt.json"
    bundle_path = directory / "real_input.bin"
    metadata_path = directory / "metadata.json"
    if not bundle_path.is_file() or bundle_path.is_symlink() or not metadata_path.is_file() or metadata_path.is_symlink():
        raise RuntimeError(f"{dataset}: prepared input bundle or metadata is missing or unsafe")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema") != "zkgat_real_mechanism_input_v1" or metadata.get("dataset") != dataset:
        raise RuntimeError(f"{dataset}: prepared input metadata schema/dataset mismatch")
    if metadata.get("config_sha256") != config_hash:
        raise RuntimeError(f"{dataset}: prepare-real metadata is not bound to the auto-prepare-disabled config")
    actual = metadata.get("actual", {})
    expected_nodes, expected_edges, expected_graphs = EXPECTED_DATASET_COUNTS[dataset]
    if (actual.get("N"), actual.get("E"), actual.get("G")) != (expected_nodes, expected_edges, expected_graphs):
        raise RuntimeError(f"{dataset}: prepared real input does not cover the full formal graph scope")
    if actual.get("N") != quant.get("rows") or actual.get("E") != quant.get("edge_count") or actual.get("G") != quant.get("graph_count"):
        raise RuntimeError(f"{dataset}: prepared input scope disagrees with the completed quantization experiment")
    components = metadata.get("selected_components")
    expected_ids = list(expected_components(dataset))
    if not isinstance(components, list) or [item.get("canonical_id") for item in components] != expected_ids:
        raise RuntimeError(f"{dataset}: prepared component IDs are not the complete canonical selection")
    node_ptr = metadata.get("node_ptr")
    edge_ptr = metadata.get("edge_ptr")
    if not isinstance(node_ptr, list) or not isinstance(edge_ptr, list) or len(node_ptr) != expected_graphs + 1 or len(edge_ptr) != expected_graphs + 1:
        raise RuntimeError(f"{dataset}: prepared input lacks complete node/edge boundary arrays")
    if node_ptr[0] != 0 or node_ptr[-1] != expected_nodes or edge_ptr[0] != 0 or edge_ptr[-1] != expected_edges:
        raise RuntimeError(f"{dataset}: prepared node/edge boundaries do not cover the full dataset")
    if any(a >= b for a, b in zip(node_ptr, node_ptr[1:])) or any(a >= b for a, b in zip(edge_ptr, edge_ptr[1:])):
        raise RuntimeError(f"{dataset}: prepared component ranges must be strictly nonempty and monotone")
    if sha256_file(bundle_path) != metadata.get("bundle", {}).get("sha256"):
        raise RuntimeError(f"{dataset}: real-input bundle hash disagrees with metadata")
    bundle_sha = sha256_file(bundle_path)
    metadata_sha = sha256_file(metadata_path)
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("schema") != PREPARE_SCHEMA or receipt.get("status") != "SUCCESS":
            raise RuntimeError(f"{dataset}: preparation receipt is incomplete")
        if receipt.get("bundle_sha256") != bundle_sha or receipt.get("metadata_sha256") != metadata_sha:
            raise RuntimeError(f"{dataset}: preparation receipt artifact hashes changed")
        if receipt.get("original_config_sha256") != sha256_file(PROJECT_ROOT / "configs" / f"{dataset}_secure.cfg"):
            raise RuntimeError(f"{dataset}: original secure config changed after preparation")
        return receipt
    receipt = {
        "schema": PREPARE_SCHEMA,
        "status": "SUCCESS",
        "dataset": dataset,
        "selected_components": expected_ids,
        "actual": actual,
        "config_path": str(directory / "prepare_real.cfg"),
        "derived_config_sha256": config_hash,
        "original_config_path": str(PROJECT_ROOT / "configs" / f"{dataset}_secure.cfg"),
        "original_config_sha256": sha256_file(PROJECT_ROOT / "configs" / f"{dataset}_secure.cfg"),
        "auto_prepare_dataset_override": {"from": "true" if dataset in {"citeseer", "pubmed", "ppi"} else "false", "to": "false"},
        "mechanism_binary_path": str(MECHANISM_BINARY),
        "mechanism_binary_sha256": sha256_file(MECHANISM_BINARY),
        "bundle_path": str(bundle_path),
        "bundle_sha256": bundle_sha,
        "metadata_path": str(metadata_path),
        "metadata_sha256": metadata_sha,
        "witness_sha256": metadata.get("witness_sha256"),
        "source_manifest_sha256": metadata.get("source_manifest_sha256"),
        "checkpoint_bundle": metadata.get("checkpoint_bundle"),
        "srs_expectation": metadata.get("srs_expectation"),
        "input_preprocess_id": metadata.get("input_preprocess_id"),
        "component_boundaries": {"node_ptr": node_ptr, "edge_ptr": edge_ptr},
        "quantization_manifest_sha256": sha256_file(SUPPLEMENT_ROOT / "results" / "quantization" / dataset / "run_manifest.json"),
        "quantization_raw_output_hashes": {name: item["sha256"] for name, item in quant["raw_outputs"].items()},
        "completed_at_utc": utc_now(),
    }
    atomic_json(receipt_path, receipt)
    return receipt


def prepare_inputs(environment: dict[str, str], selected_datasets: tuple[str, ...], source_fp: str) -> dict[str, dict[str, Any]]:
    prepared: dict[str, dict[str, Any]] = {}
    for dataset in selected_datasets:
        quant, _ = quant_manifest(dataset)
        directory = INPUT_ROOT / dataset
        directory.mkdir(parents=True, exist_ok=True)
        original_config = PROJECT_ROOT / "configs" / f"{dataset}_secure.cfg"
        config_path, original_config_hash, derived_config_hash = derive_prepare_config(dataset, directory, original_config)
        receipt_path = directory / "prepare_receipt.json"
        if receipt_path.is_file():
            receipt = validate_prepared(dataset, directory, quant, derived_config_hash)
            if not receipt.get("source_fingerprint"):
                log_path = directory / "prepare.log"
                receipt.update(
                    {
                        "source_fingerprint": source_fp,
                        "prepare_log_path": relative_to_supplement(log_path) if log_path.is_file() else None,
                        "prepare_log_sha256": sha256_file(log_path) if log_path.is_file() else None,
                        "receipt_recovered_after_process_exit": True,
                    }
                )
                atomic_json(receipt_path, receipt)
            print(f"PREPARE_REAL_RESUME_SKIP dataset={dataset} N={receipt['actual']['N']} E={receipt['actual']['E']} G={receipt['actual']['G']}", flush=True)
            prepared[dataset] = {"directory": directory, "metadata": json.loads((directory / "metadata.json").read_text()), "receipt": receipt}
            continue

        bundle_path = directory / "real_input.bin"
        metadata_path = directory / "metadata.json"
        log_path = directory / "prepare.log"
        if bundle_path.is_file() and metadata_path.is_file():
            receipt = validate_prepared(dataset, directory, quant, derived_config_hash)
            receipt.update(
                {
                    "source_fingerprint": source_fp,
                    "prepare_log_path": relative_to_supplement(log_path) if log_path.is_file() else None,
                    "prepare_log_sha256": sha256_file(log_path) if log_path.is_file() else None,
                    "receipt_recovered_after_process_exit": True,
                }
            )
            atomic_json(receipt_path, receipt)
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            print(f"PREPARE_REAL_RECOVERED dataset={dataset} N={receipt['actual']['N']} E={receipt['actual']['E']} G={receipt['actual']['G']}", flush=True)
            prepared[dataset] = {"directory": directory, "metadata": metadata, "receipt": receipt}
            continue
        components = ",".join(str(value) for value in expected_components(dataset))
        command = [
            str(MECHANISM_BINARY),
            "prepare-real",
            "--config",
            str(config_path),
            "--components",
            components,
            "--real-input-out",
            str(bundle_path),
            "--metadata-out",
            str(metadata_path),
        ]
        print(f"PREPARE_REAL_START dataset={dataset} components={len(expected_components(dataset))} log={log_path}", flush=True)
        exit_code, _ = stream_command(command, log_path, environment, f"prepare:{dataset}")
        if exit_code != 0:
            raise RuntimeError(f"{dataset}: prepare-real failed with exit code {exit_code}; see {log_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("config_sha256") != derived_config_hash:
            raise RuntimeError(f"{dataset}: native prepare-real did not load the approved derived config")
        receipt = validate_prepared(dataset, directory, quant, derived_config_hash)
        receipt.update(
            {
                "source_fingerprint": source_fp,
                "prepare_command": command,
                "prepare_log_path": str(log_path.relative_to(SUPPLEMENT_ROOT)),
                "prepare_log_sha256": sha256_file(log_path),
            }
        )
        atomic_json(receipt_path, receipt)
        print(f"PREPARE_REAL_SUCCESS dataset={dataset} N={receipt['actual']['N']} E={receipt['actual']['E']} G={receipt['actual']['G']} bundle_sha256={receipt['bundle_sha256']}", flush=True)
        prepared[dataset] = {"directory": directory, "metadata": metadata, "receipt": receipt}
    return prepared


def attempt_number(cell_root: Path) -> int:
    attempts_root = cell_root / "attempts"
    attempts_root.mkdir(parents=True, exist_ok=True)
    numbers = []
    for path in attempts_root.glob("attempt_*"):
        match = re.fullmatch(r"attempt_(\d{4,})", path.name)
        if match and path.is_dir():
            numbers.append(int(match.group(1)))
    return max(numbers, default=0) + 1


def write_attempt_state(path: Path, value: dict[str, Any]) -> None:
    atomic_json(path, value)


def create_seed(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = secrets.token_bytes(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        try:
            path.unlink()
        except OSError:
            pass
        raise
    return sha256_bytes(data)


def validate_native_pair(
    experiment: str,
    scheme: str,
    dataset: str,
    metadata: dict[str, Any],
    attempt_dir: Path,
    verify_marker: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    prove_path = attempt_dir / "prove_receipt.json"
    verify_path = attempt_dir / "verify_receipt.json"
    proof_path = attempt_dir / "proof.bin"
    statement_path = attempt_dir / "statement.json"
    for path in (prove_path, verify_path, proof_path, statement_path):
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"{dataset}/{scheme}: required proof artifact is missing or unsafe: {path}")
    prove = json.loads(prove_path.read_text(encoding="utf-8"))
    verify = json.loads(verify_path.read_text(encoding="utf-8"))
    if prove.get("format") != "zkgat_supplementary_prove_receipt_v1" or prove.get("status") != "proof_generated":
        raise RuntimeError(f"{dataset}/{scheme}: native prove receipt schema/status mismatch")
    if verify.get("format") != "zkgat_supplementary_verify_receipt_v1" or verify.get("accepted") is not True:
        raise RuntimeError(f"{dataset}/{scheme}: native independent verify receipt does not accept the proof")
    expected_identity = {"experiment": experiment, "scheme": scheme, "dataset": dataset}
    if any(prove.get(key) != value or verify.get(key) != value for key, value in expected_identity.items()):
        raise RuntimeError(f"{dataset}/{scheme}: proof or verification receipt identity mismatch")
    actual = metadata["actual"]
    for receipt in (prove, verify):
        if (receipt.get("nodes"), receipt.get("edges"), receipt.get("graphs")) != (
            actual["N"],
            actual["E"],
            actual["G"],
        ):
            raise RuntimeError(f"{dataset}/{scheme}: receipt scope does not match the full prepared dataset")
        if receipt.get("width") != 8 or receipt.get("formal_head_width") not in (None, 8):
            raise RuntimeError(f"{dataset}/{scheme}: receipt does not cover hidden layer 0/head 0 at width 8")
    if prove.get("layer") != 0 or prove.get("head") != 0 or prove.get("formal_head_width") != 8:
        raise RuntimeError(f"{dataset}/{scheme}: native proof receipt is not the specified layer/head/width")
    if prove.get("real_input") is not True or prove.get("backend") != "cuda" or prove.get("actual_cuda") is not True:
        raise RuntimeError(f"{dataset}/{scheme}: proof is not bound to a real input and actual CUDA execution")
    if not verify_marker:
        raise RuntimeError(f"{dataset}/{scheme}: independent verifier did not print its native VERIFY_OK token")
    proof_sha = sha256_file(proof_path)
    statement_sha = sha256_file(statement_path)
    if prove.get("proof_sha256") != proof_sha or verify.get("proof_sha256") != proof_sha:
        raise RuntimeError(f"{dataset}/{scheme}: proof hash differs across artifact and receipts")
    if prove.get("statement_sha256") != statement_sha or verify.get("statement_sha256") != statement_sha:
        raise RuntimeError(f"{dataset}/{scheme}: statement hash differs across artifact and receipts")
    if prove.get("inventory_sha256") != verify.get("inventory_sha256") or prove.get("security_budget_sha256") != verify.get("security_budget_sha256"):
        raise RuntimeError(f"{dataset}/{scheme}: verifier checked different inventory/security-budget commitments")
    if prove.get("proof_size_bytes") != proof_path.stat().st_size or verify.get("proof_size_bytes") != proof_path.stat().st_size:
        raise RuntimeError(f"{dataset}/{scheme}: proof size differs across artifact and receipts")
    if prove.get("real_input_bundle_sha256") != metadata.get("bundle", {}).get("sha256"):
        raise RuntimeError(f"{dataset}/{scheme}: proof receipt binds another real-input bundle")
    for field in ("source_relation_sha256", "source_score_sha256", "pair_input_commitment_sha256", "srs_id", "srs_manifest_sha256"):
        if prove.get(field) != verify.get(field):
            raise RuntimeError(f"{dataset}/{scheme}: verifier receipt conflicts on {field}")
    return prove, verify


def validate_cell_manifest(cell_root: Path, manifest: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    if manifest.get("schema") != CELL_SCHEMA or manifest.get("status") != "SUCCESS":
        raise RuntimeError(f"formal cell manifest is not a successful supported record: {cell_root}")
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise RuntimeError(f"formal cell {cell_root} has mismatched {key}")
    if manifest.get("verify_status") != "VERIFY_OK" or manifest.get("verify_marker") != "VERIFY_OK" or manifest.get("verify_exit_code") != 0:
        raise RuntimeError(f"formal cell {cell_root} lacks a successful independent verifier marker")
    artifact_fields = (
        ("proof_path", "proof_sha256"),
        ("statement_path", "statement_sha256"),
        ("prove_receipt_path", "prove_receipt_sha256"),
        ("verify_receipt_path", "verify_receipt_sha256"),
        ("attempt_state_path", "attempt_state_sha256"),
    )
    paths: dict[str, Path] = {}
    for path_key, hash_key in artifact_fields:
        path = safe_relative_file(cell_root, manifest.get(path_key, ""), path_key)
        if sha256_file(path) != manifest.get(hash_key):
            raise RuntimeError(f"formal cell {cell_root} has an invalid {hash_key}")
        paths[path_key] = path
    for path_key, hash_key in (("prove_log_path", "prove_log_sha256"), ("verify_log_path", "verify_log_sha256")):
        path = safe_relative_log(manifest.get(path_key, ""), path_key)
        if sha256_file(path) != manifest.get(hash_key):
            raise RuntimeError(f"formal cell {cell_root} has an invalid {hash_key}")
        paths[path_key] = path
    state = json.loads(paths["attempt_state_path"].read_text(encoding="utf-8"))
    if state.get("status") != "SUCCESS" or state.get("verify_exit_code") != 0 or state.get("verify_marker") != "VERIFY_OK":
        raise RuntimeError(f"formal cell {cell_root} selected attempt is not independently verified")
    state_hash_pairs = (
        ("proof_sha256", "proof_sha256"),
        ("statement_sha256", "statement_sha256"),
        ("prove_receipt_sha256", "prove_receipt_sha256"),
        ("verify_receipt_sha256", "verify_receipt_sha256"),
        ("prove_log_sha256", "prove_log_sha256"),
        ("verify_log_sha256", "verify_log_sha256"),
    )
    if any(state.get(state_key) != manifest.get(manifest_key) for state_key, manifest_key in state_hash_pairs):
        raise RuntimeError(f"formal cell {cell_root} selected attempt hashes do not match its artifacts")
    if state.get("prove_exit_code") != 0 or state.get("verify_marker") != manifest.get("verify_marker"):
        raise RuntimeError(f"formal cell {cell_root} selected attempt lacks successful Prove/Verify process status")
    for field in (
        "canonical_score_source_path",
        "canonical_score_source_sha256",
        "canonical_score_source_receipt_path",
        "canonical_score_source_receipt_sha256",
        "canonical_score_source_semantic_sha256",
        "canonical_score_source_log_path",
        "canonical_score_source_log_sha256",
    ):
        if state.get(field) != manifest.get(field):
            raise RuntimeError(f"formal cell {cell_root} selected attempt differs on {field}")
    for field in (
        "binary_sha256",
        "protocol_binary_path",
        "protocol_build_manifest_path",
        "protocol_build_manifest_sha256",
        "protocol_selected_build_path",
        "protocol_selected_build_sha256",
        "protocol_source_manifest_path",
        "protocol_source_manifest_sha256",
    ):
        if state.get(field) != manifest.get(field):
            raise RuntimeError(f"formal cell {cell_root} selected attempt differs on {field}")
    verify_log = paths["verify_log_path"].read_text(encoding="utf-8", errors="replace")
    if not any(line.strip() == "VERIFY_OK" for line in verify_log.splitlines()):
        raise RuntimeError(f"formal cell {cell_root} has no native VERIFY_OK line in the actual verifier log")
    prove = json.loads(paths["prove_receipt_path"].read_text(encoding="utf-8"))
    verify = json.loads(paths["verify_receipt_path"].read_text(encoding="utf-8"))
    score_source_path = safe_relative_file(
        SUPPLEMENT_ROOT, manifest.get("canonical_score_source_path", ""), "canonical score-source sidecar"
    )
    score_source_receipt_path = safe_relative_file(
        SUPPLEMENT_ROOT, manifest.get("canonical_score_source_receipt_path", ""), "canonical score-source receipt"
    )
    if (
        sha256_file(score_source_path) != manifest.get("canonical_score_source_sha256")
        or sha256_file(score_source_receipt_path) != manifest.get("canonical_score_source_receipt_sha256")
    ):
        raise RuntimeError(f"formal cell {cell_root} canonical score-source sidecar/receipt hash mismatch")
    score_source_receipt = json.loads(score_source_receipt_path.read_text(encoding="utf-8"))
    score_source_log_path = safe_relative_score_source_log(
        manifest.get("canonical_score_source_log_path", ""), "canonical score-source preparation log"
    )
    if (
        sha256_file(score_source_log_path) != manifest.get("canonical_score_source_log_sha256")
        or
        score_source_receipt.get("canonical_score_source_sha256") != manifest.get("canonical_score_source_sha256")
        or score_source_receipt.get("source_score_sha256") != manifest.get("source_score_sha256")
        or prove.get("source_score_sha256") != manifest.get("source_score_sha256")
        or verify.get("source_score_sha256") != manifest.get("source_score_sha256")
    ):
        raise RuntimeError(f"formal cell {cell_root} proof receipts do not bind the prepared canonical score source")
    if prove.get("proof_sha256") != manifest.get("proof_sha256") or verify.get("proof_sha256") != manifest.get("proof_sha256"):
        raise RuntimeError(f"formal cell {cell_root} has a proof hash mismatch in native receipts")
    if prove.get("statement_sha256") != manifest.get("statement_sha256") or verify.get("statement_sha256") != manifest.get("statement_sha256"):
        raise RuntimeError(f"formal cell {cell_root} has a statement hash mismatch in native receipts")
    if verify.get("accepted") is not True:
        raise RuntimeError(f"formal cell {cell_root} native verifier receipt rejects the proof")
    if prove.get("inventory_sha256") != verify.get("inventory_sha256") or prove.get("security_budget_sha256") != verify.get("security_budget_sha256"):
        raise RuntimeError(f"formal cell {cell_root} prover and verifier receipts disagree on authenticated inventory")
    for receipt in (prove, verify):
        if (receipt.get("nodes"), receipt.get("edges"), receipt.get("graphs")) != (
            manifest.get("node_count"), manifest.get("edge_count"), manifest.get("graph_count")
        ):
            raise RuntimeError(f"formal cell {cell_root} native receipts do not cover the recorded full scope")
    if prove.get("status") != "proof_generated" or verify.get("format") != "zkgat_supplementary_verify_receipt_v1":
        raise RuntimeError(f"formal cell {cell_root} native receipt status/schema is invalid")
    if prove.get("experiment") != expected["experiment"] or prove.get("dataset") != expected["dataset"] or prove.get("scheme") != expected["scheme"]:
        raise RuntimeError(f"formal cell {cell_root} prove receipt identity is invalid")
    if verify.get("experiment") != expected["experiment"] or verify.get("dataset") != expected["dataset"] or verify.get("scheme") != expected["scheme"]:
        raise RuntimeError(f"formal cell {cell_root} verify receipt identity is invalid")
    if manifest.get("dataset") == "ppi" and (manifest.get("graph_count") != 295 or manifest.get("component_count") != 295):
        raise RuntimeError(f"formal cell {cell_root} does not represent the full 295-component PPI workload")

    protocol_binary = resolve_supplement_path(manifest.get("protocol_binary_path", ""), "cell pinned protocol binary")
    protocol_build_manifest_path = resolve_supplement_path(manifest.get("protocol_build_manifest_path", ""), "cell protocol build manifest")
    protocol_source_manifest_path = resolve_supplement_path(manifest.get("protocol_source_manifest_path", ""), "cell protocol source manifest")
    try:
        protocol_root = (RUNTIME_ROOT / "protocol_build").resolve(strict=True)
        protocol_binary.relative_to(protocol_root)
        protocol_build_manifest_path.relative_to(protocol_root)
    except ValueError as error:
        raise RuntimeError(f"formal cell {cell_root} protocol build is outside the pinned build root") from error
    if sha256_file(protocol_binary) != manifest.get("binary_sha256"):
        raise RuntimeError(f"formal cell {cell_root} pinned binary hash mismatch")
    if sha256_file(protocol_build_manifest_path) != manifest.get("protocol_build_manifest_sha256"):
        raise RuntimeError(f"formal cell {cell_root} protocol build manifest hash mismatch")
    if sha256_file(protocol_source_manifest_path) != manifest.get("protocol_source_manifest_sha256"):
        raise RuntimeError(f"formal cell {cell_root} protocol source manifest hash mismatch")
    build_record = json.loads(protocol_build_manifest_path.read_text(encoding="utf-8"))
    if build_record.get("schema") != "zkgat_supplementary_protocol_build_v1" or build_record.get("binary_sha256") != manifest.get("binary_sha256"):
        raise RuntimeError(f"formal cell {cell_root} pinned build manifest does not bind its binary")
    if resolve_supplement_path(build_record.get("binary_path", ""), "build manifest binary") != protocol_binary:
        raise RuntimeError(f"formal cell {cell_root} build manifest binary path mismatch")
    if build_record.get("source_manifest_sha256") != manifest.get("protocol_source_manifest_sha256"):
        raise RuntimeError(f"formal cell {cell_root} compiled source manifest hash mismatch")
    if resolve_supplement_path(build_record.get("source_manifest_path", ""), "build manifest source manifest") != protocol_source_manifest_path:
        raise RuntimeError(f"formal cell {cell_root} build manifest source path mismatch")
    core_library = resolve_supplement_path(build_record.get("native_core_library_path", ""), "build manifest native core library")
    if sha256_file(core_library) != build_record.get("native_core_library_sha256") or build_record.get("native_core_library_sha256") != manifest.get("native_core_library_sha256"):
        raise RuntimeError(f"formal cell {cell_root} native core library hash mismatch")
    if build_record.get("source_stable") is not True or build_record.get("source_hash_before_build") != build_record.get("source_hash_after_build"):
        raise RuntimeError(f"formal cell {cell_root} build was not made from a stable source tree")
    if manifest.get("binary_path") != manifest.get("protocol_binary_path"):
        raise RuntimeError(f"formal cell {cell_root} binary paths disagree")
    selected_path = resolve_supplement_path(manifest.get("protocol_selected_build_path", ""), "cell selected build pointer")
    expected_selection = protocol_selection_path(expected["experiment"], expected["scheme"]).resolve(strict=True)
    if selected_path != expected_selection:
        raise RuntimeError(f"formal cell {cell_root} selected build pointer is not allowed for this scheme")
    approved_selection = PINNED_PROTOCOL_BUILDS[expected_selection]
    if (
        sha256_file(selected_path) != manifest.get("protocol_selected_build_sha256")
        or manifest.get("protocol_selected_build_sha256") != approved_selection["selection_sha256"]
        or manifest.get("binary_sha256") != approved_selection["binary_sha256"]
    ):
        raise RuntimeError(f"formal cell {cell_root} selected build pointer hash mismatch")
    selected_record = json.loads(selected_path.read_text(encoding="utf-8"))
    if (
        selected_record.get("binary_sha256") != manifest.get("binary_sha256")
        or selected_record.get("build_manifest_sha256") != manifest.get("protocol_build_manifest_sha256")
    ):
        raise RuntimeError(f"formal cell {cell_root} selected build pointer does not bind its pinned binary")
    if build_record.get("protocol_source_tree_sha256") != manifest.get("protocol_source_tree_sha256") or build_record.get("native_core_source_tree_sha256") != manifest.get("native_core_source_tree_sha256"):
        raise RuntimeError(f"formal cell {cell_root} compiled source tree hashes differ from its build manifest")
    negative_path = manifest.get("nonformal_tamper_validation_manifest_path")
    negative_hash = manifest.get("nonformal_tamper_validation_manifest_sha256")
    if (negative_path is None) != (negative_hash is None):
        raise RuntimeError(f"formal cell {cell_root} has an incomplete non-formal tamper-validation reference")
    if negative_path is not None:
        negative_manifest_path = safe_relative_file(SUPPLEMENT_ROOT, negative_path, "non-formal tamper validation manifest")
        if sha256_file(negative_manifest_path) != negative_hash:
            raise RuntimeError(f"formal cell {cell_root} non-formal tamper-validation hash mismatch")
        negative_record = json.loads(negative_manifest_path.read_text(encoding="utf-8"))
        if negative_record.get("status") != "SUCCESS" or negative_record.get("classification") != "NONFORMAL_VERIFY_ONLY_MUTATIONS":
            raise RuntimeError(f"formal cell {cell_root} non-formal tamper-validation is incomplete")
        if negative_record.get("base_hashes", {}).get("proof_sha256") != manifest.get("proof_sha256") or negative_record.get("base_hashes", {}).get("statement_sha256") != manifest.get("statement_sha256"):
            raise RuntimeError(f"formal cell {cell_root} non-formal tamper-validation is bound to another proof")
    return manifest


def collect_attempt_history(cell_root: Path) -> list[dict[str, Any]]:
    attempts_root = cell_root / "attempts"
    history = []
    if not attempts_root.is_dir():
        return history
    for attempt_dir in sorted(attempts_root.glob("attempt_*")):
        state_path = attempt_dir / "attempt_state.json"
        if not state_path.is_file():
            history.append({"attempt_path": relative_to_cell(cell_root, attempt_dir), "status": "INCOMPLETE_NO_STATE"})
            continue
        state = json.loads(state_path.read_text(encoding="utf-8"))
        item = {
            "attempt": state.get("attempt"),
            "attempt_path": relative_to_cell(cell_root, attempt_dir),
            "attempt_state_sha256": sha256_file(state_path),
            "status": state.get("status"),
            "started_at_utc": state.get("started_at_utc"),
            "completed_at_utc": state.get("completed_at_utc"),
            "prove_exit_code": state.get("prove_exit_code"),
            "verify_exit_code": state.get("verify_exit_code"),
            "failure_reason": state.get("failure_reason"),
            "seed_sha256": state.get("seed_sha256"),
            "prove_log_path": state.get("prove_log_path"),
            "prove_log_sha256": state.get("prove_log_sha256"),
            "verify_log_path": state.get("verify_log_path"),
            "verify_log_sha256": state.get("verify_log_sha256"),
        }
        history.append(item)
    return history


def publish_success_manifest(
    experiment: str,
    dataset: str,
    scheme: str,
    cell_root: Path,
    prepared_dataset: dict[str, Any],
    attempt_dir: Path,
    attempt_state_path: Path,
    source_fp: str,
) -> dict[str, Any]:
    attempt_state = json.loads(attempt_state_path.read_text(encoding="utf-8"))
    if attempt_state.get("status") != "SUCCESS" or attempt_state.get("verify_exit_code") != 0 or attempt_state.get("verify_marker") != "VERIFY_OK":
        raise RuntimeError(f"{dataset}/{scheme}: attempt state is not a fully successful independent Verify")
    if attempt_state.get("experiment") != experiment or attempt_state.get("dataset") != dataset or attempt_state.get("scheme") != scheme:
        raise RuntimeError(f"{dataset}/{scheme}: attempt state identity mismatch")

    proof_path = attempt_dir / "proof.bin"
    statement_path = attempt_dir / "statement.json"
    prove_receipt_path = attempt_dir / "prove_receipt.json"
    verify_receipt_path = attempt_dir / "verify_receipt.json"
    seed_path = attempt_dir / "witness_seed.bin"
    prove_log_path = safe_relative_log(attempt_state.get("prove_log_path", ""), "prove_log_path")
    verify_log_path = safe_relative_log(attempt_state.get("verify_log_path", ""), "verify_log_path")
    required_hashes = (
        (proof_path, "proof_sha256"),
        (statement_path, "statement_sha256"),
        (prove_receipt_path, "prove_receipt_sha256"),
        (verify_receipt_path, "verify_receipt_sha256"),
        (prove_log_path, "prove_log_sha256"),
        (verify_log_path, "verify_log_sha256"),
        (seed_path, "seed_sha256"),
    )
    for path, hash_key in required_hashes:
        if not path.is_file() or path.is_symlink() or sha256_file(path) != attempt_state.get(hash_key):
            raise RuntimeError(f"{dataset}/{scheme}: selected successful attempt has an invalid {hash_key}")

    score_source = prepared_dataset["canonical_score_source"]
    score_source_log_path = safe_relative_score_source_log(
        attempt_state.get("canonical_score_source_log_path", ""), "canonical score-source preparation log"
    )
    if (
        attempt_state.get("canonical_score_source_sha256") != prepared_dataset["canonical_score_source_sha256"]
        or attempt_state.get("canonical_score_source_receipt_sha256") != prepared_dataset["canonical_score_source_receipt_sha256"]
        or attempt_state.get("canonical_score_source_semantic_sha256") != score_source["source_score_sha256"]
        or attempt_state.get("canonical_score_source_log_sha256") != prepared_dataset["canonical_score_source_log_sha256"]
        or sha256_file(score_source_log_path) != attempt_state.get("canonical_score_source_log_sha256")
    ):
        raise RuntimeError(f"{dataset}/{scheme}: attempt state is bound to a different canonical score-source sidecar")

    metadata = prepared_dataset["metadata"]
    prepare_receipt = prepared_dataset["receipt"]
    verify_text = verify_log_path.read_text(encoding="utf-8", errors="replace")
    if not any(line.strip() == "VERIFY_OK" for line in verify_text.splitlines()) or "EXIT_CODE 0" not in verify_text.splitlines():
        raise RuntimeError(f"{dataset}/{scheme}: successful verifier log lacks actual marker/exit evidence")
    prove, verify = validate_native_pair(experiment, scheme, dataset, metadata, attempt_dir, True)
    if prove.get("source_score_sha256") != score_source["source_score_sha256"] or verify.get("source_score_sha256") != score_source["source_score_sha256"]:
        raise RuntimeError(f"{dataset}/{scheme}: native receipts do not bind the prepared canonical score-source arrays")
    if prove.get("real_input_metadata_sha256") != prepare_receipt["metadata_sha256"] or verify.get("real_input_metadata_sha256") != prepare_receipt["metadata_sha256"]:
        raise RuntimeError(f"{dataset}/{scheme}: proof receipts bind a different real-input metadata file")
    if prove.get("real_input_bundle_sha256") != prepare_receipt["bundle_sha256"] or verify.get("real_input_bundle_sha256") != prepare_receipt["bundle_sha256"]:
        raise RuntimeError(f"{dataset}/{scheme}: proof receipts bind a different real-input bundle")
    srs_path = Path(attempt_state["srs_path"]).resolve(strict=True)
    srs_manifest_hash = sha256_file(srs_path / "srs_manifest.json")
    if prove.get("srs_manifest_sha256") != srs_manifest_hash or verify.get("srs_manifest_sha256") != srs_manifest_hash:
        raise RuntimeError(f"{dataset}/{scheme}: receipts do not match the selected SRS manifest")
    if attempt_state.get("srs_manifest_sha256") != srs_manifest_hash:
        raise RuntimeError(f"{dataset}/{scheme}: attempt state SRS hash differs from the selected SRS")
    srs_preflight_path = resolve_supplement_path(attempt_state["srs_preflight_path"], "recorded SRS preflight")
    if sha256_file(srs_preflight_path) != attempt_state.get("srs_preflight_sha256"):
        raise RuntimeError(f"{dataset}/{scheme}: recorded SRS asset preflight changed")
    srs_preflight = json.loads(srs_preflight_path.read_text(encoding="utf-8"))
    if (
        srs_preflight.get("status") != "SUCCESS"
        or srs_preflight.get("dataset") != dataset
        or srs_preflight.get("srs_manifest_sha256") != srs_manifest_hash
        or Path(srs_preflight.get("srs_path", "")).resolve(strict=True) != srs_path
    ):
        raise RuntimeError(f"{dataset}/{scheme}: SRS preflight does not bind the selected canonical SRS")

    protocol_build_manifest_path = resolve_supplement_path(attempt_state["protocol_build_manifest_path"], "recorded protocol build manifest")
    protocol_binary_path = resolve_supplement_path(attempt_state["protocol_binary_path"], "recorded protocol binary")
    try:
        protocol_build_manifest_path.relative_to((RUNTIME_ROOT / "protocol_build").resolve(strict=True))
    except ValueError as error:
        raise RuntimeError("recorded protocol build manifest is outside runtime/protocol_build")
    if sha256_file(protocol_build_manifest_path) != attempt_state.get("protocol_build_manifest_sha256"):
        raise RuntimeError(f"{dataset}/{scheme}: recorded protocol build manifest changed")
    if sha256_file(protocol_binary_path) != attempt_state.get("binary_sha256"):
        raise RuntimeError(f"{dataset}/{scheme}: pinned protocol binary changed")
    protocol_build_manifest = json.loads(protocol_build_manifest_path.read_text(encoding="utf-8"))
    if protocol_build_manifest.get("schema") != "zkgat_supplementary_protocol_build_v1" or protocol_build_manifest.get("binary_sha256") != attempt_state.get("binary_sha256"):
        raise RuntimeError(f"{dataset}/{scheme}: recorded protocol build manifest does not bind the pinned binary")
    source_manifest_path = resolve_supplement_path(attempt_state["protocol_source_manifest_path"], "recorded protocol source manifest")
    if sha256_file(source_manifest_path) != attempt_state.get("protocol_source_manifest_sha256"):
        raise RuntimeError(f"{dataset}/{scheme}: recorded protocol source manifest changed")
    selected_build_path = resolve_supplement_path(attempt_state["protocol_selected_build_path"], "selected protocol build pointer")
    if sha256_file(selected_build_path) != attempt_state.get("protocol_selected_build_sha256"):
        raise RuntimeError(f"{dataset}/{scheme}: selected protocol build pointer changed during this attempt")
    expected_selection = protocol_selection_path(experiment, scheme).resolve(strict=True)
    approved_selection = PINNED_PROTOCOL_BUILDS[expected_selection]
    if (
        selected_build_path != expected_selection
        or attempt_state.get("protocol_selected_build_sha256") != approved_selection["selection_sha256"]
        or attempt_state.get("binary_sha256") != approved_selection["binary_sha256"]
    ):
        raise RuntimeError(f"{dataset}/{scheme}: attempt used a protocol build outside the scheme-to-pin allowlist")
    selected_build = json.loads(selected_build_path.read_text(encoding="utf-8"))
    if selected_build.get("binary_sha256") != attempt_state.get("binary_sha256") or selected_build.get("build_manifest_sha256") != attempt_state.get("protocol_build_manifest_sha256"):
        raise RuntimeError(f"{dataset}/{scheme}: selected protocol build pointer differs from the attempt provenance")
    if resolve_supplement_path(protocol_build_manifest["source_manifest_path"], "recorded build source manifest") != source_manifest_path:
        raise RuntimeError(f"{dataset}/{scheme}: protocol build manifest points to another source manifest")
    core_library_path = resolve_supplement_path(protocol_build_manifest["native_core_library_path"], "recorded native core library")
    if sha256_file(core_library_path) != protocol_build_manifest.get("native_core_library_sha256"):
        raise RuntimeError(f"{dataset}/{scheme}: native core library changed since the frozen build")

    context_provenance = quant_manifest(dataset)[0]["context_provenance"]
    manifest: dict[str, Any] = {
        "schema": CELL_SCHEMA,
        "experiment": experiment,
        "dataset": dataset,
        "scheme": scheme,
        "status": "SUCCESS",
        "selected_attempt": attempt_dir.name,
        "attempt_state_path": relative_to_cell(cell_root, attempt_state_path),
        "attempt_state_sha256": sha256_file(attempt_state_path),
        "graph_count": int(metadata["actual"]["G"]),
        "component_count": len(metadata["selected_components"]),
        "node_count": int(metadata["actual"]["N"]),
        "edge_count": int(metadata["actual"]["E"]),
        "width": 8,
        "layer": 0,
        "head": 0,
        "formal_head_width": 8,
        "proof_path": relative_to_cell(cell_root, proof_path),
        "statement_path": relative_to_cell(cell_root, statement_path),
        "prove_receipt_path": relative_to_cell(cell_root, prove_receipt_path),
        "verify_receipt_path": relative_to_cell(cell_root, verify_receipt_path),
        "prove_log_path": relative_to_supplement(prove_log_path),
        "verify_log_path": relative_to_supplement(verify_log_path),
        "proof_sha256": sha256_file(proof_path),
        "statement_sha256": sha256_file(statement_path),
        "prove_receipt_sha256": sha256_file(prove_receipt_path),
        "verify_receipt_sha256": sha256_file(verify_receipt_path),
        "prove_log_sha256": sha256_file(prove_log_path),
        "verify_log_sha256": sha256_file(verify_log_path),
        "verify_exit_code": 0,
        "prove_exit_code": 0,
        "verify_status": "VERIFY_OK",
        "verify_marker": "VERIFY_OK",
        "proof_size_bytes": int(prove["proof_size_bytes"]),
        "commit_time_s": float(prove["commitment_time_ms"]) / 1000.0,
        "prove_time_s": float(prove["prove_time_ms"]) / 1000.0,
        "verify_time_s": float(verify["verify_time_ms"]) / 1000.0,
        "commitment_count": int(prove["commitment_count"]),
        "opening_group_count": int(prove["opening_group_count"]),
        "opening_fold_degree_sum": int(prove["opening_fold_degree_sum"]),
        "fiat_shamir_challenge_count": int(prove["fiat_shamir_challenge_count"]),
        "inventory_sha256": prove["inventory_sha256"],
        "security_budget_sha256": prove["security_budget_sha256"],
        "scheme_id": prove["scheme_id"],
        "backend": attempt_state["backend"],
        "device": attempt_state["device"],
        "binary_path": attempt_state["protocol_binary_path"],
        "binary_sha256": attempt_state["binary_sha256"],
        "protocol_binary_path": attempt_state["protocol_binary_path"],
        "protocol_build_manifest_path": attempt_state["protocol_build_manifest_path"],
        "protocol_build_manifest_sha256": attempt_state["protocol_build_manifest_sha256"],
        "protocol_selected_build_path": attempt_state["protocol_selected_build_path"],
        "protocol_selected_build_sha256": attempt_state["protocol_selected_build_sha256"],
        "protocol_source_manifest_path": attempt_state["protocol_source_manifest_path"],
        "protocol_source_manifest_sha256": attempt_state["protocol_source_manifest_sha256"],
        "protocol_source_tree_sha256": protocol_build_manifest["protocol_source_tree_sha256"],
        "native_core_source_tree_sha256": protocol_build_manifest["native_core_source_tree_sha256"],
        "native_core_library_path": relative_to_supplement(resolve_supplement_path(protocol_build_manifest["native_core_library_path"], "recorded native core library")),
        "native_core_library_sha256": protocol_build_manifest["native_core_library_sha256"],
        "orchestrator_source_fingerprint": attempt_state["source_fingerprint"],
        "context_snapshot_id": context_provenance["snapshot_id"],
        "context_manifest_sha256": context_provenance["context_manifest_sha256"],
        "source_hashes": context_provenance["source_hashes"],
        "source_exclusions": context_provenance["source_exclusions"],
        "real_input_path": str(prepared_dataset["directory"] / "real_input.bin"),
        "real_input_bundle_sha256": prepare_receipt["bundle_sha256"],
        "real_input_metadata_path": str(prepared_dataset["directory"] / "metadata.json"),
        "real_input_metadata_sha256": prepare_receipt["metadata_sha256"],
        "source_relation_sha256": prove["source_relation_sha256"],
        "source_score_sha256": prove["source_score_sha256"],
        "canonical_score_source_path": attempt_state["canonical_score_source_path"],
        "canonical_score_source_sha256": attempt_state["canonical_score_source_sha256"],
        "canonical_score_source_receipt_path": attempt_state["canonical_score_source_receipt_path"],
        "canonical_score_source_receipt_sha256": attempt_state["canonical_score_source_receipt_sha256"],
        "canonical_score_source_semantic_sha256": attempt_state["canonical_score_source_semantic_sha256"],
        "canonical_score_source_log_path": attempt_state["canonical_score_source_log_path"],
        "canonical_score_source_log_sha256": attempt_state["canonical_score_source_log_sha256"],
        "pair_input_commitment_sha256": prove["pair_input_commitment_sha256"],
        "srs_id": prove["srs_id"],
        "srs_path": str(srs_path),
        "srs_manifest_sha256": prove["srs_manifest_sha256"],
        "srs_preflight_path": attempt_state["srs_preflight_path"],
        "srs_preflight_sha256": attempt_state["srs_preflight_sha256"],
        "checkpoint_bundle_sha256": prove["checkpoint_bundle_sha256"],
        "source_manifest_sha256": prove["source_manifest_sha256"],
        "witness_seed_path": relative_to_cell(cell_root, seed_path),
        "witness_seed_sha256": attempt_state["seed_sha256"],
        "attempt_history": collect_attempt_history(cell_root),
        "started_at_utc": attempt_state.get("started_at_utc"),
        "completed_at_utc": attempt_state.get("completed_at_utc"),
    }
    cell_manifest_path = cell_root / "cell_manifest.json"
    atomic_json(cell_manifest_path, manifest)
    validate_cell_manifest(cell_root, manifest, {"experiment": experiment, "dataset": dataset, "scheme": scheme})
    return manifest


def validate_tamper_result(
    result_dir: Path,
    experiment: str,
    dataset: str,
    scheme: str,
    base_hashes: dict[str, str],
    binary_sha256: str,
    srs_manifest_sha256: str,
) -> dict[str, Any] | None:
    record_path = result_dir / "negative_validation_manifest.json"
    summary_path = result_dir / "tamper_validation.json"
    if not record_path.is_file() or record_path.is_symlink() or not summary_path.is_file() or summary_path.is_symlink():
        return None
    record = json.loads(record_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_mutations = {
        "lookup": {"opening_scalar", "source_score_evaluation", "source_score_hash", "kzg_witness_byte", "scheme_header"},
        "neighborhood": {"opening_scalar", "kzg_witness_byte", "scheme_header"},
    }[experiment]
    if record.get("status") != "SUCCESS" or record.get("experiment") != experiment or record.get("dataset") != dataset or record.get("scheme") != scheme:
        return None
    if record.get("base_hashes") != base_hashes or record.get("binary_sha256") != binary_sha256 or record.get("srs_manifest_sha256") != srs_manifest_sha256:
        return None
    if record.get("summary_sha256") != sha256_file(summary_path):
        return None
    log_path_value = record.get("test_log_path")
    log_path_value = record.get("test_log_path")
    if not isinstance(log_path_value, str):
        return None
    log_path = safe_relative_negative_log(log_path_value, "negative validation log")
    if record.get("test_log_sha256") != sha256_file(log_path):
        return None
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    if "NONFORMAL_TAMPER_VALIDATION_OK" not in log_text or "EXIT_CODE 0" not in log_text.splitlines():
        return None
    if summary.get("format") != "zkgat_supplementary_nonformal_tamper_validation_v1" or summary.get("classification") != "NONFORMAL_VERIFY_ONLY_MUTATIONS":
        return None
    if summary.get("experiment") != experiment or summary.get("dataset") != dataset or summary.get("scheme") != scheme:
        return None
    if summary.get("base_proof_sha256") != base_hashes["proof_sha256"] or summary.get("base_statement_sha256") != base_hashes["statement_sha256"]:
        return None
    results = summary.get("results")
    if not isinstance(results, list) or {item.get("mutation") for item in results} != expected_mutations or any(item.get("status") != "rejected" for item in results):
        return None
    return record


def run_negative_validation(
    experiment: str,
    dataset: str,
    scheme: str,
    cell_root: Path,
    cell_manifest: dict[str, Any],
    environment: dict[str, str],
) -> dict[str, Any]:
    if dataset != "cora":
        return {}
    proof_path = safe_relative_file(cell_root, cell_manifest["proof_path"], "base proof")
    statement_path = safe_relative_file(cell_root, cell_manifest["statement_path"], "base statement")
    verified_receipt_path = safe_relative_file(cell_root, cell_manifest["verify_receipt_path"], "base Verify receipt")
    binary = resolve_supplement_path(cell_manifest["protocol_binary_path"], "pinned protocol binary")
    srs_path = Path(cell_manifest["srs_path"]).resolve(strict=True)
    srs_manifest_hash = sha256_file(srs_path / "srs_manifest.json")
    base_hashes = {
        "proof_sha256": sha256_file(proof_path),
        "statement_sha256": sha256_file(statement_path),
        "verify_receipt_sha256": sha256_file(verified_receipt_path),
    }
    if base_hashes["proof_sha256"] != cell_manifest.get("proof_sha256") or base_hashes["statement_sha256"] != cell_manifest.get("statement_sha256"):
        raise RuntimeError(f"{dataset}/{scheme}: formal base artifacts changed before negative validation")
    if sha256_file(binary) != cell_manifest.get("binary_sha256") or srs_manifest_hash != cell_manifest.get("srs_manifest_sha256"):
        raise RuntimeError(f"{dataset}/{scheme}: pinned binary or SRS changed before negative validation")

    base_dir = SUPPLEMENT_ROOT / "tests" / "tamper" / experiment / dataset / scheme
    if base_dir.is_dir():
        for existing_dir in sorted(base_dir.glob("test_*"), reverse=True):
            record = validate_tamper_result(existing_dir, experiment, dataset, scheme, base_hashes, cell_manifest["binary_sha256"], srs_manifest_hash)
            if record is not None:
                print(f"NONFORMAL_TAMPER_RESUME_SKIP experiment={experiment} dataset={dataset} scheme={scheme} test={existing_dir.name}", flush=True)
                return record
    base_dir.mkdir(parents=True, exist_ok=True)
    prior = [int(match.group(1)) for path in base_dir.glob("test_*") if (match := re.fullmatch(r"test_(\d{4,})", path.name)) and path.is_dir()]
    test_number = max(prior, default=0) + 1
    test_name = f"test_{test_number:04d}"
    output_dir = base_dir / test_name
    output_dir.mkdir(parents=True, exist_ok=False)
    log_dir = SUPPLEMENT_ROOT / "logs" / "negative_validation" / experiment / dataset / scheme
    log_path = log_dir / f"{test_name}.log"
    command = [
        sys.executable,
        "-u",
        str(TAMPER_TEST_SCRIPT),
        "--binary",
        str(binary),
        "--proof",
        str(proof_path),
        "--statement",
        str(statement_path),
        "--srs",
        str(srs_path),
        "--verified-receipt",
        str(verified_receipt_path),
        "--output-dir",
        str(output_dir),
    ]
    print(f"NONFORMAL_TAMPER_BEGIN experiment={experiment} dataset={dataset} scheme={scheme} test={test_name}", flush=True)
    exit_code, marker = stream_command(command, log_path, environment, f"tamper:{experiment}:{scheme}")
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    if exit_code != 0 or marker or "NONFORMAL_TAMPER_VALIDATION_OK" not in log_text:
        raise RuntimeError(f"{dataset}/{scheme}: verify-only tamper script failed or emitted the proof success marker; see {log_path}")
    summary_path = output_dir / "tamper_validation.json"
    if not summary_path.is_file():
        raise RuntimeError(f"{dataset}/{scheme}: tamper script exited zero without its summary")
    expected_mutations = {
        "lookup": {"opening_scalar", "source_score_evaluation", "source_score_hash", "kzg_witness_byte", "scheme_header"},
        "neighborhood": {"opening_scalar", "kzg_witness_byte", "scheme_header"},
    }[experiment]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    results = summary.get("results")
    if summary.get("format") != "zkgat_supplementary_nonformal_tamper_validation_v1" or summary.get("classification") != "NONFORMAL_VERIFY_ONLY_MUTATIONS":
        raise RuntimeError(f"{dataset}/{scheme}: tamper script wrote an unsupported summary")
    if summary.get("experiment") != experiment or summary.get("dataset") != dataset or summary.get("scheme") != scheme:
        raise RuntimeError(f"{dataset}/{scheme}: tamper script summary identity mismatch")
    if summary.get("base_proof_sha256") != base_hashes["proof_sha256"] or summary.get("base_statement_sha256") != base_hashes["statement_sha256"]:
        raise RuntimeError(f"{dataset}/{scheme}: tamper script summary is not bound to the verified proof")
    if not isinstance(results, list) or {item.get("mutation") for item in results} != expected_mutations or any(item.get("status") != "rejected" for item in results):
        raise RuntimeError(f"{dataset}/{scheme}: not every expected negative mutation was rejected")
    if any(sha256_file(path) != digest for path, digest in ((proof_path, base_hashes["proof_sha256"]), (statement_path, base_hashes["statement_sha256"]), (verified_receipt_path, base_hashes["verify_receipt_sha256"]))):
        raise RuntimeError(f"{dataset}/{scheme}: negative validation modified a formal proof artifact")
    record = {
        "schema": "zkgat.supplementary.nonformal_tamper_cell.v1",
        "status": "SUCCESS",
        "classification": "NONFORMAL_VERIFY_ONLY_MUTATIONS",
        "experiment": experiment,
        "dataset": dataset,
        "scheme": scheme,
        "test_path": relative_to_supplement(output_dir),
        "test_log_path": relative_to_supplement(log_path),
        "test_log_sha256": sha256_file(log_path),
        "summary_path": relative_to_supplement(summary_path),
        "summary_sha256": sha256_file(summary_path),
        "base_hashes": base_hashes,
        "binary_path": relative_to_supplement(binary),
        "binary_sha256": cell_manifest["binary_sha256"],
        "protocol_build_manifest_path": cell_manifest["protocol_build_manifest_path"],
        "protocol_build_manifest_sha256": cell_manifest["protocol_build_manifest_sha256"],
        "srs_id": cell_manifest["srs_id"],
        "srs_path": str(srs_path),
        "srs_manifest_sha256": srs_manifest_hash,
        "mutations": sorted(expected_mutations),
        "completed_at_utc": utc_now(),
    }
    atomic_json(output_dir / "negative_validation_manifest.json", record)
    print(f"NONFORMAL_TAMPER_SUCCESS experiment={experiment} dataset={dataset} scheme={scheme} mutations={len(expected_mutations)}", flush=True)
    return record


def enforce_cora_negative_gate(
    experiment: str,
    dataset: str,
    scheme: str,
    cell_root: Path,
    manifest: dict[str, Any],
    environment: dict[str, str],
) -> dict[str, Any]:
    record = run_negative_validation(experiment, dataset, scheme, cell_root, manifest, environment)
    if record:
        record_path = SUPPLEMENT_ROOT / record["test_path"] / "negative_validation_manifest.json"
        manifest["nonformal_tamper_validation_manifest_path"] = relative_to_supplement(record_path)
        manifest["nonformal_tamper_validation_manifest_sha256"] = sha256_file(record_path)
        atomic_json(cell_root / "cell_manifest.json", manifest)
        validate_cell_manifest(cell_root, manifest, {"experiment": experiment, "dataset": dataset, "scheme": scheme})
    return manifest


def run_formal_cell(
    experiment: str,
    dataset: str,
    scheme: str,
    prepared: dict[str, dict[str, Any]],
    binary: Path,
    protocol_build: dict[str, Any],
    backend: str,
    device: int,
    environment: dict[str, str],
    source_fp: str,
) -> dict[str, Any]:
    cell_root = FORMAL_ROOT / experiment / dataset / scheme
    cell_root.mkdir(parents=True, exist_ok=True)
    cell_manifest_path = cell_root / "cell_manifest.json"
    prepared_dataset = prepared[dataset]
    metadata = prepared_dataset["metadata"]
    prepare_receipt = prepared_dataset["receipt"]
    expected = {"experiment": experiment, "dataset": dataset, "scheme": scheme}
    if cell_manifest_path.is_file():
        existing = json.loads(cell_manifest_path.read_text(encoding="utf-8"))
        if existing.get("status") == "SUCCESS":
            validated = validate_cell_manifest(cell_root, existing, expected)
            if validated.get("real_input_bundle_sha256") != metadata["bundle"]["sha256"] or validated.get("real_input_metadata_sha256") != sha256_file(prepared_dataset["directory"] / "metadata.json"):
                raise RuntimeError(f"{dataset}/{scheme}: completed proof belongs to a different prepared input bundle")
            validated = enforce_cora_negative_gate(experiment, dataset, scheme, cell_root, validated, environment)
            print(f"FORMAL_CELL_RESUME_SKIP experiment={experiment} dataset={dataset} scheme={scheme} proof_sha256={validated['proof_sha256']}", flush=True)
            return validated

    # Recover a cell if Verify completed and the process stopped before publishing
    # cell_manifest.json. This reuses the exact proof and verifier artifacts.
    attempts_root = cell_root / "attempts"
    if attempts_root.is_dir():
        for previous_attempt_dir in sorted(attempts_root.glob("attempt_*"), reverse=True):
            previous_state_path = previous_attempt_dir / "attempt_state.json"
            if not previous_state_path.is_file():
                continue
            previous_state = json.loads(previous_state_path.read_text(encoding="utf-8"))
            if previous_state.get("status") != "SUCCESS":
                continue
            manifest = publish_success_manifest(
                experiment,
                dataset,
                scheme,
                cell_root,
                prepared_dataset,
                previous_attempt_dir,
                previous_state_path,
                source_fp,
            )
            if manifest.get("real_input_bundle_sha256") != metadata["bundle"]["sha256"] or manifest.get("real_input_metadata_sha256") != sha256_file(prepared_dataset["directory"] / "metadata.json"):
                raise RuntimeError(f"{dataset}/{scheme}: recovered proof belongs to a different prepared input bundle")
            manifest = enforce_cora_negative_gate(experiment, dataset, scheme, cell_root, manifest, environment)
            print(f"FORMAL_CELL_RECOVERED experiment={experiment} dataset={dataset} scheme={scheme} attempt={previous_attempt_dir.name} proof_sha256={manifest['proof_sha256']}", flush=True)
            return manifest

    attempt = attempt_number(cell_root)
    attempt_name = f"attempt_{attempt:04d}"
    attempt_dir = cell_root / "attempts" / attempt_name
    attempt_dir.mkdir(parents=True, exist_ok=False)
    proof_path = attempt_dir / "proof.bin"
    statement_path = attempt_dir / "statement.json"
    prove_receipt_path = attempt_dir / "prove_receipt.json"
    verify_receipt_path = attempt_dir / "verify_receipt.json"
    seed_path = attempt_dir / "witness_seed.bin"
    formal_log_dir = LOG_ROOT / experiment / dataset / scheme
    formal_log_dir.mkdir(parents=True, exist_ok=True)
    prove_log_path = formal_log_dir / f"{attempt_name}_prove.log"
    verify_log_path = formal_log_dir / f"{attempt_name}_verify.log"
    attempt_state_path = attempt_dir / "attempt_state.json"
    seed_hash = create_seed(seed_path)
    started_at = utc_now()
    attempt_state: dict[str, Any] = {
        "schema": "zkgat.supplementary.formal_attempt.v1",
        "attempt": attempt,
        "experiment": experiment,
        "dataset": dataset,
        "scheme": scheme,
        "status": "PREPARED",
        "started_at_utc": started_at,
        "binary_path": str(binary),
        "binary_sha256": sha256_file(binary),
        "protocol_binary_path": relative_to_supplement(binary),
        "protocol_build_manifest_path": relative_to_supplement(protocol_build["manifest_path"]),
        "protocol_build_manifest_sha256": protocol_build["manifest_sha256"],
        "protocol_selected_build_path": relative_to_supplement(protocol_build["selected_path"]),
        "protocol_selected_build_sha256": protocol_build["selected_sha256"],
        "protocol_source_manifest_path": relative_to_supplement(protocol_build["source_manifest_path"]),
        "protocol_source_manifest_sha256": protocol_build["source_manifest_sha256"],
        "source_fingerprint": source_fp,
        "backend": backend,
        "device": device,
        "seed_path": relative_to_cell(cell_root, seed_path),
        "seed_sha256": seed_hash,
        "real_input_bundle_sha256": prepare_receipt["bundle_sha256"],
        "real_input_metadata_sha256": prepare_receipt["metadata_sha256"],
        "context_snapshot_id": quant_manifest(dataset)[0]["context_provenance"]["snapshot_id"],
        "context_manifest_sha256": quant_manifest(dataset)[0]["context_provenance"]["context_manifest_sha256"],
        "srs_id": metadata["srs_expectation"]["srs_id"],
        "srs_manifest_sha256": None,
        "canonical_score_source_path": relative_to_supplement(prepared_dataset["canonical_score_source_path"]),
        "canonical_score_source_sha256": prepared_dataset["canonical_score_source_sha256"],
        "canonical_score_source_receipt_path": relative_to_supplement(prepared_dataset["canonical_score_source_receipt_path"]),
        "canonical_score_source_receipt_sha256": prepared_dataset["canonical_score_source_receipt_sha256"],
        "canonical_score_source_semantic_sha256": prepared_dataset["canonical_score_source"]["source_score_sha256"],
        "canonical_score_source_log_path": relative_to_supplement(prepared_dataset["canonical_score_source_log_path"]),
        "canonical_score_source_log_sha256": prepared_dataset["canonical_score_source_log_sha256"],
        "srs_preflight_path": relative_to_supplement(prepared_dataset["srs_preflight_path"]),
        "srs_preflight_sha256": prepared_dataset["srs_preflight_sha256"],
        "prove_log_path": relative_to_supplement(prove_log_path),
        "verify_log_path": relative_to_supplement(verify_log_path),
        "attempt_dir": relative_to_cell(cell_root, attempt_dir),
        "output_paths": {
            "proof": relative_to_cell(cell_root, proof_path),
            "statement": relative_to_cell(cell_root, statement_path),
            "prove_receipt": relative_to_cell(cell_root, prove_receipt_path),
            "verify_receipt": relative_to_cell(cell_root, verify_receipt_path),
        },
    }
    write_attempt_state(attempt_state_path, attempt_state)
    config_path = prepared_dataset["directory"] / "prepare_real.cfg"
    # The native catalog uses the canonical per-dataset SRS path from the unchanged secure config.
    config_entries = {}
    for raw_line in config_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            config_entries[key.strip()] = value.strip()
    configured_srs = Path(config_entries["srs_path"])
    if not configured_srs.is_absolute():
        configured_srs = PROJECT_ROOT / configured_srs
    srs_path = configured_srs.resolve(strict=True)
    srs_manifest = srs_path / "srs_manifest.json"
    srs_manifest_hash = sha256_file(srs_manifest)
    if srs_path != Path(prepared_dataset["srs_preflight"]["srs_path"]).resolve(strict=True):
        raise RuntimeError(f"{dataset}/{scheme}: configured SRS differs from the preflighted SRS")
    if srs_manifest_hash != prepared_dataset["srs_preflight"]["srs_manifest_sha256"]:
        raise RuntimeError(f"{dataset}/{scheme}: canonical SRS manifest changed after preflight")
    attempt_state["srs_path"] = str(srs_path)
    attempt_state["srs_manifest_sha256"] = srs_manifest_hash
    attempt_state["status"] = "PROVE_RUNNING"
    attempt_state["prove_started_at_utc"] = utc_now()
    write_attempt_state(attempt_state_path, attempt_state)
    prove_command = [
        str(binary),
        "prove",
        "--experiment",
        experiment,
        "--scheme",
        scheme,
        "--dataset",
        dataset,
        "--real-input",
        str(prepared_dataset["directory"] / "real_input.bin"),
        "--real-input-metadata",
        str(prepared_dataset["directory"] / "metadata.json"),
        "--score-source",
        str(prepared_dataset["canonical_score_source_path"]),
        "--srs",
        str(srs_path),
        "--witness-seed-file",
        str(seed_path),
        "--backend",
        backend,
        "--device",
        str(device),
        "--proof-out",
        str(proof_path),
        "--statement-out",
        str(statement_path),
        "--receipt-out",
        str(prove_receipt_path),
    ]
    attempt_state["prove_command"] = prove_command
    write_attempt_state(attempt_state_path, attempt_state)
    print(f"FORMAL_CELL_START experiment={experiment} dataset={dataset} scheme={scheme} attempt={attempt_name}", flush=True)
    prove_start = time.monotonic()
    prove_exit, _ = stream_command(prove_command, prove_log_path, environment, f"prove:{dataset}:{scheme}")
    attempt_state["prove_exit_code"] = prove_exit
    attempt_state["prove_elapsed_seconds_controller"] = time.monotonic() - prove_start
    attempt_state["prove_completed_at_utc"] = utc_now()
    if prove_exit != 0:
        attempt_state["status"] = "PROVE_FAILED"
        attempt_state["failure_reason"] = f"Prove process exited with {prove_exit}"
        attempt_state["prove_log_sha256"] = sha256_file(prove_log_path)
        attempt_state["completed_at_utc"] = utc_now()
        write_attempt_state(attempt_state_path, attempt_state)
        history = collect_attempt_history(cell_root)
        atomic_json(cell_manifest_path, {"schema": CELL_SCHEMA, **expected, "status": "FAILED", "attempt_history": history, "last_failure_reason": attempt_state["failure_reason"]})
        raise RuntimeError(f"{dataset}/{experiment}/{scheme}: Prove failed ({prove_exit}); see {prove_log_path}")

    if not prove_receipt_path.is_file() or not proof_path.is_file() or not statement_path.is_file():
        attempt_state["status"] = "PROVE_FAILED"
        attempt_state["failure_reason"] = "Prove returned success without all proof artifacts"
        attempt_state["completed_at_utc"] = utc_now()
        write_attempt_state(attempt_state_path, attempt_state)
        atomic_json(cell_manifest_path, {"schema": CELL_SCHEMA, **expected, "status": "FAILED", "attempt_history": collect_attempt_history(cell_root), "last_failure_reason": attempt_state["failure_reason"]})
        raise RuntimeError(f"{dataset}/{experiment}/{scheme}: Prove returned success without all artifacts")
    prove_receipt = json.loads(prove_receipt_path.read_text(encoding="utf-8"))
    attempt_state["prove_receipt_sha256"] = sha256_file(prove_receipt_path)
    attempt_state["proof_sha256"] = sha256_file(proof_path)
    attempt_state["statement_sha256"] = sha256_file(statement_path)
    attempt_state["prove_log_sha256"] = sha256_file(prove_log_path)
    attempt_state["status"] = "PROVE_SUCCEEDED"
    attempt_state["prove_receipt_summary"] = {
        key: prove_receipt.get(key)
        for key in (
            "scheme_id",
            "commitment_time_ms",
            "prove_time_ms",
            "proof_size_bytes",
            "inventory_sha256",
            "security_budget_sha256",
            "commitment_count",
            "opening_group_count",
            "opening_fold_degree_sum",
            "fiat_shamir_challenge_count",
            "nodes",
            "edges",
            "graphs",
            "width",
            "srs_id",
            "srs_manifest_sha256",
            "source_relation_sha256",
            "source_score_sha256",
        )
    }
    write_attempt_state(attempt_state_path, attempt_state)

    verify_command = [
        str(binary),
        "verify",
        "--proof",
        str(proof_path),
        "--statement",
        str(statement_path),
        "--srs",
        str(srs_path),
        "--receipt-out",
        str(verify_receipt_path),
    ]
    attempt_state["status"] = "VERIFY_RUNNING"
    attempt_state["verify_command"] = verify_command
    attempt_state["verify_started_at_utc"] = utc_now()
    write_attempt_state(attempt_state_path, attempt_state)
    verify_start = time.monotonic()
    verify_exit, verify_marker = stream_command(verify_command, verify_log_path, environment, f"verify:{dataset}:{scheme}")
    attempt_state["verify_exit_code"] = verify_exit
    attempt_state["verify_elapsed_seconds_controller"] = time.monotonic() - verify_start
    attempt_state["verify_completed_at_utc"] = utc_now()
    attempt_state["verify_marker"] = "VERIFY_OK" if verify_marker else None
    attempt_state["verify_log_sha256"] = sha256_file(verify_log_path) if verify_log_path.is_file() else None
    if verify_exit != 0 or not verify_marker or not verify_receipt_path.is_file():
        attempt_state["status"] = "VERIFY_FAILED"
        attempt_state["failure_reason"] = f"independent verifier exit={verify_exit}, native VERIFY_OK marker={verify_marker}"
        attempt_state["completed_at_utc"] = utc_now()
        write_attempt_state(attempt_state_path, attempt_state)
        atomic_json(cell_manifest_path, {"schema": CELL_SCHEMA, **expected, "status": "FAILED", "attempt_history": collect_attempt_history(cell_root), "last_failure_reason": attempt_state["failure_reason"]})
        raise RuntimeError(f"{dataset}/{experiment}/{scheme}: independent Verify failed; see {verify_log_path}")

    json.loads(verify_receipt_path.read_text(encoding="utf-8"))
    attempt_state["verify_receipt_sha256"] = sha256_file(verify_receipt_path)
    attempt_state["status"] = "SUCCESS"
    attempt_state["completed_at_utc"] = utc_now()
    attempt_state["failure_reason"] = None
    write_attempt_state(attempt_state_path, attempt_state)
    manifest = publish_success_manifest(
        experiment,
        dataset,
        scheme,
        cell_root,
        prepared_dataset,
        attempt_dir,
        attempt_state_path,
        source_fp,
    )
    manifest = enforce_cora_negative_gate(experiment, dataset, scheme, cell_root, manifest, environment)
    print(f"FORMAL_CELL_SUCCESS experiment={experiment} dataset={dataset} scheme={scheme} graph_count={manifest['graph_count']} proof_size_bytes={manifest['proof_size_bytes']} commit={manifest['commit_time_s']:.6f}s prove={manifest['prove_time_s']:.6f}s verify={manifest['verify_time_s']:.6f}s", flush=True)
    return manifest


def write_status(status: str, phase: str, source_fp: str, current: dict[str, Any] | None = None, error: str | None = None) -> None:
    value = {
        "schema": SCHEMA,
        "status": status,
        "phase": phase,
        "source_fingerprint": source_fp,
        "updated_at_utc": utc_now(),
        "current_cell": current,
        "error": error,
    }
    atomic_json(STATUS_PATH, value)


def ensure_quantization(environment: dict[str, str], source_fp: str) -> None:
    log_path = SUPPLEMENT_ROOT / "logs" / "orchestrator" / "quantization.log"
    command = [sys.executable, "-u", str(QUANT_RUNNER), "--dataset", "all"]
    print("EXPERIMENT1_BEGIN five full datasets", flush=True)
    write_status("RUNNING", "quantization", source_fp)
    exit_code, _ = stream_command(command, log_path, environment, "quantization")
    if exit_code != 0:
        raise RuntimeError(f"experiment 1 runner failed with exit code {exit_code}; see {log_path}")
    for dataset in DATASETS:
        quant_manifest(dataset)
    print("EXPERIMENT1_ALL_FIVE_SUCCESS", flush=True)


def run() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "lookup", "neighborhood", "quantization", "prepare-inputs"), default="all")
    parser.add_argument("--backend", choices=("cuda",), default="cuda")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--proof-binary", type=Path, default=None)
    parser.add_argument("--mechanism-binary", type=Path, default=MECHANISM_BINARY)
    args = parser.parse_args()
    if args.device < 0:
        parser.error("--device must be non-negative")
    mechanism_binary = args.mechanism_binary.expanduser().resolve()
    if not mechanism_binary.is_file() or not os.access(mechanism_binary, os.X_OK):
        parser.error(f"supplementary mechanism executable is unavailable: {mechanism_binary}")
    if mechanism_binary != MECHANISM_BINARY.resolve():
        parser.error("mechanism executable must be the source-matched binary under the supplementary build directory")
    formal_phase = args.phase in {"all", "lookup", "neighborhood", "prepare-inputs"}
    protocol_builds: dict[Path, dict[str, Any]] = {}
    if formal_phase:
        protocol_builds[DEFAULT_PROTOCOL_SELECTION] = load_pinned_protocol_build(args.proof_binary)
        if args.phase in {"all", "neighborhood"}:
            protocol_builds[BATCHED_KZG_FIX_SELECTION] = load_pinned_protocol_build(
                None, BATCHED_KZG_FIX_SELECTION
            )
    protocol_build = protocol_builds.get(DEFAULT_PROTOCOL_SELECTION)
    binary = protocol_build["binary"] if protocol_build is not None else None
    if binary is not None and (not binary.is_file() or not os.access(binary, os.X_OK)):
        parser.error(f"coordinator-selected frozen proof executable is unavailable: {binary}")
    for selected_build in protocol_builds.values():
        if not selected_build["binary"].is_file() or not os.access(selected_build["binary"], os.X_OK):
            parser.error(f"scheme-selected frozen proof executable is unavailable: {selected_build['binary']}")

    RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
    FORMAL_ROOT.mkdir(parents=True, exist_ok=True)
    environment = make_environment()
    source_fp = orchestrator_fingerprint()
    with LOCK_PATH.open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another supplementary run_all controller already holds the serial-execution lock") from error
        try:
            write_status("RUNNING", args.phase, source_fp)
            ensure_quantization(environment, source_fp)
            if args.phase == "quantization":
                write_status("SUCCESS", args.phase, source_fp)
                return 0

            prepared = prepare_inputs(environment, DATASETS, source_fp)
            validate_srs_preflight(prepared)
            if binary is not None:
                prepare_score_sources(prepared, binary, environment)
            if args.phase == "prepare-inputs":
                write_status("SUCCESS", args.phase, source_fp)
                return 0

            phases = ("lookup", "neighborhood") if args.phase == "all" else (args.phase,)
            for experiment in phases:
                for dataset in DATASETS:
                    for scheme in EXPERIMENT_SCHEMES[experiment]:
                        current = {"experiment": experiment, "dataset": dataset, "scheme": scheme}
                        write_status("RUNNING", args.phase, source_fp, current=current)
                        selection_path = protocol_selection_path(experiment, scheme)
                        cell_protocol_build = protocol_builds.get(selection_path)
                        if cell_protocol_build is None:
                            raise RuntimeError("formal phase has no validated frozen protocol build")
                        run_formal_cell(
                            experiment,
                            dataset,
                            scheme,
                            prepared,
                            cell_protocol_build["binary"],
                            cell_protocol_build,
                            args.backend,
                            args.device,
                            environment,
                            source_fp,
                        )
            write_status("SUCCESS", args.phase, source_fp)
            print(f"RUN_ALL_SUCCESS phase={args.phase}", flush=True)
            return 0
        except Exception as error:
            write_status("FAILED", args.phase, source_fp, error=str(error))
            print(f"RUN_ALL_ERROR {error}", file=sys.stderr, flush=True)
            return 1
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    raise SystemExit(run())
