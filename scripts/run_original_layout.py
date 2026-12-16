#!/usr/bin/env python3
"""Preflight or run the original full-network proof on ARM64 CPU."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
# Research note §12.2: N, E including self-loops, feature width, classes, components.
GEOMETRY = {
    "cora": (2708, 13264, 1433, 7, 1),
    "citeseer": (3327, 12431, 3703, 6, 1),
    "pubmed": (19717, 108365, 500, 3, 1),
    "ppi": (56944, 875660, 50, 121, 295),
    "ogbn_arxiv": (169343, 1335586, 128, 40, 1),
}
TIME = Path("/usr/bin/time")


def read_config(path):
    config = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            key, value = map(str.strip, line.split("=", 1))
            if key in config:
                raise ValueError(f"duplicate field {key} in {path}")
            config[key] = value
    return config


def check_graph(dataset, config, inventory=None):
    nodes, expected_edges, features, classes, components = GEOMETRY[dataset]
    cache = ROOT / config["cache_root"] / dataset
    meta = read_config(cache / "meta.cfg")
    if (meta["name"], int(meta["num_nodes"]), int(meta["num_features"]),
        int(meta["num_classes"]), int(meta.get("graph_count", "1"))) != (dataset, nodes, features, classes, components):
        raise ValueError(f"{cache} metadata differs from the registered full graph")
    if meta["input_preprocess_id"] != config["input_preprocess_id"]:
        raise ValueError(f"{cache} preprocessing identity differs from the configuration")
    boundaries = [0, nodes]
    if components != 1:
        boundaries = [int(value) for value in (cache / "node_ptr.txt").read_text(encoding="ascii").split()]
    if (len(boundaries) != components + 1 or boundaries[0] != 0 or boundaries[-1] != nodes
        or any(left >= right for left, right in zip(boundaries, boundaries[1:]))):
        raise ValueError(f"{cache} has invalid component boundaries")
    edges = set()
    raw_edges = raw_loops = 0
    with (cache / "edges.txt").open(encoding="ascii") as stream:
        for row, line in enumerate(stream, 1):
            values = [int(value) for value in line.split()]
            graph, source, target = values if components != 1 else [0, *values]
            if not (0 <= graph < components and boundaries[graph] <= source < boundaries[graph + 1]
                    and boundaries[graph] <= target < boundaries[graph + 1]):
                raise ValueError(f"{cache}/edges.txt:{row} crosses a component or goes outside the graph")
            edges.add((source, target))
            raw_edges += 1
            raw_loops += source == target
    existing_loops = sum(source == target for source, target in edges)
    actual_edges = len(edges) + nodes - existing_loops
    if actual_edges != expected_edges:
        reason = (" The original registered PPI edge inventory and matching checkpoint provenance are missing."
                  if dataset == "ppi" else "")
        raise ValueError(f"{cache}: {raw_edges} input rows, {raw_loops} existing self-loop rows, "
                         f"{actual_edges} edges after native normalization, {expected_edges} registered (§12.2).{reason}")
    if inventory is not None:
        degrees = [1] * nodes
        for source, target in edges:
            if source != target:
                degrees[target] += 1
        inventory.update(nodes=nodes, edges=actual_edges, input_width=features, classes=classes, graphs=components,
                         input_rows=raw_edges, input_self_loops=raw_loops, mean_in_degree=actual_edges / nodes,
                         max_in_degree=max(degrees), cache=str(cache), input_preprocess_id=meta["input_preprocess_id"])
    inputs = (("features.npy", "labels_multi.npy", "node_ptr.txt") if dataset == "ppi" else
              ("features.npy", "labels.txt") if dataset == "ogbn_arxiv" else ("features.txt", "labels.txt"))
    return [cache / member for member in inputs]


def preflight(dataset, config_path, binary, graph_inventory=None):
    config = read_config(config_path)
    if config["dataset"] != dataset:
        raise ValueError(f"{config_path} does not identify {dataset}")
    blockers = []
    if platform.machine() != "aarch64" or platform.system() != "Linux":
        blockers.append("the original-layout runner requires ARM64 Linux")
    if not (binary.is_file() and os.access(binary, os.X_OK)):
        blockers.append(f"missing executable: {binary}")
    if not (TIME.is_file() and os.access(TIME, os.X_OK)):
        blockers.append(f"missing GNU time: {TIME}")
    for key, expected in (("self_loop_rule", "per_node"), ("deduplicate_edges", "true"),
                          ("symmetrize_edges", "false")):
        if config.get(key, expected) != expected:
            blockers.append(f"{config_path}: {key} must be {expected} for the registered graph preflight")
    checkpoint = ROOT / config["checkpoint_bundle"]
    srs = ROOT / config["srs_path"]
    registry = ROOT / config.get("verifier_registry_path", f"artifacts/verifier_registry/{dataset}/verifier_registry.txt")
    files = [checkpoint / name for name in ("manifest.json", "tensors.npz", "tensors.txt")]
    files.extend((srs / "srs_manifest.json", registry))
    try:
        files.extend(check_graph(dataset, config, graph_inventory))
    except (OSError, KeyError, ValueError) as error:
        blockers.append(f"graph preflight: {error}")
    blockers.extend(f"missing file: {path}" for path in files if not path.is_file())
    digest = config.get("verifier_registry_digest", "")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        blockers.append("a trusted verifier_registry_digest is required in the config")
    return config, blockers


def check_proof(run, dataset, digest):
    proof = run / "proof.bin"
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    report = json.loads((run / "verifier_report.json").read_text(encoding="utf-8"))
    with proof.open("rb") as stream:
        proof_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    nodes, edges, _, classes, components = GEOMETRY[dataset]
    required = {"compute_backend_name": "cpu", "status": "VERIFY_OK", "dataset": dataset,
                "verifier_accepted": "true", "reference_consistency_passed": "true",
                "security_budget_passed": "true", "node_count": str(nodes), "edge_count": str(edges),
                "G_batch": str(components), "gpu_kernel_invocation_count": "0", "proof_hash": proof_hash,
                "proof_size_bytes": str(proof.stat().st_size)}
    for key, value in required.items():
        if manifest.get(key) != value:
            raise ValueError(f"proof manifest {key} differs from the accepted original run requirements")
    for key, value in {"verify_result": "true", "reference_consistency_passed": "true",
                       "trusted_registry_digest": digest, "proof_bin_sha256": proof_hash,
                       "parsed_output_count": str(nodes * classes), "security_budget_passed": "true"}.items():
        if report.get(key) != value:
            raise ValueError(f"verifier report {key} differs from the authenticated original run")
    return proof.stat().st_size, manifest["timing_schema"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=GEOMETRY, default="cora")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/research1-cpu/gatzk_run")
    parser.add_argument("--run", action="store_true", help="generate and verify proofs after preflight")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--timeout-seconds", type=int, default=0)
    args = parser.parse_args()
    if args.repetitions <= 0 or args.timeout_seconds < 0:
        parser.error("repetitions must be positive and timeout must be nonnegative")

    os.umask(0o077)
    config_path = (args.config or ROOT / f"configs/{args.dataset}_secure.cfg").resolve()
    binary = args.binary.resolve()
    results_root = ROOT / "results"
    if results_root.resolve() != results_root:
        parser.error(f"expected a regular project result directory: {results_root}")
    session = results_root / "original_layout" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + f"-{os.getpid()}")
    if session.resolve() != session:
        parser.error(f"expected a regular project session directory: {session}")
    session.mkdir(parents=True)
    receipt = {"dataset": args.dataset, "layout": "original", "backend": "cpu", "config": str(config_path),
               "binary": str(binary), "cpu_affinity": sorted(os.sched_getaffinity(0)), "system": platform.uname()._asdict(),
               "requested_repetitions": args.repetitions, "scope": "full_network", "cells": [], "verified_proofs": 0}

    def save():
        temporary = session / "status.json.partial"
        temporary.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        temporary.replace(session / "status.json")

    print(f"status={session / 'status.json'}", flush=True)
    try:
        config, receipt["blockers"] = preflight(args.dataset, config_path, binary)
    except (OSError, ValueError, KeyError) as error:
        receipt["blockers"] = [f"config preflight: {error}"]
    receipt["status"] = "blocked" if receipt["blockers"] else "preflight_passed"
    save()
    for blocker in receipt["blockers"]:
        print(blocker, file=sys.stderr)
    if receipt["blockers"] or not args.run:
        return 1 if receipt["blockers"] else 0

    run_config = session / "run.cfg"
    config.update(export_dir=str(session), auto_prepare_dataset="false")
    run_config.write_text("".join(f"{key} = {value}\n" for key, value in config.items()), encoding="utf-8")
    for repetition in range(1, args.repetitions + 1):
        tag = f"rep-{repetition}"
        run = session / tag / "single"
        log = session / f"{tag}.log"
        resources = session / f"{tag}.resource.txt"
        command = [str(binary), "--config", str(run_config), "--compute-backend", "cpu", "--export-tag", tag]
        if args.timeout_seconds:
            command = ["/usr/bin/timeout", "--kill-after=30s", str(args.timeout_seconds), *command]
        command = [str(TIME), "-v", "-o", str(resources), "--", *command]
        cell = {"repetition": repetition, "command": command, "artifacts": str(run), "log": str(log),
                "resources": str(resources), "status": "running"}
        receipt["status"] = "running"
        receipt["cells"].append(cell)
        save()
        try:
            with log.open("w", encoding="utf-8") as stream:
                result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                        env={**os.environ, "LC_ALL": "C"}, check=False)
            cell["exit_code"] = result.returncode
            if result.returncode != 0:
                raise ValueError(f"native execution exited {result.returncode}")
            prefix = f"dataset={args.dataset} config={run_config} backend=cpu status=VERIFY_OK "
            with log.open(encoding="utf-8") as stream:
                if not any(line.startswith(prefix) for line in stream):
                    raise ValueError("missing original CPU VERIFY_OK receipt")
            cell["proof_size_bytes"], cell["native_timing_schema"] = check_proof(run, args.dataset, config["verifier_registry_digest"])
            cell["status"] = "verified_original"
            receipt["verified_proofs"] += 1
        except (OSError, KeyError, ValueError) as error:
            cell["status"] = "timeout" if cell.get("exit_code") == 124 else "failed"
            cell["failure_reason"] = str(error)
        save()
    receipt["status"] = "finished" if receipt["verified_proofs"] == args.repetitions else "failed"
    save()
    return 0 if receipt["status"] == "finished" else 1


if __name__ == "__main__":
    sys.exit(main())
