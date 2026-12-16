#!/usr/bin/env python3
"""Plan, run, and summarize the CPU experiment matrix in section 12."""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import signal
import statistics
import subprocess
import sys
from time import monotonic, sleep

from run_original_layout import GEOMETRY, ROOT, check_graph, check_proof, preflight, read_config

ORIGINAL_BINDING = "zk_subproof_for_crpc"
INTEGER_BINDING = "compact_crpc_integer_numerator"
MECHANISM_SWITCHES = {"A0": (False, False), "A1": (True, False), "A2": (False, True), "A3": (True, True)}
STRUCTURE_PROFILES = {
    "cora-depth-2": (2, 8, 8), "cora-depth-4": (4, 8, 8),
    "cora-heads-4": (3, 4, 16), "cora-heads-16": (3, 16, 4),
    "cora-width-4": (3, 8, 4), "cora-width-16": (3, 8, 16),
}


@dataclass(frozen=True)
class Cell:
    name: str
    dataset: str
    family: str
    scope: str
    configuration: str
    threads: int
    workload: str = "L3/K8/d8/Kout2"
    reused_by: tuple[str, ...] = ()


def matrix(max_threads, pubmed_comparator):
    for dataset in GEOMETRY:
        uses = ("real_graph_scaling", "fidelity", "cost")
        if dataset == "cora":
            uses += ("full_factorial", "structure_scaling", "thread_scaling", "original_layout")
        elif dataset == "pubmed":
            uses += ("ablation_replication",)
        yield Cell(f"{dataset}-A3", dataset, "main", "full_network", "A3", max_threads, reused_by=uses)
    for configuration in ("A0", "A1", "A2", "original"):
        yield Cell(f"cora-{configuration}", "cora", "full_ablation", "full_network", configuration, max_threads)
    yield Cell("pubmed-strongest", "pubmed", "full_ablation", "full_network", pubmed_comparator, max_threads)
    for name, (layers, heads, width) in STRUCTURE_PROFILES.items():
        yield Cell(name, "cora", "structure_scaling", "full_network", "A3", max_threads, f"L{layers}/K{heads}/d{width}/Kout2")
    for threads in (1, 4, 8):
        if threads < max_threads:
            yield Cell(f"cora-threads-{threads}", "cora", "thread_scaling", "full_network", "A3", threads)
    for width in range(1, 9):
        for configuration in ("A2", "A3"):
            yield Cell(f"cora-head-d{width}-{configuration}", "cora", "module", "head_operator", configuration, max_threads,
                       f"layer0/head0/width{width}", ("neighborhood_scaling",) if width == 8 else ())
    for dataset in GEOMETRY:
        for configuration in (("A1",) if dataset == "cora" else ("A1", "A2", "A3")):
            yield Cell(f"{dataset}-head-d8-{configuration}", dataset, "module", "head_operator", configuration, max_threads, "layer0/head0/width8")
    for configuration in ("coordinate_logup", "tuple_logup", "original_compact"):
        yield Cell(f"cora-head-d8-{configuration}", "cora", "module", "head_operator", configuration, max_threads, "layer0/head0/width8")


def config_for(cell, configs):
    if cell.family == "module":
        return base_config(cell.dataset, configs)
    if cell.configuration == "original":
        path = configs / f"{cell.name}.cfg"
        return path if path.exists() else base_config(cell.dataset, configs)
    if cell.family == "structure_scaling":
        return configs / f"{cell.name}.cfg"
    return configs / f"{cell.dataset}-{cell.configuration}.cfg"


def base_config(dataset, configs):
    filename = f"{dataset}_secure.cfg"
    path = configs / filename
    return path if path.is_file() else ROOT / "configs" / filename


def profile_fields(cell):
    layers, heads, width, output_heads = map(int, re.fullmatch(r"L(\d+)/K(\d+)/d(\d+)/Kout(\d+)", cell.workload).groups())
    _, _, input_width, classes, _ = GEOMETRY[cell.dataset]
    fields = {
        "L": str(layers), "K_out": str(output_heads), "num_classes": str(classes),
        "hidden_profile": "[" + ",".join([f"{heads}x{width}"] * (layers - 1)) + "]",
        "d_in_profile": "[" + ",".join(map(str, [input_width] + [heads * width] * (layers - 2))) + "]",
        "binding_mode": ORIGINAL_BINDING if cell.configuration == "original" else INTEGER_BINDING,
    }
    if cell.configuration in MECHANISM_SWITCHES:
        ff, sn = MECHANISM_SWITCHES[cell.configuration]
        fields.update(feature_folding=str(ff).lower(), shared_neighborhood=str(sn).lower())
    return fields


def preflight_cell(cell, args):
    if cell.configuration == "pending_cora_pilot":
        return {}, ["freeze the PubMed control from a paired Cora pilot"]
    config_path = config_for(cell, args.configs)
    base_path = base_config(cell.dataset, args.configs)
    if cell.family == "module" or not config_path.exists():
        if base_path not in args.graph_checks:
            try:
                check_graph(cell.dataset, read_config(base_path), args.graph_inventory.setdefault(cell.dataset, {}))
                args.graph_checks[base_path] = []
            except (KeyError, OSError, ValueError) as error:
                args.graph_checks[base_path] = [f"graph preflight: {error}"]
        errors = list(args.graph_checks[base_path])
        if cell.family == "module":
            errors.append(f"{cell.configuration}: the formal native module route and independently authorized operands are required")
        else:
            errors.append(f"missing experiment configuration: {config_path}")
        return {}, errors

    if config_path not in args.full_checks:
        try:
            binary = args.build / "gatzk_run"
            config, errors = preflight(cell.dataset, config_path, binary, args.graph_inventory.setdefault(cell.dataset, {}))
            if binary.is_file() and os.access(binary, os.X_OK):
                result = subprocess.run([binary, "--config", config_path.resolve(), "--check-config"],
                                        cwd=ROOT, capture_output=True, text=True, timeout=10)
                if result.returncode:
                    errors.append(f"native configuration refused: {result.stderr.strip()}")
        except subprocess.TimeoutExpired:
            errors.append("native configuration validation timed out")
        except (KeyError, OSError, ValueError) as error:
            config, errors = {}, [str(error)]
        args.full_checks[config_path] = config, errors
    config, errors = args.full_checks[config_path]
    if not config:
        return config, errors

    errors = list(errors)
    for key, value in profile_fields(cell).items():
        if config.get(key, "").replace(" ", "") != value:
            errors.append(f"{config_path}: {cell.configuration} {cell.workload} requires {key}={value}")
    return config, errors


def write_json(path, data):
    part = path.with_suffix(".partial")
    part.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    part.replace(path)


def process_group_usage(group, page_bytes):
    # RSS sums resident pages of all processes in the experiment's process group.
    resident = threads = 0
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text(encoding="ascii", errors="replace").rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError):
            continue
        if int(fields[2]) == group:
            resident += int(fields[21]) * page_bytes
            threads += int(fields[17])
    return resident, threads


def execute(command, log, cpus, timeout, memory_limit):
    threads = len(cpus)
    environment = {
        **os.environ, "LC_ALL": "C", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": str(threads),
        "OMP_THREAD_LIMIT": str(threads), "OMP_MAX_ACTIVE_LEVELS": "1", "OPENBLAS_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads), "RAYON_NUM_THREADS": str(threads),
    }
    command = ["/usr/bin/taskset", "-c", ",".join(map(str, cpus)), *command]
    started = monotonic()
    peak_rss = peak_threads = samples = 0
    stop_reason = None
    page_bytes = os.sysconf("SC_PAGE_SIZE")
    with log.open("x", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            while process.poll() is None:
                rss, workers = process_group_usage(process.pid, page_bytes)
                peak_rss = max(peak_rss, rss)
                peak_threads = max(peak_threads, workers)
                samples += 1
                if rss > memory_limit:
                    stop_reason = "memory_limit"
                    break
                if monotonic() - started >= timeout:
                    stop_reason = "timeout"
                    break
                sleep(0.1)
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    return {"exit_code": process.returncode, "runner_wall_ms": (monotonic() - started) * 1000,
            "peak_sampled_process_group_rss_bytes": peak_rss if samples else None, "peak_sampled_threads": peak_threads if samples else None,
            "sample_count": samples, "nominal_sampling_interval_ms": 100, "rss_definition": "sum of process RSS; shared pages can be counted by each process",
            "command": command, "cpus": list(cpus), "stop_reason": stop_reason}


def run_full_network(cell, config, path, args):
    config = {**config, "export_dir": str(path), "auto_prepare_dataset": "false"}
    run_config = path / "run.cfg"
    run_config.write_text("".join(f"{key} = {value}\n" for key, value in config.items()), encoding="utf-8")
    log = path / "proof.log"
    result = execute([str(args.build / "gatzk_run"), "--config", str(run_config), "--compute-backend", "cpu",
                      "--export-tag", "native"],
                     log, args.cpus[:cell.threads], args.timeout_seconds, args.memory_limit_bytes)
    write_json(path / "resources.json", result)
    if result["exit_code"]:
        return {"status": result["stop_reason"] or "failed", "log": str(log), "resource_path": str(path / "resources.json"),
                "reason": f"native process exit {result['exit_code']}"}
    run = path / "native" / "single"
    try:
        size, timing_schema = check_proof(run, cell.dataset, config["verifier_registry_digest"])
        native = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
        if native.get("binding_mode") != config["binding_mode"]:
            raise ValueError("native proof binding mode differs from the scheduled configuration")
        if native.get("model_arch") != config["model_arch_id"] or not re.fullmatch(r"registry_sha256=[a-f0-9]{64}", native.get("model_params", "")):
            raise ValueError("native proof model differs from the scheduled configuration")
        if cell.configuration in MECHANISM_SWITCHES:
            for key in ("feature_folding", "shared_neighborhood"):
                if native.get(key) != config[key]:
                    raise ValueError(f"native proof {key} differs from the scheduled configuration")
        measures = {"proof_size_bytes": size}
        for key in ("request_generation_time_ms", "prover_time_ms", "verification_time_ms", "public_logits_bytes",
                    "proof_core_bytes", "full_transmission_bytes", "srs_storage_bytes", "registry_storage_bytes",
                    "public_precompute_storage_bytes", "plain_reference_time_ms"):
            value = native.get(key)
            if value not in ("", None):
                number = float(value) if key.endswith("_ms") else int(value)
                if number < 0 or not math.isfinite(number):
                    raise ValueError(f"invalid native metric {key}")
                measures[key] = number
        if not {"public_logits_bytes", "proof_core_bytes", "full_transmission_bytes"} <= measures.keys():
            raise ValueError("native receipt lacks the required communication size fields")
        if measures["proof_core_bytes"] + measures["public_logits_bytes"] != measures["full_transmission_bytes"]:
            raise ValueError("native communication size inventory does not reconcile")
        if "verification_time_ms" not in measures or not any(key in measures for key in ("prover_time_ms", "request_generation_time_ms")):
            raise ValueError("native receipt lacks complete verification and generation timing")
        srs = ROOT / config["srs_path"]
        registry = ROOT / config["verifier_registry_path"] if config.get("verifier_registry_path") else (
            ROOT / "artifacts/verifier_registry" / cell.dataset / "verifier_registry.txt")
        measures["srs_storage_bytes"] = sum(file.stat().st_size for file in srs.iterdir() if file.is_file() and file.name != "setup_time.json")
        measures["registry_storage_bytes"] = registry.stat().st_size
        for path_to_cost, keys in ((srs / "setup_time.json", ("setup_ms", "validation_ms")),
                                   (registry.parent / "registration_time.json", ("registration_ms",))):
            if path_to_cost.is_file():
                costs = json.loads(path_to_cost.read_text(encoding="utf-8"))
                for key in keys:
                    value = float(costs[key])
                    if not math.isfinite(value) or value < 0:
                        raise ValueError(f"invalid preparation metric {key}")
                    measures[key] = value
    except (OSError, TypeError, KeyError, ValueError) as error:
        return {"status": "failed", "log": str(log), "reason": str(error)}
    return {"status": "verified", "log": str(log), "artifact": str(run), "timing_schema": timing_schema,
            "setup_identity": config["verifier_registry_digest"], "metrics": measures,
            "config_path": str(run_config), "topology_digest": native["topology_digest"],
            "public_input_digest": native["public_input_digest"], "integer_logits_digest": native["proof_public_output_hash"],
            "model_param_id": config["model_param_id"], "quantization_digest": native["quant_config_hash"],
            "static_tables_digest": native["static_table_hash"], "srs_manifest_hash": native["srs_manifest_hash"],
            "protocol_schema_id": native["protocol_schema_id"], "security_budget": native["security_budget_exact"],
            "security_ledger_digest": native["security_budget_ledger_digest"], "domain_config": native["domain_cfg"],
            "effective_shape": native["dim_cfg"], "native_manifest": str(run / "run_manifest.json"),
            "phase_cost_ms": {key: float(native[key]) for key in ("quotient_build_ms", "lookup_trace_ms",
                                                                   "dynamic_msm_ms", "proof_serialization_ms") if key in native},
            "resource_path": str(path / "resources.json"), "timing_eligible": "verification_time_ms" in measures,
            "peak_sampled_process_group_rss_bytes": result["peak_sampled_process_group_rss_bytes"]}


def run_plan(cells, checks, args):
    results = ROOT / "results" / "research1"
    session = results / args.session
    if session.resolve() != session:
        raise ValueError(f"invalid experiment result directory {session}")
    session.mkdir(parents=True, exist_ok=False)
    ledger = {"session": args.session, "host": platform.uname()._asdict(), "started_at": datetime.now(timezone.utc).isoformat(),
              "cpu_affinity": args.cpus, "memory_limit_bytes": args.memory_limit_bytes, "timeout_seconds": args.timeout_seconds,
              "block_order_seed": args.seed, "plan_repetitions": args.repetitions, "cells": [],
              "experiment_section": 12, "graph_inventory": args.graph_inventory, "pubmed_selection": args.pubmed_selection,
              "pilot": args.pilot}
    by_name = {}
    for cell in cells:
        blockers = checks[cell.name][1]
        entry = {**asdict(cell), "config_path": str(config_for(cell, args.configs)), "planned_repetitions": args.repetitions, "verified_proofs": 0,
                 "blockers": blockers, "status": "blocked" if blockers else "planned", "measurements": []}
        ledger["cells"].append(entry)
        by_name[cell.name] = entry
    ledger_path = session / "ledger.json"
    write_json(ledger_path, ledger)
    print(ledger_path, flush=True)
    eligible = [cell for cell in cells if not by_name[cell.name]["blockers"]]
    if len(eligible) != len(cells):
        for entry in ledger["cells"]:
            for reason in entry["blockers"]:
                print(f"{entry['name']}: {reason}", file=sys.stderr)
        return 1
    randomizer = random.Random(args.seed)
    for block in range(1, args.repetitions + 1):
        randomizer.shuffle(eligible)
        for cell in eligible:
            path = session / cell.name / f"block-{block}"
            path.mkdir(parents=True)
            entry = by_name[cell.name]
            measurement = {"block": block, "status": "running"}
            entry["measurements"].append(measurement)
            entry["status"] = "running"
            write_json(ledger_path, ledger)
            try:
                outcome = run_full_network(cell, checks[cell.name][0], path, args)
            except (OSError, ValueError) as error:
                outcome = {"status": "failed", "reason": str(error)}
            measurement.update(outcome)
            entry["verified_proofs"] += int(measurement["status"] == "verified")
            entry["status"] = "verified" if entry["verified_proofs"] == args.repetitions else "incomplete"
            write_json(ledger_path, ledger)
    if not args.pilot and any(cell.family == "main" for cell in cells):
        fidelity_models = [cell.dataset for cell in cells if cell.family == "main"]
        ledger["fidelity"] = fidelity(ledger_path, fidelity_models, args.build / "gatzk_run")
    ledger["finished_at"] = datetime.now(timezone.utc).isoformat()
    write_json(ledger_path, ledger)
    summary_path = session / "summary.json"
    write_json(summary_path, summarize(ledger_path))
    return int(not all(entry["status"] == "verified" for entry in ledger["cells"]) or
               any(row["status"] != "verified" for row in ledger.get("fidelity", [])))


def describe(values):
    results = {"n": len(values), "median": statistics.median(values), "min": min(values), "max": max(values)}
    if len(values) >= 2:
        lower, _, upper = statistics.quantiles(values, n=4, method="inclusive")
        results.update(q1=lower, q3=upper, iqr=upper-lower)
    return results


def paired(cells, metric):
    """Return blocks having matching timing boundaries and all required measurements."""
    rows = [{row["block"]: row for row in cell["measurements"] if row["status"] == "verified" and
             row["metrics"].get(metric, 0) > 0} for cell in cells]
    for block in sorted(set.intersection(*(set(row) for row in rows))):
        matched = [row[block] for row in rows]
        identity = ("topology_digest", "public_input_digest", "integer_logits_digest", "model_param_id",
                    "quantization_digest", "static_tables_digest")
        if any(len({row.get(name) for row in matched}) != 1 for name in identity):
            continue
        if metric == "verification_time_ms" or len({row["timing_schema"] for row in matched}) == 1:
            yield block, [row["metrics"][metric] for row in matched]


def common_metric(cells):
    for name in ("prover_time_ms", "request_generation_time_ms"):
        blocks = list(paired(cells, name))
        if blocks:
            return name, blocks
    return None, []


def select_pubmed_control(ledger):
    if ledger.get("experiment_section") != 12 or not ledger.get("pilot"):
        raise ValueError("PubMed control selection requires a Chapter 12 Cora pilot ledger")
    index = {cell["name"]: cell for cell in ledger["cells"]}
    names = ("A0", "A1", "A2", "A3")
    cells = [index["cora-" + name] for name in names]
    metric, blocks = common_metric(cells)
    if not blocks or len(blocks) != ledger["plan_repetitions"]:
        raise ValueError("every scheduled Cora pilot block must contain all four verified equivalent layouts and a common timing boundary")
    medians = {name: statistics.median(times[i] for _, times in blocks) for i, name in enumerate(names)}
    selected = min(names[:3], key=medians.__getitem__)
    return {"selection": selected, "source_session": ledger["session"], "metric": metric,
            "paired_blocks": [block for block, _ in blocks], "median_ms": medians}


def summarize(path):
    ledger = json.loads(path.read_text(encoding="utf-8"))
    for cell in ledger["cells"]:
        values = defaultdict(list)
        for measurement in cell["measurements"]:
            if measurement["status"] != "verified":
                continue
            for key, value in measurement["metrics"].items():
                values[key].append(value)
            metrics = measurement["metrics"]
            if metrics.get("plain_reference_time_ms", 0) > 0 and metrics.get("request_generation_time_ms", 0) > 0:
                values["request_over_integer_forward"].append(metrics["request_generation_time_ms"] / metrics["plain_reference_time_ms"])
            shape = ledger.get("graph_inventory", {}).get(cell["dataset"], {})
            if metrics.get("request_generation_time_ms", 0) > 0 and shape:
                values["request_ms_per_node"].append(metrics["request_generation_time_ms"] / shape["nodes"])
                values["request_ms_per_edge"].append(metrics["request_generation_time_ms"] / shape["edges"])
            if measurement.get("peak_sampled_process_group_rss_bytes") is not None:
                values["peak_sampled_process_group_rss_bytes"].append(measurement["peak_sampled_process_group_rss_bytes"])
        cell["descriptive_statistics"] = {key: describe(items) for key, items in values.items()}
    index = {cell["name"]: cell for cell in ledger["cells"]}
    summary = {"complete_factorial": {}, "paired_comparisons": {}, "thread_scaling": {}}
    factorial = [index.get("cora-" + name) for name in ("A0", "A1", "A2", "A3")]
    if all(factorial):
        metric, blocks = common_metric(factorial)
        effects = defaultdict(list)
        for _, times in blocks:
            t00, t10, t01, t11 = map(math.log, times)
            effects["FF"].append((t00 - t10 + t01 - t11) / 2)
            effects["SN"].append((t00 - t01 + t10 - t11) / 2)
            effects["interaction"].append(t11 - t10 - t01 + t00)
        if effects:
            summary["complete_factorial"] = {"metric": metric, "blocks": [block for block, _ in blocks],
                                             "paired_log_effects": {key: describe(items) for key, items in effects.items()}}
    comparisons = []
    for name, cell in index.items():
        dataset = cell["dataset"]
        if cell["family"] == "full_ablation":
            comparisons.append((name, f"{dataset}-A3"))
        if cell["family"] == "module" and cell["configuration"] != "A3":
            prefix = f"{dataset}-head-d{cell['workload'].rsplit('width', 1)[1]}"
            comparisons.append((name, f"{prefix}-A3"))
    for left, right in comparisons:
        if left not in index or right not in index:
            continue
        cells = [index[left], index[right]]
        metric, blocks = common_metric(cells)
        verification = list(paired(cells, "verification_time_ms"))
        size = list(paired(cells, "proof_size_bytes"))
        result = {}
        for key, matched in ((metric, blocks), ("verification_time_ms", verification), ("proof_size_bytes", size)):
            if matched:
                ratios = [right_value / left_value if key == "proof_size_bytes" else left_value / right_value
                          for _, (left_value, right_value) in matched]
                result[key] = {"blocks": [block for block, _ in matched], **describe(ratios)}
        if result:
            summary["paired_comparisons"][f"{left}_vs_{right}"] = result
    if "cora-threads-1" in index:
        for cell in (item for item in ledger["cells"] if item["name"] == "cora-A3" or item["family"] == "thread_scaling"):
            if cell["threads"] == 1:
                continue
            metric, blocks = common_metric([index["cora-threads-1"], cell])
            if blocks:
                ratios = [single / parallel for _, (single, parallel) in blocks]
                summary["thread_scaling"][str(cell["threads"])] = {"metric": metric, "speedup": describe(ratios),
                                                                 "efficiency": describe([value / cell["threads"] for value in ratios])}
    ledger["comparison_statistics"] = summary
    ledger["experiment_counts"] = {scope: {
        "configurations": len(cells),
        "planned_proofs": sum(cell["planned_repetitions"] for cell in cells),
        "verified_proofs": sum(cell["verified_proofs"] for cell in cells),
    } for scope in ("full_network", "head_operator") if (cells := [cell for cell in ledger["cells"] if cell["scope"] == scope])}
    return ledger


def fidelity(ledger_path, datasets, binary):
    from research1_fidelity import evaluate

    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    session = ROOT / "results/research1" / ledger["session"]
    if session.resolve() != session or ledger_path.resolve() != session / "ledger.json":
        raise ValueError("fidelity requires an original research-one session ledger under results/research1")
    rows = []
    for dataset in datasets:
        cell = next((cell for cell in ledger["cells"] if cell["name"] == f"{dataset}-A3"), None)
        verified = next((row for row in cell["measurements"] if row["status"] == "verified"), None) if cell else None
        if not verified:
            rows.append({"dataset": dataset, "status": "blocked", "reason": "a verified full-network main result is required for E4"})
            continue
        config_path = Path(verified["config_path"])
        try:
            config, blockers = preflight(dataset, config_path, binary)
            if blockers:
                raise ValueError("; ".join(blockers))
            proof = Path(verified["artifact"]) / "proof.bin"
            check_proof(proof.parent, dataset, verified["setup_identity"])
            path = session / "fidelity" / dataset
            if path.resolve() != path:
                raise ValueError(f"invalid fidelity output directory {path}")
            prior = path / "fidelity.json"
            if prior.is_file():
                metrics = json.loads(prior.read_text(encoding="utf-8"))
                if metrics.get("source_proof") == str(proof) and metrics.get("block") == verified["block"]:
                    rows.append(metrics)
                    continue
                raise ValueError("existing fidelity result references a different accepted proof")
            path.mkdir(parents=True, exist_ok=False)
            reference_path, proof_path = path / "reference.i64le", path / "proved.i64le"
            cpus = ledger["cpu_affinity"][:cell["threads"]]
            commands = ([str(binary), "--config", str(config_path), "--check-integer-forward", "--logits-output", str(reference_path)],
                        [str(binary), "verify", "--proof", str(proof), "--registry", str(ROOT / config.get(
                            "verifier_registry_path", f"artifacts/verifier_registry/{dataset}/verifier_registry.txt")),
                         "--registry-digest", verified["setup_identity"], "--logits-output", str(proof_path)])
            for command, stage in zip(commands, ("reference", "verify")):
                resources = execute(command, path / f"{stage}.log", cpus, ledger["timeout_seconds"], ledger["memory_limit_bytes"])
                write_json(path / f"{stage}_resources.json", resources)
                if resources["exit_code"]:
                    raise ValueError(f"{stage} did not complete successfully; see {path / (stage + '.log')}")
            old_affinity = os.sched_getaffinity(0)
            try:
                os.sched_setaffinity(0, cpus)
                metrics = evaluate(dataset, config, reference_path, proof_path)
            finally:
                os.sched_setaffinity(0, old_affinity)
            result = {"status": "verified", **metrics, "source_proof": str(proof), "block": verified["block"]}
            write_json(path / "fidelity.json", result)
            rows.append(result)
        except (OSError, KeyError, ValueError) as error:
            rows.append({"dataset": dataset, "status": "failed", "reason": str(error)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "preflight", "run", "summarize", "select-pubmed-control", "fidelity"))
    parser.add_argument("--build", type=Path, default=ROOT / "build/research1-cpu")
    parser.add_argument("--configs", type=Path, default=ROOT / "artifacts/research1_configs")
    parser.add_argument("--session")
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--pilot-ledger", type=Path)
    parser.add_argument("--pilot", action="store_true", help="schedule the four paired Cora equivalent layouts")
    parser.add_argument("--dataset", choices=GEOMETRY, action="append", help="select datasets for fidelity")
    parser.add_argument("--cell", action="append", default=[])
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--cpus", help="ordered comma-separated CPU IDs; smaller thread counts use their prefix")
    parser.add_argument("--timeout-seconds", type=float)
    parser.add_argument("--memory-limit-gib", type=float)
    parser.add_argument("--seed", type=int, default=11, help="randomized block order only")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.action in ("summarize", "select-pubmed-control", "fidelity"):
            if args.ledger is None:
                parser.error(f"{args.action} requires --ledger")
            if args.action == "summarize":
                result = summarize(args.ledger)
            elif args.action == "select-pubmed-control":
                result = select_pubmed_control(json.loads(args.ledger.read_text(encoding="utf-8")))
            else:
                result = fidelity(args.ledger, args.dataset or GEOMETRY, args.build.resolve() / "gatzk_run")
            print(json.dumps(result, indent=2, allow_nan=False))
            return int(args.action == "fidelity" and any(row["status"] != "verified" for row in result))
        available = os.sched_getaffinity(0)
        args.cpus = tuple(map(int, args.cpus.split(","))) if args.cpus else tuple(sorted(available))
        if not args.cpus or len(set(args.cpus)) != len(args.cpus) or not set(args.cpus) <= available:
            raise ValueError("CPU list must select distinct cores available to this process")
        args.build = args.build.resolve()
        if args.action == "run":
            if not args.session or not args.session.replace("-", "").replace("_", "").isalnum():
                raise ValueError(f"{args.action} requires a session name made of letters, digits, hyphens or underscores")
            for value in (args.timeout_seconds, args.memory_limit_gib):
                if value is None or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{args.action} requires positive --timeout-seconds and --memory-limit-gib")
            args.memory_limit_bytes = int(args.memory_limit_gib * 2**30)
        if args.pilot and (args.cell or args.pilot_ledger):
            raise ValueError("--pilot selects the full Cora A0–A3 cohort and takes no --cell or --pilot-ledger")
        args.pubmed_selection = None
        if args.pilot_ledger:
            pilot = json.loads(args.pilot_ledger.read_text(encoding="utf-8"))
            if tuple(pilot.get("cpu_affinity", ())) != args.cpus:
                raise ValueError("the Cora pilot and the measured configurations must use the same CPU affinity")
            args.pubmed_selection = select_pubmed_control(pilot)
        comparator = args.pubmed_selection["selection"] if args.pubmed_selection else "pending_cora_pilot"
        selected = [f"cora-A{idx}" for idx in range(4)] if args.pilot else args.cell
        cells = [cell for cell in matrix(len(args.cpus), comparator) if not selected or cell.name in selected]
        if set(args.cell) - {cell.name for cell in cells}:
            raise ValueError("one or more selected cells are outside the planned matrix")
        if args.repetitions < 1:
            raise ValueError("repetitions must be positive")
        if args.action == "plan":
            print(json.dumps([{**asdict(cell), "planned_repetitions": args.repetitions} for cell in cells], indent=2))
            return 0
        args.full_checks = {}
        args.graph_checks = {}
        args.graph_inventory = {}
        checks = {cell.name: preflight_cell(cell, args) for cell in cells}
        if args.action == "preflight":
            entries = [{**asdict(cell), "config_path": str(config_for(cell, args.configs)), "blockers": checks[cell.name][1]}
                       for cell in cells]
            print(json.dumps(entries, indent=2))
            return int(any(entry["blockers"] for entry in entries))
        return run_plan(cells, checks, args)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
