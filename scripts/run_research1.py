#!/usr/bin/env python3
"""Plan, run, and summarize the CPU experiment matrix in sections 12–13."""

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
import signal
import statistics
import subprocess
from time import monotonic, sleep

from run_original_layout import GEOMETRY, ROOT, check_graph, check_proof, preflight, read_config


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
        uses = ("real_graph_scaling", "fidelity", "cost", "external_comparison")
        if dataset == "cora":
            uses += ("full_factorial", "structure_scaling", "thread_scaling", "original_layout")
        elif dataset == "pubmed":
            uses += ("ablation_replication",)
        yield Cell(f"{dataset}-A3", dataset, "main", "full_network", "A3", max_threads, reused_by=uses)
    for configuration in ("A0", "A1", "A2", "original"):
        yield Cell(f"cora-{configuration}", "cora", "full_ablation", "full_network", configuration, max_threads)
    yield Cell("pubmed-strongest", "pubmed", "full_ablation", "full_network", pubmed_comparator, max_threads)
    for axis, profiles in (
        ("depth", {2: "L2/K8/d8/Kout2", 4: "L4/K8/d8/Kout2"}),
        ("heads", {4: "L3/K4/d16/Kout2", 16: "L3/K16/d4/Kout2"}),
        ("width", {4: "L3/K8/d4/Kout2", 16: "L3/K8/d16/Kout2"}),
    ):
        for value, profile in profiles.items():
            yield Cell(f"cora-{axis}-{value}", "cora", "structure_scaling", "full_network", "A3", max_threads, profile)
    for threads in (1, 4, 8):
        if threads < max_threads:
            yield Cell(f"cora-threads-{threads}", "cora", "thread_scaling", "full_network", "A3", threads)
    for baseline in ("ezkl", "zkgpt", "deepprove"):
        for dataset in GEOMETRY:
            yield Cell(f"{dataset}-{baseline}", dataset, "external", "full_network", baseline, max_threads)
    for width in range(1, 9):
        for configuration in ("A2", "A3"):
            yield Cell(f"cora-head-d{width}-{configuration}", "cora", "module", "head_operator", configuration, max_threads,
                       f"layer0/head0/width{width}", ("neighborhood_scaling",) if width == 8 else ())
    for dataset in GEOMETRY:
        for configuration in (("A1",) if dataset == "cora" else ("A1", "A2", "A3")):
            yield Cell(f"{dataset}-head-d8-{configuration}", dataset, "module", "head_operator", configuration, max_threads, "layer0/head0/width8")
    for configuration in ("coordinate_logup", "tuple_logup", "original_compact"):
        yield Cell(f"cora-head-d8-{configuration}", "cora", "module", "head_operator", configuration, max_threads, "layer0/head0/width8")


def availability(cell, checks):
    errors = list(checks[cell.dataset][1])
    if cell.name == "cora-original":
        return errors
    if cell.family == "external":
        reason = {
            "ezkl": "ARM64 CPU CLI checks, but native GAT setup still requires GPU admission and trusted assets",
            "zkgpt": "native CPU proof and independent model-bound full-graph E4 qualification are pending",
            "deepprove": "no same-statement sparse integer GAT adapter or private-model proof verification",
        }[cell.configuration]
        errors.append(f"{cell.configuration}: {reason}")
    elif cell.family == "module":
        if cell.configuration in ("A1", "A3"):
            errors.append("formal integer neighborhood verification needs independently authorized operand commitments and registered SRS")
        else:
            errors.append(f"{cell.configuration}: exact common-input and same-boundary operator qualification is pending")
    else:
        errors.append("integer-numerator full-network protocol is unavailable")
        if cell.name == "pubmed-strongest" and cell.configuration == "pending_cora_pilot":
            errors.append("freeze the strongest eligible equivalent control from the Cora pilot first")
        if cell.family == "structure_scaling":
            errors.append(f"fixed registered checkpoint and actual SRS envelope required for {cell.workload}")
    return errors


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
        except (FileNotFoundError, ProcessLookupError, PermissionError):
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


def full_original(cell, config, path, args):
    config = {**config, "export_dir": str(path), "auto_prepare_dataset": "false"}
    run_config = path / "run.cfg"
    run_config.write_text("".join(f"{key} = {value}\n" for key, value in config.items()), encoding="utf-8")
    log = path / "proof.log"
    result = execute([str(args.build / "gatzk_run"), "--config", str(run_config), "--compute-backend", "cpu"],
                     log, args.cpus[:cell.threads], args.timeout_seconds, args.memory_limit_bytes)
    write_json(path / "resources.json", result)
    if result["exit_code"]:
        return {"status": result["stop_reason"] or "failed", "log": str(log), "reason": f"native process exit {result['exit_code']}"}
    run = path / "single"
    try:
        size, timing_schema = check_proof(run, cell.dataset, config["verifier_registry_digest"])
        native = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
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
    except (OSError, TypeError, KeyError, ValueError) as error:
        return {"status": "failed", "log": str(log), "reason": str(error)}
    return {"status": "verified", "log": str(log), "artifact": str(run), "timing_schema": timing_schema,
            "setup_identity": config["verifier_registry_digest"], "metrics": measures,
            "config_path": str(run_config), "topology_digest": native["topology_digest"],
            "public_input_digest": native["public_input_digest"],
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
              "block_order_seed": args.seed, "plan_repetitions": args.repetitions, "cells": []}
    by_name = {}
    for cell in cells:
        blockers = availability(cell, checks)
        entry = {**asdict(cell), "planned_repetitions": args.repetitions, "verified_proofs": 0,
                 "blockers": blockers, "status": "blocked" if blockers else "planned", "measurements": []}
        ledger["cells"].append(entry)
        by_name[cell.name] = entry
    ledger_path = session / "ledger.json"
    write_json(ledger_path, ledger)
    print(ledger_path, flush=True)
    eligible = [cell for cell in cells if not by_name[cell.name]["blockers"]]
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
                outcome = full_original(cell, checks[cell.dataset][0], path, args)
            except (OSError, ValueError) as error:
                outcome = {"status": "failed", "reason": str(error)}
            measurement.update(outcome)
            entry["verified_proofs"] += int(measurement["status"] == "verified")
            entry["status"] = "verified" if entry["verified_proofs"] == args.repetitions else "incomplete"
            write_json(ledger_path, ledger)
    return 0 if all(entry["status"] == "verified" for entry in ledger["cells"]) else 1


def check_zkgpt_forward(args):
    import numpy as np

    path = ROOT / "results/research1" / args.session / "zkgpt_forward"
    if path.resolve() != path:
        raise ValueError(f"invalid baseline result directory {path}")
    path.mkdir(parents=True)
    rows = []
    for dataset in args.dataset or GEOMETRY:
        row = {"dataset": dataset, "status": "failed", "scope": "ordinary_integer_forward"}
        try:
            config_path = (args.configs / f"{dataset}_secure.cfg").resolve()
            config = read_config(config_path)
            if config.get("dataset") != dataset:
                raise ValueError("configuration selects a different registered dataset")
            check_graph(dataset, config)
            case = path / dataset
            case.mkdir()
            reference_path, zkgpt_path = case / "reference.i64le", case / "zkgpt_logits.txt"
            reference = [str(args.build / "gatzk_run"), "--config", str(config_path), "--check-integer-forward",
                         "--logits-output", str(reference_path)]
            zkgpt = [str(args.zkgpt_build.resolve() / "gat_adapter/zkgpt_gat_prover"), "--dataset", dataset,
                     "--backend", "cpu", "--baseline-root", str(ROOT), "--config", str(config_path.relative_to(ROOT)),
                     "--quant-config", "comparison/zkGPT/baseline-local/configs/quantization_scale_chain.cfg",
                     "--formal-run-directory", str(case.relative_to(ROOT)), "--integer-logits", str(zkgpt_path.relative_to(ROOT))]
            for name, command in (("reference", reference), ("zkgpt", zkgpt)):
                log = case / f"{name}.log"
                usage = execute(command, log, args.cpus, args.timeout_seconds, args.memory_limit_bytes)
                write_json(case / f"{name}_resources.json", usage)
                if usage["exit_code"]:
                    row["status"] = usage["stop_reason"] or "failed"
                    raise ValueError(f"{name} failed; see {log}")
            nodes, _, _, classes, _ = GEOMETRY[dataset]
            with zkgpt_path.open(encoding="ascii") as stream:
                if tuple(map(int, stream.readline().split())) != (nodes, classes):
                    raise ValueError("zkGPT logits do not declare the complete registered output shape")
                candidate = np.loadtxt(stream, dtype=np.int64).reshape(-1)
            expected = np.memmap(reference_path, mode="r", dtype="<i8")
            if len(expected) != nodes * classes or not np.array_equal(expected, candidate):
                raise ValueError("zkGPT and reference logits differ on the registered graph")
            row.update(status="integer_forward_match", matched_logits=nodes * classes, shape=[nodes, classes],
                       reference=str(reference_path), baseline_logits=str(zkgpt_path))
        except (OSError, KeyError, ValueError) as error:
            row["reason"] = str(error)
        rows.append(row)
        write_json(path / "receipt.json", rows)
    print(path / "receipt.json")
    return int(any(row["status"] != "integer_forward_match" for row in rows))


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
        if metric == "verification_time_ms" or len({row["timing_schema"] for row in matched}) == 1:
            yield block, [row["metrics"][metric] for row in matched]


def common_metric(cells):
    for name in ("prover_time_ms", "request_generation_time_ms"):
        blocks = list(paired(cells, name))
        if blocks:
            return name, blocks
    return None, []


def select_pubmed_control(ledger):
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
        if cell["family"] in ("external", "full_ablation"):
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
    parser.add_argument("action", choices=("plan", "preflight", "run", "summarize", "select-pubmed-control", "fidelity", "zkgpt-forward"))
    parser.add_argument("--build", type=Path, default=ROOT / "build/research1-cpu")
    parser.add_argument("--zkgpt-build", type=Path, default=ROOT / "comparison/zkGPT/build/cpu")
    parser.add_argument("--configs", type=Path, default=ROOT / "configs")
    parser.add_argument("--session")
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--pilot-ledger", type=Path)
    parser.add_argument("--dataset", choices=GEOMETRY, action="append", help="select datasets for fidelity or external forward checking")
    parser.add_argument("--cell", action="append", default=[])
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--cpus", help="ordered comma-separated CPU IDs; smaller thread counts use their prefix")
    parser.add_argument("--timeout-seconds", type=float)
    parser.add_argument("--memory-limit-gib", type=float)
    parser.add_argument("--seed", type=int, default=11, help="randomized block order only")
    parser.add_argument("--pubmed-comparator", choices=("A0", "A1", "A2"), default="pending_cora_pilot")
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
        if args.action in ("run", "zkgpt-forward"):
            if not args.session or not args.session.replace("-", "").replace("_", "").isalnum():
                raise ValueError(f"{args.action} requires a session name made of letters, digits, hyphens or underscores")
            for value in (args.timeout_seconds, args.memory_limit_gib):
                if value is None or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{args.action} requires positive --timeout-seconds and --memory-limit-gib")
            args.memory_limit_bytes = int(args.memory_limit_gib * 2**30)
        if args.action == "zkgpt-forward":
            return check_zkgpt_forward(args)
        if args.pilot_ledger:
            pilot = json.loads(args.pilot_ledger.read_text(encoding="utf-8"))
            args.pubmed_comparator = select_pubmed_control(pilot)["selection"]
        cells = [cell for cell in matrix(len(args.cpus), args.pubmed_comparator) if not args.cell or cell.name in args.cell]
        if set(args.cell) - {cell.name for cell in cells}:
            raise ValueError("one or more selected cells are outside the planned matrix")
        if args.repetitions < 1:
            raise ValueError("repetitions must be positive")
        if args.action == "plan":
            print(json.dumps([{**asdict(cell), "planned_repetitions": args.repetitions} for cell in cells], indent=2))
            return 0
        datasets = {cell.dataset for cell in cells}
        checks = {}
        for dataset in sorted(datasets):
            try:
                checks[dataset] = preflight(dataset, args.configs / f"{dataset}_secure.cfg", args.build / "gatzk_run")
            except (KeyError, OSError, ValueError) as error:
                checks[dataset] = ({}, [str(error)])
        if args.action == "preflight":
            entries = [{**asdict(cell), "blockers": availability(cell, checks)} for cell in cells]
            print(json.dumps(entries, indent=2))
            return int(any(entry["blockers"] for entry in entries))
        return run_plan(cells, checks, args)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
