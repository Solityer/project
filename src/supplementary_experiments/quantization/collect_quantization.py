#!/usr/bin/env python3
"""Validate and collect the five completed quantization result rows."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from run_quantization import DATASETS, DEFAULT_OUTPUT_ROOT, SUPPLEMENT_ROOT, sha256_file


def load_dataset_row(dataset: str, output_root: Path) -> tuple[dict[str, str], dict[str, Any]]:
    directory = output_root / dataset
    manifest_path = directory / "run_manifest.json"
    state_path = directory / "runner_state.json"
    row_path = directory / "quantization_error_row.csv"
    if not manifest_path.is_file() or not state_path.is_file() or not row_path.is_file():
        raise RuntimeError(f"{dataset}: expected manifest, resume receipt, and CSV row are all required")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "SUCCESS" or state.get("status") != "SUCCEEDED":
        raise RuntimeError(f"{dataset}: quantization experiment is not recorded as successful")
    if state.get("run_manifest_sha256") != sha256_file(manifest_path):
        raise RuntimeError(f"{dataset}: success receipt does not bind the current result manifest")
    if manifest.get("dataset") != dataset:
        raise RuntimeError(f"{dataset}: manifest dataset identity mismatch")
    expected_graphs = 295 if dataset == "ppi" else 1
    if manifest.get("graph_count") != expected_graphs:
        raise RuntimeError(f"{dataset}: expected {expected_graphs} graph(s), got {manifest.get('graph_count')}")
    if manifest.get("finite_pairs") != manifest.get("logit_count"):
        raise RuntimeError(f"{dataset}: finite output count does not cover all logits")
    output_hashes = {}
    for name, value in manifest.get("raw_outputs", {}).items():
        file_path = directory / value["path"]
        if not file_path.is_file() or sha256_file(file_path) != value.get("sha256"):
            raise RuntimeError(f"{dataset}: raw output hash mismatch for {name}")
        output_hashes[name] = value["sha256"]
    if state.get("output_hashes") != output_hashes:
        raise RuntimeError(f"{dataset}: success receipt has different raw output hashes")
    with row_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
        fields = rows and list(rows[0].keys())
    if len(rows) != 1 or rows[0].get("dataset") != dataset or rows[0].get("status") != "SUCCESS":
        raise RuntimeError(f"{dataset}: expected exactly one successful result row")
    return rows[0], {"fields": fields, "manifest": manifest, "manifest_path": str(manifest_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output", type=Path, default=SUPPLEMENT_ROOT / "results" / "quantization_error.csv")
    arguments = parser.parse_args()
    input_root = arguments.input_root.expanduser().resolve()
    output_path = arguments.output.expanduser().resolve()
    if SUPPLEMENT_ROOT.resolve() not in input_root.parents:
        parser.error("--input-root must remain below src/supplementary_experiments")
    if SUPPLEMENT_ROOT.resolve() not in output_path.parents:
        parser.error("--output must remain below src/supplementary_experiments")
    try:
        collected = [load_dataset_row(dataset, input_root) for dataset in DATASETS]
        fields = collected[0][1]["fields"]
        if any(item[1]["fields"] != fields for item in collected):
            raise RuntimeError("per-dataset result CSV schemas do not match")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_name(output_path.name + ".partial")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
            writer.writeheader()
            for row, _ in collected:
                writer.writerow(row)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output_path)
        digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
        print(f"QUANTIZATION_COLLECT_SUCCESS rows={len(collected)} output={output_path} sha256={digest}")
        return 0
    except Exception as error:
        parser.exit(1, f"QUANTIZATION_COLLECT_ERROR {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
