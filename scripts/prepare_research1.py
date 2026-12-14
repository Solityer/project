#!/usr/bin/env python3
"""Prepare the registered full-graph inputs, SRS, and verifier registration."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from check_checkpoint_bundle import check_bundle
from ogbn_arxiv_data import ensure_cache
from run_original_layout import GEOMETRY, ROOT, check_graph, read_config

MODEL_FILES = ("best_model.pt", "manifest.json", "tensors.npz", "tensors.txt")
MODEL_COMMIT = "9fcdda527"


def artifact_path(*parts):
    path = ROOT.joinpath("artifacts", *parts)
    if path.resolve() != path:
        raise ValueError(f"artifact destination crosses a filesystem alias: {path}")
    return path


def restore_checkpoint(dataset, source):
    name = f"{dataset}_gat"
    destination = artifact_path("checkpoints", name)
    if destination.exists():
        check_bundle(destination, dataset, None)
        print(destination)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source:
        origin = source.resolve()
        read = lambda member: (origin / member).read_bytes()
    else:
        origin = f"{MODEL_COMMIT}:comparison/zkGPT/baseline-local/checkpoints/{name}"
        read = lambda member: subprocess.check_output(["git", "show", f"{origin}/{member}"], cwd=ROOT)

    manifest = read("integrity.sha256")
    digests = {}
    for line in manifest.decode("ascii").splitlines():
        if line and not line.startswith("#"):
            digest, filename = line.split()
            if not re.fullmatch(r"[a-f0-9]{64}", digest) or Path(filename).name != filename or filename in digests:
                raise ValueError("invalid checkpoint integrity manifest")
            digests[filename] = digest
    if not set(MODEL_FILES) <= digests.keys():
        raise ValueError("checkpoint integrity manifest is incomplete")
    with TemporaryDirectory(dir=destination.parent) as temporary:
        bundle = Path(temporary) / name
        bundle.mkdir()
        for filename, digest in digests.items():
            contents = read(filename)
            if hashlib.sha256(contents).hexdigest() != digest:
                raise ValueError(f"checkpoint integrity mismatch for {filename}")
            (bundle / filename).write_bytes(contents)
        (bundle / "integrity.sha256").write_bytes(manifest)
        (bundle / "model_origin.txt").write_text(f"{origin}\n", encoding="utf-8")
        check_bundle(bundle, dataset, None)
        bundle.rename(destination)
    print(destination)


def prepare_graph(dataset, source):
    cache_root = artifact_path("data")
    cache = cache_root / dataset
    config = read_config(ROOT / f"configs/{dataset}_secure.cfg")
    config["cache_root"] = str(cache_root)
    if cache.exists():
        check_graph(dataset, config)
        print(cache)
        return
    if dataset == "ppi":
        raise ValueError("the local raw PPI yields 850576 edges with one self-loop per node. "
                         "Supply the original registered 875660-edge cache with --data-root "
                         "pointing to its parent.")
    cache_root.mkdir(parents=True, exist_ok=True)
    source = source.resolve()
    with TemporaryDirectory(dir=cache_root) as temporary:
        work = Path(temporary)
        if dataset == "ogbn_arxiv":
            ensure_cache(work, source).rename(work / dataset)
        else:
            subprocess.run([sys.executable, "-B", str(ROOT / "scripts/prepare_planetoid.py"),
                            "--data-root", str(source), "--dataset", dataset, "--cache-root", str(work)],
                           cwd=ROOT, check=True)
        config["cache_root"] = str(work)
        check_graph(dataset, config)
        (work / dataset).rename(cache)
    print(cache)


def register(dataset, config, build):
    settings = read_config(config)
    if settings["dataset"] != dataset:
        raise ValueError("registration configuration selects a different dataset")
    check_graph(dataset, settings)
    destination = artifact_path("verifier_registry", dataset, "candidate_registry.txt")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    start = monotonic()
    result = subprocess.run([str(build / "gatzk_registry_register"), "--config", str(config), "--output",
                             str(destination)], cwd=ROOT, check=True, capture_output=True, text=True)
    print(result.stdout, end="")
    (destination.parent / "registration_time.json").write_text(json.dumps(
        {"registration_ms": (monotonic() - start) * 1000, "registry_bytes": destination.stat().st_size,
         "candidate_registry": str(destination)}, indent=2) + "\n", encoding="utf-8")


def prepare_srs(dataset, config, build, run_ceremony):
    settings = read_config(config)
    if settings["dataset"] != dataset:
        raise ValueError("setup configuration selects a different dataset")
    check_graph(dataset, settings)
    srs_id = settings["srs_id"]
    if not re.fullmatch(r"[a-z0-9_]+", srs_id):
        raise ValueError("invalid SRS ID")
    directory = artifact_path("srs")
    directory.mkdir(parents=True, exist_ok=True)
    artifact = artifact_path("srs", f"{srs_id}.compiler.txt")
    destination = artifact_path("srs", srs_id)
    if destination != (ROOT / settings["srs_path"]).resolve():
        raise ValueError(f"configure srs_path = {destination} for this setup")
    plan = subprocess.run([str(build / "gatzk_run"), "--config", str(config), "--print-srs-capacity"],
                          cwd=ROOT, check=True, capture_output=True, text=True)
    capacities = json.loads(plan.stdout)
    domain_sizes = capacities["domain_sizes"]
    if set(domain_sizes) != {"C", "FH", "N", "cat", "d", "edge", "in"}:
        raise ValueError("native capacity report does not contain the seven required domains")
    tool = str(build / "gatzk_srs_setup")
    if not artifact.exists():
        subprocess.run([tool, "compile", str(artifact), str(capacities["degree_bound"]),
                        str(ROOT / f"configs/srs_{dataset}_max_envelope.cfg"),
                        *(f"{domain}={size}" for domain, size in sorted(domain_sizes.items()))],
                       cwd=ROOT, check=True)
    if not run_ceremony:
        print(artifact)
        return
    if destination.exists():
        raise FileExistsError(destination)
    start = monotonic()
    subprocess.run([tool, "ceremony", str(destination), str(artifact), srs_id], cwd=ROOT, check=True)
    creation_ms = (monotonic() - start) * 1000
    start = monotonic()
    subprocess.run([tool, "validate", str(destination), srs_id], cwd=ROOT, check=True)
    (destination / "setup_time.json").write_text(json.dumps(
        {"setup_ms": creation_ms, "validation_ms": (monotonic() - start) * 1000,
         "srs_storage_bytes": sum(file.stat().st_size for file in destination.iterdir() if file.is_file())},
        indent=2) + "\n", encoding="utf-8")
    print(destination)


def prepare_module(dataset, config, build):
    settings = read_config(config)
    if settings["dataset"] != dataset:
        raise ValueError("module configuration selects a different dataset")
    check_graph(dataset, settings)
    nodes, edges, _, _, graphs = GEOMETRY[dataset]
    destination = artifact_path("mechanism_inputs", dataset)
    destination.mkdir(parents=True)
    bundle = destination / "head.bin"
    metadata = destination / "head.json"
    log_path = destination / "prepare.log"
    with log_path.open("x", encoding="utf-8") as log:
        result = subprocess.run([str(build / "gatzk_mechanism"), "prepare-real", "--config", str(config),
                                 "--components", ",".join(map(str, range(graphs))), "--real-input-out", str(bundle),
                                 "--metadata-out", str(metadata)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError(f"native module input preparation failed; see {log_path}")
    actual = json.loads(metadata.read_text(encoding="utf-8"))
    with bundle.open("rb") as stream:
        bundle_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if (actual.get("dataset") != dataset or actual.get("actual") != {"N": nodes, "E": edges, "G": graphs}
            or (actual.get("layer"), actual.get("head"), actual.get("formal_head_width")) != (0, 0, 8)
            or actual.get("bundle") != {"path": str(bundle), "sha256": bundle_digest}):
        raise ValueError("native module input is not the registered complete first head")
    print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("checkpoint", "graph", "prepare-module", "compile-srs", "setup-srs", "register"))
    parser.add_argument("dataset", choices=GEOMETRY)
    parser.add_argument("--checkpoint-source", type=Path)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--build", type=Path, default=ROOT / "build/research1-cpu")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.action == "checkpoint":
            restore_checkpoint(args.dataset, args.checkpoint_source)
        elif args.action == "graph":
            if args.dataset == "ppi" and (args.data_root / "ppi/meta.cfg").is_file():
                config = read_config(ROOT / "configs/ppi_secure.cfg")
                config["cache_root"] = str(args.data_root.resolve())
                check_graph("ppi", config)
                print(args.data_root.resolve() / "ppi")
            else:
                prepare_graph(args.dataset, args.data_root)
        else:
            config = args.config or ROOT / f"configs/{args.dataset}_secure.cfg"
            if args.action == "register":
                register(args.dataset, config.resolve(), args.build.resolve())
            elif args.action == "prepare-module":
                prepare_module(args.dataset, config.resolve(), args.build.resolve())
            else:
                prepare_srs(args.dataset, config.resolve(), args.build.resolve(), args.action == "setup-srs")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
