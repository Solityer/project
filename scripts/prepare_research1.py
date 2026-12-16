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
from checkpoint_bundle import archive_key, build_family_manifest, validate_tensor_encodings, write_text_tensor_dump
from ogbn_arxiv_data import ensure_cache
from quantization_scale_chain import STRUCTURE_QUANT_CFG_ID, canonical_quantization_scale_chain
from run_original_layout import GEOMETRY, ROOT, check_graph, read_config
from run_research1 import MECHANISM_SWITCHES, STRUCTURE_PROFILES, matrix, profile_fields, write_json

MODEL_FILES = ("best_model.pt", "manifest.json", "tensors.npz", "tensors.txt")


def artifact_path(*parts):
    path = ROOT.joinpath("artifacts", *parts)
    if path.resolve() != path:
        raise ValueError(f"artifact destination crosses a filesystem alias: {path}")
    return path


def structure_bundle(name, settings):
    import numpy as np

    layers, heads, width = STRUCTURE_PROFILES[name]
    _, _, input_width, classes, _ = GEOMETRY["cora"]
    inputs = [input_width] + [heads * width] * (layers - 2)
    architecture = f"gat_family_L{layers}_hid{'-'.join([f'{heads}x{width}'] * (layers - 1))}_kout2_c{classes}"
    model = f"{name.replace('-', '_')}_fixed_coefficients_v1"
    destination = artifact_path("checkpoints", model)
    hidden_layers = [{"layer_index": layer, "input_dim": size, "head_count": heads, "head_dim": width}
                     for layer, size in enumerate(inputs)]
    chain = canonical_quantization_scale_chain(STRUCTURE_QUANT_CFG_ID, hidden_layers)
    tensors, hidden_specs, output_specs = {}, [], []
    rng = np.random.Generator(np.random.PCG64(11))

    def head(prefix, d_in, d_out, scales, output=False):
        specs = {}
        fields = (("seq_kernel", "seq/kernel", (1, d_in, d_out), scales[0]),
                  ("attn_src_kernel", "attn_src/kernel", (1, d_out, 1), scales[1]),
                  ("attn_dst_kernel", "attn_dst/kernel", (1, d_out, 1), scales[2]))
        if output:
            fields += (("output_bias", "output_bias", (d_out,), scales[3]),)
        for key, suffix, shape, scale in fields:
            tensor_name = f"{prefix}/{suffix}"
            tensors[tensor_name] = rng.integers(-1, 2, size=shape, dtype=np.int8).astype(np.float32) / np.float32(scale)
            specs[key] = tensor_name
        return specs

    for layer, size in enumerate(inputs):
        for idx in range(heads):
            scales = (chain.s_w_hidden[layer][idx], chain.s_a_src_hidden[layer][idx], chain.s_a_dst_hidden[layer][idx])
            hidden_specs.append({"layer_index": layer, "local_head_index": idx,
                                 **head(f"hidden/layer{layer}/head{idx}", size, width, scales)})
    for idx in range(2):
        scales = (chain.s_w_output[idx], chain.s_a_src_output[idx], chain.s_a_dst_output[idx], chain.s_b_output[idx])
        output_specs.append({"head_index": idx, **head(f"output/head{idx}", heads * width, classes, scales, output=True)})
    manifest = build_family_manifest(
        tensors, "fixed_coefficients_pcg64_seed11_complexity_only_v1", d_in_profile=inputs, hidden_layers=hidden_layers,
        hidden_head_specs=hidden_specs, output_head_specs=output_specs, num_classes=classes, task_type=settings["task_type"],
        report_unit=settings["report_unit"], quant_cfg_id=STRUCTURE_QUANT_CFG_ID, quantization_scale_chain=chain.canonical_serialization(),
        static_table_id=settings["static_table_id"], degree_bound_id=settings["degree_bound_id"], model_arch_id=architecture,
        model_param_id=model, dataset="cora", input_preprocess_id=settings["input_preprocess_id"])

    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as temporary:
            bundle = Path(temporary)
            np.savez_compressed(bundle / "tensors.npz", **{archive_key(key): value for key, value in tensors.items()})
            write_text_tensor_dump(bundle / "tensors.txt", tensors)
            (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            validate_tensor_encodings(manifest, bundle / "tensors.npz", bundle / "tensors.txt")
            bundle.rename(destination)
    else:
        existing = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        if existing != manifest:
            raise ValueError(f"fixed structural model identity differs from {destination}")
        baseline = validate_tensor_encodings(existing, destination / "tensors.npz", destination / "tensors.txt")
        if any(not np.array_equal(tensor, baseline[key]) for key, tensor in tensors.items()):
            raise ValueError(f"fixed structural model coefficients differ from {destination}")
    return {"checkpoint_bundle": str(destination), "model_param_id": model, "model_arch_id": architecture,
            "quant_cfg_id": STRUCTURE_QUANT_CFG_ID}


def configure(dataset, name, registry_digest, cache_root, srs_id):
    cells = {cell.name: cell for cell in matrix(20, "A0")
             if cell.scope == "full_network" and cell.family not in ("thread_scaling",) and cell.name != "pubmed-strongest"}
    if name in {f"pubmed-{key}" for key in MECHANISM_SWITCHES if key != "A3"}:
        cell = next(cell for cell in matrix(20, name.rsplit("-", 1)[1]) if cell.name == "pubmed-strongest")
    else:
        cell = cells.get(name)
    if cell is None or cell.dataset != dataset:
        raise ValueError("specify a registered full-network configuration for this dataset with --cell")
    settings = read_config(ROOT / f"configs/{dataset}_secure.cfg")
    settings.update(profile_fields(cell))
    if cache_root is not None:
        settings["cache_root"] = str(cache_root.resolve())
    elif (artifact_path("data", dataset, "meta.cfg")).is_file():
        settings["cache_root"] = str(artifact_path("data"))
    if name in STRUCTURE_PROFILES:
        settings.update(structure_bundle(name, settings))
    identifier = srs_id or (name.replace("-", "_") + "_srs" if name in STRUCTURE_PROFILES else settings["srs_id"])
    if not re.fullmatch(r"[a-z0-9_]+", identifier):
        raise ValueError("invalid SRS ID")
    registry = artifact_path("verifier_registry", name, "candidate_registry.txt")
    settings.update(srs_id=identifier, srs_path=str(artifact_path("srs", identifier)), verifier_registry_path=str(registry))
    settings.pop("verifier_registry_digest", None)
    if registry_digest:
        if not re.fullmatch(r"[a-f0-9]{64}", registry_digest) or not registry.is_file():
            raise ValueError("supply the independently approved digest of the generated candidate registry")
        settings["verifier_registry_digest"] = registry_digest
    path = artifact_path("research1_configs", f"{name}.cfg")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if registry_digest is None else "w", encoding="utf-8") as handle:
        handle.writelines(f"{key} = {value}\n" for key, value in settings.items())
    print(path)


def restore_checkpoint(dataset, source):
    name = f"{dataset}_gat"
    destination = artifact_path("checkpoints", name)
    if destination.exists():
        check_bundle(destination, dataset, None)
        print(destination)
        return
    if source is None:
        raise ValueError("supply the directory of the original registered model bundle with --checkpoint-source")
    destination.parent.mkdir(parents=True, exist_ok=True)
    origin = source.resolve()
    read = lambda member: (origin / member).read_bytes()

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
    existing_cache = source.resolve() / "cache"
    if (existing_cache / dataset / "meta.cfg").is_file():
        config["cache_root"] = str(existing_cache)
        check_graph(dataset, config)
        print(existing_cache / dataset)
        return
    cache_root.mkdir(parents=True, exist_ok=True)
    source = source.resolve()
    with TemporaryDirectory(dir=cache_root) as temporary:
        work = Path(temporary)
        if dataset == "ogbn_arxiv":
            ensure_cache(work, source).rename(work / dataset)
        elif dataset == "ppi":
            subprocess.run([sys.executable, "-B", str(ROOT / "scripts/prepare_ppi.py"),
                            "--data-root", str(source / dataset), "--output-root", str(work / dataset)], cwd=ROOT, check=True)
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
    registration = config.stem.replace("_secure", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", registration):
        raise ValueError("invalid verifier registration name")
    destination = artifact_path("verifier_registry", registration, "candidate_registry.txt")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    start = monotonic()
    result = subprocess.run([str(build / "gatzk_registry_register"), "--config", str(config), "--output",
                             str(destination)], cwd=ROOT, check=True, capture_output=True, text=True)
    print(result.stdout, end="")
    elapsed = (monotonic() - start) * 1000
    with destination.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    inspected = subprocess.run([str(build / "gatzk_registry_inspect"), "--registry", str(destination), "--trusted-digest", digest],
                               cwd=ROOT, check=True, capture_output=True, text=True)
    receipt = json.loads(inspected.stdout)
    fields = ("dataset", "model_arch_id", "model_param_id", "quant_cfg_id", "static_table_id", "srs_id")
    if (receipt.get("registry_digest") != digest or receipt.get("security_budget_passed") is not True or
        any(receipt.get(key) != settings.get(key) for key in fields)):
        raise ValueError("independent registry reconstruction differs from the registered configuration")
    write_json(destination.parent / "registration_time.json",
               {"registration_ms": elapsed, "registry_bytes": destination.stat().st_size, "registry_path": str(destination),
                "authenticated_registration": receipt})
    if config == artifact_path("research1_configs", f"{registration}.cfg"):
        if Path(settings["verifier_registry_path"]) != destination or settings.get("verifier_registry_digest", digest) != digest:
            raise ValueError("generated configuration does not match the independently inspected registry")
        settings["verifier_registry_digest"] = digest
        staged_config = config.with_suffix(".partial")
        with staged_config.open("x", encoding="utf-8") as stream:
            stream.writelines(f"{key} = {value}\n" for key, value in settings.items())
        staged_config.replace(config)
        print(f"configured verifier registry digest in {config}")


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
    if artifact.exists():
        compiler_config = dict(line.split("=", 1) for line in artifact.read_text(encoding="utf-8").splitlines()[1:])
        if int(compiler_config["degree_bound"]) != capacities["degree_bound"] or any(
            int(compiler_config[f"domain.{key}"].split(",", 1)[0]) != value for key, value in domain_sizes.items()
        ):
            raise ValueError("existing SRS compiler artifact has a different capacity; configure a new SRS identity")
        result = subprocess.run([tool, "check-compiler", str(artifact)], cwd=ROOT, capture_output=True, text=True)
        if result.returncode:
            raise ValueError(f"existing SRS compiler artifact failed the native schema check ({result.stderr.strip()}); configure a new SRS identity")
    else:
        envelope = ROOT / f"configs/srs_{dataset}_max_envelope.cfg"
        if settings["quant_cfg_id"] == STRUCTURE_QUANT_CFG_ID:
            envelope_values = read_config(envelope)
            layers = int(settings["L"])
            profile = settings["hidden_profile"].strip("[]").split(",")
            hidden = [tuple(map(int, item.split("x"))) for item in profile]
            envelope_values.update(max_layers=str(layers), max_hidden_heads_per_layer=str(max(heads for heads, _ in hidden)),
                                   max_hidden_head_dim=str(max(width for _, width in hidden)),
                                   max_concat_dim=str(max(heads * width for heads, width in hidden)))
            envelope = artifact_path("srs", f"{srs_id}.envelope.cfg")
            if envelope.is_file():
                if read_config(envelope) != envelope_values:
                    raise ValueError("existing structural SRS envelope differs from the selected profile")
            else:
                with envelope.open("x", encoding="utf-8") as output:
                    output.writelines(f"{key}={value}\n" for key, value in envelope_values.items())
        subprocess.run([tool, "compile", str(artifact), str(capacities["degree_bound"]),
                        str(envelope),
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
    parser.add_argument("action", choices=("configure", "checkpoint", "graph", "prepare-module", "compile-srs", "setup-srs", "register"))
    parser.add_argument("dataset", choices=GEOMETRY)
    parser.add_argument("--checkpoint-source", type=Path)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--cell")
    parser.add_argument("--registry-digest")
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--srs-id")
    parser.add_argument("--build", type=Path, default=ROOT / "build/research1-cpu")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.action == "configure":
            configure(args.dataset, args.cell, args.registry_digest, args.cache_root, args.srs_id)
        elif args.action == "checkpoint":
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
        parser.exit(1, f"{error.stderr.strip() if isinstance(error, subprocess.CalledProcessError) and error.stderr else error}\n")


if __name__ == "__main__":
    main()
