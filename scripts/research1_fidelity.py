#!/usr/bin/env python3
"""Evaluate fixed-point fidelity on the registered graph and original test split."""

import gzip
import hashlib
import json
from time import monotonic

from check_checkpoint_bundle import check_bundle
from ogbn_arxiv_data import dataset_root
from run_original_layout import GEOMETRY, ROOT, check_graph


def fp32_logits(dataset, config):
    import numpy as np

    nodes, edges, width, classes, components = GEOMETRY[dataset]
    cache = ROOT / config["cache_root"] / dataset
    check_graph(dataset, config)
    features_file = cache / "features.npy"
    sparse_file = cache / "features.txt"
    if sparse_file.is_file():
        features = np.zeros((nodes, width), dtype=np.float64)
        with sparse_file.open(encoding="ascii") as source:
            if tuple(map(int, source.readline().split())) != features.shape:
                raise ValueError("registered sparse feature dimensions differ from the dataset")
            for row in features:
                line = source.readline()
                if not line:
                    raise ValueError("truncated registered sparse feature matrix")
                for entry in line.split():
                    index, value = entry.split(":", 1)
                    row[int(index)] = float(value)
            if source.read().strip():
                raise ValueError("registered sparse feature matrix contains additional rows")
    else:
        features = np.load(features_file, allow_pickle=False)
    if features.shape != (nodes, width) or not np.isfinite(features).all():
        raise ValueError("invalid full floating-point input feature matrix")
    if config["input_preprocess_id"] == "row_normalize":
        features = features.astype(np.float64, copy=False)
        sums = features.sum(axis=1, keepdims=True)
        features = features / np.where(sums == 0, 1.0, sums)
    elif config["input_preprocess_id"] != "ogbn_arxiv_raw_float32" or features.dtype != np.float32:
        raise ValueError("unsupported original feature preprocessing identity")
    features = features.astype(np.float32, copy=False)

    edge_rows = np.loadtxt(cache / "edges.txt", dtype=np.int64, ndmin=2)[:, -2:]
    # Keep first occurrences, add only missing loops, and preserve incoming order.
    _, first = np.unique(edge_rows[:, 0] * nodes + edge_rows[:, 1], return_index=True)
    edge_rows = edge_rows[np.sort(first)]
    loop_nodes = edge_rows[edge_rows[:, 0] == edge_rows[:, 1], 0]
    missing = np.setdiff1d(np.arange(nodes), loop_nodes, assume_unique=True)
    edge_rows = np.concatenate((edge_rows, np.column_stack((missing, missing))))
    sources, targets = edge_rows[np.argsort(edge_rows[:, 1], kind="stable")].T
    degrees = np.bincount(targets, minlength=nodes)
    if len(sources) != edges or np.any(degrees == 0):
        raise ValueError(f"complete input differs from the registered graph with {components} components")

    checkpoint = ROOT / config["checkpoint_bundle"]
    check_bundle(checkpoint, dataset, None)
    manifest = json.loads((checkpoint / "manifest.json").read_text(encoding="utf-8"))
    if any(manifest[name] != config[name] for name in ("model_arch_id", "model_param_id", "quant_cfg_id")):
        raise ValueError("floating-point checkpoint identity differs from the integer experiment")

    with np.load(checkpoint / "tensors.npz", allow_pickle=False) as archive:
        tensors = {name: archive[entry["archive_key"]] for name, entry in manifest["tensor_index"].items()}

        def head(inputs, spec):
            projection = inputs @ tensors[spec["seq_kernel"]][0]
            scores_src = projection @ tensors[spec["attn_src_kernel"]].reshape(-1)
            scores_dst = projection @ tensors[spec["attn_dst_kernel"]].reshape(-1)
            scores = scores_src[sources] + scores_dst[targets]
            activated = np.where(scores >= 0, scores, np.float32(0.2) * scores)
            maximum = np.full(nodes, -np.inf, dtype=np.float32)
            np.maximum.at(maximum, targets, activated)
            weights = np.exp(activated - maximum[targets])
            denominator = np.zeros(nodes, dtype=np.float32)
            np.add.at(denominator, targets, weights)
            weights /= denominator[targets]
            output = np.zeros_like(projection)
            for start in range(0, edges, 32768):
                chunk = slice(start, start + 32768)
                np.add.at(output, targets[chunk], weights[chunk, None] * projection[sources[chunk]])
            if "output_bias" in spec:
                return output + tensors[spec["output_bias"]]
            negative = output < 0
            output[negative] = np.expm1(output[negative])
            return output

        start = monotonic()
        for layer in range(manifest["L"] - 1):
            heads = (spec for spec in manifest["hidden_head_specs"] if spec["layer_index"] == layer)
            features = np.concatenate([head(features, spec) for spec in sorted(heads, key=lambda spec: spec["local_head_index"])], axis=1)
        outputs = sorted(manifest["output_head_specs"], key=lambda spec: spec["head_index"])
        logits = np.mean([head(features, spec) for spec in outputs], axis=0, dtype=np.float32)
        elapsed_ms = (monotonic() - start) * 1000
    if logits.shape != (nodes, classes) or not np.isfinite(logits).all():
        raise ValueError("invalid complete FP32 output")
    return logits, degrees, elapsed_ms


def evaluate(dataset, config, fixed_path, proved_path):
    import numpy as np

    nodes, _, _, classes, _ = GEOMETRY[dataset]
    nbytes = nodes * classes * np.dtype("<i8").itemsize
    if any(path.stat().st_size != nbytes for path in (fixed_path, proved_path)):
        raise ValueError("integer logits file must cover all registered nodes and classes")
    fixed = np.fromfile(fixed_path, dtype="<i8").reshape(nodes, classes)
    proved = np.fromfile(proved_path, dtype="<i8").reshape(nodes, classes)
    if not np.array_equal(fixed, proved):
        raise ValueError("complete proof logits differ from the independent integer reference (E4)")
    floating, degrees, elapsed_ms = fp32_logits(dataset, config)
    cache = ROOT / config["cache_root"] / dataset
    if dataset == "ppi":
        mask = np.load(cache / "test_mask.npy", allow_pickle=False)
        labels = np.load(cache / "labels_multi.npy", allow_pickle=False)
        if mask.shape != (nodes,) or not np.isin(mask, (0, 1)).all() or labels.shape != fixed.shape or not np.isin(labels, (0, 1)).all():
            raise ValueError("invalid registered PPI test masks or multi-hot labels")
        index = np.flatnonzero(mask)
        truth = labels[index].astype(bool)
        predicted_fp, predicted_fixed = floating[index] > 0, fixed[index] > 0

        def score(predicted):
            true_positive = int(np.count_nonzero(predicted & truth))
            positive_count = int(np.count_nonzero(predicted) + np.count_nonzero(truth))
            return 2 * true_positive / positive_count if positive_count else 0.0

        metric, rule = "micro_f1", "logit > 0 (probability > 0.5)"
    else:
        labels = np.loadtxt(cache / "labels.txt", dtype=np.int64, ndmin=1)
        if labels.shape != (nodes,):
            raise ValueError("invalid registered labels")
        if dataset == "ogbn_arxiv":
            with gzip.open(dataset_root(ROOT / config["data_root"]) / "split/time/test.csv.gz", "rt") as split:
                index = np.loadtxt(split, dtype=np.int64, ndmin=1)
        else:
            index = np.loadtxt(cache / "test.index", dtype=np.int64, ndmin=1)
        if np.any((index < 0) | (index >= nodes)) or np.unique(index).size != index.size:
            raise ValueError("invalid registered test node IDs")
        truth = labels[index]
        if np.any((truth < 0) | (truth >= classes)):
            raise ValueError("registered test set contains an invalid class label")
        predicted_fp, predicted_fixed = floating[index].argmax(axis=1), fixed[index].argmax(axis=1)

        def score(predicted):
            return float(np.mean(predicted == truth))

        metric, rule = "accuracy", "argmax, first class in a tie"
    if not index.size:
        raise ValueError("registered test split is empty")
    score_fp, score_fixed = score(predicted_fp), score(predicted_fixed)
    return {"dataset": dataset, "metric": metric, "prediction_rule": rule, "fp32_score": score_fp,
            "fixed_score": score_fixed, "loss_percentage_points": 100 * (score_fp - score_fixed),
            "prediction_agreement": float(np.mean(predicted_fp == predicted_fixed)), "test_nodes": int(index.size),
            "test_prediction_count": int(predicted_fp.size), "mae_full_graph_logits": float(np.mean(np.abs(fixed / 16 - floating))),
            "mae_count": nodes * classes, "output_scale": 16, "full_integer_consistency": True,
            "average_in_degree": float(degrees.mean()), "max_in_degree": int(degrees.max()),
            "fp32_forward_ms": elapsed_ms, "fp32_logits_sha256": hashlib.sha256(floating.astype("<f4", copy=False).tobytes()).hexdigest()}
