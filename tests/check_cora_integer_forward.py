#!/usr/bin/env python3

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description="Verify all canonical Cora integer logits without setting up a proof.")
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    config = project / "configs/cora_secure.cfg"
    executable = args.executable.resolve(strict=True)
    affinity = sorted(os.sched_getaffinity(0))
    with tempfile.TemporaryDirectory(prefix="cora-forward-", dir=project / "tests") as temp:
        temp = Path(temp)
        logits = temp / "logits.i64"
        run = subprocess.run(["taskset", "--cpu-list", str(affinity[0]), executable, "--config", config,
                              "--check-integer-forward", "--logits-output", logits],
                             cwd=project, check=True, capture_output=True, text=True, timeout=60)
        report = json.loads(run.stdout)
        expected = {
            "integer_outputs_equal": True,
            "nodes": 2708,
            "edges": 13264,
            "components": 1,
            "classes": 7,
            "cpu_threads": 1,
            "logits_count": 18_956,
            "logits_digest": "be04018ed10663b5168cce5a2667c543619c2250a07b94fb30991003e93f069d",
        }
        for name, value in expected.items():
            if report[name] != value:
                raise RuntimeError(f"Cora report {name}={report[name]!r}, expected {value!r}")
        scores = list(struct.iter_unpack("<q", logits.read_bytes()))
        if len(scores) != expected["logits_count"] or not min(scores)[0] < 0 < max(scores)[0]:
            raise RuntimeError("incomplete signed row-major Cora logits")

        invalid = temp / "wrong-model.cfg"
        formal = config.read_text()
        mismatched = formal.replace("model_param_id = cora_planetoid_seed11", "model_param_id = wrong_cora_checkpoint")
        if formal == mismatched:
            raise RuntimeError("the Cora config no longer has the expected registered model identity")
        invalid.write_text(mismatched)
        rejected = subprocess.run([executable, "--config", invalid, "--check-integer-forward"],
                                  cwd=project, capture_output=True, text=True, timeout=60)
        if rejected.returncode == 0 or "model_param_id conflicts" not in rejected.stderr:
            raise RuntimeError(f"expected config-model mismatch rejection, received {rejected.stderr!r}")
        print(json.dumps({**report, "wrong_model_identity_rejected": True}))


if __name__ == "__main__":
    main()
