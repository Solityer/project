#!/usr/bin/env python3

import argparse
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description="Check both integer SN layouts on the complete Cora graph.")
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    build = args.build.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="cora-sn-input-", dir=build / "tests") as directory:
        bundle = Path(directory) / "cora.input"
        metadata = Path(directory) / "cora.json"
        subprocess.run([build / "gatzk_mechanism", "prepare-real", "--config", project / "configs/cora_secure.cfg",
                        "--components", "0", "--real-input-out", bundle, "--metadata-out", metadata],
                       cwd=project, check=True, timeout=45)
        subprocess.run([build / "tests" / "check_cora_integer_sn", bundle], cwd=project, check=True, timeout=120)


if __name__ == "__main__":
    main()
