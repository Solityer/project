#!/usr/bin/env python3
"""NONFORMAL marker-only task used to validate detached launcher survival."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marker", required=True, type=Path)
    parser.add_argument("--delay", required=True, type=float)
    args = parser.parse_args()
    if args.delay < 1 or args.delay > 60:
        raise SystemExit("delay must be between 1 and 60 seconds")
    time.sleep(args.delay)
    args.marker.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "classification": "NONFORMAL_DETACHMENT_SMOKE_ONLY",
        "pid": os.getpid(),
        "written_at_utc": datetime.now(timezone.utc).isoformat(),
        "delay_seconds": args.delay,
    }
    temporary = args.marker.with_suffix(args.marker.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.marker)
    print(f"NONFORMAL_DETACHED_MARKER_WRITTEN {args.marker}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
