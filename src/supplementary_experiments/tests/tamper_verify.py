#!/usr/bin/env python3
"""Verify-only negative mutations for an already verified supplementary proof.

This is deliberately not a fixture or Prove runner. It consumes a retained
proof/statement/receipt triple, copies the proof artifacts under the supplement
tree, mutates copies, and asks the independent CLI verifier to reject them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path


SCALAR_MODULUS = 52435875175126190479447740508185965837690552500527637822603658699938581184513
PROOF_MAGIC = b"GZKSUPP1"
NATIVE_MAGIC = b"GZKMECH2"


class FormatError(RuntimeError):
    pass


def u32(data: bytes | bytearray, offset: int) -> tuple[int, int]:
    if offset < 0 or offset + 4 > len(data):
        raise FormatError("truncated u32")
    return struct.unpack_from("<I", data, offset)[0], offset + 4


def u64(data: bytes | bytearray, offset: int) -> tuple[int, int]:
    if offset < 0 or offset + 8 > len(data):
        raise FormatError("truncated u64")
    return struct.unpack_from("<Q", data, offset)[0], offset + 8


def read_string(data: bytes | bytearray, offset: int) -> tuple[str, int, int]:
    size, offset = u32(data, offset)
    end = offset + size
    if end > len(data):
        raise FormatError("truncated string")
    try:
        value = bytes(data[offset:end]).decode("utf-8")
    except UnicodeDecodeError as error:
        raise FormatError("invalid UTF-8 string") from error
    return value, offset, end


def read_blob(data: bytes | bytearray, offset: int, max_size: int) -> tuple[int, int, int]:
    size, offset = u32(data, offset)
    if size > max_size or offset + size > len(data):
        raise FormatError("invalid or truncated blob")
    return offset, size, offset + size


def parse_outer(data: bytes | bytearray) -> tuple[int, int, str, int]:
    if bytes(data[:8]) != PROOF_MAGIC:
        raise FormatError("supplementary proof magic mismatch")
    version, offset = u32(data, 8)
    if version != 1:
        raise FormatError("unsupported supplementary proof version")
    strings = []
    scheme_start = -1
    for index in range(6):
        value, start, offset = read_string(data, offset)
        strings.append(value)
        if index == 1:
            scheme_start = start
    payload_size, offset = u64(data, offset)
    payload_start = offset
    if payload_size != len(data) - payload_start:
        raise FormatError("supplementary proof payload size mismatch")
    return payload_start, int(payload_size), strings[1], scheme_start


def parse_native(data: bytes | bytearray, payload_start: int, payload_size: int) -> tuple[list[tuple[str, int]], list[int]]:
    payload_end = payload_start + payload_size
    payload = data[payload_start:payload_end]
    if bytes(payload[:8]) != NATIVE_MAGIC:
        raise FormatError("native proof magic mismatch")
    version, offset = u32(payload, 8)
    if version != 2:
        raise FormatError("unsupported native proof version")
    offset += 2  # mechanism and variant
    for _ in range(6):
        _, _, offset = read_string(payload, offset)
    commitment_count, offset = u32(payload, offset)
    if commitment_count > 4096:
        raise FormatError("commitment count exceeds codec bound")
    for _ in range(commitment_count):
        _, _, offset = read_string(payload, offset)
        _, _, offset = read_blob(payload, offset, 128)
    group_count, offset = u32(payload, offset)
    if group_count > 512:
        raise FormatError("opening-group count exceeds codec bound")

    score_value_offsets: list[int] = []
    any_value_offsets: list[int] = []
    witness_offsets: list[int] = []
    for _ in range(group_count):
        _, _, offset = read_string(payload, offset)
        member_count, offset = u32(payload, offset)
        labels: list[str] = []
        for _ in range(member_count):
            label, _, offset = read_string(payload, offset)
            labels.append(label)
        value_offsets: list[int] = []
        for _ in range(member_count):
            start, size, offset = read_blob(payload, offset, 32)
            if size != 32:
                raise FormatError("field element is not 32 bytes")
            value_offsets.append(start)
            any_value_offsets.append(payload_start + start)
        for label, value_offset in zip(labels, value_offsets, strict=True):
            if label == "ff/H_node/8":
                score_value_offsets.append(payload_start + value_offset)
        witness_start, _, offset = read_blob(payload, offset, 128)
        witness_offsets.append(payload_start + witness_start)
    if offset != payload_size:
        raise FormatError("native proof has trailing or unparsed bytes")
    return score_value_offsets or any_value_offsets, witness_offsets


def parse_native_targets(data: bytes | bytearray, payload_start: int, payload_size: int) -> dict:
    """Return labeled commitment and opening offsets for targeted Verify-only mutations.

    Point bytes are not decoded or synthesized here: a point-swap mutation can
    only copy an encoding already present in the independently verified proof.
    """
    payload = data[payload_start:payload_start + payload_size]
    if bytes(payload[:8]) != NATIVE_MAGIC:
        raise FormatError("native proof magic mismatch")
    version, offset = u32(payload, 8)
    if version != 2:
        raise FormatError("unsupported native proof version")
    offset += 2  # mechanism and variant
    for _ in range(6):
        _, _, offset = read_string(payload, offset)

    commitment_count, offset = u32(payload, offset)
    if commitment_count > 4096:
        raise FormatError("commitment count exceeds codec bound")
    commitments: dict[str, dict] = {}
    for _ in range(commitment_count):
        label, _, offset = read_string(payload, offset)
        point_start, point_size, offset = read_blob(payload, offset, 128)
        if label in commitments:
            raise FormatError(f"duplicate commitment label {label}")
        commitments[label] = {
            "offset": payload_start + point_start,
            "size": point_size,
            "encoding": bytes(payload[point_start:point_start + point_size]),
        }

    group_count, offset = u32(payload, offset)
    if group_count > 512:
        raise FormatError("opening-group count exceeds codec bound")
    openings: list[dict] = []
    witness_offsets: list[int] = []
    for _ in range(group_count):
        group_label, _, offset = read_string(payload, offset)
        member_count, offset = u32(payload, offset)
        if member_count > 4096:
            raise FormatError("opening member count exceeds codec bound")
        labels = []
        for _ in range(member_count):
            label, _, offset = read_string(payload, offset)
            labels.append(label)
        values = []
        for _ in range(member_count):
            value_start, value_size, offset = read_blob(payload, offset, 32)
            if value_size != 32:
                raise FormatError("field element is not 32 bytes")
            values.append((value_start, value_size))
        for label, (value_start, value_size) in zip(labels, values, strict=True):
            openings.append({
                "group": group_label,
                "label": label,
                "offset": payload_start + value_start,
                "size": value_size,
            })
        witness_start, _, offset = read_blob(payload, offset, 128)
        witness_offsets.append(payload_start + witness_start)
    if offset != payload_size:
        raise FormatError("native proof has trailing or unparsed bytes")
    return {"commitments": commitments, "openings": openings, "witness_offsets": witness_offsets}


def find_opening_value_offset(data: bytes | bytearray, payload_start: int, payload_size: int,
                              group_label: str, commitment_label: str) -> int:
    """Find one exact opening field by its group and commitment labels."""
    targets = parse_native_targets(data, payload_start, payload_size)["openings"]
    matches = [entry for entry in targets
               if entry["group"] == group_label and entry["label"] == commitment_label]
    if len(matches) != 1:
        raise FormatError(
            f"expected exactly one opening for {commitment_label} in {group_label}; found {len(matches)}"
        )
    return matches[0]["offset"]


def swap_valid_commitment_point(data: bytearray, payload_start: int, payload_size: int,
                                target_label: str, donor_label: str) -> dict:
    """Replace one commitment with another proof-embedded valid point encoding."""
    commitments = parse_native_targets(data, payload_start, payload_size)["commitments"]
    if target_label not in commitments or donor_label not in commitments:
        raise FormatError(f"missing commitment point for target={target_label} donor={donor_label}")
    target = commitments[target_label]
    donor = commitments[donor_label]
    if target["size"] == 0 or target["size"] != donor["size"]:
        raise FormatError("commitment point encodings have incompatible sizes")
    if target["encoding"] == donor["encoding"]:
        raise FormatError("point-swap donor is identical to target encoding")
    data[target["offset"]:target["offset"] + target["size"]] = donor["encoding"]
    return {
        "target_label": target_label,
        "donor_label": donor_label,
        "target_offset": target["offset"],
        "donor_encoding_sha256": hashlib.sha256(donor["encoding"]).hexdigest(),
        "encoding_size_bytes": donor["size"],
        "encoding_source": "different commitment point copied from the same independently verified proof",
    }


def mutate_scalar(data: bytearray, offset: int) -> None:
    current = int.from_bytes(data[offset:offset + 32], "little")
    if current >= SCALAR_MODULUS:
        raise FormatError("opening scalar is non-canonical")
    data[offset:offset + 32] = ((current + 1) % SCALAR_MODULUS).to_bytes(32, "little")


def run_reject(binary: Path, proof_path: Path, statement_path: Path, srs: Path,
               output_dir: Path, label: str) -> str:
    receipt_path = output_dir / f"{label}.verify_receipt.json"
    command = [str(binary), "verify", "--proof", str(proof_path), "--statement", str(statement_path),
               "--srs", str(srs), "--receipt-out", str(receipt_path)]
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    if completed.returncode == 0:
        raise RuntimeError(f"independent verifier accepted negative mutation {label}")
    reason = (completed.stderr or completed.stdout).strip()
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("accepted") is not False:
            raise RuntimeError(f"negative mutation {label} did not produce an explicit rejected receipt")
    return reason


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--proof", required=True, type=Path)
    parser.add_argument("--statement", required=True, type=Path)
    parser.add_argument("--srs", required=True, type=Path)
    parser.add_argument("--verified-receipt", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    supplement_root = Path(__file__).resolve().parents[1]
    binary = args.binary.resolve(strict=True)
    proof_path = args.proof.resolve(strict=True)
    statement_path = args.statement.resolve(strict=True)
    srs = args.srs.resolve(strict=True)
    receipt_path = args.verified_receipt.resolve(strict=True)
    output_dir = args.output_dir.resolve()
    if supplement_root not in output_dir.parents:
        raise RuntimeError("negative-test outputs must stay under src/supplementary_experiments")

    original_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    proof_bytes = proof_path.read_bytes()
    statement_bytes = statement_path.read_bytes()
    proof_sha = hashlib.sha256(proof_bytes).hexdigest()
    statement_sha = hashlib.sha256(statement_bytes).hexdigest()
    if original_receipt.get("format") != "zkgat_supplementary_verify_receipt_v1" or \
            original_receipt.get("accepted") is not True or original_receipt.get("proof_sha256") != proof_sha or \
            original_receipt.get("statement_sha256") != statement_sha:
        raise RuntimeError("input proof/statement lack a matching prior independent-Verify success receipt")

    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(statement_path, output_dir / "statement.json")
    payload_start, payload_size, scheme, scheme_start = parse_outer(proof_bytes)
    if original_receipt.get("scheme") != scheme:
        raise RuntimeError("proof envelope scheme does not match its prior independent-Verify receipt")
    score_or_first_offsets, witness_offsets = parse_native(proof_bytes, payload_start, payload_size)
    if not score_or_first_offsets or not witness_offsets:
        raise FormatError("proof does not contain an opening evaluation and KZG witness")

    results: list[dict[str, str]] = []

    def save_and_check(label: str, mutation) -> None:
        altered = bytearray(proof_bytes)
        mutation(altered)
        path = output_dir / f"{label}.proof"
        path.write_bytes(altered)
        reason = run_reject(binary, path, output_dir / "statement.json", srs, output_dir, label)
        results.append({"mutation": label, "status": "rejected", "reason": reason})

    def scalar_mutation(data: bytearray) -> None:
        mutate_scalar(data, score_or_first_offsets[0])

    save_and_check("opening_scalar", scalar_mutation)

    if original_receipt.get("experiment") == "lookup":
        # parse_native returns the source-score opening when present; verify it
        # exists by scanning the already parsed proof payload before mutation.
        source_score_offset = find_score_opening_offset(proof_bytes, payload_start, payload_size)

        def score_mutation(data: bytearray) -> None:
            mutate_scalar(data, source_score_offset)

        save_and_check("source_score_evaluation", score_mutation)

        statement_text = statement_bytes.decode("utf-8")
        marker = '"source_score_sha256":"'
        marker_start = statement_text.find(marker)
        if marker_start < 0:
            raise FormatError("statement envelope has no source_score_sha256 binding")
        digest_start = marker_start + len(marker)
        digest_end = statement_text.find('"', digest_start)
        if digest_end < 0 or digest_end - digest_start != 64:
            raise FormatError("statement source-score digest is malformed")
        tampered_text = statement_text[:digest_start] + ("0" * 64) + statement_text[digest_end:]
        tampered_statement = output_dir / "source_score_hash.statement.json"
        tampered_statement.write_text(tampered_text, encoding="utf-8")
        reason = run_reject(binary, proof_path, tampered_statement, srs, output_dir, "source_score_hash")
        results.append({"mutation": "source_score_hash", "status": "rejected", "reason": reason})

    def witness_mutation(data: bytearray) -> None:
        data[witness_offsets[0]] ^= 1

    save_and_check("kzg_witness_byte", witness_mutation)

    def scheme_mutation(data: bytearray) -> None:
        if not scheme or scheme_start < 0:
            raise FormatError("proof scheme header is missing")
        data[scheme_start] = ord("X")

    save_and_check("scheme_header", scheme_mutation)

    summary = {
        "format": "zkgat_supplementary_nonformal_tamper_validation_v1",
        "classification": "NONFORMAL_VERIFY_ONLY_MUTATIONS",
        "experiment": original_receipt.get("experiment"),
        "scheme": original_receipt.get("scheme"),
        "dataset": original_receipt.get("dataset"),
        "base_proof_sha256": proof_sha,
        "base_statement_sha256": statement_sha,
        "base_independent_verify_receipt": str(receipt_path),
        "results": results,
    }
    (output_dir / "tamper_validation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"NONFORMAL_TAMPER_VALIDATION_OK mutations={len(results)} scheme={original_receipt.get('scheme')}")
    return 0


def find_score_opening_offset(data: bytes, payload_start: int, payload_size: int) -> int:
    payload = data[payload_start:payload_start + payload_size]
    if bytes(payload[:8]) != NATIVE_MAGIC:
        raise FormatError("native proof magic mismatch")
    _, offset = u32(payload, 8)
    offset += 2
    for _ in range(6):
        _, _, offset = read_string(payload, offset)
    commitment_count, offset = u32(payload, offset)
    for _ in range(commitment_count):
        _, _, offset = read_string(payload, offset)
        _, _, offset = read_blob(payload, offset, 128)
    group_count, offset = u32(payload, offset)
    for _ in range(group_count):
        _, _, offset = read_string(payload, offset)
        count, offset = u32(payload, offset)
        labels = []
        for _ in range(count):
            label, _, offset = read_string(payload, offset)
            labels.append(label)
        value_offsets = []
        for _ in range(count):
            start, size, offset = read_blob(payload, offset, 32)
            if size != 32:
                raise FormatError("field element is not 32 bytes")
            value_offsets.append(start)
        for label, value_offset in zip(labels, value_offsets, strict=True):
            if label == "ff/H_node/8":
                return payload_start + value_offset
        _, _, offset = read_blob(payload, offset, 128)
    raise FormatError("lookup proof has no opened source-score commitment ff/H_node/8")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:  # emit a concise machine-readable failure on stderr
        print(f"TAMPER_VALIDATION_ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
