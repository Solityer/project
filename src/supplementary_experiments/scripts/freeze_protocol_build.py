#!/usr/bin/env python3
"""Build once and atomically publish a hash-addressed supplementary binary."""

from __future__ import annotations

import hashlib
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path


PROJECT = Path("/home/pzh/project")
SUPPLEMENT = PROJECT / "src/supplementary_experiments"
BUILD = SUPPLEMENT / "build"
TARGET = BUILD / "CMakeFiles/gatzk_supplementary.dir"
BUILD_MAKE = TARGET / "build.make"
FLAGS_MAKE = TARGET / "flags.make"
LINK_FILE = TARGET / "link.txt"
CACHE_FILE = BUILD / "CMakeCache.txt"
COMPILE_COMMANDS = BUILD / "compile_commands.json"
BINARY = BUILD / "bin/gatzk_supplementary"
CORE_LIBRARY = BUILD / "gatzk-core/libgatzkml.a"
CORE_HEADER = BUILD / "generated/gatzk/build_provenance.hpp"
CORE_MANIFEST = BUILD / "generated/gatzk/source_manifest.json"
BUILD_LOG = SUPPLEMENT / "logs/build/protocol_final_freeze_build.log"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")


def root_relative(path: Path) -> str:
    return Path(os.path.relpath(str(path), str(SUPPLEMENT))).as_posix()


def digest_records(records: list[dict], algorithm: str) -> str:
    files = sorted(
        ({"path": record["path"], "sha256": record["sha256"]} for record in records),
        key=lambda record: record["path"],
    )
    return hashlib.sha256(canonical_json({"algorithm": algorithm, "files": files})).hexdigest()


def parse_cache_value(cache_text: str, key: str) -> str:
    match = re.search(rf"^{re.escape(key)}:[^=]*=(.*)$", cache_text, re.MULTILINE)
    return match.group(1).strip() if match else ""


def read_flags() -> dict[str, str]:
    values: dict[str, str] = {}
    for line in FLAGS_MAKE.read_text(encoding="utf-8").splitlines():
        if " = " not in line or line.lstrip().startswith("#"):
            continue
        key, value = line.split(" = ", 1)
        values[key.strip()] = value
    for key in ("CXX_DEFINES", "CXX_INCLUDES", "CXX_FLAGS"):
        if key not in values:
            raise RuntimeError(f"{FLAGS_MAKE} is missing {key}")
    return values


def compile_commands() -> list[dict]:
    flags = read_flags()
    result = []
    for line in BUILD_MAKE.read_text(encoding="utf-8").splitlines():
        command = line.strip()
        if (
            not command.startswith("/usr/bin/c++ ")
            or " -c " not in command
            or "CMakeFiles/gatzk_supplementary.dir/" not in command
        ):
            continue
        for key in ("CXX_DEFINES", "CXX_INCLUDES", "CXX_FLAGS"):
            command = command.replace(f"$({key})", flags[key])
        source = Path(command.rsplit(" -c ", 1)[1])
        if not source.is_absolute():
            source = BUILD / source
        source = Path(os.path.abspath(source))
        result.append({"source": source, "command": command})
    result.sort(key=lambda record: root_relative(record["source"]))
    if len(result) != 6:
        raise RuntimeError(f"expected 6 final executable translation units, found {len(result)}")
    return result


def parse_depfile(path: Path) -> list[Path]:
    text = path.read_text(encoding="utf-8").replace("\\\n", " ")
    if ":" not in text:
        raise RuntimeError(f"malformed dependency file: {path}")
    dependencies = []
    for token in shlex.split(text.split(":", 1)[1]):
        dependency = Path(token)
        if not dependency.is_absolute():
            dependency = BUILD / dependency
        dependency = Path(os.path.abspath(dependency))
        if dependency.is_file():
            dependencies.append(dependency)
    return dependencies


def copy_destination(path: Path) -> tuple[str, str]:
    absolute = Path(os.path.abspath(path))
    try:
        project_relative = absolute.relative_to(PROJECT).as_posix()
        return "project", project_relative
    except ValueError:
        pass
    return "external", absolute.as_posix().lstrip("/")


def collect_inputs(commands: list[dict]) -> list[dict]:
    included_by: dict[str, set[str]] = {}
    for command in commands:
        object_match = re.search(r"-MT\s+(\S+)", command["command"])
        if not object_match:
            raise RuntimeError(f"compile command has no object target: {command['source']}")
        depfile = BUILD / (object_match.group(1) + ".d")
        if not depfile.is_file():
            raise RuntimeError(f"missing compiled dependency file: {depfile}")
        for dependency in parse_depfile(depfile):
            included_by.setdefault(str(dependency), set()).add(root_relative(command["source"]))
    for command in commands:
        included_by.setdefault(str(command["source"]), set())
    for path in (
        SUPPLEMENT / "CMakeLists.txt",
        CORE_HEADER,
        CORE_MANIFEST,
    ):
        if not path.is_file():
            raise RuntimeError(f"required build input is missing: {path}")
        included_by.setdefault(str(path), set())

    translation_units = {str(command["source"]) for command in commands}
    records = []
    for path_text, users in sorted(included_by.items()):
        path = Path(path_text)
        if not path.is_file():
            raise RuntimeError(f"build input disappeared: {path}")
        relative = root_relative(path)
        if path == SUPPLEMENT / "CMakeLists.txt":
            role, scope = "supplementary_build_configuration", "protocol_adapter"
        elif path_text in translation_units:
            role, scope = "compiled_translation_unit", "protocol_adapter"
        elif path == CORE_HEADER:
            role, scope = "generated_native_build_provenance_header", "native_core_provenance"
        elif path == CORE_MANIFEST:
            role, scope = "generated_native_source_manifest", "native_core_provenance"
        elif path.is_relative_to(SUPPLEMENT) and not path.is_relative_to(BUILD):
            role, scope = "supplementary_header_dependency", "protocol_adapter"
        elif path.is_relative_to(PROJECT / "include") or path.is_relative_to(PROJECT / "src"):
            role, scope = "native_core_header_dependency", "native_core_input"
        elif path.is_relative_to(PROJECT / "third_party"):
            role, scope = "project_third_party_header_dependency", "native_core_input"
        else:
            role, scope = "compiler_or_cuda_header_dependency", "toolchain_input"
        copy_scope, copy_subpath = copy_destination(path)
        if path == CORE_HEADER:
            copy_rel = "provenance/build_provenance.hpp"
        elif path == CORE_MANIFEST:
            copy_rel = "provenance/source_manifest.json"
        else:
            copy_rel = f"sources/inputs/{copy_scope}/{copy_subpath}"
        records.append(
            {
                "path": relative,
                "role": role,
                "scope": scope,
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
                "included_by": sorted(users),
                "_absolute": str(path),
                "_copy_relative": copy_rel,
            }
        )
    return sorted(records, key=lambda record: record["path"])


def command_output(argv: list[str]) -> str:
    return subprocess.run(
        argv, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True
    ).stdout.strip()


def parse_selection_output() -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection-output",
        default="runtime/protocol_build/selected.json",
        help="supplement-root-relative pointer filename directly under runtime/protocol_build",
    )
    args = parser.parse_args()
    relative = Path(args.selection_output)
    if relative.is_absolute() or relative.parent != Path("runtime/protocol_build") or relative.name in ("", ".", ".."):
        raise RuntimeError("--selection-output must name a direct child of runtime/protocol_build under the supplementary root")
    package_root = SUPPLEMENT / "runtime/protocol_build"
    package_root.mkdir(parents=True, exist_ok=True)
    if package_root.is_symlink():
        raise RuntimeError("runtime/protocol_build must not be a symlink")
    selected_path = package_root / relative.name
    if selected_path.is_symlink():
        raise RuntimeError("selection output must not be a symlink")
    if selected_path.exists() and not selected_path.is_file():
        raise RuntimeError("selection output must be a regular file when it already exists")
    return selected_path


def main() -> int:
    selected_path = parse_selection_output()
    build_log_path = BUILD_LOG
    if selected_path.name != "selected.json":
        build_log_path = BUILD_LOG.with_name(
            f"protocol_final_freeze_build.{selected_path.stem.removeprefix('selected.')}.log"
        )
    required = (
        BUILD_MAKE,
        FLAGS_MAKE,
        LINK_FILE,
        CACHE_FILE,
        COMPILE_COMMANDS,
        BINARY,
        CORE_LIBRARY,
        CORE_HEADER,
        CORE_MANIFEST,
    )
    if any(not path.is_file() for path in required):
        raise RuntimeError("final executable or build provenance inputs are missing")

    commands = compile_commands()
    before = collect_inputs(commands)
    before_hash = digest_records(before, "zkgat_supplementary_compiled_input_tree_v1")

    build_command = ["cmake", "--build", "build", "--target", "gatzk_supplementary", "-j2"]
    build_result = subprocess.run(
        build_command,
        cwd=SUPPLEMENT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    build_log_path.parent.mkdir(parents=True, exist_ok=True)
    build_log_path.write_text(
        "command=" + " ".join(shlex.quote(value) for value in build_command)
        + "\nexit_code=" + str(build_result.returncode) + "\n" + build_result.stdout,
        encoding="utf-8",
    )
    if build_result.returncode != 0:
        raise RuntimeError(f"incremental build failed; see {root_relative(build_log_path)}")

    after = collect_inputs(commands)
    before_values = {record["path"]: record["sha256"] for record in before}
    after_values = {record["path"]: record["sha256"] for record in after}
    after_hash = digest_records(after, "zkgat_supplementary_compiled_input_tree_v1")
    if before_values != after_values:
        raise RuntimeError(f"compiled source inputs changed across build: {before_hash} -> {after_hash}")

    binary_hash = sha256_file(BINARY)
    core_doc = json.loads(CORE_MANIFEST.read_text(encoding="utf-8"))
    header_text = CORE_HEADER.read_text(encoding="utf-8")
    embedded = re.search(r'kSourceTreeHash\[\] = "([0-9a-f]{64})"', header_text)
    if not embedded or embedded.group(1) != core_doc.get("source_tree_hash"):
        raise RuntimeError("generated native build-provenance header and source manifest disagree")

    package_root = SUPPLEMENT / "runtime/protocol_build"
    package_root.mkdir(parents=True, exist_ok=True)
    relative_package = f"runtime/protocol_build/{binary_hash}"
    final_package = SUPPLEMENT / relative_package
    if final_package.exists():
        raise RuntimeError(f"hash-addressed package already exists: {final_package}")
    staging = package_root / f".staging.{binary_hash}.{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()

    shutil.copy2(BINARY, staging / "gatzk_supplementary")
    (staging / "gatzk_supplementary").chmod(0o555)
    final_files = []
    for record in after:
        source = Path(record["_absolute"])
        copy_relative = record["_copy_relative"]
        destination = staging / copy_relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        final_files.append(
            {
                key: value
                for key, value in record.items()
                if not key.startswith("_")
            }
            | {"copy_path": f"{relative_package}/{copy_relative}"}
        )

    provenance_records = []
    for path, destination_name in (
        (CACHE_FILE, "CMakeCache.txt"),
        (FLAGS_MAKE, "flags.make"),
        (BUILD_MAKE, "build.make"),
        (LINK_FILE, "link.txt"),
        (COMPILE_COMMANDS, "compile_commands.json"),
    ):
        destination = staging / "provenance" / destination_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        provenance_records.append(
            {
                "path": root_relative(path),
                "sha256": sha256_file(path),
                "copy_path": f"{relative_package}/provenance/{destination_name}",
            }
        )

    adapter_records = [record for record in final_files if record["scope"] == "protocol_adapter"]
    protocol_hash = digest_records(adapter_records, "zkgat_supplementary_protocol_tree_v1")
    source_manifest = {
        "schema": "zkgat_supplementary_source_manifest_v1",
        "root_path": ".",
        "algorithm": "sha256:canonical-json(sorted-path-sha256-records)",
        "protocol_tree_algorithm": "sha256:canonical-json(sorted-path-sha256-records where scope=protocol_adapter)",
        "compiled_input_tree_algorithm": "sha256:canonical-json(sorted-path-sha256-records)",
        "file_count": len(final_files),
        "protocol_source_file_count": len(adapter_records),
        "protocol_source_tree_sha256": protocol_hash,
        "compiled_input_tree_sha256": after_hash,
        "files": final_files,
    }
    source_bytes = canonical_json(source_manifest) + b"\n"
    (staging / "source_manifest.json").write_bytes(source_bytes)
    source_hash = hashlib.sha256(source_bytes).hexdigest()

    cache_text = CACHE_FILE.read_text(encoding="utf-8")
    flags = read_flags()
    compile_records = [
        {"source_path": root_relative(record["source"]), "command": record["command"]}
        for record in commands
    ]
    compile_doc = json.loads(COMPILE_COMMANDS.read_text(encoding="utf-8"))
    compile_coverage = sum(
        1
        for item in compile_doc
        if "CMakeFiles/gatzk_supplementary.dir/" in item.get("output", "") + item.get("command", "")
    )
    cuda_text = command_output(["/usr/local/cuda/bin/nvcc", "--version"])
    cuda_match = re.search(r"Cuda compilation tools, release ([^,\n]+)(?:, ([^\n]+))?", cuda_text)
    cuda_version = (
        f"release {cuda_match.group(1)}, {cuda_match.group(2)}" if cuda_match and cuda_match.group(2)
        else (f"release {cuda_match.group(1)}" if cuda_match else cuda_text)
    )
    compile_banner = command_output(["/usr/bin/c++", "--version"]).splitlines()[0]
    cache_value = lambda key: parse_cache_value(cache_text, key)
    flags_joined = " ".join(flags.values())
    backend_match = re.search(r'GATZK_CRYPTO_BACKEND_NAME=\\?"([^" ]+)', flags_joined)
    backend = backend_match.group(1) if backend_match else ("mcl" if "GATZK_USE_MCL=1" in flags_joined else "unknown")

    build_manifest = {
        "schema": "zkgat_supplementary_protocol_build_v1",
        "binary_path": f"{relative_package}/gatzk_supplementary",
        "binary_sha256": binary_hash,
        "build_manifest_path": f"{relative_package}/build_manifest.json",
        "source_manifest_path": f"{relative_package}/source_manifest.json",
        "source_manifest_sha256": source_hash,
        "protocol_source_tree_sha256": protocol_hash,
        "native_core_source_tree_sha256": core_doc["source_tree_hash"],
        "native_core_library_path": root_relative(CORE_LIBRARY),
        "native_core_library_sha256": sha256_file(CORE_LIBRARY),
        "compiler_id": "GNU",
        "compiler_version": "13.3.0",
        "compiler_banner": compile_banner,
        "cuda_version": cuda_version,
        "build_type": cache_value("CMAKE_BUILD_TYPE"),
        "compile_flags": compile_records,
        "link_flags": LINK_FILE.read_text(encoding="utf-8").strip(),
        "source_hash_before_build": before_hash,
        "source_hash_after_build": after_hash,
        "source_stable": True,
        "source_hash_algorithm": "sha256:canonical-json(sorted-path-sha256-records)",
        "native_core_provenance_header_path": f"{relative_package}/provenance/build_provenance.hpp",
        "native_core_provenance_header_sha256": sha256_file(CORE_HEADER),
        "native_core_source_manifest_path": f"{relative_package}/provenance/source_manifest.json",
        "native_core_source_manifest_sha256": sha256_file(CORE_MANIFEST),
        "native_core_embedded_source_tree_hash": core_doc["source_tree_hash"],
        "native_core_source_manifest_build_path": root_relative(CORE_MANIFEST),
        "native_core_provenance_header_build_path": root_relative(CORE_HEADER),
        "native_core_manifest_inventory_id": core_doc.get("inventory_id"),
        "native_core_manifest_file_count": core_doc.get("file_count"),
        "compile_commands_path": root_relative(COMPILE_COMMANDS),
        "compile_commands_sha256": sha256_file(COMPILE_COMMANDS),
        "compile_commands_supplementary_entry_count": compile_coverage,
        "adapter_compile_rules_path": root_relative(BUILD_MAKE),
        "adapter_flags_make_path": root_relative(FLAGS_MAKE),
        "adapter_link_file_path": root_relative(LINK_FILE),
        "captured_build_config_files": provenance_records,
        "cmake_version": command_output(["cmake", "--version"]).splitlines()[0],
        "cuda_architectures": cache_value("CMAKE_CUDA_ARCHITECTURES"),
        "crypto_backend": backend,
        "final_build_command": build_command,
    }
    build_bytes = canonical_json(build_manifest) + b"\n"
    (staging / "build_manifest.json").write_bytes(build_bytes)
    build_hash = hashlib.sha256(build_bytes).hexdigest()

    for path in staging.rglob("*"):
        if path.is_file():
            path.chmod(0o555 if path.name == "gatzk_supplementary" else 0o444)
    for path in sorted((path for path in staging.rglob("*") if path.is_dir()), key=lambda path: len(path.parts), reverse=True):
        path.chmod(0o555)
    staging.chmod(0o555)
    os.replace(staging, final_package)

    selected = {
        "schema": "zkgat_supplementary_selected_build_v1",
        "binary_path": f"{relative_package}/gatzk_supplementary",
        "binary_sha256": binary_hash,
        "build_manifest_path": f"{relative_package}/build_manifest.json",
        "build_manifest_sha256": build_hash,
    }
    selected_temp = package_root / f".selected.{os.getpid()}.tmp"
    selected_bytes = canonical_json(selected) + b"\n"
    with selected_temp.open("wb") as output:
        output.write(selected_bytes)
        output.flush()
        os.fsync(output.fileno())
    selected_temp.chmod(0o444)
    os.replace(selected_temp, selected_path)
    package_fd = os.open(package_root, os.O_RDONLY)
    try:
        os.fsync(package_fd)
    finally:
        os.close(package_fd)

    summary = {
        "build_exit_code": build_result.returncode,
        "build_log": root_relative(build_log_path),
        "binary_path": selected["binary_path"],
        "binary_sha256": binary_hash,
        "build_manifest_path": selected["build_manifest_path"],
        "build_manifest_sha256": build_hash,
        "source_manifest_path": f"{relative_package}/source_manifest.json",
        "source_manifest_sha256": source_hash,
        "protocol_source_tree_sha256": protocol_hash,
        "native_core_source_tree_sha256": core_doc["source_tree_hash"],
        "source_hash_before_build": before_hash,
        "source_hash_after_build": after_hash,
        "source_stable": True,
        "source_manifest_file_count": len(final_files),
        "adapter_compile_command_count": len(compile_records),
        "compile_commands_supplementary_entry_count": compile_coverage,
        "selected_path": root_relative(selected_path),
    }
    status_name = "protocol_build_freeze_status.json"
    if selected_path.name != "selected.json":
        status_name = f"protocol_build_freeze_status.{selected_path.stem.removeprefix('selected.')}.json"
    (SUPPLEMENT / "logs/build" / status_name).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
