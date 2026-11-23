#!/usr/bin/env python3
"""Create and verify a byte-identical, read-only core-source root."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Any, Callable


SCHEMA = "zkgat.supplementary.context_root.v1"
EXCLUDED_SOURCE_PATHS = ["src/supplementary_experiments/**"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_inventory(root: Path, excluded_root_child: str | None = None) -> list[dict[str, str]]:
    if not root.is_dir():
        raise RuntimeError(f"context source directory is missing: {root}")
    entries: list[dict[str, str]] = []
    for current, directories, files in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        relative_dir = current_path.relative_to(root)
        if relative_dir == Path(".") and excluded_root_child:
            directories[:] = [name for name in directories if name != excluded_root_child]
        for name in sorted(directories):
            path = current_path / name
            if path.is_symlink():
                entries.append({"path": path.relative_to(root).as_posix(), "type": "symlink_dir", "target": os.readlink(path)})
        for name in sorted(files):
            path = current_path / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                entries.append({"path": relative, "type": "symlink_file", "target": os.readlink(path), "sha256": sha256_file(path)})
            elif path.is_file():
                entries.append({"path": relative, "type": "file", "sha256": sha256_file(path)})
    entries.sort(key=lambda entry: entry["path"])
    return entries


def _inventory_hash(inventory: list[dict[str, str]]) -> str:
    canonical = json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _hash_path(path: Path) -> str:
    resolved = path.resolve(strict=True)
    if resolved.is_file():
        return sha256_file(resolved)
    if resolved.is_dir():
        return _inventory_hash(_tree_inventory(resolved))
    raise RuntimeError(f"resource path is neither a file nor a directory: {resolved}")


def parse_config(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _copy_tree_readonly(source: Path, destination: Path, excluded_root_child: str | None = None) -> None:
    def ignore(directory: str, names: list[str]) -> set[str]:
        if excluded_root_child and Path(directory).resolve() == source.resolve():
            return {excluded_root_child} if excluded_root_child in names else set()
        return set()

    shutil.copytree(source, destination, symlinks=True, ignore=ignore)
    for current, directories, files in os.walk(destination, topdown=False, followlinks=False):
        current_path = Path(current)
        for name in files:
            path = current_path / name
            if not path.is_symlink():
                mode = stat.S_IMODE(path.stat().st_mode)
                path.chmod(mode & ~0o222)
        for name in directories:
            path = current_path / name
            if not path.is_symlink():
                mode = stat.S_IMODE(path.stat().st_mode)
                path.chmod(mode & ~0o222)
        if not current_path.is_symlink():
            mode = stat.S_IMODE(current_path.stat().st_mode)
            current_path.chmod(mode & ~0o222)


def _snapshot_source_inventory(project_root: Path) -> dict[str, list[dict[str, str]]]:
    return {
        "include": _tree_inventory(project_root / "include"),
        "src": _tree_inventory(project_root / "src", excluded_root_child="supplementary_experiments"),
        "configs": _tree_inventory(project_root / "configs"),
        "cmake": [{"path": "CMakeLists.txt", "type": "file", "sha256": sha256_file(project_root / "CMakeLists.txt")}],
    }


def _read_only_tree_inventory(snapshot_root: Path) -> dict[str, list[dict[str, str]]]:
    return {
        "include": _tree_inventory(snapshot_root / "include"),
        "src": _tree_inventory(snapshot_root / "src"),
        "configs": _tree_inventory(snapshot_root / "configs"),
        "cmake": [{"path": "CMakeLists.txt", "type": "file", "sha256": sha256_file(snapshot_root / "CMakeLists.txt")}],
    }


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _resolve_resource(project_root: Path, configured_path: str) -> Path:
    configured = Path(configured_path)
    return (configured if configured.is_absolute() else project_root / configured).resolve(strict=True)


def _resource_identity(configured: str, resolved: Path) -> dict[str, str]:
    return {"configured": configured, "resolved": str(resolved), "sha256": _hash_path(resolved)}


def _dataset_resources(project_root: Path, dataset: str, config: dict[str, str], progress: Callable[[str], None]) -> dict[str, dict[str, str]]:
    fields = ("data_root", "cache_root", "checkpoint_bundle", "srs_path")
    resource_paths: dict[str, dict[str, str]] = {}
    resolved_fields: dict[str, Path] = {}
    for name in fields:
        configured = config.get(name, "")
        if not configured:
            raise RuntimeError(f"{dataset}: secure config is missing {name}")
        resolved_fields[name] = _resolve_resource(project_root, configured)

    for name in fields:
        resolved = resolved_fields[name]
        progress(f"RESOURCE_HASH_BEGIN dataset={dataset} name={name} path={resolved}")
        resource_paths[name] = _resource_identity(config[name], resolved)
        progress(f"RESOURCE_HASH_DONE dataset={dataset} name={name} sha256={resource_paths[name]['sha256']}")

    dataset_cache = (resolved_fields["cache_root"] / dataset).resolve(strict=True)
    progress(f"RESOURCE_HASH_BEGIN dataset={dataset} name=dataset_cache path={dataset_cache}")
    resource_paths["dataset_cache"] = _resource_identity(str(Path(config["cache_root"]) / dataset), dataset_cache)
    progress(f"RESOURCE_HASH_DONE dataset={dataset} name=dataset_cache sha256={resource_paths['dataset_cache']['sha256']}")

    dataset_data = (resolved_fields["data_root"] / dataset).resolve(strict=False)
    if not dataset_data.exists() and dataset == "ogbn_arxiv":
        dataset_data = (resolved_fields["data_root"] / "ogbn-arxiv").resolve(strict=True)
    if dataset_data.exists():
        dataset_data = dataset_data.resolve(strict=True)
        progress(f"RESOURCE_HASH_BEGIN dataset={dataset} name=dataset_data path={dataset_data}")
        resource_paths["dataset_data"] = _resource_identity(str(dataset_data), dataset_data)
        progress(f"RESOURCE_HASH_DONE dataset={dataset} name=dataset_data sha256={resource_paths['dataset_data']['sha256']}")
    return resource_paths


def create_context_root(
    project_root: Path,
    supplementary_root: Path,
    dataset: str,
    progress: Callable[[str], None] = lambda _message: None,
) -> dict[str, Any]:
    project_root = project_root.resolve(strict=True)
    supplementary_root = supplementary_root.resolve(strict=True)
    original_config = project_root / "configs" / f"{dataset}_secure.cfg"
    if not original_config.is_file():
        raise RuntimeError(f"original secure config is missing: {original_config}")
    scale_chain_path = project_root / "configs" / "quantization_scale_chain.cfg"
    if not scale_chain_path.is_file():
        raise RuntimeError(f"canonical quantization scale-chain config is missing: {scale_chain_path}")

    progress(f"CONTEXT_SOURCE_HASH_BEGIN dataset={dataset}")
    source_inventory = _snapshot_source_inventory(project_root)
    source_hashes = {name: _inventory_hash(entries) for name, entries in source_inventory.items()}
    snapshot_payload = json.dumps(
        {"original_project_root": str(project_root), "source_hashes": source_hashes},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    snapshot_id = hashlib.sha256(snapshot_payload).hexdigest()
    context_root = supplementary_root / "runtime" / "context_roots" / snapshot_id
    manifest_path = context_root / "snapshot_manifest.json"
    progress(f"CONTEXT_SOURCE_HASH_DONE dataset={dataset} snapshot_id={snapshot_id}")

    if not context_root.exists():
        context_root.parent.mkdir(parents=True, exist_ok=True)
        staging_root = Path(tempfile.mkdtemp(prefix=f".{snapshot_id}.", dir=context_root.parent))
        try:
            progress(f"CONTEXT_SNAPSHOT_COPY_BEGIN dataset={dataset} snapshot_id={snapshot_id}")
            _copy_tree_readonly(project_root / "include", staging_root / "include")
            _copy_tree_readonly(project_root / "src", staging_root / "src", excluded_root_child="supplementary_experiments")
            _copy_tree_readonly(project_root / "configs", staging_root / "configs")
            shutil.copy2(project_root / "CMakeLists.txt", staging_root / "CMakeLists.txt")
            cmake_mode = stat.S_IMODE((staging_root / "CMakeLists.txt").stat().st_mode)
            (staging_root / "CMakeLists.txt").chmod(cmake_mode & ~0o222)

            copied_inventory = _read_only_tree_inventory(staging_root)
            copied_hashes = {name: _inventory_hash(entries) for name, entries in copied_inventory.items()}
            if copied_hashes != source_hashes:
                raise RuntimeError("bytewise context-source snapshot differs from the original source inventory")
            after_copy_inventory = _snapshot_source_inventory(project_root)
            after_copy_hashes = {name: _inventory_hash(entries) for name, entries in after_copy_inventory.items()}
            if after_copy_hashes != source_hashes:
                raise RuntimeError("original core/config sources changed while the read-only snapshot was being created")

            original_secure_config_hashes = {
                path.name: sha256_file(path) for path in sorted((project_root / "configs").glob("*_secure.cfg"))
            }
            manifest = {
                "schema": SCHEMA,
                "status": "SUCCESS",
                "snapshot_id": snapshot_id,
                "original_project_root": str(project_root),
                "context_project_root": str(context_root),
                "source_exclusions": EXCLUDED_SOURCE_PATHS,
                "source_hashes": source_hashes,
                "source_inventory": source_inventory,
                "copied_source_inventory": copied_inventory,
                "source_resource_paths": {
                    "include": str(project_root / "include"),
                    "src": str(project_root / "src"),
                    "configs": str(project_root / "configs"),
                    "cmake": str(project_root / "CMakeLists.txt"),
                },
                "original_secure_config_sha256": original_secure_config_hashes,
                "original_quantization_scale_chain_sha256": sha256_file(scale_chain_path),
                "resource_write_policy": "source/config snapshot is immutable; original data, cache, checkpoint, and SRS paths are read-only; experiment output/spill/TMP are supplementary-local",
            }
            atomic_json(staging_root / "snapshot_manifest.json", manifest)
            staging_root.chmod(stat.S_IMODE(staging_root.stat().st_mode) & ~0o222)
            os.rename(staging_root, context_root)
            progress(f"CONTEXT_SNAPSHOT_COPY_DONE dataset={dataset} snapshot_id={snapshot_id}")
        except Exception:
            shutil.rmtree(staging_root, ignore_errors=True)
            raise

    if not manifest_path.is_file():
        raise RuntimeError(f"context snapshot is incomplete: {context_root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA or manifest.get("status") != "SUCCESS" or manifest.get("snapshot_id") != snapshot_id:
        raise RuntimeError(f"context snapshot manifest is invalid: {manifest_path}")
    if manifest.get("original_project_root") != str(project_root):
        raise RuntimeError(f"context snapshot belongs to a different project root: {manifest_path}")
    actual_inventory = _read_only_tree_inventory(context_root)
    actual_hashes = {name: _inventory_hash(entries) for name, entries in actual_inventory.items()}
    if actual_hashes != source_hashes:
        raise RuntimeError(f"read-only context snapshot no longer matches original core/config sources: {context_root}")

    original_config_hash = sha256_file(original_config)
    if manifest.get("original_secure_config_sha256", {}).get(original_config.name) != original_config_hash:
        raise RuntimeError(f"original secure config changed after snapshot creation: {original_config}")
    scale_chain_hash = sha256_file(scale_chain_path)
    if manifest.get("original_quantization_scale_chain_sha256") != scale_chain_hash:
        raise RuntimeError(f"quantization scale-chain config changed after snapshot creation: {scale_chain_path}")
    progress(f"CONTEXT_RESOURCE_IDENTITY_BEGIN dataset={dataset}")
    resource_paths = _dataset_resources(project_root, dataset, parse_config(original_config), progress)
    progress(f"CONTEXT_RESOURCE_IDENTITY_DONE dataset={dataset}")

    provenance = {
        "schema": SCHEMA,
        "snapshot_id": snapshot_id,
        "original_project_root": str(project_root),
        "context_project_root": str(context_root),
        "context_manifest_path": str(manifest_path),
        "context_manifest_sha256": sha256_file(manifest_path),
        "source_exclusions": EXCLUDED_SOURCE_PATHS,
        "source_hashes": source_hashes,
        "original_dataset_config": str(original_config),
        "original_dataset_config_sha256": original_config_hash,
        "original_quantization_scale_chain": str(scale_chain_path),
        "original_quantization_scale_chain_sha256": scale_chain_hash,
        "resource_paths": resource_paths,
        "auto_prepare_dataset": False,
        "resource_write_policy": manifest["resource_write_policy"],
    }
    return {
        "context_root": context_root,
        "config_path": context_root / "configs" / f"{dataset}_secure.cfg",
        "manifest_path": manifest_path,
        "manifest": manifest,
        "manifest_sha256": provenance["context_manifest_sha256"],
        "provenance": provenance,
    }
