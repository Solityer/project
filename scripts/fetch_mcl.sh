#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TARGET_DIR="${ROOT_DIR}/third_party/mcl"
MCL_REVISION="d1a53d4e1b4ef184c48adb3194db037695f97ad8"

if [ -e "${TARGET_DIR}/.git" ]; then
    if [ "$(git -C "${TARGET_DIR}" rev-parse HEAD)" != "${MCL_REVISION}" ]; then
        echo "mcl at ${TARGET_DIR} must be checked out at ${MCL_REVISION}" >&2
        exit 1
    fi
    if [ -f "${TARGET_DIR}/Makefile" ] && [ -f "${TARGET_DIR}/include/mcl/bn.hpp" ]; then
        echo "mcl already present at ${TARGET_DIR}"
        exit 0
    fi
    if [ -n "$(find "${TARGET_DIR}" -mindepth 1 -maxdepth 1 ! -name .git -print -quit)" ]; then
        echo "mcl worktree is incomplete and contains local files: ${TARGET_DIR}" >&2
        exit 1
    fi
    git -C "${TARGET_DIR}" restore --source="${MCL_REVISION}" --worktree -- .
    echo "mcl restored to ${TARGET_DIR}"
    exit 0
fi

git clone --no-checkout https://github.com/herumi/mcl.git "${TARGET_DIR}"
git -C "${TARGET_DIR}" checkout --detach "${MCL_REVISION}"
echo "mcl fetched to ${TARGET_DIR}"
