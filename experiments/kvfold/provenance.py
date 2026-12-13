#!/usr/bin/env python3
"""Cryptographic provenance helper covering executables, shared libs, git diff, and untracked sources."""
import hashlib
import os
import subprocess
import time

REPO_DIR = "/home/james/stochastic/llama-ropedemod"
BIN_DIR  = "/home/james/stochastic/build-ropedemod/bin"

SHARED_LIBS = [
    "libllama.so",
    "libggml-hip.so",
    "libggml-cpu.so",
    "libggml-base.so",
    "libggml.so",
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_untracked_hashes() -> dict:
    out = subprocess.check_output(
        ["git", "-C", REPO_DIR, "ls-files", "--others", "--exclude-standard"], text=True
    ).splitlines()
    res = {}
    for rel in sorted(out):
        full = os.path.join(REPO_DIR, rel)
        if os.path.isfile(full):
            res[rel] = sha256_file(full)
    return res


def get_provenance(binary_path: str) -> dict:
    git_head = subprocess.check_output(
        ["git", "-C", REPO_DIR, "rev-parse", "HEAD"], text=True
    ).strip()
    git_diff = subprocess.check_output(["git", "-C", REPO_DIR, "diff"])
    diff_sha = hashlib.sha256(git_diff).hexdigest()
    diff_stat = subprocess.check_output(
        ["git", "-C", REPO_DIR, "diff", "--shortstat"], text=True
    ).strip()
    libs = {}
    for lib in SHARED_LIBS:
        p = os.path.join(BIN_DIR, lib)
        if os.path.exists(p):
            libs[lib] = sha256_file(p)
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "binary_path": binary_path,
        "binary_sha256": sha256_file(binary_path) if os.path.exists(binary_path) else None,
        "binary_mtime": os.path.getmtime(binary_path) if os.path.exists(binary_path) else None,
        "shared_libs_sha256": libs,
        "git_head": git_head,
        "git_diff_sha256": diff_sha,
        "git_diff_shortstat": diff_stat,
        "untracked_files_sha256": get_untracked_hashes(),
    }
