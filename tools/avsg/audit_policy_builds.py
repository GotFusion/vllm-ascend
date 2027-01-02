#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

POLICIES = ("default", "relax", "dynamic")
FORCED_POLICIES = ("force_ld", "force_stripe")


def sha256(p):
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def tree_sha(root):
    h = hashlib.sha256()
    for p in sorted(
        x
        for x in root.rglob("*")
        if x.is_file()
        and ".git" not in x.parts
        and not any(k in x.parts for k in ("build", "build_cache", "build_out", "output"))
    ):
        rel = p.relative_to(root).as_posix().encode()
        h.update(len(rel).to_bytes(8, "big"))
        h.update(rel)
        h.update(bytes.fromhex(sha256(p)))
    return h.hexdigest()


def val(path, key):
    if not path.is_file():
        return None
    for line in path.read_text(errors="replace").splitlines():
        name, sep, value = line.partition("=")
        if sep and name.partition(":")[0] == key:
            return value
    return None


def files(root, name):
    return sorted({p for p in root.rglob(name) if p.is_file()})


def audit(root):
    # The diagnostic pair has its own build root. Never count a normal policy
    # as one of the two controlled paths, or require five builds for one audit.
    forced = any((root / name).exists() for name in FORCED_POLICIES)
    if forced and any((root / name).exists() for name in POLICIES):
        raise ValueError("Use separate build roots for forced and normal AVSG policies")
    policies = FORCED_POLICIES if forced else POLICIES
    rows = []
    for policy in policies:
        src = root / policy
        build = src / "csrc" / "build"
        cache = build / "CMakeCache.txt"
        inv = src / "build-invocation.txt"
        status = val(inv, "build_status") or "UNKNOWN"
        runs = [
            {"path": str(p.relative_to(src)), "sha256": sha256(p), "bytes": p.stat().st_size}
            for p in files(src, "*.run")
        ]
        sos = [
            {"path": str(p.relative_to(src)), "sha256": sha256(p), "bytes": p.stat().st_size}
            for p in files(src, "libcust_opapi.so")
        ]
        # Only the deployed device objects carry the compile-time scheduler policy.
        # The host API may be identical and CPack can stage multiple copies of one run.
        kernels = {
            str(p.relative_to(src)): sha256(p)
            for p in files(build / "_CPack_Packages", "FusedQuantLightningIndexerAvsgMatch_*.o")
            if "ascend950" in p.parts
        }
        syms = []
        for s in sos:
            p = src / s["path"]
            q = subprocess.run(["nm", "-D", "--defined-only", str(p)], capture_output=True, text=True)
            syms += [x for x in q.stdout.splitlines() if "aclnnFusedQuantLightningIndexerAvsgMatch" in x]
        compile_files = files(src, "compile_commands.json")
        cmake_policy = val(cache, "AVSG_STRIPE_POLICY")
        prepare_policy = val(build / "prepare_build" / "CMakeCache.txt", "AVSG_STRIPE_POLICY")
        invocation = inv.read_text(errors="replace") if inv.is_file() else ""
        source_hash = tree_sha(src)
        fp = hashlib.sha256(f"{policy}|{cmake_policy}|{source_hash}|{invocation}".encode()).hexdigest()
        rows.append(
            {
                "policy": policy,
                "status": status,
                "exit_code": val(inv, "exit_code"),
                "build_dir": str(build),
                "source_tree_sha256": source_hash,
                "cmake_policy": cmake_policy,
                "prepare_policy": prepare_policy,
                "policy_verified": cmake_policy == prepare_policy == policy,
                "cache_dir": val(cache, "VLLM_ASCEND_BUILD_CACHE_DIR"),
                "cmake_home": val(cache, "CMAKE_HOME_DIRECTORY"),
                "build_invocation_sha256": sha256(inv),
                "compile_commands": [{"path": str(p.relative_to(src)), "sha256": sha256(p)} for p in compile_files],
                "run_artifacts": runs,
                "vendor_opapi_artifacts": sos,
                "exported_symbols": sorted(set(syms)),
                "device_kernels": kernels,
                "policy_fingerprint": fp,
            }
        )
    valid_runs = [x["sha256"] for r in rows for x in r["run_artifacts"] if x["sha256"]]
    valid_sos = [x["sha256"] for r in rows for x in r["vendor_opapi_artifacts"] if x["sha256"]]
    built = [r for r in rows if r["status"] == "PASS"]
    run_sets = [{x["sha256"] for x in row["run_artifacts"]} for row in built]
    kernel_sets = [frozenset(row["device_kernels"].values()) for row in built]
    return {
        "schema": "avsg-stripe-policy-build-audit-v4",
        "policies": rows,
        "built_policy_count": len(built),
        "distinct_run_hashes": len(set(valid_runs)),
        "distinct_opapi_hashes": len(set(valid_sos)),
        "complete_artifacts": len(built) == len(policies)
        and all(r["policy_verified"] for r in built)
        and all(len(runs) == 1 for runs in run_sets)
        and all(len(kernels) == 3 for kernels in kernel_sets),
        "collision_detected": any(a & b for i, a in enumerate(run_sets) for b in run_sets[:i])
        or len(set(filter(bool, kernel_sets))) < sum(map(bool, kernel_sets)),
        "execution": "static_file_audit_only",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    r = audit(a.root)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(r, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "built_policy_count": r["built_policy_count"],
                "statuses": {x["policy"]: x["status"] for x in r["policies"]},
                "policy_mismatches": [
                    x["policy"] for x in r["policies"] if x["status"] == "PASS" and not x["policy_verified"]
                ],
                "distinct_run_hashes": r["distinct_run_hashes"],
                "distinct_opapi_hashes": r["distinct_opapi_hashes"],
                "complete_artifacts": r["complete_artifacts"],
                "collision_detected": r["collision_detected"],
                "output": str(a.output),
            },
            sort_keys=True,
        )
    )
    if r["collision_detected"] or any(row["status"] == "PASS" and not row["policy_verified"] for row in r["policies"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
