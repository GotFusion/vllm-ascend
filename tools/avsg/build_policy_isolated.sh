#!/usr/bin/env bash
set -euo pipefail
SRC_ROOT=${1:?source vllm-ascend checkout required}
OUT_ROOT=${2:?private output root required}
SOC=${SOC:-ascend950}
OPS=${OPS:-fused_quant_lightning_indexer_avsg_match}
USE_GIT_APPLY_SHIM=${USE_GIT_APPLY_SHIM:-0}
DECORATOR_PYTHONPATH=${DECORATOR_PYTHONPATH:-}
COMPAT_PYTHONPATH=${COMPAT_PYTHONPATH:-}
POLICIES=${POLICIES:-default relax dynamic}
mkdir -p "$OUT_ROOT"
cp "$SRC_ROOT/tools/avsg/audit_policy_builds.py" "$OUT_ROOT/audit_policy_builds.py"
SOURCE_TREE_SHA256=$(python3 - "$SRC_ROOT" <<'PY3'
import hashlib, pathlib, sys
r=pathlib.Path(sys.argv[1]); h=hashlib.sha256()
for p in sorted(x for x in r.rglob('*') if x.is_file() and '.git' not in x.parts and not any(k in x.parts for k in ('build','build_cache','build_out','output'))):
    rel=p.relative_to(r).as_posix().encode(); h.update(len(rel).to_bytes(8,'big')); h.update(rel); h.update(hashlib.sha256(p.read_bytes()).digest())
print(h.hexdigest())
PY3
)
overall=0
for policy in $POLICIES; do
  case "$policy" in
    default|relax|dynamic|force_ld|force_stripe) ;;
    *) echo "Unknown AVSG policy: $policy" >&2; exit 2 ;;
  esac
  dst="$OUT_ROOT/$policy"
  if [[ -e "$dst" ]]; then echo "refusing existing destination $dst" >&2; exit 2; fi
  mkdir -p "$dst"
  tar -C "$SRC_ROOT" --exclude=.git -cf - . | tar -C "$dst" -xf -
  mkdir -p "$dst/build_cache" "$dst/build_out" "$dst/output"
  python3 - "$dst/csrc/build.sh" "$policy" "$dst" <<'PY2'
from pathlib import Path
import sys
p=Path(sys.argv[1]); policy=sys.argv[2]; root=sys.argv[3]
s=p.read_text()
if s.count('CUSTOM_OPTION="-DBUILD_OPEN_PROJECT=ON"') != 1:
    raise SystemExit("cannot locate the policy injection point")
s=s.replace('CUSTOM_OPTION="-DBUILD_OPEN_PROJECT=ON"', f'CUSTOM_OPTION="-DBUILD_OPEN_PROJECT=ON -DAVSG_STRIPE_POLICY={policy}"', 1)
s=s.replace('BUILD_DIR=${CURRENT_DIR}/build', f'BUILD_DIR="{root}/csrc/build"', 1)
s=s.replace('OUTPUT_DIR=${CURRENT_DIR}/output', f'OUTPUT_DIR="{root}/csrc/output"', 1)
s=s.replace('BUILD_OUT_DIR=${CURRENT_DIR}/build_out', f'BUILD_OUT_DIR="{root}/csrc/build_out"', 1)
p.write_text(s)
PY2
  src_sha="$SOURCE_TREE_SHA256"
  cat > "$dst/build-invocation.txt" <<EOF2
policy=$policy
source_root=$SRC_ROOT
source_tree_sha256=$src_sha
build_dir=$dst/csrc/build
cache_dir=$dst/build_cache
build_out_dir=$dst/csrc/build_out
output_dir=$dst/csrc/output
cmake_policy=-DAVSG_STRIPE_POLICY=$policy
command=bash build.sh --pkg --soc=$SOC --ops=$OPS -j4
npu_execution=disabled
decorator_pythonpath=$DECORATOR_PYTHONPATH
compat_pythonpath=$COMPAT_PYTHONPATH
EOF2
  status=0
  shim_dir="$dst/shim-bin"
  if [[ "$USE_GIT_APPLY_SHIM" == "1" ]]; then
    mkdir -p "$shim_dir"
    # CMake invokes this as `patch -p1 < patchfile`, so the shell has already
    # connected stdin. Normalize only this input and apply it in the current tree.
    cat > "$shim_dir/patch" <<'SHIM'
#!/usr/bin/env python3
import pathlib, subprocess, sys, tempfile
if sys.argv[1:] != ['-p1']:
    print('git-apply shim only supports -p1', file=sys.stderr); raise SystemExit(2)
data=sys.stdin.buffer.read().replace(b'\r\n', b'\n').replace(b'\r', b'\n')
if not data.endswith(b'\n'): data += b'\n'
with tempfile.NamedTemporaryFile() as f:
    f.write(data); f.flush()
    check=subprocess.run(['git','apply','--check','-p1',f.name])
    if check.returncode: raise SystemExit(check.returncode)
    raise SystemExit(subprocess.run(['git','apply','-p1',f.name]).returncode)
SHIM
    chmod +x "$shim_dir/patch"
    printf 'git_apply_shim=enabled\nshim_path=%s\nshim_sha256=%s\n' "$shim_dir" "$(sha256sum "$shim_dir/patch" | awk '{print $1}')" >> "$dst/build-invocation.txt"
    for patch_file in "$dst/csrc/cmake/third_party/build/modules/patch/"*.patch; do
      [[ -f "$patch_file" ]] && printf 'patch_%s_sha256=%s\n' "$(basename "$patch_file")" "$(sha256sum "$patch_file" | awk '{print $1}')" >> "$dst/build-invocation.txt"
    done
  else
    printf 'git_apply_shim=disabled\n' >> "$dst/build-invocation.txt"
  fi
  (
    cd "$dst/csrc"
    export VLLM_ASCEND_BUILD_CACHE_DIR="$dst/build_cache"
    export BUILD_DIR="$dst/csrc/build" OUTPUT_DIR="$dst/csrc/output" BUILD_OUT_DIR="$dst/csrc/build_out"
    if [[ "$USE_GIT_APPLY_SHIM" == "1" ]]; then export PATH="$shim_dir:$PATH"; fi
    if [[ -n "$COMPAT_PYTHONPATH" ]]; then export PYTHONPATH="$COMPAT_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"; fi
    if [[ -n "$DECORATOR_PYTHONPATH" ]]; then export PYTHONPATH="$DECORATOR_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"; fi
    # The nested make in prepare.sh does not inherit the outer -j4 limit.
    MAX_JOBS=4 bash build.sh --pkg --soc="$SOC" --ops="$OPS" -j4
  ) >"$dst/build-$policy.log" 2>&1 || status=$?
  for cache in "$dst/csrc/build/"{,prepare_build/}CMakeCache.txt; do
    if ! grep -Eq "^AVSG_STRIPE_POLICY:[^=]+=$policy$" "$cache"; then
      echo "AVSG policy mismatch: expected $policy in $cache" >&2
      if [[ $status -eq 0 ]]; then status=2; fi
    fi
  done
  if [[ $status -eq 0 ]]; then result=PASS; else result=FAILED; overall=1; fi
  printf 'build_status=%s\nexit_code=%s\n' "$result" "$status" >> "$dst/build-invocation.txt"
  python3 "$OUT_ROOT/audit_policy_builds.py" "$OUT_ROOT" --output "$dst/build-audit.json" || overall=1
done
exit "$overall"
